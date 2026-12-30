from langchain.agents import create_agent
from agent.tools.agent_tools import rag_summarize, get_weather, get_user_location, get_user_id, \
    get_current_month, fetch_external_data, fill_context_for_report
from agent.tools.middleware import monitor_tool, report_prompt_switch, log_before_model
from model.factory import get_chat_model
from utils.config_handler import agent_conf
from utils.prompt_loader import load_system_prompts


class ReactAgent:
    def __init__(self):
        self.agent = create_agent(
            model=get_chat_model(),
            system_prompt=load_system_prompts(),
            tools=[
                rag_summarize,
                get_weather,
                get_user_location,
                get_user_id,
                get_current_month,
                fetch_external_data,
                fill_context_for_report
            ],
            middleware=[
                monitor_tool,
                log_before_model,
                report_prompt_switch
            ]
        )

    def _trim_history(self, history: list) -> list[dict]:
        """按消息条数和字符预算倒序裁剪历史对话，并确保裁剪后首条消息为 user。"""
        max_messages = int(agent_conf.get("max_history_messages", 12))
        max_chars = int(agent_conf.get("max_history_chars", 6000))
        if not history or max_messages <= 0 or max_chars <= 0:
            return []

        single_limit = max(1, max_chars // 2)
        kept: list[dict] = []
        total_chars = 0

        for item in reversed(history):
            role = item["role"] if isinstance(item, dict) else item.role
            content = item["content"] if isinstance(item, dict) else item.content
            if not content:
                continue

            text = str(content)
            if len(text) > single_limit:
                text = text[:single_limit] + "..."

            if kept and (len(kept) >= max_messages or total_chars + len(text) > max_chars):
                break
            if not kept and len(text) > max_chars:
                text = text[:max_chars]

            kept.append({"role": role, "content": text})
            total_chars += len(text)

        kept.reverse()
        while kept and kept[0]["role"] != "user":
            kept.pop(0)
        return kept

    def _build_input(self, query: str, history: list | None = None):
        messages = self._trim_history(history) if history else []
        messages.append({
            "role": "user",
            "content": query,
        })
        return {"messages": messages}

    def _is_final_ai_message(self, msg) -> bool:
        """过滤 HumanMessage、ToolMessage 以及带 tool_calls 的中间 AIMessage，仅保留最终助手回复。"""
        if isinstance(msg, dict):
            return msg.get("role") == "assistant" and not msg.get("tool_calls")

        if getattr(msg, "tool_calls", None):
            return False

        msg_type = getattr(msg, "type", None)
        class_name = msg.__class__.__name__
        return msg_type in ("ai", "AIMessageChunk") or class_name.startswith("AIMessage")

    def _is_tool_message(self, token, node_name: str = "") -> bool:
        return (
            node_name == "tools"
            or getattr(token, "type", None) == "tool"
            or token.__class__.__name__.startswith("ToolMessage")
        )

    # 不展示 thinking 过程，兼容旧 /api/chat 接口
    def execute_stream(self, query: str, history: list | None = None):
        input_dict = self._build_input(query, history)
        last_content = ""

        for chunk in self.agent.stream(
                input_dict,
                stream_mode="values",
                context={"report": False},
        ):
            if not isinstance(chunk, dict):
                continue

            chunk_messages = chunk.get("messages")
            if not chunk_messages:
                continue

            latest_message = chunk_messages[-1]
            if not self._is_final_ai_message(latest_message):
                continue

            content = self._extract_token_text(latest_message)
            if not content:
                continue

            if content.startswith(last_content):
                delta = content[len(last_content):]
            else:
                delta = content

            # last_content 必须保存完整内容，不能保存 delta
            last_content = content

            if delta:
                yield delta

    # 提取token文本
    def _extract_token_text(self, token) -> str:
        """
            从 langchain 的 token chunk中提取真实文本
            不同模型/版本返回结构可能略有差异
            1. token.content is str
            2. token.content is list
            3. token.content_blocks includes text block
            这里做兼容处理, 避免因为某一种结构变化导致前端没输出
        """
        content = getattr(token, "content", None)

        if isinstance(content, str):
            return content

        if isinstance(content, list):
            texts = []
            for item in content:
                if isinstance(item, dict):
                    if item.get("type") in ("text", "text_delta"):
                        texts.append(item.get("text", ""))
                elif isinstance(item, str):
                    texts.append(item)
            return "".join(texts)

        content_blocks = getattr(token, "content_blocks", None)
        if isinstance(content_blocks, list):
            texts = []
            for block in content_blocks:
                if isinstance(block, dict) and block.get("type") in ("text", "text_delta"):
                    texts.append(block.get("text", ""))
            return "".join(texts)

        if isinstance(token, dict) and isinstance(token.get("content"), str):
            return token["content"]

        return ""

    def _extract_thinking_text(self, token) -> str:
        """提取模型原生推理链文本（若后端模型返回 reasoning_content 或 thinking block）。"""
        additional_kwargs = getattr(token, "additional_kwargs", None)
        if isinstance(additional_kwargs, dict):
            reasoning = additional_kwargs.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning:
                return reasoning

        content_blocks = getattr(token, "content_blocks", None)
        if isinstance(content_blocks, list):
            texts = []
            for block in content_blocks:
                if isinstance(block, dict) and block.get("type") in ("thinking", "reasoning"):
                    text = block.get("thinking") or block.get("text") or ""
                    if text:
                        texts.append(text)
            if texts:
                return "".join(texts)

        return ""

    def _extract_tool_calls_from_token(self, token) -> list[tuple[str | None, str]]:
        """从 AIMessageChunk / token 中提取 (call_id_or_index, tool_name) 列表。"""
        found: list[tuple[str | None, str]] = []

        for attr_name in ("tool_call_chunks", "tool_calls"):
            items = getattr(token, attr_name, None)
            if isinstance(items, list):
                for idx, item in enumerate(items):
                    if isinstance(item, dict):
                        name = item.get("name")
                        call_id = item.get("id")
                        if call_id is None and item.get("index") is not None:
                            call_id = f"idx:{item.get('index')}"
                    else:
                        name = getattr(item, "name", None)
                        call_id = getattr(item, "id", None)
                    if name:
                        found.append((call_id, name))

        for attr_name in ("content_blocks", "content"):
            items = getattr(token, attr_name, None)
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict) and item.get("type") in ("tool_call_chunk", "tool_call"):
                        name = item.get("name")
                        call_id = item.get("id")
                        if call_id is None and item.get("index") is not None:
                            call_id = f"idx:{item.get('index')}"
                        if name:
                            found.append((call_id, name))

        return found

    # 兼容保留单工具名提取接口
    def _extract_tool_name_from_token(self, token) -> str | None:
        calls = self._extract_tool_calls_from_token(token)
        return calls[0][1] if calls else None

    # 流式输出，展示 thinking 过程和最终 answer
    def execute_event_stream(self, query: str, history: list | None = None):
        """
            token 级流式输出
            输出结构化事件流，用于前端区分：
            1. thinking：小号灰色展示的执行过程
            2. answer：正常字号展示的最终答案

            注意：thinking 不是模型私有推理链（除非模型原生提供 reasoning_content），而是可解释的执行过程提示。
        """
        input_dict = self._build_input(query, history)

        yield {
            "type": "thinking",
            "content": "正在理解你的问题...\n"
        }

        seen_tool_calls: set[str] = set()
        step_round = 0
        in_tools_node = False
        has_tool_called = False
        has_answer_started = False

        for token, metadata in self.agent.stream(
            input_dict,
            stream_mode="messages",
            context={"report": False}
        ):
            # metadata 可用于判断当前 token 来自哪个 langgraph 节点
            node_name = metadata.get("langgraph_node", "") if isinstance(metadata, dict) else ""

            # 1. 严格过滤工具返回节点与 ToolMessage，防止工具原始输出混入 answer
            if self._is_tool_message(token, node_name):
                in_tools_node = True
                continue

            if in_tools_node:
                step_round += 1
                in_tools_node = False

            # 2. 识别工具调用 token（支持 tool_call_chunks / tool_calls / content_blocks / content）
            tool_calls = self._extract_tool_calls_from_token(token)
            if tool_calls:
                emitted_tool = False
                for idx, (call_id, tool_name) in enumerate(tool_calls):
                    if call_id and not str(call_id).startswith("idx:"):
                        dedup_key = f"{call_id}"
                    else:
                        dedup_key = f"{step_round}:{call_id or idx}:{tool_name}"
                    if dedup_key not in seen_tool_calls:
                        seen_tool_calls.add(dedup_key)
                        has_tool_called = True
                        emitted_tool = True
                        yield {
                            "type": "thinking",
                            "content": f"正在调用工具 {tool_name}...\n"
                        }
                if emitted_tool or getattr(token, "tool_call_chunks", None):
                    continue

            if getattr(token, "tool_call_chunks", None):
                continue

            # 3. 若模型原生输出 reasoning_content 或 thinking block，归入 thinking 事件
            thinking_text = self._extract_thinking_text(token)
            if thinking_text:
                yield {
                    "type": "thinking",
                    "content": thinking_text,
                }

            # 4. 提取模型 token 文本
            text = self._extract_token_text(token)
            if not text:
                continue

            # 5. 第一次真正输出答案前, 补一个 thinking 提示
            if not has_answer_started:
                has_answer_started = True
                if has_tool_called:
                    yield {
                        "type": "thinking",
                        "content": "工具结果已返回, 正在生成最终回答...\n"
                    }
                else:
                    yield {
                        "type": "thinking",
                        "content": "正在生成最终回答...\n"
                    }

            yield {
                "type": "answer",
                "content": text,
            }

    # 异步非流式增量输出，供 FastAPI async /api/chat 接口使用
    async def aexecute_stream(self, query: str, history: list | None = None):
        input_dict = self._build_input(query, history)
        last_content = ""

        async for chunk in self.agent.astream(
            input_dict,
            stream_mode="values",
            context={"report": False},
        ):
            if not isinstance(chunk, dict):
                continue

            chunk_messages = chunk.get("messages")
            if not chunk_messages:
                continue

            latest_message = chunk_messages[-1]
            if not self._is_final_ai_message(latest_message):
                continue

            content = self._extract_token_text(latest_message)
            if not content:
                continue

            if content.startswith(last_content):
                delta = content[len(last_content):]
            else:
                delta = content

            last_content = content
            if delta:
                yield delta

    # 异步 token 级事件流，供 FastAPI async SSE /api/chat/stream 使用
    async def aexecute_event_stream(self, query: str, history: list | None = None):
        input_dict = self._build_input(query, history)

        yield {
            "type": "thinking",
            "content": "正在理解你的问题...\n",
        }

        seen_tool_calls: set[str] = set()
        step_round = 0
        in_tools_node = False
        has_tool_called = False
        has_answer_started = False

        async for token, metadata in self.agent.astream(
            input_dict,
            stream_mode="messages",
            context={"report": False},
        ):
            node_name = metadata.get("langgraph_node", "") if isinstance(metadata, dict) else ""

            if self._is_tool_message(token, node_name):
                in_tools_node = True
                continue

            if in_tools_node:
                step_round += 1
                in_tools_node = False

            tool_calls = self._extract_tool_calls_from_token(token)
            if tool_calls:
                emitted_tool = False
                for idx, (call_id, tool_name) in enumerate(tool_calls):
                    if call_id and not str(call_id).startswith("idx:"):
                        dedup_key = f"{call_id}"
                    else:
                        dedup_key = f"{step_round}:{call_id or idx}:{tool_name}"
                    if dedup_key not in seen_tool_calls:
                        seen_tool_calls.add(dedup_key)
                        has_tool_called = True
                        emitted_tool = True
                        yield {
                            "type": "thinking",
                            "content": f"正在调用工具 {tool_name}...\n",
                        }
                if emitted_tool or getattr(token, "tool_call_chunks", None):
                    continue

            if getattr(token, "tool_call_chunks", None):
                continue

            thinking_text = self._extract_thinking_text(token)
            if thinking_text:
                yield {
                    "type": "thinking",
                    "content": thinking_text,
                }

            text = self._extract_token_text(token)
            if not text:
                continue

            if not has_answer_started:
                has_answer_started = True
                if has_tool_called:
                    yield {
                        "type": "thinking",
                        "content": "工具结果已返回, 正在生成最终回答...\n",
                    }
                else:
                    yield {
                        "type": "thinking",
                        "content": "正在生成最终回答...\n",
                    }

            yield {
                "type": "answer",
                "content": text,
            }


if __name__ == '__main__':
    agent = ReactAgent()
    for chunk in agent.execute_stream("给我生成我的使用报告"):
        print(chunk, end="", flush=True)
