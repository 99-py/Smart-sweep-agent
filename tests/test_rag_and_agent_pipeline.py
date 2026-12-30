import json
import os
import sys
import tempfile
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document

from agent.react_agent import ReactAgent
from agent.tools import agent_tools
from rag import rag_service as rag_service_module
from rag.rag_service import RagSummarizeService
from rag.reranker import SimpleReranker, tokenize_for_search
from rag.retriever import BM25Index, HybridRetriever
from rag.vector_store import VectorStoreService


def _invoke_tool(tool_obj, payload: dict):
    if hasattr(tool_obj, "invoke"):
        return tool_obj.invoke(payload)
    return tool_obj(**payload)


def test_rag_tool_returns_raw_context_with_citations_without_inner_llm():
    service = object.__new__(RagSummarizeService)
    service.model = MagicMock()
    service.chain = None
    service.prompt_text = None
    service.prompt_template = None
    service.retriever = MagicMock()
    service.retriever.retrieve.return_value = [
        Document(page_content="建议选择≥3000Pa吸力机型", metadata={"source": "/abs/path/选购指南.txt"}),
        Document(page_content="电池续航衰减需检查是否鼓包", metadata={"source": "扫地机器人100问.pdf", "page": 2}),
    ]

    with patch.object(rag_service_module.cache_service, "get", return_value=None), \
         patch.object(rag_service_module.cache_service, "set") as mock_set, \
         patch.object(agent_tools, "get_rag_service", return_value=service):
        output = _invoke_tool(agent_tools.rag_summarize, {"query": "  吸力参数  "})

    assert "[参考资料1] (来源: 选购指南.txt)" in output
    assert "建议选择≥3000Pa吸力机型" in output
    assert "[参考资料2] (来源: 扫地机器人100问.pdf 第3页)" in output
    assert service.chain is None
    service.model.invoke.assert_not_called()
    # 缓存 key 使用 strip() 后的规范化查询词
    mock_set.assert_called_once()
    assert mock_set.call_args.args == ("rag_docs", "吸力参数")


def test_bm25_and_hybrid_retriever_rrf_fusion():
    doc_h13 = Document(
        page_content="过滤系统：HEPA滤网等级≥H13可过滤细小灰尘和过敏原，故障码E04请检查滤网。",
        metadata={"source": "选购指南.txt", "chunk_index": 0},
    )
    doc_motor = Document(
        page_content="主刷不旋转时应检查主刷电机线路是否松动。",
        metadata={"source": "故障排除.txt", "chunk_index": 1},
    )
    doc_mop = Document(
        page_content="电动旋转拖布清洁力优于静压拖布，适合顽固污渍。",
        metadata={"source": "选购指南.txt", "chunk_index": 2},
    )
    doc_battery = Document(
        page_content="大户型建议选择锂电池容量≥5200mAh且支持快充。",
        metadata={"source": "选购指南.txt", "chunk_index": 3},
    )

    tokens = tokenize_for_search("HEPA滤网 H13 E04 怎么选")
    assert "h13" in tokens
    assert "e04" in tokens
    assert "怎么" not in tokens

    bm25 = BM25Index([doc_h13, doc_motor, doc_mop, doc_battery])
    hits = bm25.search("H13 E04", top_k=2)
    assert len(hits) == 1
    assert hits[0].metadata["chunk_index"] == 0

    retriever = object.__new__(HybridRetriever)
    retriever.vector_store = MagicMock()
    retriever.vector_store.get_all_documents.return_value = [doc_h13, doc_motor, doc_mop, doc_battery]
    retriever.retriever = MagicMock()
    # 模拟向量路漏掉精确型号/故障码文档，且存在重复文档
    retriever.retriever.invoke.return_value = [doc_motor, doc_mop]
    retriever.reranker = SimpleReranker(use_dashscope_rerank=False)
    retriever._bm25_index = None
    retriever._indexed_doc_count = -1

    results = retriever.retrieve("H13 E04")
    assert results
    assert results[0].metadata["chunk_index"] == 0
    # 验证去重生效（不含重复 doc_motor/doc_mop）
    keys = [(d.metadata["source"], d.metadata["chunk_index"]) for d in results]
    assert len(keys) == len(set(keys))


def test_reranker_dashscope_and_fallback():
    doc_a = Document(page_content="无关内容甲", metadata={"source": "a.txt", "chunk_index": 0})
    doc_b = Document(page_content="无关内容乙", metadata={"source": "b.txt", "chunk_index": 1})
    doc_c = Document(page_content="无关内容丙", metadata={"source": "c.txt", "chunk_index": 2})

    fake_dashscope = types.ModuleType("dashscope")
    fake_rerank_cls = MagicMock()
    fake_rerank_cls.call.return_value = SimpleNamespace(
        status_code=200,
        output={"results": [{"index": 2, "relevance_score": 0.95}, {"index": 0, "relevance_score": 0.80}]},
    )
    fake_dashscope.TextReRank = fake_rerank_cls

    reranker = SimpleReranker(use_dashscope_rerank=True, model_name="gte-rerank-v2")
    with patch.dict(os.environ, {"DASHSCOPE_API_KEY": "test-key"}, clear=False), \
         patch.dict(sys.modules, {"dashscope": fake_dashscope}):
        ranked = reranker.rerank("同义语义查询", [doc_a, doc_b, doc_c], top_k=2)

    assert [d.metadata["chunk_index"] for d in ranked] == [2, 0]

    # DashScope 报错时无缝降级；且无词法命中时严格保持上游 RRF/向量顺序
    fake_rerank_cls.call.side_effect = RuntimeError("network timeout")
    with patch.dict(os.environ, {"DASHSCOPE_API_KEY": "test-key"}, clear=False), \
         patch.dict(sys.modules, {"dashscope": fake_dashscope}):
        fallback = reranker.rerank("完全无关的同义词", [doc_a, doc_b, doc_c], top_k=2)

    assert [d.metadata["chunk_index"] for d in fallback] == [0, 1]

    # 高频停用词不应扭曲正确排序
    doc_noise = Document(page_content="的了了吗呢啊吧是在有请问一下怎么什么", metadata={"source": "noise.txt", "chunk_index": 0})
    doc_target = Document(page_content="水箱密封圈老化会导致漏水，需要更换密封圈。", metadata={"source": "fix.txt", "chunk_index": 1})
    local_reranker = SimpleReranker(use_dashscope_rerank=False)
    stopword_res = local_reranker.rerank("请问一下水箱漏水怎么办", [doc_noise, doc_target], top_k=2)
    assert stopword_res[0].metadata["source"] == "fix.txt"


def test_vector_store_abs_path_and_manifest_lifecycle():
    with tempfile.TemporaryDirectory() as tmp_dir:
        data_dir = os.path.join(tmp_dir, "data")
        os.makedirs(data_dir)
        manifest_path = os.path.join(tmp_dir, "md5.text")
        legacy_file = os.path.join(data_dir, "legacy.txt")
        edit_file = os.path.join(data_dir, "guide.txt")
        removed_file = os.path.join(data_dir, "old.txt")

        with open(legacy_file, "w", encoding="utf-8") as f:
            f.write("旧版存量文档内容")
        with open(edit_file, "w", encoding="utf-8") as f:
            f.write("初版选购指南")
        with open(removed_file, "w", encoding="utf-8") as f:
            f.write("待删除文档")

        from utils.file_handler import get_file_md5_hex
        legacy_md5 = get_file_md5_hex(legacy_file)
        with open(manifest_path, "w", encoding="utf-8") as f:
            f.write(legacy_md5 + "\n")

        store_docs: dict[str, Document] = {}

        class FakeChroma:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def get(self, where=None, include=None):
                if where and "source" in where:
                    target = where["source"]
                    ids = [k for k, v in store_docs.items() if v.metadata.get("source") == target]
                    return {"ids": ids}
                return {
                    "ids": list(store_docs.keys()),
                    "documents": [d.page_content for d in store_docs.values()],
                    "metadatas": [d.metadata for d in store_docs.values()],
                }

            def add_documents(self, docs, ids=None):
                for idx, doc in enumerate(docs):
                    doc_id = ids[idx] if ids else f"auto-{len(store_docs)}"
                    store_docs[doc_id] = doc

            def delete(self, ids):
                for doc_id in ids:
                    store_docs.pop(doc_id, None)

        class FakeSplitter:
            def __init__(self, **kwargs):
                pass

            def split_documents(self, docs):
                return [Document(page_content=d.page_content, metadata=dict(d.metadata or {})) for d in docs]

        fake_conf = {
            "collection_name": "agent",
            "persist_directory": "chroma_db",
            "k": 3,
            "retriever_k": 8,
            "rerank_top_k": 3,
            "data_path": data_dir,
            "md5_hex_store": manifest_path,
            "allow_knowledge_file_type": ["pdf", "txt"],
            "chunk_size": 400,
            "chunk_overlap": 60,
            "separators": ["\n\n", "\n"],
        }

        with patch("rag.vector_store.Chroma", FakeChroma), \
             patch("rag.vector_store.RecursiveCharacterTextSplitter", FakeSplitter), \
             patch("rag.vector_store.chroma_conf", fake_conf), \
             patch("rag.vector_store.get_embedding_model", return_value=MagicMock()):
            vs = VectorStoreService()
            assert os.path.isabs(vs.persist_directory)
            assert vs.persist_directory.endswith(os.path.join("chroma_db"))

            # 首次同步：legacy.txt 迁移不重入库；guide.txt 与 old.txt 新增
            vs.load_documents()
            sources = {d.metadata["source"] for d in store_docs.values()}
            assert sources == {"guide.txt", "old.txt"}

            manifest = json.loads(open(manifest_path, encoding="utf-8").read())["files"]
            assert set(manifest.keys()) == {"legacy.txt", "guide.txt", "old.txt"}

            old_guide_ids = [k for k, v in store_docs.items() if v.metadata["source"] == "guide.txt"]
            # 修改 guide.txt 并删除 old.txt
            with open(edit_file, "w", encoding="utf-8") as f:
                f.write("更新后的选购指南：吸力4000Pa")
            os.unlink(removed_file)

            vs.load_documents()
            new_guide_ids = [k for k, v in store_docs.items() if v.metadata["source"] == "guide.txt"]
            assert new_guide_ids != old_guide_ids
            assert not any(v.metadata["source"] == "old.txt" for v in store_docs.values())
            assert all(store_docs[doc_id].page_content == "更新后的选购指南：吸力4000Pa" for doc_id in new_guide_ids)
            all_docs = vs.get_all_documents()
            assert len(all_docs) == len(new_guide_ids)


def test_react_agent_history_trimming_and_stream_filtering():
    agent = object.__new__(ReactAgent)
    history = [
        {"role": "assistant", "content": "孤立开头"},
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2"},
        {"role": "user", "content": "u3"},
        {"role": "assistant", "content": "a3"},
    ]
    with patch("agent.react_agent.agent_conf", {"max_history_messages": 5, "max_history_chars": 100}):
        trimmed = agent._trim_history(history)
    # 倒序取最后 5 条为 [a1, u2, a2, u3, a3]，丢弃开头孤立 assistant 后首条必为 user
    assert trimmed[0]["role"] == "user"
    assert [m["content"] for m in trimmed] == ["u2", "a2", "u3", "a3"]

    class HumanMessage:
        type = "human"
        def __init__(self, content):
            self.content = content

    class ToolMessage:
        type = "tool"
        def __init__(self, content):
            self.content = content

    class AIMessage:
        type = "ai"
        def __init__(self, content="", tool_calls=None, tool_call_chunks=None, additional_kwargs=None):
            self.content = content
            self.tool_calls = tool_calls or []
            self.tool_call_chunks = tool_call_chunks or []
            self.additional_kwargs = additional_kwargs or {}

    class FakeRunnable:
        def stream(self, input_dict, stream_mode="values", context=None):
            if stream_mode == "values":
                yield {"messages": [HumanMessage("问题")]}
                yield {"messages": [AIMessage("准备查资料", tool_calls=[{"name": "rag_summarize"}])]}
                yield {"messages": [ToolMessage("原始工具内容")]}
                yield {"messages": [AIMessage("最终")]}
                yield {"messages": [AIMessage("最终回答")]}
            else:
                yield AIMessage(tool_call_chunks=[{"name": "rag_summarize", "index": 0}]), {"langgraph_node": "model"}
                yield ToolMessage("工具原始输出不应进入answer"), {"langgraph_node": "tools"}
                yield AIMessage(tool_call_chunks=[{"name": "rag_summarize", "index": 0}]), {"langgraph_node": "model"}
                yield ToolMessage("第二次工具输出不应进入answer"), {"langgraph_node": "tools"}
                yield AIMessage(content="", additional_kwargs={"reasoning_content": "先整合资料\n"}), {"langgraph_node": "model"}
                yield AIMessage(content="最终答案"), {"langgraph_node": "model"}

    agent.agent = FakeRunnable()
    deltas = list(agent.execute_stream("问题"))
    assert "".join(deltas) == "最终回答"

    events = list(agent.execute_event_stream("问题"))
    tool_thinking = [e["content"] for e in events if e["type"] == "thinking" and "rag_summarize" in e["content"]]
    assert len(tool_thinking) == 2
    reasoning_events = [e["content"] for e in events if e["type"] == "thinking" and "先整合资料" in e["content"]]
    assert reasoning_events == ["先整合资料\n"]
    answer_text = "".join(e["content"] for e in events if e["type"] == "answer")
    assert answer_text == "最终答案"
