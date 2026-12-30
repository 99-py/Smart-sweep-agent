import os
import anyio
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from model.factory import get_chat_model
from rag.retriever import HybridRetriever
from utils.cache import cache_service
from utils.logger_handler import logger
from utils.prompt_loader import load_rag_prompts


class RagSummarizeService(object):
    def __init__(self):
        self.retriever = HybridRetriever()
        self.prompt_text = None
        self.prompt_template = None
        self.model = None
        self.chain = None

    def _ensure_chain(self):
        """仅在独立调用 rag_summarize() 时惰性构建 LLM 总结链，避免 Agent 工具路径触发无谓模型初始化。"""
        if self.chain is None:
            if self.model is None:
                self.model = get_chat_model()
            self.prompt_text = load_rag_prompts()
            self.prompt_template = PromptTemplate.from_template(self.prompt_text)
            self.chain = self.prompt_template | self.model | StrOutputParser()
        return self.chain

    def _format_context_docs(self, context_docs: list[Document]) -> str:
        if not context_docs:
            return "未在知识库中检索到相关参考资料。"

        blocks = []
        for idx, doc in enumerate(context_docs, start=1):
            metadata = doc.metadata or {}
            source = os.path.basename(str(metadata.get("source", ""))) or "知识库"
            page = metadata.get("page")
            if isinstance(page, bool):
                page_info = ""
            elif isinstance(page, int):
                page_info = f" 第{page + 1}页"
            elif isinstance(page, str) and page.isdigit():
                page_info = f" 第{int(page) + 1}页"
            else:
                page_info = ""

            header = f"[参考资料{idx}] (来源: {source}{page_info})"
            blocks.append(f"{header}\n{doc.page_content.strip()}")

        return "\n\n".join(blocks)

    def retriever_docs(self, query: str) -> list[Document]:
        normalized_query = (query or "").strip()
        if not normalized_query:
            return []

        cache_key_args = (normalized_query,)
        cached = cache_service.get("rag_docs", *cache_key_args)
        if cached is not None:
            logger.info(f"[rag] 使用缓存的检索结果, query={normalized_query[:20]}...")
            return [
                Document(page_content=doc["page_content"], metadata=doc.get("metadata", {}))
                for doc in cached
            ]

        docs = self.retriever.retrieve(normalized_query)
        cache_value = [
            {"page_content": doc.page_content, "metadata": doc.metadata}
            for doc in docs
        ]
        cache_service.set("rag_docs", *cache_key_args, value=cache_value)
        return docs

    async def aretriever_docs(self, query: str) -> list[Document]:
        """异步检索：Redis 使用 redis.asyncio，本地 Chroma 与 DashScope 同步 SDK 卸载到工作线程。"""
        normalized_query = (query or "").strip()
        if not normalized_query:
            return []

        cache_key_args = (normalized_query,)
        cached = await cache_service.aget("rag_docs", *cache_key_args)
        if cached is not None:
            logger.info(f"[rag] 使用异步缓存的检索结果, query={normalized_query[:20]}...")
            return [
                Document(page_content=doc["page_content"], metadata=doc.get("metadata", {}))
                for doc in cached
            ]

        docs = await anyio.to_thread.run_sync(self.retriever.retrieve, normalized_query)
        cache_value = [
            {"page_content": doc.page_content, "metadata": doc.metadata}
            for doc in docs
        ]
        await cache_service.aset("rag_docs", *cache_key_args, value=cache_value)
        return docs

    def retrieve_context(self, query: str) -> str:
        """直接返回带编号和来源出处的参考资料原文，消除 Agent 工具内部二次调用 LLM 总结。"""
        return self._format_context_docs(self.retriever_docs(query))

    async def aretrieve_context(self, query: str) -> str:
        """异步返回带编号和来源出处的参考资料原文。"""
        return self._format_context_docs(await self.aretriever_docs(query))

    # 保留独立 RAG 总结方法，兼容 python -m rag.rag_service 单独调试场景
    def rag_summarize(self, query: str) -> str:
        context = self.retrieve_context(query)
        if context == "未在知识库中检索到相关参考资料。":
            return context

        chain = self._ensure_chain()
        return chain.invoke(
            {
                "input": query,
                "context": context,
            }
        )


if __name__ == '__main__':
    rag = RagSummarizeService()
    print(rag.rag_summarize("小户型适合哪些扫地机器人"))