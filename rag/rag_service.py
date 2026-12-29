import os
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from model.factory import chat_model
from rag.retriever import HybridRetriever
from utils.cache import cache_service
from utils.logger_handler import logger
from utils.prompt_loader import load_rag_prompts


class RagSummarizeService(object):
    def __init__(self):
        self.retriever = HybridRetriever()
        self.prompt_text = None
        self.prompt_template = None
        self.model = chat_model
        self.chain = None

    def _ensure_chain(self):
        """仅在独立调用 rag_summarize() 时惰性构建 LLM 总结链，避免 Agent 工具路径触发无谓模型初始化。"""
        if self.chain is None:
            self.prompt_text = load_rag_prompts()
            self.prompt_template = PromptTemplate.from_template(self.prompt_text)
            self.chain = self.prompt_template | self.model | StrOutputParser()
        return self.chain

    def retriever_docs(self, query: str) -> list[Document]:
        normalized_query = (query or "").strip()
        if not normalized_query:
            return []

        cache_key_args = (normalized_query,)
        cached = cache_service.get("rag_docs", *cache_key_args)

        # 先找缓存, 找得到直接返回
        # 防止Redis存了个[], 这样的if cached == [] 也是False, 即使命中也会跳过
        if cached is not None:
            logger.info(f"[rag] 使用缓存的检索结果, query={normalized_query[:20]}...")
            return [
                # 读取时再还原
                Document(page_content=doc["page_content"], metadata=doc.get("metadata", {}))
                for doc in cached
            ]

        # 检索到的匹配文档
        docs = self.retriever.retrieve(normalized_query)

        # 存入cache
        cache_value = [
            # Document 对象不能直接 JSON 序列化，所以要转成字典
            {"page_content": doc.page_content, "metadata": doc.metadata}
            for doc in docs
        ]
        cache_service.set("rag_docs", *cache_key_args, value=cache_value)

        return docs

    def retrieve_context(self, query: str) -> str:
        """直接返回带编号和来源出处的参考资料原文，消除 Agent 工具内部二次调用 LLM 总结。"""
        context_docs = self.retriever_docs(query)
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