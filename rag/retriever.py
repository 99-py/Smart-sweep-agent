import math
from collections import Counter
from typing import List
from langchain_core.documents import Document
from rag.reranker import SimpleReranker, tokenize_for_search
from rag.vector_store import VectorStoreService
from utils.config_handler import chroma_conf
from utils.logger_handler import logger


class BM25Index:
    """零新增依赖的轻量级 Okapi BM25 稀疏检索索引。"""

    def __init__(self, documents: List[Document], k1: float = 1.5, b: float = 0.75):
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.doc_freqs: list[Counter] = []
        self.doc_lens: list[int] = []
        self.idf: dict[str, float] = {}
        self.avgdl: float = 0.0
        self._build()

    def _build(self):
        if not self.documents:
            return

        df = Counter()
        total_len = 0
        for doc in self.documents:
            tokens = tokenize_for_search(doc.page_content)
            tf = Counter(tokens)
            self.doc_freqs.append(tf)
            doc_len = len(tokens)
            self.doc_lens.append(doc_len)
            total_len += doc_len
            for token in tf:
                df[token] += 1

        num_docs = len(self.documents)
        self.avgdl = total_len / num_docs if num_docs else 0.0
        self.idf = {
            token: math.log(1.0 + (num_docs - freq + 0.5) / (freq + 0.5))
            for token, freq in df.items()
        }

    def search(self, query: str, top_k: int = 8) -> List[Document]:
        if not self.documents or top_k <= 0 or self.avgdl == 0.0:
            return []

        query_tokens = tokenize_for_search(query)
        if not query_tokens:
            return []

        scores = []
        for idx, (tf, doc_len) in enumerate(zip(self.doc_freqs, self.doc_lens)):
            score = 0.0
            norm = self.k1 * (1.0 - self.b + self.b * (doc_len / self.avgdl))
            for token in query_tokens:
                freq = tf.get(token)
                if not freq:
                    continue
                idf = self.idf.get(token, 0.0)
                score += idf * (freq * (self.k1 + 1.0)) / (freq + norm)
            if score > 0.0:
                scores.append((score, idx))

        scores.sort(key=lambda item: item[0], reverse=True)
        return [self.documents[idx] for _, idx in scores[:top_k]]


def _doc_key(doc: Document):
    metadata = doc.metadata or {}
    source = metadata.get("source", "")
    chunk_index = metadata.get("chunk_index")
    if chunk_index is not None:
        return (source, chunk_index)
    return (source, metadata.get("page"), doc.page_content)


def _rrf_fuse(
        result_lists: list[List[Document]],
        rrf_k: int = 60,
) -> List[Document]:
    scores: dict = {}
    docs_by_key: dict = {}

    for docs in result_lists:
        for rank, doc in enumerate(docs, start=1):
            key = _doc_key(doc)
            docs_by_key.setdefault(key, doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)

    ranked_keys = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)
    return [docs_by_key[key] for key in ranked_keys]


# 向量召回 + Okapi BM25 稀疏召回 + RRF 融合 + 模型/词法重排
class HybridRetriever:
    def __init__(self):
        self.vector_store = VectorStoreService()
        self.retriever = self.vector_store.get_retriever()
        self.reranker = SimpleReranker()
        self._bm25_index: BM25Index | None = None
        self._indexed_doc_count: int = -1

    def _search_bm25(self, query: str, top_k: int) -> List[Document]:
        all_docs = self.vector_store.get_all_documents()
        if not all_docs:
            self._bm25_index = None
            self._indexed_doc_count = 0
            return []

        if self._bm25_index is None or len(all_docs) != self._indexed_doc_count:
            self._bm25_index = BM25Index(all_docs)
            self._indexed_doc_count = len(all_docs)

        return self._bm25_index.search(query=query, top_k=top_k)

    def retrieve(self, query: str) -> List[Document]:
        retriever_k = chroma_conf.get("retriever_k", chroma_conf["k"])
        top_k = chroma_conf.get("rerank_top_k", chroma_conf["k"])

        try:
            vector_docs = self.retriever.invoke(query)
        except Exception as e:
            logger.warning(f"[retriever] 向量检索失败，降级为仅 BM25 检索: {e}")
            vector_docs = []

        bm25_docs = self._search_bm25(query=query, top_k=retriever_k)

        fused_docs = _rrf_fuse([vector_docs, bm25_docs], rrf_k=60)
        return self.reranker.rerank(
            query=query,
            documents=fused_docs,
            top_k=top_k,
        )
