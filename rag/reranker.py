import math
import os
import re
from collections import Counter
from typing import List
from langchain_core.documents import Document
from utils.config_handler import rag_conf
from utils.logger_handler import logger

_STOP_PHRASES = ("为什么", "怎么", "什么", "如何", "哪些", "可以", "请问", "一下")
_STOP_CHARS = {
    "的", "了", "吗", "呢", "啊", "吧", "是", "在", "有", "和", "与", "或",
    "及", "就", "都", "而", "着", "被", "把", "让", "给", "我", "你", "他",
    "这", "那", "会", "能", "要", "去", "到", "对", "于", "也", "很", "再",
}


def tokenize_for_search(text: str) -> list[str]:
    """中英混合检索分词：保留型号/参数词元、中文双字组（bigram）与去停用词后的有效单字。"""
    if not text:
        return []

    lowered = text.lower()
    tokens: list[str] = []

    # 提取英文、型号及带单位/版本号的数字参数（如 3000pa、h13、2.4g、e04、ipx4）
    tokens.extend(re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", lowered))

    for segment in re.findall(r"[\u4e00-\u9fff]+", lowered):
        cleaned = segment
        for phrase in _STOP_PHRASES:
            cleaned = cleaned.replace(phrase, " ")
        for sub in cleaned.split():
            if len(sub) >= 2:
                for idx in range(len(sub) - 1):
                    bigram = sub[idx:idx + 2]
                    if bigram[0] in _STOP_CHARS and bigram[1] in _STOP_CHARS:
                        continue
                    tokens.append(bigram)
            for ch in sub:
                if ch not in _STOP_CHARS:
                    tokens.append(ch)

    return tokens


class SimpleReranker:
    """重排器：优先调用 DashScope TextReRank 模型，无密钥或异常时自动降级为 IDF+短语+先验保序重排。"""

    def __init__(
            self,
            use_dashscope_rerank: bool | None = None,
            model_name: str | None = None,
    ):
        if use_dashscope_rerank is None:
            self.use_dashscope_rerank = bool(rag_conf.get("use_dashscope_rerank", True))
        else:
            self.use_dashscope_rerank = bool(use_dashscope_rerank)
        self.model_name = model_name or rag_conf.get("rerank_model_name", "gte-rerank-v2")

    def rerank(
            self,
            query: str,
            documents: List[Document],
            top_k: int = 3,
    ) -> List[Document]:
        if not documents or top_k <= 0:
            return []
        if len(documents) <= 1:
            return documents[:top_k]

        if self.use_dashscope_rerank and os.getenv("DASHSCOPE_API_KEY"):
            reranked = self._dashscope_rerank(query=query, documents=documents, top_k=top_k)
            if reranked is not None:
                return reranked

        return self._lexical_rerank(query=query, documents=documents, top_k=top_k)

    def _dashscope_rerank(
            self,
            query: str,
            documents: List[Document],
            top_k: int,
    ) -> List[Document] | None:
        try:
            import dashscope

            resp = dashscope.TextReRank.call(
                model=self.model_name,
                query=query,
                documents=[doc.page_content for doc in documents],
                top_n=min(top_k, len(documents)),
            )
            if getattr(resp, "status_code", None) != 200:
                logger.warning(
                    f"[reranker] DashScope 重排返回非200状态: {getattr(resp, 'status_code', None)}, 降级到本地重排"
                )
                return None

            output = getattr(resp, "output", None)
            results = output.get("results") if isinstance(output, dict) else getattr(output, "results", None)
            if not results:
                return None

            ordered: List[Document] = []
            seen_indices: set[int] = set()
            for item in results:
                idx = item.get("index") if isinstance(item, dict) else getattr(item, "index", None)
                if isinstance(idx, int) and 0 <= idx < len(documents) and idx not in seen_indices:
                    seen_indices.add(idx)
                    ordered.append(documents[idx])
                if len(ordered) >= top_k:
                    break

            return ordered or None
        except Exception as e:
            logger.warning(f"[reranker] DashScope 重排调用失败，自动降级到本地重排: {e}")
            return None

    def _lexical_rerank(
            self,
            query: str,
            documents: List[Document],
            top_k: int,
    ) -> List[Document]:
        query_tokens = list(dict.fromkeys(tokenize_for_search(query)))
        query_norm = query.strip().lower()

        doc_token_sets = [set(tokenize_for_search(doc.page_content)) for doc in documents]
        num_docs = len(documents)
        df = Counter()
        for token_set in doc_token_sets:
            for token in token_set:
                df[token] += 1

        idf_map = {
            token: math.log(1.0 + (num_docs - df[token] + 0.5) / (df[token] + 0.5))
            for token in query_tokens
        }
        max_idf = sum(idf_map.values()) or 1.0

        scored_docs = []
        for rank, (doc, token_set) in enumerate(zip(documents, doc_token_sets), start=1):
            prior_score = 1.0 / (60.0 + rank)
            if not query_tokens:
                lexical_score = 0.0
            else:
                matched_idf = sum(idf_map[tok] for tok in query_tokens if tok in token_set)
                lexical_score = matched_idf / max_idf

            # 若较长原查询作为完整短语直接出现，给予显著加分
            phrase_bonus = 0.35 if (len(query_norm) >= 2 and query_norm in doc.page_content.lower()) else 0.0
            total_score = lexical_score + phrase_bonus + prior_score
            scored_docs.append((total_score, -rank, doc))

        scored_docs.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [doc for _, _, doc in scored_docs[:top_k]]
