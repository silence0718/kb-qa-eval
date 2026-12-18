"""检索管线：vector / hybrid / hybrid_rerank 三种配置，RRF 融合。"""
import numpy as np

from .. import config
from .embedding import embed
from .bm25 import BM25Index
from .reranker import rerank, rerank_scores


def _rrf_fuse(rank_lists, k=config.RRF_K):
    """RRF（Reciprocal Rank Fusion）：把多个排序列表融合成一个。

    每个列表里的 rank 从 1 开始计，score 累加 1/(k+rank)。
    好处是不关心各列表的原始分数尺度（向量余弦 vs BM25 分数不可比）。
    """
    scores = {}
    for ranks in rank_lists:
        for rank, doc_idx in enumerate(ranks, start=1):
            scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (k + rank)
    order = sorted(scores.keys(), key=lambda i: scores[i], reverse=True)
    return order


class RetrievalPipeline:
    def __init__(self, corpus):
        self.corpus = list(corpus)  # list[dict]：{id, section, text}
        self.id_to_idx = {c["id"]: i for i, c in enumerate(self.corpus)}
        self.texts = [c["text"] for c in self.corpus]
        self.embeddings = embed(self.texts)          # (n, dim) 已归一化
        self.bm25 = BM25Index(self.texts)

    def _vector_rank(self, query, pool=200):
        q = embed([query], is_query=True)[0]
        sims = self.embeddings @ q                     # 归一化后点积 == 余弦
        order = np.argsort(-sims)
        return order[:pool].tolist()

    def _bm25_rank(self, query, pool=200):
        return self.bm25.search(query, pool)

    def retrieve(self, query, config_name="hybrid", top_k=config.TOP_K):
        """返回语料索引列表（按相关性降序），长度为 top_k。"""
        if config_name == "vector_only":
            return self._vector_rank(query)[:top_k]

        v = self._vector_rank(query)
        b = self._bm25_rank(query)
        fused = _rrf_fuse([v, b])

        if config_name == "hybrid":
            return fused[:top_k]

        if config_name == "hybrid_rerank":
            candidates = fused[:config.RERANK_CANDIDATES]
            passages = [self.texts[i] for i in candidates]
            order = rerank(query, passages)
            return [candidates[i] for i in order][:top_k]

        raise ValueError(f"未知配置: {config_name}")

    def retrieve_hybrid_rerank_scored(self, query, top_k=config.TOP_K):
        """返回 [(语料索引, 重排分数)]，按分数降序。用于证据门控评估。"""
        v = self._vector_rank(query)
        b = self._bm25_rank(query)
        fused = _rrf_fuse([v, b])
        candidates = fused[:config.RERANK_CANDIDATES]
        passages = [self.texts[i] for i in candidates]
        scores = rerank_scores(query, passages)
        scored = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return scored[:top_k]
