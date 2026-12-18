"""交叉编码器重排（bge-reranker-base）。

交叉编码器把 query 和 passage 拼接后一起过模型，比双塔（各自编码再点积）更准，
代价是慢——所以只对融合后的少量候选做重排，而不是对全语料做。
"""
import os

from .. import config

_model = None


def get_model():
    global _model
    if _model is None:
        if config.HF_ENDPOINT and "HF_ENDPOINT" not in os.environ:
            os.environ["HF_ENDPOINT"] = config.HF_ENDPOINT
        from sentence_transformers import CrossEncoder
        _model = CrossEncoder(config.RERANK_MODEL)
    return _model


def rerank_scores(query, passages):
    """返回每条 passage 的重排分数（按传入顺序）。分数越高越相关。"""
    model = get_model()
    pairs = [(query, p) for p in passages]
    scores = model.predict(pairs)
    return [float(s) for s in scores]


def rerank(query, passages):
    """返回按相关性从高到低的 passage 索引。"""
    scores = rerank_scores(query, passages)
    order = sorted(range(len(passages)), key=lambda i: scores[i], reverse=True)
    return order
