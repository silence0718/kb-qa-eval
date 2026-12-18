"""稠密向量编码（bge-small-zh）。

语料只有几十条时，直接用 numpy 算余弦相似度即可，不需要引入向量库（Chroma/Milvus）。
这是刻意为之的工程判断：规模没到，先不背框架债。
"""
import os
import numpy as np

from .. import config

_model = None

# bge-small-zh-v1.5 官方建议：query 侧加这条指令，passage 侧不加
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


def _ensure_hf_endpoint():
    if config.HF_ENDPOINT and "HF_ENDPOINT" not in os.environ:
        os.environ["HF_ENDPOINT"] = config.HF_ENDPOINT


def get_model():
    global _model
    if _model is None:
        _ensure_hf_endpoint()
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(config.EMBEDDING_MODEL)
    return _model


def embed(texts, is_query=False):
    """返回 L2 归一化后的向量。bge 模型归一化后可直接用点积当余弦相似度。"""
    model = get_model()
    if is_query:
        texts = [QUERY_INSTRUCTION + t for t in texts]
    vecs = model.encode(list(texts), normalize_embeddings=True)
    return np.asarray(vecs, dtype=np.float32)
