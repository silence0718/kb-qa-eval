"""全局配置：路径、模型、检索参数。"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CORPUS_PATH = DATA_DIR / "corpus" / "product_manual.jsonl"
QA_PATH = DATA_DIR / "eval" / "qa_set.jsonl"

# 国内默认走 hf-mirror 镜像下载模型；海外可 export HF_ENDPOINT=https://huggingface.co 覆盖
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")

EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"   # 中文稠密向量，约 95MB
RERANK_MODEL = "BAAI/bge-reranker-base"      # 交叉编码重排，约 1.1GB（仅跑 hybrid_rerank 时下载）

TOP_K = 5                 # 评估用 Top-K
RRF_K = 60                # RRF 融合常数
RERANK_CANDIDATES = 20    # 重排前保留的候选数

# 三组评估配置：vector_only / hybrid / hybrid_rerank
CONFIGS = ["vector_only", "hybrid", "hybrid_rerank"]
