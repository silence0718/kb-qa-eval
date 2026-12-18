"""跑多组检索配置，输出 Recall@5 / MRR 对比表。

用法（在 kb-qa-eval 目录下）：
    .venv/bin/python -m app.evaluation.runner              # 跑全部三组
    .venv/bin/python -m app.evaluation.runner vector_only hybrid   # 只跑指定组
"""
import json

from .. import config
from ..core.pipeline import RetrievalPipeline
from .metrics import recall_at_k, mrr


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run(configs):
    corpus = load_jsonl(config.CORPUS_PATH)
    qa = load_jsonl(config.QA_PATH)
    answerable = [q for q in qa if q.get("answerable", True)]

    print(f"语料 {len(corpus)} 条 | 评估问题 {len(qa)} 条（可回答 {len(answerable)} 条，不可回答 {len(qa) - len(answerable)} 条）")
    print("加载嵌入模型并编码语料……")
    pipe = RetrievalPipeline(corpus)

    print()
    print(f"{'配置':<16}{'Recall@5':>10}{'MRR':>10}")
    print("-" * 38)

    summary = []
    for cfg in configs:
        recalls, mrrs = [], []
        for q in answerable:
            gt = [pipe.id_to_idx[g] for g in q["ground_truth_ids"] if g in pipe.id_to_idx]
            if not gt:
                continue
            retrieved = pipe.retrieve(q["question"], config_name=cfg)
            recalls.append(recall_at_k(retrieved, gt, config.TOP_K))
            mrrs.append(mrr(retrieved, gt))
        r = sum(recalls) / len(recalls) if recalls else 0.0
        m = sum(mrrs) / len(mrrs) if mrrs else 0.0
        summary.append((cfg, r, m))
        print(f"{cfg:<16}{r:>10.3f}{m:>10.3f}")

    return summary


def main():
    import argparse
    p = argparse.ArgumentParser(description="检索评估对比")
    p.add_argument("configs", nargs="*", default=config.CONFIGS,
                   help="要跑的配置，如 vector_only hybrid hybrid_rerank")
    args = p.parse_args()
    run(args.configs)


if __name__ == "__main__":
    main()
