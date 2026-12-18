"""证据门控评估（LangGraph 版）：低置信度不硬答，量化"误答率 vs 误拒率"的取舍。

用 LangGraph 的 StateGraph 把"低置信度拒答"实现成显式条件路由，
再扫一遍阈值，看"不可回答的问题被误答"和"可回答的问题被误拒"如何此消彼长。
不调 LLM，纯检索分数 + 统计。

用法：
    .venv/bin/python -m app.evaluation.gating
"""
import numpy as np

from .. import config
from ..core.pipeline import RetrievalPipeline
from ..graph import build_graph
from .runner import load_jsonl

RECOMMENDED_THRESHOLD = 0.87


def classify(rows, threshold):
    """按阈值把每道题的决策分成五类。"""
    m = {"corr": 0, "wrong": 0, "refuse": 0, "false_ans": 0, "true_refuse": 0}
    for r in rows:
        answered = r["confidence"] >= threshold
        if r["answerable"]:
            if answered and r["top1_correct"]:
                m["corr"] += 1
            elif answered:
                m["wrong"] += 1
            else:
                m["refuse"] += 1
        else:
            if answered:
                m["false_ans"] += 1
            else:
                m["true_refuse"] += 1
    return m


def run():
    corpus = load_jsonl(config.CORPUS_PATH)
    qa = load_jsonl(config.QA_PATH)
    print("加载模型并构建 LangGraph……")
    pipeline = RetrievalPipeline(corpus)
    graph = build_graph(pipeline)

    rows = []
    for q in qa:
        answerable = q.get("answerable", True)
        gt = {pipeline.id_to_idx[g] for g in q["ground_truth_ids"] if g in pipeline.id_to_idx}
        result = graph.invoke({"question": q["question"], "threshold": RECOMMENDED_THRESHOLD})
        top_id = result["top_chunks"][0]["id"] if result["top_chunks"] else None
        top_idx = pipeline.id_to_idx.get(top_id) if top_id else None
        rows.append({
            "id": q["id"], "question": q["question"],
            "answerable": answerable,
            "confidence": result["confidence"],
            "decision": result["decision"],
            "top1_correct": (top_idx in gt),
        })

    n_a = sum(r["answerable"] for r in rows)
    n_u = len(rows) - n_a
    confs = [r["confidence"] for r in rows]
    lo, hi = min(confs), max(confs)
    print(f"可回答 {n_a} 题 / 不可回答 {n_u} 题 | 置信度范围 [{lo:.2f}, {hi:.2f}]\n")

    thresholds = np.linspace(lo, hi, 16)
    print(f"{'阈值':>8}{'可答·答对':>10}{'可答·答错':>10}{'可答·误拒':>10}{'不可答·误答':>12}{'不可答·拒对':>12}")
    print("-" * 62)
    table = []
    for t in thresholds:
        m = classify(rows, t)
        table.append((t, m))
        print(f"{t:>8.2f}{m['corr']:>10}{m['wrong']:>10}{m['refuse']:>10}{m['false_ans']:>12}{m['true_refuse']:>12}")

    def total_errors(m):
        return m["wrong"] + m["false_ans"] + m["refuse"]

    best_t, best_m = min(table, key=lambda x: total_errors(x[1]))

    print(f"\n=== 图的实际路由示例（阈值 {RECOMMENDED_THRESHOLD:.2f}）===")
    for r in [x for x in rows if x["decision"] == "refuse"][:3]:
        print(f"  · 「{r['question']}」→ refuse（置信度 {r['confidence']:.2f}）")
    for r in [x for x in rows if x["decision"] == "answer"][:2]:
        print(f"  · 「{r['question']}」→ answer（置信度 {r['confidence']:.2f}）")

    print(f"\n=== 可靠性报告（推荐阈值 {best_t:.2f}）===")
    print(f"可回答 {n_a} 题：答对 {best_m['corr']} · 答错 {best_m['wrong']} · 误拒 {best_m['refuse']}")
    print(f"不可回答 {n_u} 题：正确拒答 {best_m['true_refuse']} · 误答（漏网）{best_m['false_ans']}")

    leaks = [r for r in rows if not r["answerable"] and r["confidence"] >= best_t]
    if leaks:
        print(f"\n漏网的 {len(leaks)} 道（重排分数虚高）：")
        for r in leaks:
            print(f"  · {r['question']}（置信度 {r['confidence']:.2f}）")

    print(f"\n一句话：不加门控时 {n_u} 道不可回答题会被全部误答；加门控（阈值 {best_t:.2f}）后降到 {best_m['false_ans']} 道，")
    print(f"同时可回答题的答错降到 {best_m['wrong']}，代价是误拒 {best_m['refuse']}/{n_a}（{best_m['refuse']/n_a:.0%}）。")
    print("这正是'可靠性报告'要告诉客户的实话：门控有用，但不是免费的，也不是万能的。")


if __name__ == "__main__":
    run()
