"""LangGraph 图：把"证据质量决定回答还是拒答"这个决策，变成图上的显式条件边。

这是简历里"会用 LangGraph"的那一步。不是为了堆框架，而是用 StateGraph 的
State + 条件路由，把 RAG 的"低置信度不硬答"做成一个可检查、可解释的决策点。

图结构：
    START → retrieve → assess →（条件边）→ answer / refuse → END

其中 assess 节点做的事，就是把"证据够不够 → 下一步去哪"从代码里隐式的 if
（或从 prompt 里一句"请判断是否拒答"）拿出来，变成一条显式的条件边。
"""
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from .core.pipeline import RetrievalPipeline


class RagState(TypedDict):
    question: str
    threshold: float
    top_chunks: list      # [{id, section, text, score}]，重排后的 Top-K
    confidence: float     # top-1 的重排分数，作为"证据置信度"
    route: str            # "answer" / "refuse"
    decision: str         # 最终决策


def build_graph(pipeline: RetrievalPipeline):
    """构建图。pipeline 是已加载的检索管线（模型只加载一次，避免重复加载）。"""

    def retrieve(state: RagState) -> dict:
        scored = pipeline.retrieve_hybrid_rerank_scored(state["question"])
        top_chunks = [
            {
                "id": pipeline.corpus[idx]["id"],
                "section": pipeline.corpus[idx]["section"],
                "text": pipeline.corpus[idx]["text"],
                "score": round(float(score), 4),
            }
            for idx, score in scored
        ]
        confidence = scored[0][1] if scored else 0.0
        return {"top_chunks": top_chunks, "confidence": float(confidence)}

    def assess(state: RagState) -> dict:
        # 把"证据质量 → 下一步"写成显式路由，而不是藏在 prompt 或一堆 if 里
        route = "answer" if state["confidence"] >= state["threshold"] else "refuse"
        return {"route": route}

    def answer(state: RagState) -> dict:
        return {"decision": "answer"}

    def refuse(state: RagState) -> dict:
        return {"decision": "refuse"}

    def route_after_assess(state: RagState) -> str:
        return state["route"]

    g = StateGraph(RagState)
    g.add_node("retrieve", retrieve)
    g.add_node("assess", assess)
    g.add_node("answer", answer)
    g.add_node("refuse", refuse)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "assess")
    g.add_conditional_edges("assess", route_after_assess, {"answer": "answer", "refuse": "refuse"})
    g.add_edge("answer", END)
    g.add_edge("refuse", END)
    return g.compile()
