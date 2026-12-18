"""云桥客服知识库问答 —— 演示入口（Streamlit）。

用法（在 kb-qa-eval 目录下）：
    .venv/bin/streamlit run demo.py

演示什么：混合检索 + 重排 + 证据门控（低置信度拒答）。
左侧拖动"拒答阈值"，能实时看到决策在 answer / refuse 之间翻转——
这就是把"可靠性"从口号变成可交互的东西。
"""
import streamlit as st

from app import config
from app.core.pipeline import RetrievalPipeline
from app.graph import build_graph
from app.evaluation.runner import load_jsonl

st.set_page_config(page_title="云桥客服知识库问答", page_icon="💬", layout="wide")


@st.cache_resource
def load():
    """模型只加载一次，之后缓存到内存，后续提问不重新加载。"""
    corpus = load_jsonl(config.CORPUS_PATH)
    pipeline = RetrievalPipeline(corpus)
    graph = build_graph(pipeline)
    return pipeline, graph


# ---- 侧边栏：参数 + 项目背景 ----
with st.sidebar:
    st.header("⚙️ 参数")
    threshold = st.slider("拒答阈值（置信度低于它就不答）", 0.0, 1.0, 0.87, 0.01)
    st.divider()
    st.header("📊 评估结果")
    st.markdown(
        "**检索 Recall@5 / MRR**\n"
        "- 纯向量：0.968 / 0.907\n"
        "- 混合：0.947 / 0.933\n"
        "- 混合+重排：0.989 / 0.979\n\n"
        "**证据门控（阈值 0.87）**\n"
        "- 不可答误答：10 → 3\n"
        "- 可答答对：44 / 47\n"
        "- 误拒代价：2 / 47"
    )
    st.caption("技术栈：Python · LangGraph · sentence-transformers · BM25")

# ---- 主区 ----
st.title("云桥客服 · 知识库问答")
st.caption("混合检索 + 重排 + 证据门控。试试资料里有答案的问题，也试试资料里没有的问题。")

with st.spinner("加载模型（首次约 10 秒）……"):
    pipeline, graph = load()

question = st.text_input("输入问题", placeholder="例如：专业版每坐席每月多少钱？")

if question:
    result = graph.invoke({"question": question, "threshold": threshold})
    decision = result["decision"]
    confidence = result["confidence"]
    chunks = result["top_chunks"]

    st.divider()
    if decision == "answer":
        st.success(f"有把握回答 · 置信度 {confidence:.2f}（≥ 阈值 {threshold:.2f}）")
        st.markdown("**引用来源（按相关性排序）：**")
        for i, c in enumerate(chunks, 1):
            st.markdown(f"**{i}. [{c['section']}] 分数 {c['score']:.2f}**")
            st.write(c["text"])
    else:
        st.error(f"拒答 · 置信度 {confidence:.2f}（< 阈值 {threshold:.2f}）")
        st.markdown("> 这个问题我资料里没有，建议转人工客服。")
        if chunks and chunks[0]["score"] > 0.3:
            st.caption("说明：虽然拒答，但检索到了部分相关段落（属于'相关但无直接答案'的情况）：")
            for c in chunks[:3]:
                st.caption(f"· [{c['section']}] {c['text'][:50]}…")
