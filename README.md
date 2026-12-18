# kb-qa-eval · 带证据门控的 RAG 知识库问答（含检索评测）

> **一句话**：做一个"知道什么时候该闭嘴"的知识库问答系统，并用数字证明它在什么情况下可靠、什么情况下不可靠。

## 这个项目在回答什么问题

大多数 RAG demo 只证明"我能答"，却证明不了"我什么时候不该答"。这个项目把**可靠性**做成了可测量的东西：

- **检索评测**：用 57 题评估集（47 可答 + 10 道故意不可答）对比三种检索配置的 Recall@5 / MRR
- **证据门控**：低置信度不硬答，量化"误答率 vs 误拒率"的取舍
- **LangGraph 编排**：把"证据不足就拒答"这个决策，从隐式的 if 变成图上显式的条件边

## 核心结果

**检索（Recall@5 / MRR）**

| 配置 | Recall@5 | MRR |
| --- | --- | --- |
| 纯向量 | 0.968 | 0.907 |
| 混合（向量 + BM25 + RRF） | 0.947 | 0.933 |
| 混合 + 重排 | **0.989** | **0.979** |

**证据门控（阈值 0.87）**：不可答误答 10 → **3**；可答答对 **44**/47；误拒代价 2/47。

> 关键结论：混合检索把 MRR 从 0.907 提到 0.933，但召回微降（BM25 的噪声也进来了）；重排后两项都最高。门控把不可答误答从 10 降到 3，代价是误拒 2 道——**取舍是否值得，取决于业务对"编造答案"的容忍度。**

## 快速开始

```bash
# 1. 环境（Python 3.12）
pyenv local 3.12.10
python -m venv .venv
.venv/bin/pip install -r requirements.txt   # 国内加 -i https://pypi.tuna.tsinghua.edu.cn/simple

# 2. 跑评估（无需任何 API key）
.venv/bin/python -m app.evaluation.runner     # 检索三组配置对比表
.venv/bin/python -m app.evaluation.gating     # 证据门控 + 可靠性报告

# 3. 跑交互式评估台（Streamlit）
.venv/bin/streamlit run demo.py
```

> 模型首次运行会自动下载（向量 bge-small-zh 95MB、重排 bge-reranker-base 1.1GB），国内默认走 hf-mirror 镜像（已在 `config.py` 配好）。

## 架构

```
问题 ──► 混合检索（向量 + BM25 ──RRF──► 重排）──► LangGraph 门控图 ──► 回答 / 拒答
                                                  │
                                    retrieve → assess →（条件边）→ answer / refuse
```

- **检索层**：稠密向量（bge）+ BM25 + RRF 融合 + 交叉编码器重排；语料小直接用 numpy 算余弦
- **编排层**：LangGraph StateGraph，把"证据质量决定下一步"做成显式条件路由
- **评估层**：Recall@5 / MRR / 误答率 / 误拒率，用失败分类定位问题

## 目录结构

```
kb-qa-eval/
├── app/
│   ├── config.py            # 路径、模型、检索参数
│   ├── graph.py             # LangGraph 门控图（retrieve→assess→answer/refuse）
│   ├── core/                # 检索层：embedding / bm25 / reranker / pipeline
│   └── evaluation/          # 评估：metrics / runner / gating
├── data/
│   ├── corpus/              # 语料：虚构《云桥客服》产品手册（64 条）
│   └── eval/                # 评估题（57 题，含 10 道不可答）
├── demo.py                  # Streamlit 评估台
└── requirements.txt
```

## 核心设计决策（面试能讲）

1. **语料小就不用向量库**：64 条语料直接用 numpy 算余弦，规模上去再换 Chroma/Milvus——工程判断，不是偷懒。
2. **RRF 融合**：向量分数和 BM25 分数尺度不可比，用 `1/(k+rank)` 只比排名。
3. **重排只对候选做**：交叉编码器慢，只在融合后的 Top20 上重排，不是对全语料。
4. **证据门控的取舍是显式的**：误答率降下来、误拒率就上去，这个权衡用数字说，不是拍脑袋。
5. **LangGraph 没用来做多 Agent**：评估数据显示失败主要在检索侧，不需要编排复杂度——用数据决定选型。

## 诚实的边界

- 不调 LLM，"回答"是命中的原文（抽取式），项目聚焦检索 + 评测 + 门控
- 语料是虚构的《云桥客服》产品手册，用于演示评测方法
- 单机同步实现；生产化需模型服务化、请求队列、PostgresSaver、向量库
