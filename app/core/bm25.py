"""BM25 关键词检索（jieba 中文分词）。"""
import jieba
from rank_bm25 import BM25Okapi


def tokenize(text):
    return [t for t in jieba.lcut(text) if t.strip()]


class BM25Index:
    def __init__(self, corpus_texts):
        self.corpus_texts = list(corpus_texts)
        self.tokenized = [tokenize(t) for t in self.corpus_texts]
        self.index = BM25Okapi(self.tokenized)

    def search(self, query, top_k):
        scores = self.index.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return order[:top_k]
