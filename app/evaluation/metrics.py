"""评估指标：Recall@k、MRR。"""


def recall_at_k(retrieved, ground_truth, k):
    """前 k 个结果里命中 ground_truth 的比例（相对 ground_truth 总数）。"""
    if not ground_truth:
        return 0.0
    return len(set(retrieved[:k]) & set(ground_truth)) / len(ground_truth)


def mrr(retrieved, ground_truth):
    """首个命中 ground_truth 的排名的倒数。衡量"对的那个排第几"。"""
    for i, doc in enumerate(retrieved, start=1):
        if doc in ground_truth:
            return 1.0 / i
    return 0.0
