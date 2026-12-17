from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def pr_auc(y_true, y_prob) -> float:
    """PR 曲线下面积，本项目的主指标。

    参数：
        y_true: 真实标签，0/1
        y_prob: 模型预测的挂科概率

    返回：
        0~1 之间的数，随机排序时约等于正样本率（本项目约 0.29）
    """
    return float(average_precision_score(y_true, y_prob))


def roc_auc(y_true, y_prob) -> float:
    """ROC 曲线下面积，辅助参考。不平衡数据上会明显高于 PR-AUC。"""
    return float(roc_auc_score(y_true, y_prob))


def recall_at_k(y_true, y_prob, frac: float = 0.10) -> float:
    """预警名单覆盖率：风险最高的前 frac 比例学生里，有多少真挂科被抓住。"""
    y_true = np.asarray(y_true)
    n = len(y_true)
    k = max(1, int(round(n * frac)))
    order = np.argsort(-np.asarray(y_prob), kind="mergesort")
    mask = np.zeros(n, dtype=bool)
    mask[order[:k]] = True
    if y_true.sum() == 0:
        return float("nan")
    return float(y_true[mask].sum() / y_true.sum())


def lift_at_k(y_true, y_prob, frac: float = 0.10) -> float:
    """预警名单的「浓缩倍数」：名单内的挂科率是全体平均的多少倍。"""
    y_true = np.asarray(y_true)
    n = len(y_true)
    k = max(1, int(round(n * frac)))
    order = np.argsort(-np.asarray(y_prob), kind="mergesort")
    mask = np.zeros(n, dtype=bool)
    mask[order[:k]] = True
    if y_true.mean() == 0:
        return float("nan")
    return float(y_true[mask].mean() / y_true.mean())


def evaluate(y_true, y_prob) -> dict:
    """一次算完 4 个指标，返回字典。"""
    return {
        "PR-AUC": pr_auc(y_true, y_prob),
        "ROC-AUC": roc_auc(y_true, y_prob),
        "Recall@Top10%": recall_at_k(y_true, y_prob, 0.10),
        "Lift@Top10%": lift_at_k(y_true, y_prob, 0.10),
    }
