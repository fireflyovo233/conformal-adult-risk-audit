"""保形风险控制、Mondrian 分组校准与双风险最大阈值。

约定：score_i(lambda)=1{Y_i not in C_lambda(X_i)}；C_lambda(x) 随 lambda 增大。
所有损失上界 B=1。阈值只依赖训练结束后的校准数据，不接触测试集。
"""
from __future__ import annotations

from typing import Dict, Mapping

import numpy as np

EPS = 1e-12


def crc_threshold(scores: np.ndarray, alpha: float, B: float = 1.0) -> float:
    """返回符合保形风险控制的最小阈值（作用在预先计算的校准分数上）。

    lambda_hat = inf{lambda : n/(n+1) * mean_i L_i(lambda) + B/(n+1) <= alpha}.
    若可行集合为空，按原论文定义返回 lambda_max=1。
    """
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if scores.size == 0:
        return 1.0
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha 必须在 (0, 1) 内")
    if np.any(scores < 0) or np.any(scores > B + 1e-12):
        raise ValueError("分数必须位于 [0, B]")
    n = scores.size
    # 只可能在 0、1 或某个校准分数处越过分段常数的可行性边界。
    candidates = np.unique(np.concatenate(([0.0, 1.0], np.clip(scores, 0.0, 1.0))))
    ordered = np.sort(scores)
    failures = n - np.searchsorted(ordered, candidates, side="right")
    empirical_risk = failures / n
    upper_bound = n / (n + 1.0) * empirical_risk + B / (n + 1.0)
    feasible = upper_bound <= alpha + EPS
    if not np.any(feasible):
        return 1.0
    return float(candidates[np.argmax(feasible)])


def true_label_scores(y: np.ndarray, p1: np.ndarray) -> np.ndarray:
    """p1=P_hat(Y=1|x)，返回真实标签对应的非一致性分数 1-p_y。"""
    y = np.asarray(y, dtype=int)
    p1 = np.asarray(p1, dtype=float)
    return np.where(y == 1, 1.0 - p1, 1.0 - (1.0 - p1))


def build_thresholds(
    y_cal: np.ndarray,
    p1_cal: np.ndarray,
    groups_cal: np.ndarray,
    alpha_cov: float = 0.10,
    alpha_pos: float = 0.05,
) -> Dict[str, object]:
    """计算四种方法以及分组诊断分量。

    返回:
      methods: {method_name: {"default": lambda 或 None, "by_group": {g: lambda}}}
      components: 全局与逐组的覆盖阈值、正类条件漏判阈值及二者最大值。
    """
    y = np.asarray(y_cal, dtype=int)
    p1 = np.asarray(p1_cal, dtype=float)
    g = np.asarray(groups_cal).astype(str)
    s_all = true_label_scores(y, p1)
    pos = y == 1
    if not np.any(pos):
        raise ValueError("校准集中没有正类，无法校准正类风险")

    lam_cov_global = crc_threshold(s_all, alpha_cov)
    lam_pos_global = crc_threshold(s_all[pos], alpha_pos)
    lam_dual_global = max(lam_cov_global, lam_pos_global)

    components = {
        "__global__": {
            "n_cal": int(len(y)), "n_pos_cal": int(pos.sum()),
            "lambda_cov": lam_cov_global, "lambda_pos": lam_pos_global,
            "lambda_dual": lam_dual_global,
        }
    }
    by_group_cov: Dict[str, float] = {}
    by_group_dual: Dict[str, float] = {}
    for group in sorted(np.unique(g)):
        mask = g == group
        mc = mask & pos
        lc = crc_threshold(s_all[mask], alpha_cov)
        lp = crc_threshold(s_all[mc], alpha_pos) if np.any(mc) else 1.0
        by_group_cov[group] = lc
        by_group_dual[group] = max(lc, lp)
        components[group] = {
            "n_cal": int(mask.sum()), "n_pos_cal": int(mc.sum()),
            "lambda_cov": lc, "lambda_pos": lp, "lambda_dual": max(lc, lp),
        }

    methods = {
        # GCP: 全局 split conformal prediction，只控制边际误覆盖。
        "GCP": {"default": lam_cov_global, "by_group": {}},
        # MCP: Mondrian conformal prediction，逐组控制误覆盖。
        "MCP": {"default": None, "by_group": by_group_cov},
        # G-DRC: 全局双风险，只用全局覆盖与全局正类漏判两个约束。
        "G-DRC": {"default": lam_dual_global, "by_group": {}},
        # G-DRCC: 本文实现的分组双风险校准。
        "G-DRCC": {"default": None, "by_group": by_group_dual},
    }
    return {"methods": methods, "components": components}


def select_lambda_vector(
    groups_test: np.ndarray, spec: Mapping[str, object], conservative_unknown: bool = True
) -> np.ndarray:
    """将已校准阈值映射到测试点；未见的组默认取最大保守阈值 1。"""
    g = np.asarray(groups_test).astype(str)
    by_group = spec["by_group"]
    default = spec["default"]
    out = np.empty(g.size, dtype=float)
    for group in np.unique(g):
        mask = g == group
        if isinstance(by_group, Mapping) and group in by_group:
            out[mask] = float(by_group[group])
        elif default is not None:
            out[mask] = float(default)
        elif conservative_unknown:
            out[mask] = 1.0
        else:
            raise KeyError(f"测试组 {group!r} 没有可用阈值")
    return out


def prediction_sets(p1: np.ndarray, lambda_vec: np.ndarray) -> np.ndarray:
    """返回 n×2 的布尔集合矩阵，第 0 列是负类，第 1 列是正类。

    C_lambda(x) = {y : p_hat(y|x) >= 1-lambda}
                = {0: p1 <= lambda} ∪ {1: p1 >= 1-lambda}.
    """
    p1 = np.asarray(p1, dtype=float).reshape(-1)
    lam = np.asarray(lambda_vec, dtype=float).reshape(-1)
    include_neg = p1 <= lam + EPS
    include_pos = p1 >= 1.0 - lam - EPS
    return np.column_stack([include_neg, include_pos])


def set_metrics(y: np.ndarray, sets: np.ndarray) -> Dict[str, float]:
    """针对一组 y 和集合矩阵计算风险与集合效率。"""
    y = np.asarray(y, dtype=int).reshape(-1)
    sets = np.asarray(sets, dtype=bool)
    included = sets[np.arange(len(y)), y]
    sizes = sets.sum(axis=1)
    pos = y == 1
    metrics: Dict[str, float] = {
        "n": int(len(y)),
        "coverage": float(included.mean()),
        "miss_risk": float(1.0 - included.mean()),
        "avg_size": float(sizes.mean()),
        "empty_rate": float((sizes == 0).mean()),
        "singleton_rate": float((sizes == 1).mean()),
        "pair_rate": float((sizes == 2).mean()),
        "n_positive": int(pos.sum()),
    }
    if pos.any():
        pos_recall = float(sets[pos, 1].mean())
        metrics["pos_recall"] = pos_recall
        metrics["pos_miss_risk"] = 1.0 - pos_recall
        metrics["neg_recall"] = float(sets[~pos, 0].mean()) if (~pos).any() else float("nan")
    else:
        metrics["pos_recall"] = float("nan")
        metrics["pos_miss_risk"] = float("nan")
        metrics["neg_recall"] = float("nan")
    return metrics
