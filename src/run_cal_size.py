"""校准集规模敏感性：固定测试集，仅随机抽取更小的校准子集。

这是补充实验，不参与主表的假设检验。用于展示分组正类阈值在正样本不足时
会退回 lambda=1（预测集恒为 {0,1}），以及平均效率随校准样本量的变化。
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .conformal import build_thresholds, prediction_sets, select_lambda_vector, set_metrics
from .data import FEATURE_COLUMNS, group_series, load_adult
from .models import fit_model
from .run_experiments import make_repeated_split

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0-4")
    parser.add_argument("--draws", type=int, default=5)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    from .run_experiments import parse_int_spec
    seeds = parse_int_spec(args.seeds)
    df = load_adult(args.data_dir)
    rows = []
    started = time.time()
    for seed in seeds:
        split = make_repeated_split(df, seed)
        train, cal, test = (df.iloc[split[k]] for k in ["train", "cal", "test"])
        y_cal = cal["target"].to_numpy(dtype=int)
        y_test = test["target"].to_numpy(dtype=int)
        g_cal = group_series(cal, "sex").to_numpy()
        g_test = group_series(test, "sex").to_numpy()
        groups = sorted(np.unique(g_cal))
        m_values = [100, 250, 500, 1000, 2000, 4000, len(cal)]
        for model_name in ["logistic", "hgb"]:
            tick = time.time()
            model = fit_model(model_name, seed, train)
            p_cal = model.predict_proba(cal[FEATURE_COLUMNS])[:, 1]
            p_test = model.predict_proba(test[FEATURE_COLUMNS])[:, 1]
            for m in m_values:
                draws = 1 if m == len(cal) else args.draws
                for draw in range(draws):
                    rng = np.random.default_rng(seed * 100_000 + m * 101 + draw)
                    idx = rng.choice(len(cal), size=m, replace=False)
                    yy, pp, gg = y_cal[idx], p_cal[idx], g_cal[idx]
                    built = build_thresholds(yy, pp, gg, alpha_cov=0.10, alpha_pos=0.05)
                    for method in ["GCP", "MCP", "G-DRC", "G-DRCC"]:
                        lam = select_lambda_vector(g_test, built["methods"][method])
                        sets = prediction_sets(p_test, lam)
                        overall = set_metrics(y_test, sets)
                        grs = {
                            group: set_metrics(y_test[g_test == group], sets[g_test == group])
                            for group in groups
                        }
                        rows.append({
                            "seed": seed, "model": model_name, "m_cal": m, "draw": draw,
                            "method": method,
                            "coverage": overall["coverage"], "pos_recall": overall["pos_recall"],
                            "avg_size": overall["avg_size"],
                            "worst_group_coverage": min(r["coverage"] for r in grs.values()),
                            "worst_group_pos_recall": min(r["pos_recall"] for r in grs.values()),
                            "frac_test_trivial_lambda": float(np.mean(lam >= 1.0 - 1e-12)),
                        })
            print(f"[cal-size] seed={seed} {model_name} elapsed={time.time()-tick:.1f}s", flush=True)
    frame = pd.DataFrame(rows)
    out = args.results_dir
    frame.to_csv(out / "cal_size_sweep_seeds.csv", index=False)
    cols = ["coverage", "pos_recall", "avg_size", "worst_group_coverage",
            "worst_group_pos_recall", "frac_test_trivial_lambda"]
    grouped = frame.groupby(["model", "m_cal", "method"], sort=False)[cols]
    summary = pd.concat([
        grouped.mean().add_suffix("_mean"), grouped.std(ddof=1).add_suffix("_std"),
        grouped.size().rename("n_runs"),
    ], axis=1).reset_index()
    summary.to_csv(out / "cal_size_sweep_summary.csv", index=False)
    print(f"done in {time.time()-started:.1f}s; runs={len(frame)}", flush=True)


if __name__ == "__main__":
    main()
