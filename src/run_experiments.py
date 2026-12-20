"""运行项目主实验与 UCI 官方留出集验证。

用法（在仓库根目录）:
    python -m src.run_experiments --mode main --seeds 0-19
    python -m src.run_experiments --mode holdout --seeds 0-4
    python -m src.run_experiments --mode all --seeds 0-19 --holdout-seeds 0-4
所有结果均来自本脚本的真实训练与测试，不手填任何数值。
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
    f1_score, log_loss, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split

from .conformal import (
    build_thresholds, prediction_sets, select_lambda_vector, set_metrics,
    true_label_scores,
)
from .data import (
    FEATURE_COLUMNS, GROUP_COLUMNS, dataset_summary, group_series, load_adult,
)
from .models import fit_model

ROOT = Path(__file__).resolve().parents[1]
GROUPINGS = ["sex", "race2", "age4", "sex_race", "race_raw"]
METHODS = ["GCP", "MCP", "G-DRC", "G-DRCC"]
ALPHA_SWEEP = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]


def parse_int_spec(spec: str) -> List[int]:
    """解析 '0-19'、'0,5,10' 或 '0-9,19'。"""
    result: List[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-", 1)
            result.extend(range(int(a), int(b) + 1))
        else:
            result.append(int(part))
    return sorted(set(result))


def make_repeated_split(df: pd.DataFrame, seed: int) -> Dict[str, np.ndarray]:
    """60/20/20 训练/校准/测试；按性别×种族×收入分层，三个集合互不重叠。"""
    strata = (
        group_series(df, "sex_race").str.replace(" × ", "|", regex=False)
        + "|" + df["target"].astype(str)
    )
    index = np.arange(len(df))
    fit_index, test_index = train_test_split(
        index, test_size=0.20, random_state=seed, stratify=strata,
    )
    train_index, cal_index = train_test_split(
        fit_index, test_size=0.25, random_state=seed + 100_000,
        stratify=strata.iloc[fit_index],
    )
    return {"train": train_index, "cal": cal_index, "test": test_index}


def model_quality(y: np.ndarray, p1: np.ndarray) -> Dict[str, float]:
    pred = (p1 >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p1)),
        "average_precision": float(average_precision_score(y, p1)),
        "brier": float(brier_score_loss(y, p1)),
        "log_loss": float(log_loss(y, np.clip(p1, 1e-15, 1 - 1e-15))),
    }


def evaluate_one_split(
    df: pd.DataFrame,
    train_index: np.ndarray,
    cal_index: np.ndarray,
    test_index: np.ndarray,
    model_name: str,
    seed: int,
    alpha_cov: float = 0.10,
    alpha_pos: float = 0.05,
    do_alpha_sweep: bool = True,
) -> Dict[str, List[Dict[str, object]]]:
    """训练一个模型，并在同一对校准/测试划分上评估全部方法。"""
    train = df.iloc[train_index]
    cal = df.iloc[cal_index]
    test = df.iloc[test_index]
    y_train = train["target"].to_numpy(dtype=int)
    y_cal = cal["target"].to_numpy(dtype=int)
    y_test = test["target"].to_numpy(dtype=int)

    model = fit_model(model_name, seed, train)
    p_cal = model.predict_proba(cal[FEATURE_COLUMNS])[:, 1]
    p_test = model.predict_proba(test[FEATURE_COLUMNS])[:, 1]

    records: Dict[str, List[Dict[str, object]]] = {
        "model_quality": [], "overall": [], "groups": [],
        "components": [], "alpha_sweep": [],
    }
    # 仅 seed=0 的主实验需要逐样本概率；用非表格键暂存，不写入 CSV。
    records["prediction_snapshot"] = [{"p": p_test, "y": y_test}]  # type: ignore[list-item]
    mq = model_quality(y_test, p_test)
    mq.update({"seed": seed, "model": model_name, "n_train": len(train),
               "n_cal": len(cal), "n_test": len(test),
               "n_train_positive": int(y_train.sum()), "n_cal_positive": int(y_cal.sum()),
               "n_test_positive": int(y_test.sum()), "features": len(FEATURE_COLUMNS)})
    records["model_quality"].append(mq)

    for grouping in GROUPINGS:
        g_cal = group_series(cal, grouping).to_numpy()
        g_test = group_series(test, grouping).to_numpy()
        built = build_thresholds(y_cal, p_cal, g_cal, alpha_cov, alpha_pos)
        for group, comp in built["components"].items():
            row = {"seed": seed, "model": model_name, "grouping": grouping, "group": group}
            row.update(comp)
            records["components"].append(row)

        for method in METHODS:
            lam = select_lambda_vector(g_test, built["methods"][method])
            sets = prediction_sets(p_test, lam)
            overall = set_metrics(y_test, sets)
            overall.update({"seed": seed, "model": model_name, "grouping": grouping,
                            "method": method})
            group_rows: List[Dict[str, object]] = []
            for group in sorted(np.unique(g_test)):
                mask = g_test == group
                gr = set_metrics(y_test[mask], sets[mask])
                gr.update({"seed": seed, "model": model_name, "grouping": grouping,
                           "method": method, "group": group})
                group_rows.append(gr)
            records["groups"].extend(group_rows)
            worst_cov = min(group_rows, key=lambda r: r["coverage"])
            # 正类数在预注册分组中均大于 0；仍显式过滤 NaN 以防策略外推。
            valid_pos = [r for r in group_rows if not np.isnan(r["pos_recall"])]
            worst_pos = min(valid_pos, key=lambda r: r["pos_recall"])
            overall.update({
                "worst_group_coverage": worst_cov["coverage"],
                "worst_coverage_group": worst_cov["group"],
                "worst_group_pos_recall": worst_pos["pos_recall"],
                "worst_pos_group": worst_pos["group"],
                "worst_group_pos_miss": worst_pos["pos_miss_risk"],
                "min_group_avg_size": min(r["avg_size"] for r in group_rows),
                "max_group_avg_size": max(r["avg_size"] for r in group_rows),
            })
            records["overall"].append(overall)

        if do_alpha_sweep:
            for alpha in ALPHA_SWEEP:
                built_alpha = build_thresholds(y_cal, p_cal, g_cal, alpha, alpha)
                for method in METHODS:
                    lam = select_lambda_vector(g_test, built_alpha["methods"][method])
                    sets = prediction_sets(p_test, lam)
                    overall = set_metrics(y_test, sets)
                    grs = []
                    for group in sorted(np.unique(g_test)):
                        mask = g_test == group
                        grs.append(set_metrics(y_test[mask], sets[mask]))
                    records["alpha_sweep"].append({
                        "seed": seed, "model": model_name, "grouping": grouping,
                        "alpha": alpha, "alpha_cov": alpha, "alpha_pos": alpha,
                        "method": method,
                        "coverage": overall["coverage"],
                        "pos_recall": overall["pos_recall"],
                        "avg_size": overall["avg_size"],
                        "worst_group_coverage": min(r["coverage"] for r in grs),
                        "worst_group_pos_recall": min(r["pos_recall"] for r in grs),
                        "macro_group_avg_size": float(np.mean([r["avg_size"] for r in grs])),
                        "max_group_avg_size": max(r["avg_size"] for r in grs),
                    })
    return records


def _flatten_mean_std(frame: pd.DataFrame, keys: Sequence[str], cols: Sequence[str]) -> pd.DataFrame:
    grouped = frame.groupby(list(keys), sort=False)[list(cols)]
    mean = grouped.mean().add_suffix("_mean")
    std = grouped.std(ddof=1).add_suffix("_std")
    n = grouped.size().rename("n_seeds")
    return pd.concat([mean, std, n], axis=1).reset_index()


def save_protocol_results(
    prefix: str,
    records: Dict[str, List[Dict[str, object]]],
    results_dir: Path,
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    raw_names = {
        "model_quality": "model_quality_seeds.csv",
        "overall": "overall_metrics_seeds.csv",
        "groups": "group_metrics_seeds.csv",
        "components": "calibration_components_seeds.csv",
        "alpha_sweep": "alpha_sweep_seeds.csv",
    }
    frames: Dict[str, pd.DataFrame] = {}
    for key, name in raw_names.items():
        frame = pd.DataFrame(records[key])
        frames[key] = frame
        if len(frame):
            frame.to_csv(results_dir / f"{prefix}{name}", index=False)

    overall_cols = [
        "coverage", "pos_recall", "avg_size", "empty_rate", "pair_rate",
        "worst_group_coverage", "worst_group_pos_recall", "worst_group_pos_miss",
        "min_group_avg_size", "max_group_avg_size",
    ]
    if frames["overall"].empty:
        return
    summary = _flatten_mean_std(
        frames["overall"], ["model", "grouping", "method"], overall_cols,
    )
    summary.to_csv(results_dir / f"{prefix}summary_overall.csv", index=False)

    group_cols = ["coverage", "pos_recall", "pos_miss_risk", "avg_size", "empty_rate",
                  "pair_rate", "singleton_rate"]
    group_summary = _flatten_mean_std(
        frames["groups"], ["model", "grouping", "method", "group"], group_cols,
    )
    group_summary.to_csv(results_dir / f"{prefix}summary_groups.csv", index=False)

    mqcols = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc",
              "average_precision", "brier", "log_loss"]
    mq_summary = _flatten_mean_std(frames["model_quality"], ["model"], mqcols)
    mq_summary.to_csv(results_dir / f"{prefix}summary_model_quality.csv", index=False)

    if len(frames["alpha_sweep"]):
        acols = ["coverage", "pos_recall", "avg_size", "worst_group_coverage",
                 "worst_group_pos_recall", "macro_group_avg_size", "max_group_avg_size"]
        asum = _flatten_mean_std(frames["alpha_sweep"], ["model", "grouping", "alpha", "method"], acols)
        asum.to_csv(results_dir / f"{prefix}summary_alpha_sweep.csv", index=False)


def run_main(df: pd.DataFrame, seeds: Iterable[int], results_dir: Path) -> None:
    all_records: Dict[str, List[Dict[str, object]]] = {
        "model_quality": [], "overall": [], "groups": [], "components": [], "alpha_sweep": [],
    }
    started = time.time()
    for seed in seeds:
        split = make_repeated_split(df, seed)
        primary_frame: pd.DataFrame | None = None
        for model_name in ["logistic", "hgb"]:
            tick = time.time()
            rec = evaluate_one_split(
                df, split["train"], split["cal"], split["test"], model_name, seed,
            )
            for key in all_records:
                all_records[key].extend(rec[key])
            if seed == 0 and model_name == "logistic":
                test = df.iloc[split["test"]].reset_index(drop=True)
                pred = pd.DataFrame({
                    "pooled_index": split["test"],
                    "y": test["target"].to_numpy(),
                })
                for g in GROUP_COLUMNS:
                    pred[g] = test[g].to_numpy()
                primary_frame = pred
            if seed == 0:
                pcol = "p_logistic" if model_name == "logistic" else "p_hgb"
                assert primary_frame is not None
                primary_frame[pcol] = rec["prediction_snapshot"][0]["p"]  # type: ignore[index]
            print(f"[main] seed={seed} {model_name} elapsed={time.time()-tick:.1f}s", flush=True)
        if seed == 0 and primary_frame is not None:
            primary_frame.to_csv(results_dir / "primary_seed0_predictions.csv", index=False)
    save_protocol_results("", all_records, results_dir)
    manifest = {
        "protocol": "repeated stratified 60/20/20 splits",
        "seeds": list(seeds), "n_rows": len(df), "alpha_cov": 0.10, "alpha_pos": 0.05,
        "alpha_sweep": ALPHA_SWEEP, "groupings": GROUPINGS, "methods": METHODS,
        "models": ["logistic", "hgb"], "elapsed_seconds": time.time() - started,
        "python": platform.python_version(), "sklearn": sklearn.__version__,
        "numpy": np.__version__, "pandas": pd.__version__,
    }
    with open(results_dir / "manifest_main.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def run_holdout(df: pd.DataFrame, seeds: Iterable[int], results_dir: Path) -> None:
    """先拟合 adult.data 的 80%，其余官方训练数据校准，adult.test 从不参与拟合。"""
    all_records: Dict[str, List[Dict[str, object]]] = {
        "model_quality": [], "overall": [], "groups": [], "components": [], "alpha_sweep": [],
    }
    strata = (
        group_series(df, "sex_race").str.replace(" × ", "|", regex=False)
        + "|" + df["target"].astype(str)
    )
    pool_index = np.flatnonzero((df["source"] == "adult.data").to_numpy())
    test_index = np.flatnonzero((df["source"] == "adult.test").to_numpy())
    started = time.time()
    for seed in seeds:
        train_rel, cal_rel = train_test_split(
            np.arange(len(pool_index)), test_size=0.20, random_state=seed + 200_000,
            stratify=strata.iloc[pool_index],
        )
        train_index = pool_index[train_rel]
        cal_index = pool_index[cal_rel]
        for model_name in ["logistic", "hgb"]:
            tick = time.time()
            rec = evaluate_one_split(
                df, train_index, cal_index, test_index, model_name, seed,
                do_alpha_sweep=False,
            )
            for key in all_records:
                all_records[key].extend(rec[key])
            print(f"[holdout] seed={seed} {model_name} elapsed={time.time()-tick:.1f}s", flush=True)
    save_protocol_results("holdout_", all_records, results_dir)
    with open(results_dir / "manifest_holdout.json", "w", encoding="utf-8") as f:
        json.dump({
            "protocol": "official adult.test held out; adult.data split 80/20 train/calibration",
            "seeds": list(seeds), "n_pool": int(len(pool_index)), "n_test": int(len(test_index)),
            "elapsed_seconds": time.time() - started,
        }, f, ensure_ascii=False, indent=2)


def explore_data(df: pd.DataFrame, results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    dataset_summary(df).to_csv(results_dir / "dataset_group_summary.csv", index=False)
    from .data import column_profile
    column_profile(df).to_csv(results_dir / "dataset_column_profile.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--mode", choices=["main", "holdout", "all", "data-only"], default="all")
    parser.add_argument("--seeds", default="0-19")
    parser.add_argument("--holdout-seeds", default="0-4")
    args = parser.parse_args()
    df = load_adult(args.data_dir)
    print(f"loaded {len(df)} rows; positive_rate={df['target'].mean():.4f}", flush=True)
    explore_data(df, args.results_dir)
    if args.mode in {"main", "all"}:
        run_main(df, parse_int_spec(args.seeds), args.results_dir)
    if args.mode in {"holdout", "all"}:
        run_holdout(df, parse_int_spec(args.holdout_seeds), args.results_dir)


if __name__ == "__main__":
    main()
