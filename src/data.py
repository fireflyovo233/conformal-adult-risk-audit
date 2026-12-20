"""UCI Adult 数据读取、字段约定与分组定义。

本模块只处理原始数据和分组，不拟合任何预处理参数，避免训练/校准/测试泄漏。
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd


RAW_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income",
]

# 不使用 fnlwgt（抽样权重，不是个体预测特征）、education（与 education-num 冗余）、
# sex/race（受保护属性只用于分组审计与校准，不输入基模型）。
NUMERIC_FEATURES = [
    "age", "education-num", "capital-gain", "capital-loss", "hours-per-week",
]
CATEGORICAL_FEATURES = [
    "workclass", "marital-status", "occupation", "relationship", "native-country",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
SENSITIVE_COLUMNS = ["sex", "race"]
GROUP_COLUMNS = ["group_sex", "group_race2", "group_age4", "group_sex_race", "group_race_raw"]


def _read_one(path: Path, skiprows: int = 0) -> pd.DataFrame:
    frame = pd.read_csv(
        path, header=None, names=RAW_COLUMNS, skiprows=skiprows,
        skipinitialspace=True, na_values=["?"], keep_default_na=True,
    )
    for col in frame.select_dtypes(include="object").columns:
        frame[col] = frame[col].str.strip()
    # adult.test 的标签带末尾句点；只清理标签，不使用它推断任何特征。
    frame["income"] = frame["income"].str.replace(".", "", regex=False).str.strip()
    return frame


def load_adult(raw_dir: str | Path) -> pd.DataFrame:
    """合并 UCI 官方训练与测试文件，返回带二值标签和派生分组的表。"""
    raw_dir = Path(raw_dir)
    train = _read_one(raw_dir / "adult.data")
    test = _read_one(raw_dir / "adult.test", skiprows=1)
    train["source"] = "adult.data"
    test["source"] = "adult.test"
    df = pd.concat([train, test], ignore_index=True)
    if len(df) != 48842:
        raise ValueError(f"期望 48,842 行，实际 {len(df)}")
    if set(df["income"].unique()) != {"<=50K", ">50K"}:
        raise ValueError(f"标签清理异常: {df['income'].unique()}")
    df["target"] = (df["income"] == ">50K").astype(int)
    df["group_sex"] = df["sex"].astype(str)
    # 预注册的粗粒度分组：白人 vs. 非白人；原始五分类作为小样本压力测试。
    df["group_race2"] = np.where(df["race"] == "White", "White", "Non-White")
    age = pd.cut(
        df["age"], bins=[16, 29, 44, 59, 120],
        labels=["18-29", "30-44", "45-59", "60+"],
    ).astype(str)
    df["group_age4"] = age
    df["group_sex_race"] = df["group_sex"] + " × " + df["group_race2"]
    df["group_race_raw"] = df["race"].astype(str)
    return df


def group_series(df: pd.DataFrame, grouping: str) -> pd.Series:
    """按统一名称取出分组；grouping 可为 sex/race2/age4/sex_race/race_raw。"""
    mapping = {
        "sex": "group_sex", "race2": "group_race2", "age4": "group_age4",
        "sex_race": "group_sex_race", "race_raw": "group_race_raw",
    }
    return df[mapping[grouping]].astype(str)


def dataset_summary(df: pd.DataFrame) -> pd.DataFrame:
    """输出所有分组方案下每组的样本量与高收入比例。"""
    rows = []
    for grouping in ["sex", "race2", "age4", "sex_race", "race_raw"]:
        g = group_series(df, grouping)
        for name, idx in g.groupby(g, sort=True).groups.items():
            sub = df.loc[idx]
            rows.append({
                "grouping": grouping, "group": name, "n": len(sub),
                "share": len(sub) / len(df), "n_positive": int(sub["target"].sum()),
                "positive_rate": float(sub["target"].mean()),
            })
    return pd.DataFrame(rows)


def column_profile(df: pd.DataFrame) -> pd.DataFrame:
    """生成论文数据表所需的字段类型、缺失与范围摘要。"""
    rows = []
    for col in RAW_COLUMNS:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s) and col != "target":
            rows.append({"column": col, "kind": "numeric", "n_unique": int(s.nunique()),
                         "missing": int(s.isna().sum()), "missing_rate": float(s.isna().mean()),
                         "min": float(s.min()), "max": float(s.max())})
        else:
            vc = s.value_counts(dropna=False)
            rows.append({"column": col, "kind": "categorical", "n_unique": int(s.nunique(dropna=False)),
                         "missing": int(s.isna().sum()), "missing_rate": float(s.isna().mean()),
                         "most_frequent": str(vc.index[0]), "most_frequent_count": int(vc.iloc[0])})
    return pd.DataFrame(rows)
