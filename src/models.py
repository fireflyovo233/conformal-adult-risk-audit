"""两种概率分类器：L2 逻辑回归与直方图梯度提升树。

预处理只在训练集拟合；模型与预处理封装为同一个 sklearn Pipeline。
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype="float64")),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ], remainder="drop")


def make_model(name: str, seed: int) -> Pipeline:
    """构造预先固定的模型；不在测试集上调参。"""
    if name == "logistic":
        classifier = LogisticRegression(
            C=1.0, solver="lbfgs", max_iter=2000, random_state=seed,
        )
    elif name == "hgb":
        classifier = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
            min_samples_leaf=30, l2_regularization=1.0,
            early_stopping=False, random_state=seed,
        )
    else:
        raise ValueError(f"未知模型: {name}")
    return Pipeline([
        ("preprocess", make_preprocessor()),
        ("classifier", classifier),
    ])


def fit_model(name: str, seed: int, train_df) -> Pipeline:
    """在 train_df 上拟合，返回管道；预测概率由调用方用 predict_proba 获得。"""
    model = make_model(name, seed)
    model.fit(train_df[FEATURE_COLUMNS], train_df["target"].to_numpy())
    return model
