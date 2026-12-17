from __future__ import annotations

import warnings

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def make_pipeline(model, scale: bool = False) -> Pipeline:
    """把模型包成「缺失值填充 + 标准化 + 模型」三段式。

    参数：
        model: 任何 sklearn 分类器
        scale: 是否标准化。逻辑回归/KNN/SVM/MLP 需要，树模型不需要。
    """
    steps = [("填充缺失值", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("标准化", StandardScaler()))
    steps.append(("模型", model))
    return Pipeline(steps)


class LinearProbabilityModel(BaseEstimator, ClassifierMixin):
    """线性概率模型：用最小二乘直接拟合 0/1 标签。"""

    def __init__(self):
        """初始化：内部持有一个线性回归器，并预置 classes_ 以符合 sklearn 接口。"""
        self.model_ = LinearRegression()
        self.classes_ = np.array([0, 1])
        self.out_of_range_rate_ = np.nan

    def fit(self, X, y):
        """用最小二乘拟合 0/1 标签。"""
        self.model_.fit(X, y)
        return self

    def predict_proba(self, X):
        """输出概率矩阵，越界部分截断到 [0,1]，并记录越界比例。"""
        raw = np.asarray(self.model_.predict(X), dtype=float)
        self.out_of_range_rate_ = float(np.mean((raw < 0) | (raw > 1)))
        p = np.clip(raw, 0.0, 1.0)
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        """按 0.5 阈值输出类别。"""
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    @property
    def coef_(self):
        """暴露回归系数，方便统一提取特征重要性。"""
        return self.model_.coef_


def build_models(seed: int = 42) -> dict:
    """返回 14 个模型，顺序就是报告里的展示顺序。

    参数：
        seed: 随机种子，保证每次运行结果一样
    """
    models = {
        # ---- 0. 基线 ----
        "Dummy(多数类)": make_pipeline(DummyClassifier(strategy="most_frequent")),

        # ---- 1. 线性模型 ----
        "LinearReg(线性概率)": make_pipeline(LinearProbabilityModel(), scale=True),
        "LogReg(L2)": make_pipeline(
            LogisticRegression(max_iter=5000, alpha=1.0, class_weight=None),
            scale=True),
        "LogReg(L2,加权)": make_pipeline(
            LogisticRegression(max_iter=5000, alpha=1.0, class_weight="balanced"),
            scale=True),
        "LogReg(L1)": make_pipeline(
            LogisticRegression(max_iter=5000, alpha=0.5, l1_ratio=1.0,
                               solver="newton-cd", class_weight=None),
            scale=True),

        # ---- 2. 概率模型 ----
        "GaussianNB": make_pipeline(GaussianNB(), scale=True),

        # ---- 3. 距离模型 ----
        "KNN(k=25)": make_pipeline(
            KNeighborsClassifier(n_neighbors=25, weights="distance", n_jobs=-1),
            scale=True),

        # ---- 4. 支持向量机 ----
        "SVM(RBF)": make_pipeline(
            SVC(kernel="rbf", C=1.0, gamma="scale", probability=True,
                class_weight="balanced"),
            scale=True),

        # ---- 5. 单棵决策树 ----
        "DecisionTree": make_pipeline(
            DecisionTreeClassifier(max_depth=5, min_samples_leaf=30,
                                   class_weight="balanced", random_state=seed)),

        # ---- 6. Bagging ----
        "RandomForest": make_pipeline(
            RandomForestClassifier(n_estimators=400, min_samples_leaf=5,
                                   class_weight="balanced_subsample",
                                   random_state=seed, n_jobs=-1)),

        # ---- 7. Boosting ----
        "GBDT(sklearn)": make_pipeline(
            GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                       max_depth=3, random_state=seed)),

        # ---- 8. 神经网络 ----
        "MLP(64,32)": make_pipeline(
            MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=600,
                          early_stopping=True, random_state=seed),
            scale=True),
    }

    # 可选依赖：装了才加
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = make_pipeline(XGBClassifier(
            n_estimators=400, learning_rate=0.05, max_depth=4,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
            reg_lambda=1.0, tree_method="hist", eval_metric="logloss",
            random_state=seed, n_jobs=-1, verbosity=0))
    except ImportError:
        print("  （未安装 xgboost，跳过）")

    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = make_pipeline(LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=20,
            reg_lambda=1.0, class_weight="balanced",
            random_state=seed, n_jobs=-1, verbose=-1))
    except ImportError:
        print("  （未安装 lightgbm，跳过）")

    return models


def train_one(model, X_train, y_train, X_test):
    """训练一个模型并返回预测概率。

    参数：
        model:    build_models() 里的 Pipeline
        X_train:  训练特征
        y_train:  训练标签
        X_test:   要预测的特征

    返回：
        (训练好的模型, 正类概率数组)
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_train, y_train)
    return model, model.predict_proba(X_test)[:, 1]
