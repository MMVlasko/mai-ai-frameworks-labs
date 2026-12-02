from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold

CLASSIFICATION_METRICS = ["f1_macro", "balanced_accuracy", "accuracy", "roc_auc_ovr"]
REGRESSION_METRICS = ["r2", "rmse", "mae"]


def _proba_matrix(y_proba: np.ndarray, classes, labels) -> np.ndarray:
    """Разворачивает матрицу вероятностей в полный набор столбцов 'labels'
    """
    labels = list(labels)
    pos = {c: i for i, c in enumerate(labels)}
    full = np.zeros((len(y_proba), len(labels)), dtype=float)
    for j, c in enumerate(classes):
        if c in pos:
            full[:, pos[c]] = y_proba[:, j]
    return full


def classification_metrics(y_true, y_pred, y_proba=None, classes=None, labels=None) -> dict:
    """Считает набор метрик классификации."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = np.unique(y_true) if labels is None else np.asarray(labels)

    out = {"accuracy": accuracy_score(y_true, y_pred), "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
           "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
           "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0), "roc_auc_ovr": np.nan}

    if y_proba is not None and classes is not None:
        present = np.unique(y_true)
        if len(present) >= 2:
            full = _proba_matrix(np.asarray(y_proba), classes, present)
            row_sum = full.sum(axis=1, keepdims=True)
            full = np.divide(full, row_sum, out=np.zeros_like(full), where=row_sum > 0)
            try:
                out["roc_auc_ovr"] = roc_auc_score(
                    y_true, full, multi_class="ovr", average="macro", labels=present
                )
            except ValueError:
                out["roc_auc_ovr"] = np.nan
    return out


def regression_metrics(y_true, y_pred) -> dict:
    """Считает набор метрик регрессии."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "r2": r2_score(y_true, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": mean_absolute_error(y_true, y_pred),
    }


def cross_validate_metrics(
    estimator,
    X,
    y,
    task: str = "classification",
    n_splits: int = 5,
    random_state: int = 42,
    return_folds: bool = False,
):
    """Кросс-валидация вручную с расчётом полного набора метрик.
    Возвращает (mean, std) или (mean, std, folds_df).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)

    if task == "classification":
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        labels = np.unique(y)
    else:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    rows = []
    for tr, te in splitter.split(X, y):
        est = clone(estimator)
        est.fit(X[tr], y[tr])
        pred = est.predict(X[te])
        if task == "classification":
            proba = est.predict_proba(X[te]) if hasattr(est, "predict_proba") else None
            rows.append(
                classification_metrics(
                    y[te], pred, proba, getattr(est, "classes_", None), labels
                )
            )
        else:
            rows.append(regression_metrics(y[te], pred))

    folds = pd.DataFrame(rows)
    mean = folds.mean().to_dict()
    std = folds.std().to_dict()
    if return_folds:
        return mean, std, folds
    return mean, std


def evaluate_holdout(estimator, X_tr, y_tr, X_te, y_te, task="classification"):
    """Обучение на train и оценка на отложенной тестовой выборке."""
    est = clone(estimator)
    est.fit(X_tr, y_tr)
    pred = est.predict(X_te)
    if task == "classification":
        proba = est.predict_proba(X_te) if hasattr(est, "predict_proba") else None
        return classification_metrics(y_te, pred, proba, getattr(est, "classes_", None), np.unique(y_te)), est
    return regression_metrics(y_te, pred), est


def format_metrics_row(mean: dict, std: dict | None = None, digits: int = 4) -> dict:
    """Склеивает mean и std в одну строку вида «0.7123 ± 0.0410»."""
    out = {}
    for k, v in mean.items():
        if k == "f1_weighted":
            continue
        if std is None:
            out[k] = round(float(v), digits)
        else:
            out[k] = f"{v:.{digits}f} ± {std[k]:.{digits}f}"
    return out
