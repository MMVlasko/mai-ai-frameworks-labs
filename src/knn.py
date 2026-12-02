from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin


class _KNNBase(BaseEstimator):
    """Общая часть классификатора и регрессора: поиск k ближайших соседей."""

    def __init__(self, n_neighbors: int = 5, weights: str = "uniform", p: float = 2):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.p = p

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError("X должен быть двумерным массивом")
        if len(X) != len(y):
            raise ValueError("Число объектов в X и y не совпадает")
        self.n_features_in_ = X.shape[1]
        self._X_fit = X
        self._y_fit = y
        return self

    def _check_fitted(self):
        if not hasattr(self, "_X_fit"):
            raise RuntimeError("Модель не обучена: вызовите fit()")

    def _minkowski(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """Матрица расстояний Минковского между строками A и B
        """
        if self.p == 2:
            a2 = np.einsum("ij,ij->i", A, A)[:, None]
            b2 = np.einsum("ij,ij->i", B, B)[None, :]
            d2 = a2 - 2.0 * (A @ B.T) + b2
            np.maximum(d2, 0.0, out=d2)
            return np.sqrt(d2)
        diff = np.abs(A[:, None, :] - B[None, :, :])
        return np.power(diff.sum(axis=2), 1.0 / self.p)

    def kneighbors(self, X, n_neighbors: int | None = None, chunk: int = 2048):
        """Возвращает (distances, indices) для k ближайших соседей
        """
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        k = self.n_neighbors if n_neighbors is None else n_neighbors
        if k > len(self._X_fit):
            raise ValueError(f"n_neighbors={k} больше числа обучающих объектов")

        all_idx, all_dist = [], []
        step = chunk if self.p == 2 else max(64, chunk // 16)
        for start in range(0, len(X), step):
            block = X[start:start + step]
            D = self._minkowski(block, self._X_fit)
            part = np.argpartition(D, k - 1, axis=1)[:, :k]
            rows = np.arange(len(block))[:, None]
            d_part = D[rows, part]
            order = np.argsort(d_part, axis=1)
            all_idx.append(part[rows, order])
            all_dist.append(d_part[rows, order])
        return np.vstack(all_dist), np.vstack(all_idx)

    def _neighbor_weights(self, dist: np.ndarray) -> np.ndarray:
        """Веса соседей по расстоянию до них"""
        if self.weights == "uniform":
            return np.ones_like(dist)
        if self.weights == "distance":
            with np.errstate(divide="ignore"):
                w = 1.0 / dist
            zero_rows = np.isclose(dist, 0.0)
            hit = zero_rows.any(axis=1)
            if hit.any():
                w[hit] = zero_rows[hit].astype(float)
            return w
        raise ValueError("weights должен быть 'uniform' или 'distance'")


class KNNClassifier(_KNNBase, ClassifierMixin):
    """KNN для классификации."""

    def fit(self, X, y):
        super().fit(X, y)
        self.classes_, yi = np.unique(self._y_fit, return_inverse=True)
        self._yi_fit = yi
        self.class_count_ = np.bincount(yi, minlength=len(self.classes_))
        return self

    def predict_proba(self, X) -> np.ndarray:
        dist, idx = self.kneighbors(X)
        k = dist.shape[1]
        w = self._neighbor_weights(dist)
        votes = np.zeros((len(dist), len(self.classes_)), dtype=float)
        for j in range(k):
            np.add.at(votes, (np.arange(len(dist)), self._yi_fit[idx[:, j]]), w[:, j])
        s = votes.sum(axis=1, keepdims=True)
        uniform = np.full_like(votes, 1.0 / len(self.classes_))
        return np.divide(votes, s, out=uniform, where=s > 0)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


class KNNRegressor(_KNNBase, RegressorMixin):
    """KNN для регрессии (взвешенное среднее соседей)."""

    def predict(self, X):
        dist, idx = self.kneighbors(X)
        w = self._neighbor_weights(dist)
        y_nb = self._y_fit[idx].astype(float)
        w_sum = w.sum(axis=1, keepdims=True)
        w_sum = np.where(w_sum == 0, 1.0, w_sum)
        return (w * y_nb).sum(axis=1) / w_sum[:, 0]
