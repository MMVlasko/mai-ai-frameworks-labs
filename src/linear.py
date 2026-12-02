from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin


class LinearRegressor(BaseEstimator, RegressorMixin):
    """Гребневая регрессия в закрытой форме."""

    def __init__(self, alpha: float = 0.0, fit_intercept: bool = True):
        self.alpha = alpha
        self.fit_intercept = fit_intercept

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        d = X.shape[1]

        if self.fit_intercept:
            self.x_mean_ = X.mean(axis=0)
            self.y_mean_ = y.mean()
            Xc, yc = X - self.x_mean_, y - self.y_mean_
        else:
            self.x_mean_, self.y_mean_ = np.zeros(d), 0.0
            Xc, yc = X, y

        A = Xc.T @ Xc + self.alpha * np.eye(d)
        b = Xc.T @ yc
        if self.alpha > 0:
            self.coef_ = np.linalg.solve(A, b)
        else:
            self.coef_ = np.linalg.lstsq(A, b, rcond=None)[0]

        self.intercept_ = float(self.y_mean_ - self.x_mean_ @ self.coef_)
        self.n_features_in_ = d
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_


class LogisticRegressor(BaseEstimator, ClassifierMixin):
    """Многоклассовая логистическая регрессия (softmax) с L2-штрафом."""

    def __init__(
        self,
        alpha: float = 1.0,
        max_iter: int = 3000,
        tol: float = 1e-8,
        class_weight=None,
        standardize: bool = False,
        random_state: int = 42,
    ):
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.class_weight = class_weight
        self.standardize = standardize
        self.random_state = random_state

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        z = z - z.max(axis=1, keepdims=True)  # сдвиг для численной устойчивости
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def _sample_weights(self, y_idx: np.ndarray) -> np.ndarray:
        if self.class_weight == "balanced":
            counts = np.bincount(y_idx, minlength=self.n_classes_).astype(float)
            counts[counts == 0] = 1.0
            return (len(y_idx) / (self.n_classes_ * counts))[y_idx]
        if isinstance(self.class_weight, dict):
            return np.array([self.class_weight.get(c, 1.0) for c in self.classes_])[y_idx]
        return np.ones(len(y_idx))

    def _loss_grad(self, W, b, X, Y, sw, sw_sum):
        P = self._softmax(X @ W + b)
        loss = -np.sum(sw[:, None] * Y * np.log(P + 1e-12)) / sw_sum
        loss += self.alpha / (2 * sw_sum) * np.sum(W * W)
        G = (P - Y) * sw[:, None] / sw_sum
        return loss, X.T @ G + self.alpha / sw_sum * W, G.sum(axis=0)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n, d = X.shape

        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.n_classes_ = K = len(self.classes_)

        if self.standardize:
            self.x_mean_, self.x_std_ = X.mean(axis=0), X.std(axis=0)
            self.x_std_[self.x_std_ == 0] = 1.0
            X = (X - self.x_mean_) / self.x_std_
        else:
            self.x_mean_, self.x_std_ = np.zeros(d), np.ones(d)

        sw = self._sample_weights(y_idx)
        sw_sum = sw.sum()
        Y = np.zeros((n, K))
        Y[np.arange(n), y_idx] = 1.0

        W = np.zeros((d, K))
        b = np.zeros(K)
        lr = 1.0
        loss, gW, gb = self._loss_grad(W, b, X, Y, sw, sw_sum)

        self.n_iter_ = 0
        for it in range(self.max_iter):
            W_new, b_new = W - lr * gW, b - lr * gb
            new_loss, ngW, ngb = self._loss_grad(W_new, b_new, X, Y, sw, sw_sum)
            if new_loss > loss:
                lr *= 0.5
                if lr < 1e-12:
                    break
                continue
            improvement = loss - new_loss
            W, b, loss, gW, gb = W_new, b_new, new_loss, ngW, ngb
            lr *= 1.1
            self.n_iter_ = it + 1
            if improvement < self.tol:
                break

        self.coef_, self.intercept_, self.loss_ = W, b, float(loss)
        self.n_features_in_ = d
        return self

    def decision_function(self, X):
        X = (np.asarray(X, dtype=float) - self.x_mean_) / self.x_std_
        return X @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        return self._softmax(self.decision_function(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
