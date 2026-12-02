from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from .tree import DecisionTreeClassifier, DecisionTreeRegressor


class GradientBoostingRegressor(BaseEstimator, RegressorMixin):
    """Градиентный бустинг над деревьями для регрессии."""

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_leaf: int = 1,
        subsample: float = 1.0,
        random_state: int | None = 42,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n = len(X)
        rng = np.random.default_rng(self.random_state)

        self.init_ = float(y.mean())
        F = np.full(n, self.init_)
        self.estimators_ = []

        m = int(max(1, round(self.subsample * n)))
        for _ in range(self.n_estimators):
            residual = y - F
            if self.subsample < 1.0:
                idx = rng.choice(n, size=m, replace=False)
            else:
                idx = np.arange(n)
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                random_state=int(rng.integers(0, 2**31 - 1)),
            )
            tree.fit(X[idx], residual[idx])
            F += self.learning_rate * tree.predict(X)
            self.estimators_.append(tree)

        self.train_score_ = 1 - ((y - F) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        return self

    def staged_predict(self, X):
        """Предсказания после каждого шага бустинга (для диагностики переобучения)."""
        X = np.asarray(X, dtype=float)
        F = np.full(len(X), self.init_)
        for t in self.estimators_:
            F = F + self.learning_rate * t.predict(X)
            yield F

    def predict(self, X):
        return list(self.staged_predict(X))[-1]


class GradientBoostingClassifier(BaseEstimator, ClassifierMixin):
    """Градиентный бустинг с мультиномиальной логарифмической потерей."""

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_leaf: int = 1,
        subsample: float = 1.0,
        class_weight=None,
        random_state: int | None = 42,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.class_weight = class_weight
        self.random_state = random_state

    @staticmethod
    def _softmax(z):
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n = len(X)

        self.classes_, yi = np.unique(y, return_inverse=True)
        K = len(self.classes_)
        self.n_classes_ = K

        Y = np.zeros((n, K))
        Y[np.arange(n), yi] = 1.0

        sw = np.ones(n)
        if self.class_weight == "balanced":
            counts = np.bincount(yi, minlength=K).astype(float)
            counts[counts == 0] = 1.0
            sw = (n / (K * counts))[yi]
        elif isinstance(self.class_weight, dict):
            sw = np.array([self.class_weight.get(c, 1.0) for c in self.classes_])[yi]

        prior = np.clip(Y.mean(axis=0), 1e-6, 1.0)
        self.init_ = np.log(prior)
        F = np.tile(self.init_, (n, 1))

        rng = np.random.default_rng(self.random_state)
        self.estimators_ = []
        m = int(max(1, round(self.subsample * n)))

        for _ in range(self.n_estimators):
            P = self._softmax(F)
            residual = Y - P
            hess = np.clip(P * (1.0 - P), 1e-12, None)
            trees = []
            for k in range(K):
                if self.subsample < 1.0:
                    idx = rng.choice(n, size=m, replace=False)
                else:
                    idx = np.arange(n)
                r_k = residual[idx, k]
                h_k = hess[idx, k]
                sw_k = sw[idx]

                t = DecisionTreeRegressor(
                    max_depth=self.max_depth,
                    min_samples_leaf=self.min_samples_leaf,
                    random_state=int(rng.integers(0, 2**31 - 1)),
                )
                t.fit(X[idx], r_k, sample_weight=sw_k * h_k)

                leaf = t.apply(X[idx])
                num = np.bincount(leaf, weights=r_k * sw_k, minlength=t.n_leaves_)
                den = np.bincount(leaf, weights=h_k * sw_k, minlength=t.n_leaves_)
                t.leaf_gamma_ = (K - 1.0) / K * num / np.maximum(den, 1e-12)

                F[:, k] += self.learning_rate * t.leaf_gamma_[t.apply(X)]
                trees.append(t)
            self.estimators_.append(trees)

        self.train_score_ = float(np.mean(np.argmax(F, axis=1) == yi))
        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=float)
        F = np.tile(self.init_, (len(X), 1))
        for trees in self.estimators_:
            for k, t in enumerate(trees):
                F[:, k] += self.learning_rate * t.leaf_gamma_[t.apply(X)]
        return F

    def predict_proba(self, X):
        return self._softmax(self.decision_function(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def staged_predict_proba(self, X):
        """Вероятности после каждого шага - для анализа переобучения."""
        X = np.asarray(X, dtype=float)
        F = np.tile(self.init_, (len(X), 1))
        for trees in self.estimators_:
            for k, t in enumerate(trees):
                F[:, k] += self.learning_rate * t.leaf_gamma_[t.apply(X)]
            yield self._softmax(F)
