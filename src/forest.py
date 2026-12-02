from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from .tree import DecisionTreeClassifier, DecisionTreeRegressor


class _BaseForest(BaseEstimator):
    _task = "classification"

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features=None,
        bootstrap: bool = True,
        oob_score: bool = False,
        criterion: str | None = None,
        random_state: int | None = None,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.criterion = criterion
        self.random_state = random_state

    def _make_tree(self, seed: int):
        if self._task == "classification":
            return DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self._mf(),
                criterion=self.criterion,
                random_state=seed,
                class_weight=getattr(self, "class_weight", None),
            )
        return DecisionTreeRegressor(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self._mf(),
            criterion=self.criterion,
            random_state=seed,
        )

    def _mf(self):
        if self.max_features is not None:
            return self.max_features
        return "sqrt" if self._task == "classification" else 1.0

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n = len(X)
        rng = np.random.default_rng(self.random_state)

        if self._task == "classification":
            self.classes_ = np.unique(y)

        self.estimators_ = []
        self.estimators_samples_ = []
        oob_sum = np.zeros((n, len(self.classes_))) if self._task == "classification" else np.zeros(n)
        oob_cnt = np.zeros(n)

        for _ in range(self.n_estimators):
            if self.bootstrap:
                idx = rng.integers(0, n, size=n)
            else:
                idx = np.arange(n)
            tree = self._make_tree(int(rng.integers(0, 2**31 - 1)))
            tree.fit(X[idx], y[idx])
            self.estimators_.append(tree)
            self.estimators_samples_.append(idx)

            if self.oob_score:
                mask = np.ones(n, dtype=bool)
                mask[np.unique(idx)] = False
                if mask.any():
                    preds = self._tree_predict(tree, X[mask])
                    oob_sum[mask] += preds
                    oob_cnt[mask] += 1

        if self.oob_score:
            covered = oob_cnt > 0
            if self._task == "classification":
                proba = oob_sum[covered] / oob_cnt[covered][:, None]
                pred = self.classes_[np.argmax(proba, axis=1)]
                self.oob_decision_function_ = proba
                self.oob_score_ = float((pred == y[covered]).mean())
            else:
                pred = oob_sum[covered] / oob_cnt[covered]
                self.oob_prediction_ = pred
                self.oob_score_ = float(
                    1 - ((pred - y[covered]) ** 2).sum() / ((y[covered] - y[covered].mean()) ** 2).sum()
                )
        return self

    def _tree_predict(self, tree, X):
        raise NotImplementedError

    def feature_importances_(self):
        imps = np.mean([t.feature_importances_ for t in self.estimators_], axis=0)
        s = imps.sum()
        return imps / s if s > 0 else imps


class RandomForestClassifier(_BaseForest, ClassifierMixin):
    """Случайный лес для классификации."""

    _task = "classification"

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features=None,
        bootstrap: bool = True,
        oob_score: bool = False,
        criterion: str | None = None,
        random_state: int | None = None,
        class_weight=None,
    ):
        super().__init__(n_estimators, max_depth, min_samples_split, min_samples_leaf,
                         max_features, bootstrap, oob_score, criterion, random_state)
        self.class_weight = class_weight

    def _tree_predict(self, tree, X):
        """Матрица вероятностей дерева, выровненная по классам леса."""
        p = tree.predict_proba(X)
        if len(tree.classes_) == len(self.classes_):
            return p
        full = np.zeros((len(X), len(self.classes_)))
        pos = {c: i for i, c in enumerate(self.classes_)}
        for j, c in enumerate(tree.classes_):
            full[:, pos[c]] = p[:, j]
        return full

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        acc = np.zeros((len(X), len(self.classes_)))
        for t in self.estimators_:
            acc += self._tree_predict(t, X)
        return acc / len(self.estimators_)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class RandomForestRegressor(_BaseForest, RegressorMixin):
    """Случайный лес для регрессии (среднее предсказаний деревьев)."""

    _task = "regression"

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features=None,
        bootstrap: bool = True,
        oob_score: bool = False,
        criterion: str | None = None,
        random_state: int | None = None,
    ):
        super().__init__(n_estimators, max_depth, min_samples_split, min_samples_leaf,
                         max_features, bootstrap, oob_score, criterion, random_state)

    def _tree_predict(self, tree, X):
        return tree.predict(X)

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.mean([t.predict(X) for t in self.estimators_], axis=0)
