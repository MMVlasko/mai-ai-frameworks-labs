from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin


class _Node:
    """Узел дерева. Лист - узел с left = right = None."""

    __slots__ = ("feature", "threshold", "left", "right", "value",
                 "n_samples", "impurity", "weight", "leaf_id")

    def __init__(self):
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None
        self.value = None
        self.n_samples = 0
        self.impurity = 0.0
        self.weight = 0.0
        self.leaf_id = -1


class BaseDecisionTree(BaseEstimator):
    """Общая механика CART для классификации и регрессии."""

    _task = "classification"

    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features=None,
        criterion: str | None = None,
        min_impurity_decrease: float = 0.0,
        random_state: int | None = None,
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.criterion = criterion
        self.min_impurity_decrease = min_impurity_decrease
        self.random_state = random_state

    def _resolve_criterion(self) -> str:
        if self.criterion is not None:
            return self.criterion
        return "gini" if self._task == "classification" else "squared_error"

    def _resolve_max_features(self, n_features: int) -> int:
        mf = self.max_features
        if mf is None:
            return n_features
        if mf == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if mf == "log2":
            return max(1, int(np.log2(n_features)))
        if isinstance(mf, float):
            return max(1, int(mf * n_features))
        return int(mf)

    def _impurity(self, y, w) -> float:
        w_sum = w.sum()
        if w_sum <= 0:
            return 0.0
        if self._task == "classification":
            p = np.bincount(y, weights=w, minlength=self.n_classes_) / w_sum
            if self._criterion_ == "entropy":
                p = p[p > 0]
                return float(-(p * np.log2(p)).sum())
            return float(1.0 - (p ** 2).sum())
        mean = np.average(y, weights=w)
        return float(np.average((y - mean) ** 2, weights=w))

    def _leaf_value(self, y, w):
        if self._task == "classification":
            counts = np.bincount(y, weights=w, minlength=self.n_classes_)
            return counts / counts.sum()
        return float(np.average(y, weights=w))

    def _best_split(self, X, y, w, idx, rng):
        n = len(idx)
        y_sub = y[idx]
        w_sub = w[idx]
        total_w = w_sub.sum()
        parent_imp = self._impurity(y_sub, w_sub)
        n_features = X.shape[1]
        m = self._resolve_max_features(n_features)

        if m < n_features:
            features = rng.choice(n_features, size=m, replace=False)
        else:
            features = range(n_features)

        best_score = np.inf
        best = (None, None)
        min_leaf = self.min_samples_leaf

        for j in features:
            xj = X[idx, j]
            order = np.argsort(xj, kind="mergesort")
            xs = xj[order]
            ys = y_sub[order]
            ws = w_sub[order]

            distinct = xs[:-1] < xs[1:]
            if not distinct.any():
                continue

            left_w = np.cumsum(ws)[:-1]
            right_w = total_w - left_w
            left_n = np.arange(1, n)
            right_n = n - left_n

            valid = distinct & (left_n >= min_leaf) & (right_n >= min_leaf)
            if not valid.any():
                continue

            if self._task == "classification":
                onehot = np.zeros((n, self.n_classes_))
                onehot[np.arange(n), ys] = ws
                left_cnt = np.cumsum(onehot, axis=0)[:-1]
                right_cnt = onehot.sum(axis=0) - left_cnt
                if self._criterion_ == "entropy":
                    with np.errstate(divide="ignore", invalid="ignore"):
                        p_l = left_cnt / left_w[:, None]
                        p_r = right_cnt / right_w[:, None]
                        imp_l = -np.nansum(np.where(p_l > 0, p_l * np.log2(np.where(p_l > 0, p_l, 1)), 0), axis=1)
                        imp_r = -np.nansum(np.where(p_r > 0, p_r * np.log2(np.where(p_r > 0, p_r, 1)), 0), axis=1)
                else:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        imp_l = 1.0 - (left_cnt ** 2).sum(axis=1) / (left_w ** 2)
                        imp_r = 1.0 - (right_cnt ** 2).sum(axis=1) / (right_w ** 2)
            else:
                cw = np.cumsum(ws)[:-1]
                cwy = np.cumsum(ws * ys)[:-1]
                cwy2 = np.cumsum(ws * ys ** 2)[:-1]
                tw = total_w
                twy = (ws * ys).sum()
                twy2 = (ws * ys ** 2).sum()
                with np.errstate(divide="ignore", invalid="ignore"):
                    imp_l = cwy2 / cw - (cwy / cw) ** 2
                    rw = tw - cw
                    ry = twy - cwy
                    ry2 = twy2 - cwy2
                    imp_r = ry2 / rw - (ry / rw) ** 2

            imp_l = np.nan_to_num(imp_l, nan=0.0)
            imp_r = np.nan_to_num(imp_r, nan=0.0)
            score = (left_w * imp_l + right_w * imp_r) / total_w
            score = np.where(valid, score, np.inf)

            k = int(np.argmin(score))
            if score[k] < best_score:
                best_score = float(score[k])
                threshold = (xs[k] + xs[k + 1]) / 2.0
                best = (int(j), float(threshold))

        gain = parent_imp - best_score if np.isfinite(best_score) else 0.0
        return best[0], best[1], best_score, gain

    def _build(self, X, y, w, idx, depth, rng):
        node = _Node()
        node.n_samples = len(idx)
        node.weight = float(w[idx].sum())
        node.impurity = self._impurity(y[idx], w[idx])
        node.value = self._leaf_value(y[idx], w[idx])

        if self.max_depth is not None and depth >= self.max_depth:
            return node
        if len(idx) < max(2, self.min_samples_split):
            return node
        if node.impurity <= 1e-12:
            return node

        feature, threshold, score, gain = self._best_split(X, y, w, idx, rng)
        if feature is None or gain <= 0 or gain < self.min_impurity_decrease:
            return node

        mask = X[idx, feature] <= threshold
        if mask.all() or (~mask).all():
            return node

        node.feature = feature
        node.threshold = threshold
        node.left = self._build(X, y, w, idx[mask], depth + 1, rng)
        node.right = self._build(X, y, w, idx[~mask], depth + 1, rng)
        return node

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError("X должен быть двумерным")
        n, d = X.shape
        if len(y) != n:
            raise ValueError("Размеры X и y не совпадают")

        self._criterion_ = self._resolve_criterion()
        self.n_features_in_ = d

        if self._task == "classification":
            self.classes_, y_work = np.unique(y, return_inverse=True)
            self.n_classes_ = len(self.classes_)
            y_work = y_work.astype(np.int64)
        else:
            y_work = y.astype(float)

        if sample_weight is None:
            w = np.ones(n)
        else:
            w = np.asarray(sample_weight, dtype=float).copy()

        if self._task == "classification" and getattr(self, "class_weight", None) == "balanced":
            counts = np.bincount(y_work.astype(int), minlength=self.n_classes_).astype(float)
            counts[counts == 0] = 1.0
            w *= (n / (self.n_classes_ * counts))[y_work.astype(int)]

        self._y_work_ = y_work
        self._X_ = X
        rng = np.random.default_rng(self.random_state)
        self.tree_ = self._build(X, y_work, w, np.arange(n), 0, rng)
        self._assign_leaf_ids()
        self._compute_importances(d)

        if self._task == "classification":
            self.n_classes_ = len(self.classes_)
        return self

    def _assign_leaf_ids(self) -> None:
        """Нумерует листья слева направо (нужно для градиентного бустинга)."""
        self.n_leaves_ = 0
        stack = [self.tree_]
        while stack:
            node = stack.pop()
            if node.left is None:
                node.leaf_id = self.n_leaves_
                self.n_leaves_ += 1
            else:
                stack.append(node.right)
                stack.append(node.left)

    def apply(self, X) -> np.ndarray:
        """Индекс листа, в который попадает каждый объект (аналог sklearn.apply)."""
        X = np.asarray(X, dtype=float)
        out = np.empty(len(X), dtype=int)
        stack = [(self.tree_, np.arange(len(X)))]
        while stack:
            node, idx = stack.pop()
            if len(idx) == 0:
                continue
            if node.left is None:
                out[idx] = node.leaf_id
                continue
            go_left = X[idx, node.feature] <= node.threshold
            stack.append((node.left, idx[go_left]))
            stack.append((node.right, idx[~go_left]))
        return out

    def _compute_importances(self, n_features: int) -> None:
        imp = np.zeros(n_features)
        stack = [self.tree_]
        while stack:
            node = stack.pop()
            if node.left is None:
                continue
            wl, wr = node.left.weight, node.right.weight
            dec = node.weight * node.impurity - wl * node.left.impurity - wr * node.right.impurity
            imp[node.feature] += dec
            stack.append(node.left)
            stack.append(node.right)
        total = imp.sum()
        self.feature_importances_ = imp / total if total > 0 else imp

    def _apply(self, X, width: int = 1) -> np.ndarray:
        """Матрица значений листьев размера (n_objects, width)
        """
        X = np.asarray(X, dtype=float)
        out = np.empty((len(X), width), dtype=float)
        stack = [(self.tree_, np.arange(len(X)))]
        while stack:
            node, idx = stack.pop()
            if len(idx) == 0:
                continue
            if node.left is None:
                value = np.asarray(node.value, dtype=float).reshape(-1)
                out[idx] = value if width > 1 else value[0]
                continue
            go_left = X[idx, node.feature] <= node.threshold
            stack.append((node.left, idx[go_left]))
            stack.append((node.right, idx[~go_left]))
        return out

    def get_depth(self) -> int:
        """Глубина в терминах sklearn: корень без детей - 0, лист - 0, шаг по ребру - +1."""
        def rec(node):
            if node is None or node.left is None:
                return 0
            return 1 + max(rec(node.left), rec(node.right))
        return rec(self.tree_)

    def get_n_leaves(self) -> int:
        def rec(node):
            if node is None:
                return 0
            if node.left is None:
                return 1
            return rec(node.left) + rec(node.right)
        return rec(self.tree_)


class DecisionTreeClassifier(BaseDecisionTree, ClassifierMixin):
    """CART-классификатор (критерии gini / entropy)."""

    _task = "classification"

    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features=None,
        criterion: str | None = None,
        min_impurity_decrease: float = 0.0,
        random_state: int | None = None,
        class_weight=None,
    ):
        super().__init__(max_depth, min_samples_split, min_samples_leaf,
                         max_features, criterion, min_impurity_decrease, random_state)
        self.class_weight = class_weight

    def _leaf_value(self, y, w):
        counts = np.bincount(y.astype(int), weights=w, minlength=self.n_classes_)
        return counts / counts.sum()

    def predict_proba(self, X):
        return self._apply(X, self.n_classes_)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class DecisionTreeRegressor(BaseDecisionTree, RegressorMixin):
    """CART-регрессор (критерий squared_error)."""

    _task = "regression"

    def predict(self, X):
        return self._apply(X, 1)[:, 0]
