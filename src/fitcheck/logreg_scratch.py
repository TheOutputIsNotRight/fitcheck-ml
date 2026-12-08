"""Logistic regression written from scratch in NumPy (decision D15).

It minimises exactly the same objective as scikit-learn's
LogisticRegression(penalty="l2", C=C), so the two can be compared:

    loss(w, b) = sum_i  log(1 + exp(-y_i * (w . x_i + b)))   (y_i in {-1, +1})
               + 1 / (2C) * ||w||^2                         (bias b not penalised)

Step by step:
1. Score:        z = X w + b
2. Probability:  p = sigmoid(z) = 1 / (1 + e^(-z))     -> P(Good Fit | x)
3. Gradient of the loss (with labels t in {0, 1}):
       dL/dw = X^T (p - t) + w / C
       dL/db = sum(p - t)
4. Update:       w <- w - lr * dL/dw / n ,  b <- b - lr * dL/db / n
   (dividing by n keeps the step size independent of the dataset size)
5. Repeat until the gradient is tiny.

Because the loss is convex there is a single minimum, so gradient descent
reaches the same coefficients as scikit-learn's solver (lbfgs).
"""
from __future__ import annotations

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    # Numerically stable: never computes exp of a large positive number.
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class ScratchLogisticRegression:
    def __init__(self, C: float = 1.0, lr: float = 0.5, max_iter: int = 20_000, tol: float = 1e-7):
        self.C, self.lr, self.max_iter, self.tol = C, lr, max_iter, tol
        self.loss_history: list[float] = []

    def _loss(self, X, t, w, b) -> float:
        z = X @ w + b
        # log(1 + e^z) - t*z, written stably with logaddexp
        data_loss = np.sum(np.logaddexp(0, z) - t * z)
        return float(data_loss + (w @ w) / (2 * self.C))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ScratchLogisticRegression":
        X = np.asarray(X, dtype=float)
        t = np.asarray(y, dtype=float)
        n, d = X.shape
        w, b = np.zeros(d), 0.0
        for it in range(self.max_iter):
            p = sigmoid(X @ w + b)
            grad_w = X.T @ (p - t) + w / self.C
            grad_b = np.sum(p - t)
            w -= self.lr * grad_w / n
            b -= self.lr * grad_b / n
            if it % 100 == 0:
                self.loss_history.append(self._loss(X, t, w, b))
            if np.sqrt(grad_w @ grad_w + grad_b ** 2) / n < self.tol:
                break
        self.coef_, self.intercept_, self.n_iter_ = w, b, it + 1
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = sigmoid(self.decision_function(X))
        return np.column_stack([1 - p, p])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
