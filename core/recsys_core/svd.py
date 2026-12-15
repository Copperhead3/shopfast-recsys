"""Factorización matricial tipo Funk SVD entrenada con SGD y regularización L2.

Modelo: r_hat(u, i) = mu + b_u + b_i + p_u · q_i
Es el mismo modelo que el SVD de Surprise (Hug, 2020), implementado en NumPy
para que el entrenamiento sea reproducible dentro de un contenedor sin
compilación adicional.
"""
from __future__ import annotations

import numpy as np


class FunkSVD:
    def __init__(self, n_factors: int = 50, n_epochs: int = 20, lr: float = 0.005,
                 reg: float = 0.02, seed: int = 42) -> None:
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr = lr
        self.reg = reg
        self.seed = seed
        self.mu = 0.0
        self.P: np.ndarray | None = None
        self.Q: np.ndarray | None = None
        self.bu: np.ndarray | None = None
        self.bi: np.ndarray | None = None
        self.train_rmse_per_epoch: list[float] = []

    def fit(self, user_idx, item_idx, ratings, n_users: int, n_items: int) -> "FunkSVD":
        user_idx = np.asarray(user_idx, dtype=np.int64)
        item_idx = np.asarray(item_idx, dtype=np.int64)
        ratings = np.asarray(ratings, dtype=np.float64)
        if not (len(user_idx) == len(item_idx) == len(ratings)) or len(ratings) == 0:
            raise ValueError("user_idx, item_idx y ratings deben tener el mismo largo y no estar vacíos")

        rng = np.random.default_rng(self.seed)
        self.mu = float(ratings.mean())
        self.bu = np.zeros(n_users)
        self.bi = np.zeros(n_items)
        self.P = rng.normal(0.0, 0.1, (n_users, self.n_factors))
        self.Q = rng.normal(0.0, 0.1, (n_items, self.n_factors))

        us, its, rs = user_idx.tolist(), item_idx.tolist(), ratings.tolist()
        P, Q, bu, bi, mu = self.P, self.Q, self.bu, self.bi, self.mu
        lr, reg = self.lr, self.reg

        for _ in range(self.n_epochs):
            squared_error = 0.0
            for k in rng.permutation(len(us)).tolist():
                u, i, r = us[k], its[k], rs[k]
                pu = P[u].copy()
                qi = Q[i].copy()
                err = r - (mu + bu[u] + bi[i] + pu @ qi)
                squared_error += err * err
                bu[u] += lr * (err - reg * bu[u])
                bi[i] += lr * (err - reg * bi[i])
                P[u] += lr * (err * qi - reg * pu)
                Q[i] += lr * (err * pu - reg * qi)
            self.train_rmse_per_epoch.append(float(np.sqrt(squared_error / len(us))))
        return self

    def predict_pairs(self, user_idx, item_idx) -> np.ndarray:
        user_idx = np.asarray(user_idx, dtype=np.int64)
        item_idx = np.asarray(item_idx, dtype=np.int64)
        dots = np.sum(self.P[user_idx] * self.Q[item_idx], axis=1)
        return np.clip(self.mu + self.bu[user_idx] + self.bi[item_idx] + dots, 1.0, 5.0)

    def predict_user_scores(self, u: int) -> np.ndarray:
        """Puntaje sin recortar para todos los ítems; se usa para ranking."""
        return self.mu + self.bu[u] + self.bi + self.Q @ self.P[u]

    def to_arrays(self) -> dict[str, np.ndarray]:
        return {"P": self.P, "Q": self.Q, "bu": self.bu, "bi": self.bi,
                "mu": np.array(self.mu)}

    @classmethod
    def from_arrays(cls, arrays: dict[str, np.ndarray]) -> "FunkSVD":
        model = cls()
        model.P = arrays["P"]
        model.Q = arrays["Q"]
        model.bu = arrays["bu"]
        model.bi = arrays["bi"]
        model.mu = float(arrays["mu"])
        return model
