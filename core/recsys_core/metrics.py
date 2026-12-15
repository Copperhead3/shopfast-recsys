"""Métricas de evaluación: RMSE y Precision@K."""
from __future__ import annotations

import numpy as np


def rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def precision_at_k(recommended: dict, relevant: dict, k: int) -> float:
    """Promedio, sobre usuarios con ítems relevantes, de aciertos en el Top-K dividido por K."""
    users = [u for u in recommended if relevant.get(u)]
    if not users:
        return 0.0
    total = 0.0
    for u in users:
        hits = sum(1 for item in recommended[u][:k] if item in relevant[u])
        total += hits / k
    return total / len(users)
