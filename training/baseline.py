"""Línea base: Precision@K del fallback de productos más vendidos.

Usa exactamente la misma partición de prueba y la misma muestra de usuarios
que training/train.py, para que la comparación con el modelo SVD sea válida.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from recsys_core.artifacts import RELEVANT_THRESHOLD, aggregate_interactions, load_current
from recsys_core.metrics import precision_at_k


def main() -> None:
    data_dir = Path(os.getenv("DATA_DIR", "/data"))
    models_dir = Path(os.getenv("MODELS_DIR", "/models"))
    seed = int(os.getenv("SEED", "42"))
    test_size = float(os.getenv("TEST_SIZE", "0.2"))
    eval_users = int(os.getenv("EVAL_USERS", "2000"))
    k = 10

    interactions = pd.read_csv(data_dir / "interactions.csv")
    data = aggregate_interactions(interactions)

    # Misma secuencia de números aleatorios que build_artifacts
    rng = np.random.default_rng(seed)
    mask = rng.random(len(data)) < test_size
    train, test = data[~mask], data[mask]

    relevant = (test[test["rating"] >= RELEVANT_THRESHOLD]
                .groupby("user_id")["product_id"].apply(set).to_dict())
    candidates = list(relevant.keys())
    rng.shuffle(candidates)
    candidates = candidates[:eval_users]

    # Ranking de productos más vendidos calculado solo con datos de entrenamiento
    purchases = train[train["rating"] == 5].groupby("product_id").size()
    activity = train.groupby("product_id").size()
    ranking_df = pd.DataFrame({"purchases": purchases, "activity": activity}).fillna(0)
    ranking = [int(p) for p in ranking_df.sort_values(["purchases", "activity"],
                                                      ascending=False).index]

    seen = train.groupby("user_id")["product_id"].apply(set).to_dict()
    recommended = {}
    for uid in candidates:
        excluded = {int(p) for p in seen.get(uid, set())}
        recommended[int(uid)] = [p for p in ranking if p not in excluded][:k]

    baseline_p = precision_at_k(
        recommended,
        {int(u): {int(p) for p in items} for u, items in relevant.items()},
        k,
    )

    model_metrics = {}
    try:
        _, meta = load_current(models_dir)
        model_metrics = meta.get("metrics", {})
    except (FileNotFoundError, KeyError):
        pass

    print(json.dumps({
        "event": "baseline_fallback",
        "eval_users": len(candidates),
        "precision_at_k_fallback": round(baseline_p, 4),
        "precision_at_k_modelo": model_metrics.get("precision_at_k"),
        "k": k,
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
