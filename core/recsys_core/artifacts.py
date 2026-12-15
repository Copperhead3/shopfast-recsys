"""Entrenamiento, evaluación y versionado de artefactos del modelo.

Estructura en disco:
  MODELS_DIR/current.json                -> {"version": "..."}
  MODELS_DIR/versions/<version>/model.npz
  MODELS_DIR/versions/<version>/meta.json
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from recsys_core.metrics import precision_at_k, rmse
from recsys_core.ranking import top_k_indices
from recsys_core.svd import FunkSVD

RELEVANT_THRESHOLD = 4.0  # añadir al carrito (4) o comprar (5) se considera relevante


def aggregate_interactions(interactions: pd.DataFrame) -> pd.DataFrame:
    """Una fila por par (usuario, producto) con el rating máximo observado."""
    return (interactions[["user_id", "product_id", "rating"]]
            .groupby(["user_id", "product_id"], as_index=False)["rating"].max())


def build_artifacts(interactions: pd.DataFrame, out_dir, n_factors: int = 50,
                    n_epochs: int = 20, lr: float = 0.005, reg: float = 0.02,
                    seed: int = 42, test_size: float = 0.2, eval_users: int = 2000,
                    k: int = 10) -> dict:
    out_dir = Path(out_dir)
    data = aggregate_interactions(interactions)

    rng = np.random.default_rng(seed)
    mask = rng.random(len(data)) < test_size
    train, test = data[~mask], data[mask]

    user_ids = np.sort(data["user_id"].unique())
    item_ids = np.sort(data["product_id"].unique())
    u_map = {int(u): i for i, u in enumerate(user_ids)}
    i_map = {int(p): i for i, p in enumerate(item_ids)}

    model = FunkSVD(n_factors=n_factors, n_epochs=n_epochs, lr=lr, reg=reg, seed=seed)
    model.fit(train["user_id"].map(u_map).to_numpy(),
              train["product_id"].map(i_map).to_numpy(),
              train["rating"].to_numpy(),
              n_users=len(user_ids), n_items=len(item_ids))

    preds = model.predict_pairs(test["user_id"].map(u_map).to_numpy(),
                                test["product_id"].map(i_map).to_numpy())
    rmse_value = rmse(test["rating"].to_numpy(), preds)

    seen = train.groupby("user_id")["product_id"].apply(set).to_dict()
    relevant = (test[test["rating"] >= RELEVANT_THRESHOLD]
                .groupby("user_id")["product_id"].apply(set).to_dict())
    candidates = list(relevant.keys())
    rng.shuffle(candidates)
    candidates = candidates[:eval_users]

    recommended = {}
    for uid in candidates:
        scores = model.predict_user_scores(u_map[int(uid)])
        for pid in seen.get(uid, ()):
            scores[i_map[int(pid)]] = -np.inf
        recommended[int(uid)] = [int(item_ids[i]) for i in top_k_indices(scores, k)]
    p_at_k = precision_at_k(recommended, {int(u): set(map(int, s)) for u, s in relevant.items()}, k)

    version = time.strftime("%Y%m%d-%H%M%S")
    version_dir = out_dir / "versions" / version
    version_dir.mkdir(parents=True, exist_ok=True)
    np.savez(version_dir / "model.npz", **model.to_arrays(),
             user_ids=user_ids, item_ids=item_ids)

    meta = {
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "hyperparameters": {"n_factors": n_factors, "n_epochs": n_epochs, "learning_rate": lr,
                            "reg": reg, "seed": seed, "test_size": test_size,
                            "k": k, "relevance_threshold": RELEVANT_THRESHOLD},
        "data": {"n_interactions_raw": int(len(interactions)), "n_pairs": int(len(data)),
                 "n_users": int(len(user_ids)), "n_items": int(len(item_ids)),
                 "n_train": int(len(train)), "n_test": int(len(test))},
        "metrics": {"rmse": round(rmse_value, 4), "precision_at_k": round(p_at_k, 4),
                    "k": k, "eval_users": len(recommended)},
        "train_rmse_per_epoch": [round(x, 4) for x in model.train_rmse_per_epoch],
    }
    (version_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                           encoding="utf-8")
    (out_dir / "current.json").write_text(json.dumps({"version": version}), encoding="utf-8")
    return meta


def load_current(models_dir) -> tuple[dict, dict]:
    models_dir = Path(models_dir)
    current = json.loads((models_dir / "current.json").read_text(encoding="utf-8"))
    version_dir = models_dir / "versions" / current["version"]
    with np.load(version_dir / "model.npz") as npz:
        arrays = {name: npz[name] for name in npz.files}
    meta = json.loads((version_dir / "meta.json").read_text(encoding="utf-8"))
    return arrays, meta
