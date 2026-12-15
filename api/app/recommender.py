"""Servicio de recomendación: carga el modelo vigente, el catálogo y el fallback."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from recsys_core.artifacts import load_current
from recsys_core.ranking import top_k_indices
from recsys_core.svd import FunkSVD

log = logging.getLogger("recommender")


class RecommenderService:
    def __init__(self, data_dir: str, models_dir: str) -> None:
        data_path = Path(data_dir)

        products = pd.read_csv(data_path / "products.csv")
        self.catalog: dict[int, dict] = {
            int(row.product_id): {
                "product_id": int(row.product_id),
                "name": str(row.name),
                "category": str(row.category),
                "price": round(float(row.price), 2),
                "image_url": str(row.image_url),
            }
            for row in products.itertuples(index=False)
        }

        interactions = pd.read_csv(data_path / "interactions.csv",
                                   usecols=["user_id", "product_id", "interaction_type"])
        self.seen: dict[int, set[int]] = {
            int(user): set(int(p) for p in items)
            for user, items in interactions.groupby("user_id")["product_id"]
        }

        purchases = interactions.loc[interactions["interaction_type"] == "purchase", "product_id"]
        ranking = [int(p) for p in purchases.value_counts().index]
        if len(ranking) < 50:
            ranked = set(ranking)
            ranking += [int(p) for p in interactions["product_id"].value_counts().index
                        if int(p) not in ranked]
        self.top_seller_ids = ranking

        self.model: FunkSVD | None = None
        self.meta: dict = {}
        self.user_to_idx: dict[int, int] = {}
        self.item_to_idx: dict[int, int] = {}
        self.item_ids: np.ndarray | None = None
        self.item_unit: np.ndarray | None = None
        try:
            arrays, meta = load_current(models_dir)
            self.model = FunkSVD.from_arrays(arrays)
            self.item_ids = arrays["item_ids"]
            self.user_to_idx = {int(u): i for i, u in enumerate(arrays["user_ids"])}
            self.item_to_idx = {int(p): i for i, p in enumerate(self.item_ids)}
            self.meta = meta
            norms = np.linalg.norm(self.model.Q, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self.item_unit = self.model.Q / norms
            log.info("modelo cargado", extra={"status": meta["version"]})
        except (FileNotFoundError, KeyError, ValueError) as exc:
            log.warning("modelo no disponible; se usará el fallback: %s", exc)

    @property
    def version(self) -> str | None:
        return self.meta.get("version")

    def has_product(self, product_id: int) -> bool:
        return product_id in self.catalog

    def register_interaction(self, user_id: int, product_id: int) -> None:
        self.seen.setdefault(user_id, set()).add(product_id)

    def recommend(self, user_id: int, k: int) -> tuple[str, list[dict]]:
        excluded = self.seen.get(user_id, set())
        if self.model is None or user_id not in self.user_to_idx:
            return "fallback_top_sellers", self._top_sellers(k, excluded)

        scores = self.model.predict_user_scores(self.user_to_idx[user_id])
        for pid in excluded:
            idx = self.item_to_idx.get(pid)
            if idx is not None:
                scores[idx] = -np.inf
        picks = top_k_indices(scores, k)
        return "modelo_svd", [self._item(int(self.item_ids[i]), float(scores[i])) for i in picks]

    def similar(self, product_id: int, k: int) -> list[dict]:
        idx = self.item_to_idx.get(product_id)
        if self.item_unit is None or idx is None:
            return []
        sims = self.item_unit @ self.item_unit[idx]
        sims[idx] = -np.inf
        return [self._item(int(self.item_ids[i]), float(sims[i])) for i in top_k_indices(sims, k)]

    def top_sellers(self, k: int) -> list[dict]:
        return self._top_sellers(k, set())

    def status(self) -> dict:
        return {"model_loaded": self.model is not None,
                "version": self.version,
                "catalog_size": len(self.catalog)}

    def _top_sellers(self, k: int, excluded: set[int]) -> list[dict]:
        items = []
        for pid in self.top_seller_ids:
            if pid in excluded or pid not in self.catalog:
                continue
            items.append(self._item(pid, None))
            if len(items) == k:
                break
        return items

    def _item(self, product_id: int, score: float | None) -> dict:
        return {**self.catalog[product_id],
                "score": None if score is None else round(score, 4)}
