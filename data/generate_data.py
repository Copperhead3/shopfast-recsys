"""Genera datos sintéticos de ShopFast: catálogo e historial de interacciones.

Los usuarios tienen 2 categorías preferidas; el 70 % de sus interacciones cae en ellas.
Esto da al modelo una estructura latente que aprender, sin depender de archivos externos.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

CATEGORIES = {
    "Smartphones": (350, ["Nova", "Orbit", "Pixelon"]),
    "Laptops": (700, ["Vertex", "Nimbus", "Apex"]),
    "Audífonos": (60, ["Sonic", "Echo", "Bolt"]),
    "Cámaras": (500, ["Lumen", "Focus", "Aperture"]),
    "Smart TV": (450, ["Vision", "Aura", "Nexus"]),
    "Accesorios": (25, ["Core", "Flux", "Kite"]),
    "Tablets": (280, ["Nova", "Slate", "Pad"]),
    "Gaming": (150, ["Pulse", "Raid", "Hex"]),
    "Smartwatch": (180, ["Pulse", "Track", "Fit"]),
    "Parlantes": (90, ["Boom", "Echo", "Wave"]),
}


def build_products(rng, n_products: int) -> pd.DataFrame:
    categories = list(CATEGORIES)
    rows = []
    for pid in range(1, n_products + 1):
        category = categories[rng.integers(0, len(categories))]
        base_price, brands = CATEGORIES[category]
        brand = brands[rng.integers(0, len(brands))]
        rows.append({
            "product_id": pid,
            "name": f"{brand} {category} {pid:04d}",
            "category": category,
            "price": round(base_price * rng.uniform(0.5, 1.8), 2),
            "image_url": f"https://placehold.co/300x300?text=ShopFast+{pid}",
        })
    return pd.DataFrame(rows)


def build_interactions(rng, products: pd.DataFrame, n_users: int, n_interactions: int) -> pd.DataFrame:
    cat_names = sorted(products["category"].unique())
    cat_to_ids = {c: products.loc[products["category"] == c, "product_id"].to_numpy() for c in cat_names}

    favorites = rng.integers(0, len(cat_names), size=(n_users, 2))
    user_ids = rng.integers(1, n_users + 1, n_interactions)
    use_fav = rng.random(n_interactions) < 0.7
    fav_pick = favorites[user_ids - 1, rng.integers(0, 2, n_interactions)]
    rand_pick = rng.integers(0, len(cat_names), n_interactions)
    cat_pick = np.where(use_fav, fav_pick, rand_pick)

    product_ids = np.empty(n_interactions, dtype=np.int64)
    for c, name in enumerate(cat_names):
        mask = cat_pick == c
        product_ids[mask] = rng.choice(cat_to_ids[name], size=int(mask.sum()))

    itypes = rng.choice(np.array(["view", "click", "add_to_cart", "purchase"]),
                        size=n_interactions, p=[0.60, 0.25, 0.10, 0.05])
    ratings = pd.Series(itypes).map({"view": 1.0, "click": 3.0,
                                     "add_to_cart": 4.0, "purchase": 5.0}).to_numpy()
    offsets = pd.to_timedelta(rng.integers(0, 365 * 24 * 3600, n_interactions), unit="s")
    timestamps = (pd.Timestamp("2026-01-01") + offsets).strftime("%Y-%m-%dT%H:%M:%S")

    return pd.DataFrame({
        "user_id": user_ids,
        "product_id": product_ids,
        "interaction_type": itypes,
        "rating": ratings,
        "timestamp": timestamps,
    })


def main() -> None:
    n_users = int(os.getenv("N_USERS", "50000"))
    n_products = int(os.getenv("N_PRODUCTS", "5000"))
    n_interactions = int(os.getenv("N_INTERACTIONS", "150000"))
    seed = int(os.getenv("SEED", "42"))
    out = Path(os.getenv("DATA_DIR", "/data"))
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    products = build_products(rng, n_products)
    interactions = build_interactions(rng, products, n_users, n_interactions)
    products.to_csv(out / "products.csv", index=False)
    interactions.to_csv(out / "interactions.csv", index=False)

    print(json.dumps({"event": "data_generated", "products": len(products),
                      "interactions": len(interactions), "users": n_users,
                      "output_dir": str(out)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
