import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from recsys_core.artifacts import build_artifacts

API_KEY = "test-key"
AUTH = {"X-API-Key": API_KEY}


def _make_dataset(tmp_path):
    rng = np.random.default_rng(0)
    n_products, n_users, n_inter = 60, 200, 3000
    products = pd.DataFrame({
        "product_id": range(1, n_products + 1),
        "name": [f"Producto {i}" for i in range(1, n_products + 1)],
        "category": rng.choice(["Audífonos", "Laptops", "Accesorios"], n_products),
        "price": rng.uniform(10, 900, n_products).round(2),
        "image_url": ["https://placehold.co/300x300"] * n_products,
    })
    interactions = pd.DataFrame({
        "user_id": rng.integers(1, n_users + 1, n_inter),
        "product_id": rng.integers(1, n_products + 1, n_inter),
        "interaction_type": rng.choice(["view", "click", "add_to_cart", "purchase"], n_inter,
                                       p=[0.6, 0.25, 0.1, 0.05]),
    })
    interactions["rating"] = interactions["interaction_type"].map(
        {"view": 1.0, "click": 3.0, "add_to_cart": 4.0, "purchase": 5.0})
    interactions["timestamp"] = "2026-01-01T00:00:00"
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    products.to_csv(data_dir / "products.csv", index=False)
    interactions.to_csv(data_dir / "interactions.csv", index=False)
    return data_dir, interactions


@pytest.fixture()
def client(tmp_path):
    data_dir, interactions = _make_dataset(tmp_path)
    models_dir = tmp_path / "models"
    build_artifacts(interactions, models_dir, n_factors=8, n_epochs=3,
                    eval_users=50, seed=1)
    settings = Settings(api_key=API_KEY, data_dir=str(data_dir), models_dir=str(models_dir),
                        state_db=str(tmp_path / "state.db"), rate_limit_per_min=100,
                        log_level="WARNING")
    with TestClient(create_app(settings)) as c:
        yield c
