import numpy as np

from recsys_core.metrics import precision_at_k, rmse
from recsys_core.ranking import top_k_indices
from recsys_core.svd import FunkSVD


def test_svd_learns_parity_pattern():
    rng = np.random.default_rng(0)
    users = rng.integers(0, 50, 2000)
    items = rng.integers(0, 40, 2000)
    ratings = np.where((users % 2) == (items % 2), 5.0, 1.0)
    model = FunkSVD(n_factors=8, n_epochs=15, lr=0.02, reg=0.01, seed=0)
    model.fit(users, items, ratings, n_users=50, n_items=40)
    assert model.train_rmse_per_epoch[-1] < model.train_rmse_per_epoch[0]
    assert rmse(ratings, model.predict_pairs(users, items)) < 1.5


def test_precision_at_k_counts_only_users_with_relevant_items():
    recommended = {1: [10, 20, 30], 2: [40, 50, 60]}
    relevant = {1: {10, 30}, 2: set()}
    assert abs(precision_at_k(recommended, relevant, k=3) - 2 / 3) < 1e-9


def test_top_k_ignores_excluded_items():
    scores = np.array([0.1, -np.inf, 0.9, 0.5])
    assert list(top_k_indices(scores, 2)) == [2, 3]
