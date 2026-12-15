from tests.conftest import AUTH


def test_health_reports_model_loaded(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_protected_endpoints_require_api_key(client):
    assert client.get("/recommendations/1").status_code == 401
    assert client.get("/recommendations/1", headers={"X-API-Key": "mala"}).status_code == 401


def test_recommendations_return_k_items_with_scores(client):
    r = client.get("/recommendations/1?k=5", headers=AUTH)
    assert r.status_code == 200
    body = r.json()
    assert body["source"] in {"modelo_svd", "fallback_top_sellers"}
    assert len(body["items"]) == 5
    assert all("name" in item and "price" in item for item in body["items"])


def test_unknown_user_gets_fallback(client):
    body = client.get("/recommendations/999999?k=3", headers=AUTH).json()
    assert body["source"] == "fallback_top_sellers"
    assert len(body["items"]) == 3


def test_fallback_endpoint(client):
    body = client.get("/fallback/top-sellers?k=4", headers=AUTH).json()
    assert body["count"] == 4


def test_similar_products_exclude_the_product_itself(client):
    body = client.get("/products/1/similar?k=3", headers=AUTH).json()
    assert len(body["items"]) == 3
    assert all(item["product_id"] != 1 for item in body["items"])


def test_track_interaction_accepts_valid_payload(client):
    r = client.post("/track-interaction", headers=AUTH,
                    json={"user_id": 1, "product_id": 10, "interaction_type": "click"})
    assert r.status_code == 201


def test_track_interaction_rejects_unknown_product_and_bad_type(client):
    unknown = client.post("/track-interaction", headers=AUTH,
                          json={"user_id": 1, "product_id": 9999, "interaction_type": "click"})
    bad_type = client.post("/track-interaction", headers=AUTH,
                           json={"user_id": 1, "product_id": 10, "interaction_type": "hover"})
    assert unknown.status_code == 404
    assert bad_type.status_code == 422


def test_model_metrics_endpoint(client):
    body = client.get("/model/metrics", headers=AUTH).json()
    assert "rmse" in body["metrics"]
    assert "precision_at_k" in body["metrics"]
