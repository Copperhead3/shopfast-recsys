"""API REST de recomendaciones ShopFast (FastAPI)."""
from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request
from pydantic import BaseModel, Field

from .config import Settings
from .logging_utils import configure_logging
from .recommender import RecommenderService
from .security import RateLimiter, make_api_key_dependency
from .store import InteractionStore

log = logging.getLogger("api")


class TrackInteractionIn(BaseModel):
    user_id: int = Field(gt=0)
    product_id: int = Field(gt=0)
    interaction_type: Literal["view", "click", "add_to_cart", "purchase"]


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    if not settings.api_key:
        raise RuntimeError("La variable API_KEY no está definida")
    configure_logging(settings.log_level)
    require_key = make_api_key_dependency(settings.api_key,
                                          RateLimiter(settings.rate_limit_per_min))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.recs = RecommenderService(settings.data_dir, settings.models_dir)
        app.state.store = InteractionStore(settings.state_db)
        log.info("servicio listo")
        yield
        app.state.store.close()

    app = FastAPI(title="ShopFast · API de recomendaciones", version="1.0.0", lifespan=lifespan)

    @app.middleware("http")
    async def access_log(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        start = time.perf_counter()
        response = await call_next(request)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        response.headers["X-Request-ID"] = request_id
        log.info("request procesado", extra={
            "request_id": request_id, "method": request.method,
            "path": request.url.path, "status": response.status_code,
            "latency_ms": latency_ms,
        })
        return response

    @app.get("/health")
    def health(request: Request):
        recs = request.app.state.recs
        return {"status": "ok" if recs.model is not None else "degraded", **recs.status()}

    @app.get("/recommendations/{user_id}", dependencies=[Depends(require_key)])
    def recommendations(request: Request,
                        user_id: int = Path(gt=0),
                        k: int = Query(default=10, ge=1, le=50)):
        start = time.perf_counter()
        source, items = request.app.state.recs.recommend(user_id, k)
        return {"user_id": user_id, "source": source, "count": len(items),
                "latency_ms": round((time.perf_counter() - start) * 1000, 2),
                "items": items}

    @app.get("/products/{product_id}/similar", dependencies=[Depends(require_key)])
    def similar(request: Request,
                product_id: int = Path(gt=0),
                k: int = Query(default=5, ge=1, le=20)):
        items = request.app.state.recs.similar(product_id, k)
        return {"product_id": product_id, "count": len(items), "items": items}

    @app.get("/fallback/top-sellers", dependencies=[Depends(require_key)])
    def top_sellers(request: Request, k: int = Query(default=10, ge=1, le=50)):
        items = request.app.state.recs.top_sellers(k)
        return {"source": "fallback_top_sellers", "count": len(items), "items": items}

    @app.post("/track-interaction", status_code=201, dependencies=[Depends(require_key)])
    def track_interaction(request: Request, payload: TrackInteractionIn):
        recs = request.app.state.recs
        if not recs.has_product(payload.product_id):
            raise HTTPException(status_code=404, detail="Producto no existe en el catálogo")
        request.app.state.store.add(payload.user_id, payload.product_id, payload.interaction_type)
        recs.register_interaction(payload.user_id, payload.product_id)
        return {"status": "registrado", "total_registrado_en_sesion": request.app.state.store.count()}

    @app.get("/model/metrics", dependencies=[Depends(require_key)])
    def model_metrics(request: Request):
        recs = request.app.state.recs
        return {"model_version": recs.version,
                "metrics": recs.meta.get("metrics", {}),
                "hyperparameters": recs.meta.get("hyperparameters", {}),
                "data": recs.meta.get("data", {}),
                "train_rmse_per_epoch": recs.meta.get("train_rmse_per_epoch", []),
                "tracked_interactions": request.app.state.store.count()}

    return app
