"""Autenticación por API key y limitación de tasa (ventana deslizante de 60 s)."""
import hmac
import threading
import time
from collections import defaultdict, deque


from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader


class RateLimiter:
    def __init__(self, limit_per_min: int) -> None:
        self.limit = limit_per_min
        self.window = 60.0
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] > self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            return True


_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def make_api_key_dependency(expected_key: str, limiter: RateLimiter):
    def verify(x_api_key: str | None = Security(_api_key_header)) -> None:
        if not x_api_key or not hmac.compare_digest(x_api_key, expected_key):
            raise HTTPException(status_code=401, detail="API key inválida o ausente")
        if not limiter.check(x_api_key):
            raise HTTPException(status_code=429, detail="Límite de solicitudes por minuto excedido")

    return verify