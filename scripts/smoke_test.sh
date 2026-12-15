#!/usr/bin/env bash
# Prueba de humo contra la API en ejecución: health, recomendaciones y registro de interacción.
set -euo pipefail

API_URL="${API_URL:-http://localhost:8000}"
API_KEY="${API_KEY:?Define API_KEY (por ejemplo, desde .env)}"

echo "Esperando a que la API responda en $API_URL ..."
for _ in $(seq 1 60); do
  if curl -fsS "$API_URL/health" >/dev/null 2>&1; then break; fi
  sleep 2
done

curl -fsS "$API_URL/health" | python3 -c '
import json, sys
d = json.load(sys.stdin)
assert d["status"] in ("ok", "degraded"), d
print("health:", d)
'

curl -fsS -H "X-API-Key: $API_KEY" "$API_URL/recommendations/1?k=10" | python3 -c '
import json, sys
d = json.load(sys.stdin)
assert len(d["items"]) == 10, d
print("recomendaciones:", d["source"], "latencia_ms:", d["latency_ms"])
'

curl -fsS -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
  -d '{"user_id": 1, "product_id": 1, "interaction_type": "click"}' \
  "$API_URL/track-interaction" >/dev/null
echo "Prueba de humo OK"
