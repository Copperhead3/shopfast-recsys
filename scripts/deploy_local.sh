#!/usr/bin/env bash
# Despliegue local: construye y levanta los servicios y ejecuta la prueba de humo.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -f .env ]; then
  echo "Falta el archivo .env. Ejecuta: cp .env.example .env"
  exit 1
fi

docker compose up -d --build
set -a
# shellcheck disable=SC1091
. ./.env
set +a
API_URL="http://localhost:${API_PORT:-8000}" ./scripts/smoke_test.sh
echo "Despliegue local listo: dashboard http://localhost:${DASHBOARD_PORT:-8501}"
