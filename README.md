# ShopFast · Sistema de recomendación de productos (Docker local)

Proyecto de la EFT de ITY1102 (Arquitectura de Sistemas IA). Se ejecuta completo en local con Docker Compose, sin servicios de AWS.

## Documentación

- `docs/informe_tecnico.md`: informe técnico, secciones 1.1 a 1.9, en español.
- `docs/arc42.md`: documentación de arquitectura según arc42.
- `docs/c4.md`: diagramas C4 de contexto, contenedores, componentes, código y dinámica.

## Servicios

| Servicio | Función | Puerto |
|---|---|---|
| data-generator | Genera catálogo (5.000 productos) e interacciones (150.000 registros, 50.000 usuarios) | — |
| trainer | Entrena la factorización SVD, calcula RMSE y Precision@10 y guarda la versión | — |
| api | API REST: `/recommendations/{user_id}`, `/products/{id}/similar`, `/track-interaction`, `/fallback/top-sellers`, `/model/metrics`, `/health` | 8000 |
| dashboard | Interfaz Streamlit con recomendaciones, tarjetas y métricas | 8501 |
| tests | Pruebas pytest, perfil `test` | — |

## Ejecución paso a paso

1. Copia la configuración: `cp .env.example .env` y cambia `API_KEY`.
2. Levanta todo: `docker compose up --build`. La primera vez tarda varios minutos. El entrenamiento termina cuando aparece `training_finished` en los logs.
3. Abre el dashboard en http://localhost:8501 y la documentación de la API en http://localhost:8000/docs.

Alternativamente, `./scripts/deploy_local.sh` construye, levanta y ejecuta la prueba de humo en un solo paso.

Ejemplos de uso de la API (reemplaza la clave):

```bash
curl -H "X-API-Key: TU_CLAVE" http://localhost:8000/recommendations/1
curl -H "X-API-Key: TU_CLAVE" "http://localhost:8000/products/10/similar?k=5"
curl -X POST -H "X-API-Key: TU_CLAVE" -H "Content-Type: application/json" \
     -d '{"user_id":1,"product_id":10,"interaction_type":"click"}' http://localhost:8000/track-interaction
curl -H "X-API-Key: TU_CLAVE" http://localhost:8000/model/metrics
```

4. Pruebas: `docker compose --profile test run --rm tests`. Para ejecutarlas sin Docker: `PYTHONPATH=core:. pytest -q tests`, con las dependencias de `api/requirements.txt`.
5. Detener: `docker compose down`. Para borrar datos, modelos y estado: `docker compose down -v`.

## Integración continua

`.github/workflows/ci.yml` ejecuta en cada push a `main` y en cada pull request:

1. Compilación de sintaxis y pruebas pytest.
2. Validación de `docker-compose.yml`.
3. Construcción de imágenes, entrenamiento con datos reducidos, prueba de humo y apagado.

El job de despliegue local se ejecuta solo de forma manual (`workflow_dispatch`) en un runner propio con la etiqueta `shopfast-local`, y toma la clave desde el secreto `SHOPFAST_API_KEY`.

## Estructura

```
shopfast-recsys/
├── docker-compose.yml
├── .env.example
├── .github/workflows/ci.yml
├── core/recsys_core/      # Modelo SVD, métricas, ranking y artefactos (compartido)
├── data/generate_data.py  # Generador de datos sintéticos
├── training/              # Dockerfile y entrenamiento
├── api/                   # Dockerfile, FastAPI, seguridad, almacenamiento
├── frontend/              # Dashboard Streamlit
├── tests/                 # Pruebas pytest
├── scripts/               # Prueba de humo y despliegue local
└── docs/                  # Informe, arc42 y C4
```

## Notas

Los datos son sintéticos y reproducibles con semilla. Cada entrenamiento genera una versión en el volumen `models`, y `current.json` apunta a la versión vigente. La API se niega a arrancar sin `API_KEY`.
