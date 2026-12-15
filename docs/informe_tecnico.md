# Informe técnico · Sistema de recomendación de productos para ShopFast

**Asignatura:** ITY1102 · Arquitectura de Sistemas IA
**Evaluación:** Evaluación Final Transversal 
**Integrante:** Benjamín Figueroa 
**Caso:** ShopFast, tienda online de electrónica con 50.000 clientes activos y 5.000 productos
**Modalidad de despliegue:** local, con Docker Compose, sin servicios de AWS

Este informe describe una solución local, ejecutable con Docker Compose, que implementa el caso ShopFast. El despliegue no utiliza AWS, por lo que los indicadores que lo exigen no quedan cubiertos; la sección 1.7 detalla esa diferencia. Los resultados de modelo de la sección 1.8 provienen de una ejecución real del entrenamiento sobre datos sintéticos, y los resultados de pruebas se describen en el Anexo A.

## 1.1 Introducción y objetivos

ShopFast enfrenta un estancamiento de ventas en los últimos seis meses. Su tasa de conversión es de 2,3 % y el valor promedio de compra es de 85 USD. Los clientes tienen dificultades para encontrar productos relevantes en un catálogo de 5.000 ítems. El objetivo de negocio es llevar la conversión a 4 % y el ticket promedio a 120 USD mediante recomendaciones personalizadas.

El sistema de IA responde a ese objetivo con tres capacidades. La primera es un modelo de filtrado colaborativo por factorización matricial que estima el interés de cada usuario por cada producto. La segunda es una API REST que entrega el Top 10 con puntaje de relevancia, registra interacciones y expone productos similares. La tercera es un dashboard que presenta las recomendaciones en la página principal y en la sección "También te puede interesar". Cuando el modelo no puede responder, la solución recurre a los productos más vendidos, de modo que el usuario nunca recibe una pantalla vacía.

Los requisitos de negocio son generar recomendaciones en menos de 500 ms, procesar un historial de 50.000 usuarios y mantener una disponibilidad de 99 % en horario comercial. Como restricción de entorno, el proyecto se ejecuta íntegramente en local con Docker, sin cuentas ni servicios en la nube.

Los stakeholders son la gerencia comercial de ShopFast, que mide conversión y ticket promedio; el equipo de marketing, que usa las recomendaciones en la web; los clientes finales, que reciben las sugerencias; y el equipo de desarrollo y operación, que mantiene el sistema y su entrenamiento.

## 1.2 Contexto y alcance

El diagrama de contexto (C4 nivel 1) muestra al cliente final interactuando con la tienda, al analista de negocio consultando métricas y al equipo técnico ejecutando el pipeline. El sistema de recomendación se relaciona con la tienda, que consume la API, y con el historial de interacciones que alimenta el entrenamiento.

```mermaid
flowchart LR
    cliente([Cliente final]) -->|navega y hace clic| tienda[Tienda ShopFast]
    analista([Analista de negocio]) -->|consulta métricas| dash[Dashboard]
    operador([Equipo técnico]) -->|docker compose up| sistema[[Sistema de recomendación]]
    tienda -->|GET recomendaciones, similares, POST interacciones| sistema
    dash -->|consume API| sistema
    datos[(Historial de interacciones y catálogo)] -->|entrenamiento| sistema
```

Las interfaces externas son la API REST, con autenticación por cabecera `X-API-Key`, y el dashboard web. Los usuarios son los clientes, el analista de negocio y el equipo técnico. El flujo de datos parte del historial de compras, clics y vistas, pasa por el generador y el entrenamiento, y se entrega a la API como un artefacto versionado. Desde la API, la tienda recibe recomendaciones y registra nuevas interacciones.

El alcance incluye el pipeline de datos, el entrenamiento, la API, el dashboard, las pruebas automatizadas y la observabilidad local. Queda fuera del alcance el despliegue en AWS, el uso de SageMaker, el monitoreo en CloudWatch y el reentrenamiento automático.

## 1.3 Estrategia de solución

La arquitectura seleccionada es de servicios desacoplados en contenedores. Un servicio de datos genera el historial, un servicio de entrenamiento produce un artefacto versionado, una API de inferencia lo expone y un dashboard lo consume. Los servicios se comunican por HTTP dentro de redes internas de Docker. El modelo es un archivo independiente en un volumen, de modo que cambiarlo no exige recompilar la API.

El modelo elegido es una factorización matricial tipo Funk SVD, entrenada por descenso de gradiente estocástico con regularización L2. La predicción es r̂(u,i) = μ + b_u + b_i + p_u·q_i. Se eligió este modelo porque el caso lo exige y porque es ligero, reproducible y eficiente en CPU. Su implementación se hizo en NumPy y no con la biblioteca Surprise, para evitar la compilación de extensiones en el contenedor. El algoritmo es equivalente al SVD de Surprise (Hug, 2020). Los hiperparámetros coinciden con los del caso en número de factores (50) y épocas (20). La tasa de aprendizaje (0,005) y la regularización (0,02) son los valores habituales de esa biblioteca.

Los patrones aplicados son los siguientes. El patrón de servicios desacoplados separa el entrenamiento de la inferencia. El patrón de fallback entrega productos más vendidos cuando el usuario no existe en el modelo, cuando el modelo no está cargado o cuando la API no responde a tiempo. La configuración externalizada usa variables de entorno en `.env`, de modo que los hiperparámetros no quedan fijos en el código. El versionado de modelos guarda cada entrenamiento en su propio directorio con un puntero `current.json`. El reintento se aplica en el dashboard, que reintenta una vez ante errores 5xx.

En cuanto a los principios de diseño, la escalabilidad se apoya en una inferencia por usuario de costo acotado y en la posibilidad de replicar la API detrás de un balanceador, aunque la replicación no está configurada. La flexibilidad se consigue con el modelo como artefacto intercambiable. La seguridad se aborda con API key comparada en tiempo constante, limitación de 100 solicitudes por minuto por clave, validación de entrada con Pydantic y ejecución de contenedores con usuario no root. La observabilidad se logra con logs JSON que incluyen `request_id`, método, ruta, estado y latencia. La confiabilidad se apoya en el fallback, el reintento en el dashboard y el healthcheck de Docker.

Las alternativas consideradas fueron las siguientes. Un modelo de vecinos más cercanos basado en ítems era más simple de explicar, pero escala peor con 5.000 productos y no captura factores latentes. ALS era una alternativa válida para datos implícitos, pero se prefirió la comparación directa con SVD, que es la técnica del caso. Un modelo de lenguaje no se consideró por costo, latencia y falta de necesidad para este problema. SQLite en lugar de MySQL y CSV en lugar de S3 se eligieron por la restricción de ejecución local.

## 1.4 Bloques de construcción

El nivel de contenedores muestra cinco servicios. `data-generator` y `trainer` son trabajos que se ejecutan una vez y terminan. `api` es un servicio de larga ejecución con healthcheck. `dashboard` es la interfaz y depende de la API. `tests` es un perfil opcional que ejecuta pytest. Los volúmenes `shared_data`, `models` y `api_state` guardan los datos, los artefactos y las interacciones registradas. Las redes `backend` y `frontend` separan el entrenamiento de la interfaz. Solo la API pertenece a ambas.

En el nivel de componentes, la API se compone de un módulo de configuración, un servicio de recomendación que carga el modelo y el catálogo, un almacén de interacciones en SQLite, un módulo de seguridad con validación de clave y limitación de tasa, y un módulo de logging. El núcleo compartido `recsys_core` contiene el modelo SVD, las métricas RMSE y Precision@K, la selección de Top-K y la gestión de artefactos. Este núcleo se copia en las imágenes de entrenamiento y de API, de modo que ambas usan el mismo código de inferencia y de evaluación.

Las relaciones principales son las siguientes. El generador escribe `products.csv` e `interactions.csv` en `shared_data`. El entrenador lee esos archivos, entrena el modelo y escribe una versión en `models`. La API lee los volúmenes de modelos y datos en modo solo lectura, y escribe las interacciones registradas en su propio volumen de estado. El dashboard solo conoce la URL de la API y la clave.

## 1.5 Runtime y despliegue

El flujo de entrenamiento comienza con `data-generator`, que produce 50.000 usuarios potenciales, 5.000 productos y 150.000 interacciones con semilla fija (42). El entrenador agrega las interacciones por par usuario-producto con el rating máximo observado, lo que produce 149.848 pares. Luego separa 80 % para entrenamiento (119.937 pares) y 20 % para prueba (29.911 pares), entrena el SVD y calcula RMSE sobre la prueba. Precision@10 se calcula sobre una muestra de 2.000 usuarios con al menos un ítem relevante en prueba. Un ítem es relevante cuando el usuario lo añadió al carrito o lo compró, es decir, con rating igual o superior a 4.

El flujo de predicción comienza cuando el dashboard o la tienda llama a `GET /recommendations/{user_id}`. La API valida la clave, consulta el modelo, excluye los productos que el usuario ya vio o compró, toma los diez mejores puntajes y devuelve un JSON con el origen de la respuesta (`modelo_svd` o `fallback_top_sellers`) y la latencia medida. Si el usuario no está en el modelo, la API responde con el fallback.

El flujo de registro de interacciones usa `POST /track-interaction`. La API valida el tipo de interacción y verifica que el producto exista en el catálogo. Luego guarda el evento en SQLite y actualiza en memoria el conjunto de productos vistos, de modo que la siguiente recomendación ya lo excluya.

El despliegue local se hace con `docker compose up --build`. Compose ordena los servicios con condiciones de dependencia: el entrenamiento espera a que termine la generación de datos, la API espera a que termine el entrenamiento y el dashboard espera a que la API pase su healthcheck. El script `scripts/deploy_local.sh` automatiza el despliegue y ejecuta una prueba de humo al final.

La integración continua está definida en `.github/workflows/ci.yml`. Incluye compilación, pruebas pytest, validación de Compose, construcción de imágenes, entrenamiento con datos reducidos y prueba de humo. El job de despliegue local solo se ejecuta de forma manual, en un runner propio. Durante la preparación de este informe, las pruebas se ejecutaron localmente con Docker; la ejecución del workflow en GitHub Actions no está documentada en este informe.

## 1.6 Recursos y conceptos clave

El modelo SVD es intensivo en CPU y no requiere GPU ni TPU. El entrenamiento completo con 20 épocas sobre 119.937 pares se ejecutó en el contenedor de entrenamiento sin apoyo de aceleración. Los consumos de memoria y tiempo exactos no se midieron con herramientas de perfilado; la estimación de referencia es de aproximadamente 1 GB de RAM para el entrenamiento y de 300 MB para la API. Esa estimación debe confirmarse con `docker stats` durante la demostración.

El costo de la solución es nulo en la nube, porque se ejecuta en un equipo local. El costo de operación se limita al consumo eléctrico y al espacio en disco. Esta comparación no equivale al presupuesto de AWS del caso original, y por eso se declara como diferencia de alcance.

La seguridad local incluye la API key obligatoria, la comparación en tiempo constante, la limitación de tasa, la ejecución como usuario no root y la separación de redes. HTTPS no está implementado en el entorno local y requeriría un proxy inverso con certificado. Los datos son sintéticos y no contienen información personal, pero el sistema no incluye un proceso de anonimización para datos reales.

La observabilidad local consiste en logs JSON por solicitud, el endpoint `/health`, el endpoint `/model/metrics` que devuelve métricas y número de interacciones registradas, y el dashboard. No hay Prometheus ni Grafana en esta versión.

La resiliencia se basa en el fallback a productos más vendidos, el reintento de una vez ante errores 5xx, el timeout de dos segundos en el dashboard y el reinicio automático de la API.

## 1.7 Decisiones y calidad

Las decisiones arquitectónicas clave son las siguientes. Se usó factorización matricial en lugar de vecinos más cercanos, por escalabilidad y por capturar factores latentes. Se implementó el SVD en NumPy en lugar de Surprise, por reproducibilidad en contenedores sin compilación adicional. Se separó el entrenamiento de la inferencia mediante artefactos versionados, lo que permite reentrenar sin detener la API y volver a una versión anterior. Se usaron SQLite y CSV en lugar de MySQL y S3, por la restricción de ejecución local. Se definió el fallback a productos más vendidos para que la respuesta nunca quede vacía.

Los requisitos de calidad se evalúan de la siguiente forma. La latencia de recomendación observada en pruebas manuales fue de entre 17 y 61 ms, por debajo del objetivo de 500 ms. Esta cifra no proviene de una prueba de carga, así que no demuestra el percentil 95 con usuarios concurrentes. La disponibilidad se apoya en el healthcheck, el reinicio automático y el fallback, pero no se midió un 99 % sostenido. La seguridad se apoya en las medidas de la sección 1.6. La escalabilidad está diseñada, pero no se probó con más de una réplica de la API.

La tabla siguiente compara el estado de cada requisito de la pauta con la solución entregada.

| Principio o requisito de la pauta | Estado en la solución local | Observación |
|---|---|---|
| Infraestructura básica en servidor (EC2 o equivalente) | No cubierto | Contenedores locales; no hay servidor en la nube |
| Modelo de ML implementado y funcionando | Cumplido | SVD entrenado y servido por la API |
| Dataset de entrenamiento | Cumplido | Datos sintéticos reproducibles con semilla |
| API REST con documentación básica | Cumplido | Documentación automática en `/docs` |
| Despliegue accesible en AWS | No cubierto | Fuera de alcance por decisión del equipo y restricción de entorno local |
| Pipeline CI/CD (build, test, deploy) | Parcial | Build, test y prueba de humo definidos; deploy solo local |
| Dashboard o interfaz simple | Cumplido | Dashboard Streamlit |
| Testing unitario, de integración y funcional | Cumplido | 12 pruebas pytest aprobadas (Anexo A) |
| Monitoreo básico (uso, disponibilidad) | Parcial | Logs JSON, healthcheck, métricas y contador de interacciones; sin Prometheus |
| Seguridad básica (autenticación, HTTPS) | Parcial | Autenticación por API key; HTTPS no implementado |
| Despliegue en AIaaS (SageMaker u otro) | No cubierto | Fuera de alcance por decisión del equipo y restricción de entorno local |

## 1.8 Integración y resultados

El modelo se integra en la aplicación por HTTP. La tienda llama a la API con el identificador del usuario y recibe el Top 10 en JSON. El dashboard muestra las tarjetas con imagen, nombre, precio, relevancia y botón "Ver producto", y registra un clic cuando el usuario lo presiona. La sección "También te puede interesar" usa el endpoint de productos similares, que calcula similitud coseno entre vectores de ítems. La comunicación entre contenedores ocurre por nombres de servicio de Docker en las redes `frontend` y `backend`.

### Resultados del entrenamiento

La ejecución de entrenamiento produjo la versión `20261215-010053`, con los siguientes resultados.

| Métrica | Valor obtenido | Referencia del caso |
|---|---|---|
| RMSE sobre el conjunto de prueba | 1,3344 | 0,85 |
| Precision@10 del modelo SVD (2.000 usuarios evaluados) | 0,0002 | 0,72 |
| Precision@10 de la línea base, fallback de más vendidos (mismos usuarios) | 0,0003 | No aplica |
| RMSE de entrenamiento, época 1 | 1,3074 | No aplica |
| RMSE de entrenamiento, época 20 | 1,0660 | No aplica |
| Latencia de recomendación (pruebas manuales) | 17 a 61 ms | p95 < 500 ms |
| Interacciones registradas en la prueba de registro | 3 | No aplica |

Los hiperparámetros fueron 50 factores latentes, 20 épocas, tasa de aprendizaje 0,005, regularización 0,02, semilla 42 y umbral de relevancia 4.

El RMSE de entrenamiento disminuyó de forma constante de 1,3074 a 1,0660, mientras que el RMSE de prueba fue de 1,3344. La brecha entre ambos valores indica sobreajuste leve: el modelo se ajusta más a los datos que ya conoce que a los que no ha visto. El RMSE de prueba es además superior al de la primera época de entrenamiento, lo que sugiere que el modelo aprende patrones que no generalizan bien con estos datos.

El Precision@10 del modelo, de 0,0002, es prácticamente nulo. Con 5.000 productos y un promedio de tres interacciones por usuario, la señal disponible para el modelo es muy débil.

### Comparación con la línea base

La línea base se midió con el script `training/baseline.py`, que usa la misma partición de prueba y los mismos 2.000 usuarios del entrenamiento. El fallback de productos más vendidos obtuvo un Precision@10 de 0,0003, frente a 0,0002 del modelo SVD. La diferencia es de una décima de milésima y se encuentra dentro del ruido de una muestra de 2.000 usuarios, por lo que no es estadísticamente distinguible.

La conclusión es que el modelo funciona técnicamente, pero no supera a la línea base en la métrica medida. Con estos datos sintéticos no se puede demostrar que la personalización aporte valor frente a mostrar los productos más vendidos, y este informe no presenta el sistema como una mejora de conversión. Las métricas de referencia del caso (RMSE 0,85 y Precision@10 0,72) provienen de un sistema con datos reales y no son comparables con las de este proyecto.

El número de usuarios que aparecen en las interacciones generadas es de 47.533, aunque el generador produce 50.000 identificadores posibles. Los usuarios sin interacciones no entran al modelo. Esta cifra es la que corresponde al historial procesado.

## 1.9 Riesgos y referencias

Los riesgos identificados y sus mitigaciones son los siguientes.

El primer riesgo es que los datos sintéticos no reflejen el comportamiento real de los clientes, lo que hace que las métricas no sean representativas. La mitigación es documentar esta limitación y reemplazar la generación por datos reales con el mismo esquema de columnas.

El segundo riesgo es que la personalización no aporte valor medible. Los resultados muestran sobreajuste leve, un Precision@10 muy bajo y una línea base igual o superior al modelo. La mitigación consiste en reemplazar la generación por datos reales de interacción, ajustar la regularización o el número de factores, y reportar cada corrida con sus hiperparámetros y su comparación contra el fallback. Mientras el modelo no supere a la línea base de forma estadísticamente significativa, el negocio debe tratar las recomendaciones personalizadas como hipótesis y no como una mejora demostrada.

El tercer riesgo es la pérdida de disponibilidad por falla de la API. La mitigación es el fallback, el reinicio automático y el healthcheck.

El cuarto riesgo es el acceso no autorizado a la API. La mitigación es la clave obligatoria y la limitación de tasa. HTTPS queda pendiente.

El quinto riesgo es la degradación del modelo con el tiempo, porque no se reentrena automáticamente. La mitigación es el versionado de artefactos, que permite comparar versiones y volver atrás cambiando `current.json`.

El sexto riesgo es que el volumen de datos crezca más allá de la memoria del equipo local. La mitigación es ajustar `N_FACTORS` y `EVAL_USERS`, o migrar la capa de datos a una base de datos.

El séptimo riesgo es que la API no soporte varias réplicas con estado compartido, porque las interacciones viven en SQLite local. La mitigación es migrar el almacén a una base de datos compartida antes de escalar horizontalmente.

El octavo riesgo es el despliegue no productivo. Como la solución no está en AWS, no hay evidencia de disponibilidad en un entorno de nube ni de costos reales. La mitigación es presentar el despliegue local como una versión de evaluación y declarar que el paso a la nube queda pendiente.

Las referencias en formato APA son las siguientes.

Brown, S. (2018). *The C4 model for visualising software architecture*. https://c4model.com

Docker, Inc. (2024). *Docker Compose documentation*. https://docs.docker.com/compose/

Hug, N. (2020). Surprise: A Python library for recommender systems. *Journal of Open Source Software, 5*(52), 2174. https://doi.org/10.21105/joss.02174

Koren, Y., Bell, R., & Volinsky, C. (2009). Matrix factorization techniques for recommender systems. *Computer, 42*(8), 30–37. https://doi.org/10.1109/MC.2009.263

Richards, M., & Ford, N. (2020). *Fundamentals of software architecture: An engineering approach*. O'Reilly Media.

Starke, G., & Hruschka, P. *arc42: Arquitectura de software, plantilla de documentación*. https://arc42.org

## Anexo A · Informe de testing

### A.1 Alcance y entorno

Las pruebas se ejecutaron con pytest dentro de la imagen de la API, mediante el comando `docker compose --profile test run --rm tests`. Se usan dos archivos: `tests/test_core.py`, con pruebas unitarias del modelo, las métricas y el ranking, y `tests/test_api.py`, con pruebas de integración de los endpoints de la API. La fixture de `tests/conftest.py` genera un conjunto de datos pequeño (60 productos, 200 usuarios y 3.000 interacciones) y construye artefactos de modelo en un directorio temporal, de modo que las pruebas no dependen de los datos del entrenamiento completo.

### A.2 Resultados

Resultado de la última ejecución: **12 pruebas aprobadas, 0 fallidas** (1,50 s).

| Tipo | Prueba | Qué verifica |
|---|---|---|
| Unitaria | `test_svd_learns_parity_pattern` | El SVD reduce el error de entrenamiento entre la primera y la última época y predice con RMSE inferior a 1,5 en un patrón sintético |
| Unitaria | `test_precision_at_k_counts_only_users_with_relevant_items` | Precision@K promedia solo sobre usuarios con ítems relevantes |
| Unitaria | `test_top_k_ignores_excluded_items` | El ranking Top-K descarta los ítems con puntaje -inf (ya vistos) |
| Integración | `test_health_reports_model_loaded` | `/health` responde 200 y confirma que el modelo está cargado |
| Integración | `test_protected_endpoints_require_api_key` | Sin clave o con clave incorrecta, la API responde 401 |
| Integración | `test_recommendations_return_k_items_with_scores` | `/recommendations` devuelve K ítems con nombre y precio, e indica la fuente |
| Integración | `test_unknown_user_gets_fallback` | Un usuario desconocido recibe productos más vendidos |
| Integración | `test_fallback_endpoint` | `/fallback/top-sellers` devuelve la cantidad solicitada |
| Integración | `test_similar_products_exclude_the_product_itself` | `/products/{id}/similar` no incluye el producto consultado |
| Integración | `test_track_interaction_accepts_valid_payload` | `POST /track-interaction` con datos válidos responde 201 |
| Integración | `test_track_interaction_rejects_unknown_product_and_bad_type` | Producto inexistente responde 404 y tipo de interacción inválido responde 422 |
| Integración | `test_model_metrics_endpoint` | `/model/metrics` incluye RMSE y Precision@K |

### A.3 Observaciones

La ejecución mostró cuatro avisos. Dos son de deprecación en Starlette y anyio, en librerías de terceros, y no afectan al resultado. Los otros dos son de permisos: el contenedor corre como usuario no root y no puede escribir la caché de pytest en `/app`. Esto no invalida las pruebas; se corrige agregando `-p no:cacheprovider` al comando del servicio `tests`.

### A.4 Límites de la cobertura

Las pruebas no cubren los siguientes aspectos, y el equipo los declara como trabajo pendiente.

No hay prueba de carga, por lo que la latencia de 500 ms con usuarios concurrentes no está verificada. No hay pruebas del dashboard Streamlit. Dos errores de integración del dashboard y de la documentación de la API se detectaron durante la demostración manual y no los habría detectado ninguna prueba automatizada actual. No hay prueba del entrenamiento completo con 50.000 usuarios, porque solo se probó con datos reducidos y con la ejecución real que produjo los resultados de la sección 1.8. La limitación de tasa se verificó solo indirectamente, sin una prueba que supere las 100 solicitudes por minuto.

## Anexo B · Declaración de uso de herramientas de IA

Durante el desarrollo se utilizó un asistente de IA (Claude, Anthropic) para generar la estructura inicial del proyecto, el código base y una primera redacción de los documentos, a partir del enunciado de la evaluación y del caso ShopFast. El integrante revisó, ejecutó, modificó y validó el contenido, y es responsable de las decisiones técnicas, de la interpretación de los resultados y de las conclusiones. Los resultados de las secciones 1.8 y A.2 provienen de ejecuciones reales en el entorno del integrante. La cita del uso de IA sigue las indicaciones de la Biblioteca Duoc UC (https://bibliotecas.duoc.cl/ia).
