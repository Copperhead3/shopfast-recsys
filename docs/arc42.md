# arc42 · Documentación de arquitectura · ShopFast Recomendaciones

Versión 1.0 · Estado: vigente para la EFT de ITY1102

Esta documentación sigue la plantilla arc42 (Starke y Hruschka, s. f.). Los diagramas C4 están en `docs/c4.md`. El informe técnico para la evaluación está en `docs/informe_tecnico.md`.

## 1. Introducción y objetivos

El sistema entrega recomendaciones personalizadas de productos a los clientes de ShopFast, una tienda de electrónica con 50.000 clientes activos y 5.000 productos. Su propósito es subir la conversión de 2,3 % a 4 % y el ticket promedio de 85 USD a 120 USD.

Los objetivos de calidad, en orden de prioridad, son la latencia de recomendación menor a 500 ms, la disponibilidad de 99 % en horario comercial, la seguridad de la API, la observabilidad suficiente para diagnosticar fallas y la mantenibilidad del modelo, que debe poder reemplazarse sin tocar la API.

Los stakeholders son la gerencia comercial, marketing, los clientes finales, el equipo de desarrollo y operación, y el docente evaluador.

## 2. Restricciones

La solución debe ejecutarse localmente con Docker Compose y sin servicios de AWS, por decisión del equipo y por la restricción del entorno de evaluación. El entrenamiento se hace en CPU. Los datos son sintéticos y reproducibles. El lenguaje de implementación es Python 3.11 y la documentación se escribe en español. No se usan bases de datos externas: el estado se guarda en SQLite y los datos en CSV.

## 3. Contexto y alcance

Desde el punto de vista del negocio, el sistema recibe solicitudes de la tienda y del dashboard, y devuelve recomendaciones y productos similares. Recibe también eventos de interacción (vista, clic, carrito y compra) que luego pueden alimentar el reentrenamiento.

Desde el punto de vista técnico, las interfaces externas son la API REST en el puerto 8000 con autenticación por cabecera `X-API-Key`, y el dashboard Streamlit en el puerto 8501. El entrenamiento lee `products.csv` e `interactions.csv` desde un volumen de solo lectura.

Está fuera de alcance el despliegue en la nube, el monitoreo con Prometheus o Grafana, la anonimización de datos reales y el reentrenamiento automático programado.

## 4. Estrategia de solución

La arquitectura es de servicios desacoplados en contenedores. El modelo se entrena fuera de la API y se entrega como artefacto versionado. La API carga la versión vigente al arrancar. El dashboard consume la API por HTTP. El modelo es Funk SVD (factorización matricial con descenso de gradiente), con hiperparámetros configurables por variables de entorno.

Las decisiones que sostienen esta estrategia están registradas en la sección 9. Los atributos de calidad de mayor impacto son la latencia, que se logra con una inferencia por usuario de costo acotado, y la confiabilidad, que se logra con el fallback a productos más vendidos.

## 5. Vista de bloques de construcción

El nivel 1 y el nivel 2 de C4 se describen en `docs/c4.md`. Los contenedores son `data-generator`, `trainer`, `api`, `dashboard` y `tests`. El núcleo compartido `recsys_core` se copia en las imágenes de entrenamiento y de API, de modo que la inferencia usa exactamente el mismo código que la evaluación.

La caja blanca de la API contiene la capa HTTP de FastAPI con los endpoints, la capa de seguridad con validación de clave y limitación de tasa, el servicio de recomendación que mantiene el modelo, el catálogo y los conjuntos de productos vistos, el almacén de interacciones en SQLite y el logging estructurado.

## 6. Vista de tiempo de ejecución

El flujo de recomendación es el escenario principal. El cliente de la tienda o el dashboard envía `GET /recommendations/{user_id}` con su clave. La capa de seguridad valida la clave y consume un token de la limitación de tasa. El servicio de recomendación calcula los puntajes del usuario, excluye los productos ya vistos y devuelve el Top K. Si el usuario no está en el modelo o el modelo no está cargado, responde con productos más vendidos e indica la fuente en la respuesta.

El flujo de registro de interacciones valida el tipo de evento y la existencia del producto, lo guarda en SQLite y lo añade al conjunto de productos vistos en memoria, para que la siguiente recomendación ya lo excluya.

El flujo de entrenamiento agrega las interacciones, separa entrenamiento y prueba, entrena el SVD, calcula RMSE y Precision@K, escribe la nueva versión en `models/versions/` y actualiza `current.json`. La API no se reinicia sola: debe reiniciarse para cargar la nueva versión.

## 7. Vista de despliegue

En local, Docker Compose define cinco servicios en dos redes. La red `backend` conecta el generador, el entrenador y la API. La red `frontend` conecta la API y el dashboard. Los volúmenes `shared_data` y `models` se comparten entre servicios, y `api_state` conserva las interacciones registradas. El orden de arranque se controla con condiciones de finalización y de salud.

En CI, el workflow `.github/workflows/ci.yml` ejecuta compilación, pruebas, validación de Compose, construcción y prueba de humo con Docker. El job de despliegue local solo se activa manualmente y requiere un runner propio con la etiqueta `shopfast-local`.

## 8. Conceptos transversales

La seguridad se basa en una API key obligatoria comparada en tiempo constante, una limitación de 100 solicitudes por minuto por clave, validación de entrada con Pydantic, contenedores que corren como usuario no root y redes separadas. La clave se entrega por `.env` y no se versiona.

El manejo de errores devuelve 401 para clave ausente o inválida, 404 para productos inexistentes, 422 para datos mal formados y 429 al exceder la tasa. El dashboard reintenta una vez ante 5xx y aplica un timeout de dos segundos antes de usar el fallback.

La observabilidad usa logs JSON por solicitud con `request_id`, método, ruta, estado y latencia, además de los endpoints `/health` y `/model/metrics`.

El versionado de modelos conserva cada entrenamiento en su propio directorio con sus hiperparámetros, datos y métricas. Volver a una versión anterior consiste en cambiar `current.json` y reiniciar la API.

La persistencia de interacciones usa SQLite con un bloqueo de hilo porque FastAPI puede atender solicitudes en varios hilos.

## 9. Decisiones de arquitectura

ADR-001, filtrado colaborativo por factorización matricial. Se eligió Funk SVD frente a vecinos más cercanos y ALS. La factorización captura factores latentes, escala mejor con el número de ítems y es la técnica que indica el caso.

ADR-002, implementación del SVD en NumPy. Se usa NumPy en lugar de Surprise para evitar compilar extensiones de C en el contenedor y para que el entrenamiento sea reproducible con una semilla. El algoritmo es equivalente al SVD de Surprise.

ADR-003, entrenamiento separado de la inferencia mediante artefactos versionados. Permite reentrenar sin detener la API, comparar versiones y volver atrás cambiando un puntero.

ADR-004, SQLite y CSV en lugar de MySQL y S3. La restricción de ejecución local hace innecesaria una base de datos cliente-servidor. La migración a una base de datos está prevista si el volumen crece.

ADR-005, fallback a productos más vendidos. Se elige una respuesta sin personalización antes que un error, porque el usuario siempre debe ver productos.

ADR-006, autenticación por API key en lugar de OAuth. Es suficiente para un servicio interno de un solo cliente. HTTPS queda pendiente y se resolvería con un proxy inverso.

## 10. Escenarios de calidad

Escenario de latencia: 500 usuarios concurrentes solicitan recomendaciones; el percentil 95 debe ser menor a 500 ms. Se valida con una prueba de carga que aún no está automatizada.

Escenario de disponibilidad: la API no puede cargar el modelo al arrancar; debe responder con productos más vendidos y `status: degraded` en `/health`, sin caer.

Escenario de seguridad: una solicitud sin clave o con clave incorrecta recibe 401 sin revelar el catálogo.

Escenario de flexibilidad: el equipo cambia el número de factores de 50 a 100 mediante una variable de entorno y reentrena sin modificar código.

## 11. Riesgos y deuda técnica

Los datos sintéticos pueden no representar el comportamiento real de los clientes. El modelo no se reentrena automáticamente, así que puede degradarse. La API no soporta múltiples réplicas con estado compartido, porque las interacciones registradas viven en SQLite local. HTTPS y el monitoreo con métricas tipo Prometheus no están implementados. La prueba de carga para verificar la latencia de 500 ms no está automatizada. Las estimaciones de memoria y tiempo de entrenamiento deben medirse en la ejecución real.

## 12. Glosario

RMSE es la raíz del error cuadrático medio entre el rating real y el predicho. Precision@K es la proporción de aciertos entre los K productos recomendados. Fallback es la respuesta de reserva cuando el modelo no puede responder. Artefacto es el conjunto de archivos de una versión entrenada del modelo. Interacción es un evento de vista, clic, carrito o compra registrado por usuario y producto.
