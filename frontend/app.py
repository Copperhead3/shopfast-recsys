"""Dashboard ShopFast: recomendaciones, registro de clics y métricas del modelo."""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://api:8000")
API_KEY = os.getenv("API_KEY", "")
TIMEOUT = float(os.getenv("API_TIMEOUT_S", "2"))
HEADERS = {"X-API-Key": API_KEY}

st.set_page_config(page_title="ShopFast · Recomendaciones", layout="wide")


def fallback(reason):
    """Productos más vendidos. Se usa cuando el modelo falla, expira el tiempo o la API no responde."""
    try:
        r = requests.get(f"{API_URL}/fallback/top-sellers", headers=HEADERS,
                         params={"k": 10}, timeout=TIMEOUT)
        if r.status_code == 200:
            return r.json(), reason
    except requests.RequestException:
        pass
    return None, reason


def get_recommendations(user_id: int):
    """Una consulta con un reintento ante error 5xx; timeout de 2 s, luego fallback."""
    last_error = None
    for _ in range(2):
        try:
            r = requests.get(f"{API_URL}/recommendations/{user_id}", headers=HEADERS,
                             params={"k": 10}, timeout=TIMEOUT)
        except requests.Timeout:
            last_error = "tiempo de espera de 2 s excedido"
            break
        except requests.RequestException as exc:
            last_error = str(exc)
            break
        if r.status_code == 200:
            return r.json(), None
        last_error = f"HTTP {r.status_code}"
        if r.status_code < 500:
            break
    return fallback(last_error)


def track(user_id: int, product_id: int, interaction_type: str) -> None:
    try:
        requests.post(f"{API_URL}/track-interaction", headers=HEADERS, timeout=TIMEOUT,
                      json={"user_id": user_id, "product_id": product_id,
                            "interaction_type": interaction_type})
        st.toast("Interacción registrada")
    except requests.RequestException:
        st.toast("No se pudo registrar la interacción")


def render_cards(items, user_id: int, prefix: str) -> None:
    if not items:
        st.info("No hay productos para mostrar.")
        return
    cols = st.columns(5)
    for idx, item in enumerate(items):
        with cols[idx % 5]:
            st.image(item["image_url"], width=220)
            st.markdown(f"**{item['name']}**")
            st.write(f"${item['price']:,.2f} USD")
            if item.get("score") is not None:
                st.caption(f"Relevancia: {item['score']:.2f}")
            if st.button("Ver producto", key=f"{prefix}-{user_id}-{item['product_id']}"):
                track(user_id, item["product_id"], "click")


st.title("ShopFast · Recomendaciones personalizadas")

user_id = int(st.sidebar.number_input("ID de usuario", min_value=1, value=1, step=1))
st.sidebar.caption("Usuarios de 1 a 50.000. IDs no entrenados reciben productos más vendidos.")

data, note = get_recommendations(user_id)
if data is None:
    st.error("No fue posible obtener recomendaciones ni productos más vendidos. Revisa que la API esté activa.")
else:
    source = data.get("source", "")
    if note:
        st.warning(f"Mostrando productos más vendidos: {note}.")
    st.subheader("Recomendado para ti" if source == "modelo_svd" else "Productos más vendidos")
    st.caption(f"Fuente: {source} · latencia API: {data.get('latency_ms', 'n/d')} ms")
    render_cards(data.get("items", []), user_id, "home")

    if data.get("items"):
        st.subheader("También te puede interesar")
        seed_product = data["items"][0]["product_id"]
        try:
            sim = requests.get(f"{API_URL}/products/{seed_product}/similar", headers=HEADERS,
                               params={"k": 5}, timeout=TIMEOUT).json()
            render_cards(sim.get("items", []), user_id, "similar")
        except requests.RequestException:
            st.info("Productos similares no disponibles en este momento.")

with st.expander("Métricas del modelo y de uso"):
    try:
        metrics = requests.get(f"{API_URL}/model/metrics", headers=HEADERS, timeout=TIMEOUT).json()
        st.json(metrics)
    except requests.RequestException:
        st.warning("No se pudieron cargar las métricas.")
