"""Streamlit application for MNIST classification (Dense MLP and 2D CNN) with OpenCV preprocessing."""

from pathlib import Path
import json
import os
import sys
import cv2
import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_DENSE_PATH = BASE_DIR / "mnist_model.keras"
MODEL_CONV_PATH = BASE_DIR / "mnist_model_conv.keras"
MODEL_COS_PATH = BASE_DIR.parent / "regresion_no_lineal" / "modelo_coseno_regresion.keras"
TS_DIR = BASE_DIR.parent / "series_de_tiempo"
TS_MODEL_PATHS = {
    "DNN": TS_DIR / "model_ts_dnn.keras",
    "RNN": TS_DIR / "model_ts_rnn.keras",
    "LSTM": TS_DIR / "model_ts_lstm.keras",
    "GRU": TS_DIR / "model_ts_gru.keras",
}
RAG_DIR = BASE_DIR.parent / "agente_rag"
DEFAULT_RAG_PDF = RAG_DIR / "Manual_Maestro_Circuitos_y_Dispositivos.pdf"
GEMINI_KEY_CACHE_PATH = Path.home() / ".config" / "tam_rag" / "gemini_api_key.json"

st.set_page_config(
    page_title="TAM · Clasificador MNIST",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource
def load_keras_model(model_path: Path):
    """Load and cache a saved Keras model from disk."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found at: {model_path}")
    return keras.saving.load_model(model_path)


def preprocess_opencv_single_digit(cv_img):
    """Preprocess a camera or uploaded image into a centered 28x28 normalized digit.

    Steps:
    1. Convert to grayscale and detect light vs dark background.
    2. Binarize with Otsu (dark background) or morphological background division (light paper).
    3. Isolate the main digit and merge nearby strokes via connected components.
    4. Resize to fit 20x20, pad to 28x28, and center by center of mass.
    """
    if len(cv_img.shape) == 3:
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = cv_img

    border_pixels = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_median = float(np.median(border_pixels))
    max_val = float(np.max(gray))
    bg_is_dark = (bg_median < 50) and (max_val - bg_median > 80)

    if bg_is_dark:
        _, bin_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        k_size = max(25, int(min(gray.shape[:2]) * 0.1) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, k_size))
        bg = cv2.morphologyEx(gray, cv2.MORPH_DILATE, kernel)
        bg = cv2.medianBlur(bg, k_size)

        norm = cv2.divide(gray, bg, scale=255)
        p_paper = float(np.median(norm))
        p_dark = float(np.percentile(norm, 1))
        threshold = p_dark + 0.35 * (p_paper - p_dark)
        bin_img = (norm < threshold).astype(np.uint8) * 255

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(bin_img)
    if num_labels <= 1:
        return None, bin_img

    total_pixels = bin_img.shape[0] * bin_img.shape[1]
    min_area = max(40, int(total_pixels * 0.0003))
    valid_indices = [i for i in range(1, num_labels) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    if not valid_indices:
        valid_indices = [1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]

    main_idx = max(valid_indices, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    mx, my, mw, mh, _ = stats[main_idx]
    x1, y1, x2, y2 = mx, my, mx + mw, my + mh
    pad = max(mw, mh) * 0.4

    for i in valid_indices:
        if i == main_idx:
            continue
        ix, iy, iw, ih, _ = stats[i]
        if not (ix > x2 + pad or ix + iw < x1 - pad or iy > y2 + pad or iy + ih < y1 - pad):
            x1 = min(x1, ix)
            y1 = min(y1, iy)
            x2 = max(x2, ix + iw)
            y2 = max(y2, ih + iy)

    digit_crop = bin_img[y1:y2, x1:x2]
    dh, dw = digit_crop.shape
    if dh == 0 or dw == 0:
        return None, bin_img

    factor = 20.0 / max(dh, dw)
    new_w = max(1, int(round(dw * factor)))
    new_h = max(1, int(round(dh * factor)))
    resized = cv2.resize(digit_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
    dilated = cv2.dilate(resized, np.ones((2, 2), np.uint8), iterations=1)

    canvas = np.zeros((28, 28), dtype=np.uint8)
    y_off = (28 - new_h) // 2
    x_off = (28 - new_w) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = dilated

    moments = cv2.moments(canvas)
    if moments["m00"] > 0:
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        t_mat = np.float32([[1, 0, 14.0 - cx], [0, 1, 14.0 - cy]])
        canvas = cv2.warpAffine(canvas, t_mat, (28, 28))

    return {"canvas": canvas / 255.0, "box": (x1, y1, x2 - x1, y2 - y1)}, bin_img


def render_controls():
    """Render top configuration panel and return selected model flag and uploaded image."""
    with st.container(border=True):
        col_arch, col_source, col_input = st.columns([1.2, 1.0, 1.8])

        with col_arch:
            model_choice = st.radio(
                "Arquitectura del modelo",
                ["CNN 2D (Conv [32, 64])", "MLP Densa ([64, 64])"],
                horizontal=True,
            )

        with col_source:
            input_mode = st.radio(
                "Fuente de imagen",
                ["Subir imagen", "Cámara"],
                horizontal=True,
            )

        with col_input:
            if input_mode == "Subir imagen":
                uploaded_file = st.file_uploader(
                    "Archivo de imagen (JPG, PNG, WEBP)",
                    type=["jpg", "jpeg", "png", "webp"],
                )
            else:
                uploaded_file = st.camera_input("Capturar dígito con cámara")

    is_cnn = "CNN" in model_choice
    return is_cnn, uploaded_file


def render_kpi_strip(pred_digit: int, conf: float, is_cnn: bool):
    """Render summary metrics strip."""
    col1, col2, col3 = st.columns(3)
    with col1:
        with st.container(border=True):
            st.metric("Dígito detectado", f"{pred_digit}")
    with col2:
        with st.container(border=True):
            st.metric("Confianza", f"{conf:.1f}%")
    with col3:
        with st.container(border=True):
            st.metric("Arquitectura activa", "CNN 2D" if is_cnn else "MLP Densa")


def render_prediction_tab(annotated_img, pred_probs: np.ndarray):
    """Render annotated detection alongside probability distribution."""
    col_img, col_chart = st.columns([1.0, 1.4], gap="large")

    with col_img:
        with st.container(border=True):
            st.subheader("Detección sobre imagen")
            st.image(
                cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB),
                use_container_width=True,
            )

    with col_chart:
        with st.container(border=True):
            st.subheader("Distribución de probabilidades (0 al 9)")
            df_probs = pd.DataFrame({
                "Dígito": [str(d) for d in range(10)],
                "Probabilidad (%)": pred_probs * 100,
            })
            st.bar_chart(df_probs.set_index("Dígito"))

            top3 = df_probs.sort_values("Probabilidad (%)", ascending=False).head(3)
            top3["Probabilidad (%)"] = top3["Probabilidad (%)"].map(lambda v: f"{v:.2f}%")
            st.caption("Top 3 predicciones")
            st.dataframe(top3, hide_index=True, use_container_width=True)


def render_opencv_tab(annotated_img, bin_img, canvas: np.ndarray, pred_digit: int):
    """Render step-by-step OpenCV preprocessing pipeline."""
    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        with st.container(border=True):
            st.subheader("1. Localización")
            st.image(cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB), use_container_width=True)
            st.caption("Detección por componentes conectados y bounding box.")

    with col2:
        with st.container(border=True):
            st.subheader("2. Binarización")
            st.image(bin_img, use_container_width=True)
            st.caption("Segmentación adaptativa según fondo claro u oscuro.")

    with col3:
        with st.container(border=True):
            st.subheader("3. Entrada 28×28")
            st.image(canvas, width=220)
            st.caption(f"Escala 20×20 y centrado por centro de masa ({pred_digit}).")


def render_cnn_tab(model, model_input: np.ndarray, is_cnn: bool):
    """Render learned 3x3 filters and intermediate feature maps for Conv2D layers."""
    if not is_cnn:
        st.info("La inspección de filtros y mapas de características está disponible únicamente para la arquitectura CNN 2D.")
        return

    conv_layers = [layer for layer in model.layers if isinstance(layer, keras.layers.Conv2D)]
    if not conv_layers:
        st.warning("No se encontraron capas Conv2D en el modelo cargado.")
        return

    tab_filt, tab_c1, tab_c2 = st.tabs([
        "Filtros aprendidos (conv1)",
        "Feature Maps · Capa 1 (32 mapas)",
        "Feature Maps · Capa 2 (64 mapas)",
    ])

    with tab_filt:
        wc1 = conv_layers[0].get_weights()[0]
        fig_filt, axes = plt.subplots(4, 8, figsize=(8, 4))
        for idx, ax in enumerate(axes.flat):
            if idx < wc1.shape[-1]:
                ax.imshow(wc1[:, :, 0, idx], cmap="viridis")
            ax.axis("off")
        fig_filt.tight_layout()
        st.pyplot(fig_filt)
        plt.close(fig_filt)

    with tab_c1:
        model_c1 = keras.Model(inputs=model.inputs, outputs=conv_layers[0].output)
        y_c1 = model_c1.predict(model_input, verbose=0)
        st.caption(f"32 mapas de {y_c1.shape[1]}×{y_c1.shape[2]} píxeles")
        fig_c1, axes = plt.subplots(4, 8, figsize=(10, 5))
        for idx, ax in enumerate(axes.flat):
            if idx < y_c1.shape[-1]:
                ax.imshow(y_c1[0, :, :, idx], cmap="gray")
            ax.axis("off")
        fig_c1.tight_layout()
        st.pyplot(fig_c1)
        plt.close(fig_c1)

    with tab_c2:
        if len(conv_layers) <= 1:
            st.info("El modelo solo contiene una capa convolucional.")
            return
        model_c2 = keras.Model(inputs=model.inputs, outputs=conv_layers[1].output)
        y_c2 = model_c2.predict(model_input, verbose=0)
        st.caption(f"64 mapas de {y_c2.shape[1]}×{y_c2.shape[2]} píxeles (tras MaxPooling)")
        fig_c2, axes = plt.subplots(8, 8, figsize=(10, 10))
        for idx, ax in enumerate(axes.flat):
            if idx < y_c2.shape[-1]:
                ax.imshow(y_c2[0, :, :, idx], cmap="gray")
            ax.axis("off")
        fig_c2.tight_layout()
        st.pyplot(fig_c2)
        plt.close(fig_c2)


def render_cosine_regression_module():
    """Render nonlinear regression module for y = cos(2 * pi * 2 * x)."""
    st.title("Regresión No Lineal: Función Coseno")
    st.caption("Teoría de Aprendizaje de Máquinas (TAM) · Aproximación continua de y = cos(4πx) con MLP (3×64 SELU)")

    try:
        model_cos = load_keras_model(MODEL_COS_PATH)
    except FileNotFoundError as exc:
        st.error(f"No se encontró el modelo de regresión: {exc}")
        return

    with st.container(border=True):
        x_val = st.slider(
            "Valor de entrada x",
            min_value=-2.0,
            max_value=2.0,
            value=0.25,
            step=0.01,
        )

    y_real = float(np.cos(2 * np.pi * 2 * x_val))
    y_pred = float(model_cos.predict(np.array([[x_val]], dtype=np.float32), verbose=0)[0][0])
    err_abs = abs(y_real - y_pred)

    col1, col2, col3 = st.columns(3)
    with col1:
        with st.container(border=True):
            st.metric("Valor real cos(4πx)", f"{y_real:.4f}")
    with col2:
        with st.container(border=True):
            st.metric("Predicción del modelo", f"{y_pred:.4f}")
    with col3:
        with st.container(border=True):
            st.metric("Error absoluto", f"{err_abs:.4f}")

    x_grid = np.arange(-2.0, 2.0, 0.01, dtype=np.float32).reshape(-1, 1)
    y_real_curve = np.cos(2 * np.pi * 2 * x_grid)
    y_pred_curve = model_cos.predict(x_grid, verbose=0)

    with st.container(border=True):
        st.subheader("Señal real vs. predicción de la red neuronal")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(x_grid, y_real_curve, label="Señal real cos(4πx)", color="#1f77b4", linewidth=2, alpha=0.8)
        ax.plot(x_grid, y_pred_curve, label="Predicción MLP", color="#d62728", linestyle="--", linewidth=2)
        ax.scatter([x_val], [y_pred], color="#2ca02c", s=80, zorder=5, label=f"Punto evaluado (x={x_val:.2f})")
        ax.set_xlabel("x")
        ax.set_ylabel("Amplitud")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


def recursive_forecast_ts(model_name: str, keras_model, initial_window: np.ndarray, steps: int) -> np.ndarray:
    """Predict future steps autoregressively by shifting the window with each prediction."""
    w = len(initial_window)
    ventana = initial_window.copy()
    preds = []
    for _ in range(steps):
        x_in = ventana.reshape(1, w) if model_name == "DNN" else ventana.reshape(1, w, 1)
        pred = float(keras_model.predict(x_in, verbose=0)[0, 0])
        preds.append(pred)
        ventana = np.append(ventana[1:], pred)
    return np.array(preds)


def render_time_series_module():
    """Render time series comparison module (DNN, SimpleRNN, LSTM, GRU)."""
    st.title("Series de Tiempo: Comparación DNN, RNN, LSTM y GRU")
    st.caption("Teoría de Aprendizaje de Máquinas (TAM) · Tendencia + Estacionalidad + Ruido (w=100, p=20)")

    with st.container(border=True):
        col_m, col_s = st.columns([1.6, 1.0])
        with col_m:
            selected_models = st.multiselect(
                "Modelos a comparar",
                list(TS_MODEL_PATHS.keys()),
                default=list(TS_MODEL_PATHS.keys()),
            )
        with col_s:
            pasos_futuros = st.slider(
                "Pasos futuros (predicción recursiva)",
                min_value=10,
                max_value=100,
                value=50,
                step=10,
            )

    if not selected_models:
        st.info("Selecciona al menos un modelo para visualizar la comparación.")
        return

    rng = np.random.default_rng(42)
    t_seq = np.arange(0, 40, 0.01)
    y_seq = (
        0.02 * t_seq
        + np.sin(2 * np.pi * 0.5 * t_seq)
        + 0.5 * np.cos(2 * np.pi * 1.2 * t_seq)
        + rng.normal(0, 0.1, size=t_seq.shape)
    )

    w, p = 100, 20
    limite_seq = len(y_seq) - w - p - 1
    x_test_ts = np.array([y_seq[i + p : i + p + w] for i in range(0, limite_seq, p)])
    y_test_ts = np.array([y_seq[i + w + p] for i in range(0, limite_seq, p)])
    x_test_ts_3d = np.expand_dims(x_test_ts, axis=-1)
    t_test = t_seq[w + p : w + p + len(x_test_ts) * p : p]

    metrics_rows = []
    one_step_preds = {}
    recursive_preds = {}

    start_rec = len(y_seq) - w - pasos_futuros
    ultima_ventana = y_seq[start_rec : start_rec + w].copy()
    futuro_real = y_seq[start_rec + w : start_rec + w + pasos_futuros].copy()

    for name in selected_models:
        try:
            model = load_keras_model(TS_MODEL_PATHS[name])
        except FileNotFoundError as exc:
            st.error(f"No se encontró el modelo {name}: {exc}")
            return

        x_in = x_test_ts if name == "DNN" else x_test_ts_3d
        preds = model.predict(x_in, verbose=0).flatten()
        one_step_preds[name] = preds
        rec_preds = recursive_forecast_ts(name, model, ultima_ventana, pasos_futuros)
        recursive_preds[name] = rec_preds

        mse = float(np.mean((y_test_ts - preds) ** 2))
        mae = float(np.mean(np.abs(y_test_ts - preds)))
        mae_rec = float(np.mean(np.abs(futuro_real - rec_preds)))
        metrics_rows.append({
            "Modelo": name,
            "MSE (1 paso)": f"{mse:.6f}",
            "MAE (1 paso)": f"{mae:.6f}",
            f"MAE recursivo ({pasos_futuros} pasos)": f"{mae_rec:.6f}",
        })

    with st.container(border=True):
        st.subheader("Métricas en conjunto de prueba")
        st.dataframe(pd.DataFrame(metrics_rows), hide_index=True, use_container_width=True)

    with st.container(border=True):
        st.subheader("Predicción paso a paso vs. predicción recursiva")
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        zoom = min(60, len(t_test))
        axes[0].plot(t_test[-zoom:], y_test_ts[-zoom:], label="Real (Test)", color="#111111", linewidth=2.2)
        for name, preds in one_step_preds.items():
            axes[0].plot(t_test[-zoom:], preds[-zoom:], label=name, alpha=0.85, linewidth=1.6)
        axes[0].set_title(f"1. Predicción paso a paso (últimos {zoom} puntos)")
        axes[0].set_xlabel("Tiempo")
        axes[0].set_ylabel("Amplitud")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        idx_win = np.arange(0, w)
        idx_fut = np.arange(w, w + pasos_futuros)
        axes[1].plot(idx_win, ultima_ventana, label="Ventana entrada (100 pts)", color="#555555", linewidth=1.8)
        axes[1].plot(idx_fut, futuro_real, label="Real futuro", color="#111111", linewidth=2.2)
        for name, preds in recursive_preds.items():
            axes[1].plot(idx_fut, preds, linestyle="--", label=f"{name} (recursiva)", linewidth=1.6)
        axes[1].axvline(w, color="#888888", linestyle=":", linewidth=1.2)
        axes[1].set_title(f"2. Predicción recursiva ({pasos_futuros} pasos vs. real)")
        axes[1].set_xlabel("Pasos en la ventana")
        axes[1].set_ylabel("Amplitud")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


def _load_persisted_gemini_api_key() -> str:
    """Load persisted Gemini API key from local user config if present."""
    try:
        if GEMINI_KEY_CACHE_PATH.exists():
            data = json.loads(GEMINI_KEY_CACHE_PATH.read_text(encoding="utf-8"))
            return str(data.get("api_key", "")).strip()
    except Exception:
        pass
    return ""


def _save_persisted_gemini_api_key(api_key: str) -> None:
    """Persist Gemini API key locally so it is not requested again until it expires."""
    try:
        GEMINI_KEY_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        GEMINI_KEY_CACHE_PATH.write_text(
            json.dumps({"api_key": api_key.strip()}),
            encoding="utf-8",
        )
        os.chmod(GEMINI_KEY_CACHE_PATH, 0o600)
    except Exception:
        pass


def _clear_persisted_gemini_api_key() -> None:
    """Remove persisted Gemini API key when it becomes invalid or expires."""
    try:
        if GEMINI_KEY_CACHE_PATH.exists():
            GEMINI_KEY_CACHE_PATH.unlink()
    except Exception:
        pass


def _resolve_gemini_api_key() -> str:
    """Resolve Gemini API key from Streamlit secrets, env vars, or local persisted cache."""
    for key_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        try:
            val = st.secrets.get(key_name, "")
            if val:
                return str(val).strip()
        except Exception:
            pass
        if os.getenv(key_name):
            return os.getenv(key_name, "").strip()
    return _load_persisted_gemini_api_key()


def _is_api_key_error(exc: Exception) -> bool:
    """Return True when an exception indicates an invalid, expired, or exhausted API key."""
    msg = str(exc).lower()
    markers = (
        "api_key_invalid",
        "api key",
        "unauthenticated",
        "permission_denied",
        "resource_exhausted",
        "quota",
        "expired",
        "401",
        "403",
        "429",
    )
    return any(marker in msg for marker in markers)


def render_rag_module():
    """Render Module 5: RAG Agent strictly for Circuits and Devices."""
    st.title("Agente RAG: Circuitos y Dispositivos Electrónicos")
    st.caption(
        "Teoría de Aprendizaje de Máquinas (TAM) · LangChain AgentExecutor + ChromaDB + Arnés de Dominio"
    )

    if str(RAG_DIR) not in sys.path:
        sys.path.insert(0, str(RAG_DIR))
    try:
        import importlib
        import rag_agent

        importlib.reload(rag_agent)
        from rag_agent import arnes, build_vectorstore, load_rag_backend
    except ImportError as exc:
        st.error(f"Faltan dependencias de RAG en este entorno: {exc}")
        return

    with st.container(border=True):
        col_mode, col_doc = st.columns(2)
        with col_mode:
            backend_mode = st.radio(
                "Motor del agente",
                ["Online (Google Gemini)", "Local (Ollama)"],
                horizontal=True,
            )
        with col_doc:
            st.markdown("**Base de conocimiento fija**")
            st.caption(
                "Manual Maestro de Circuitos y Dispositivos "
                "(solo responde sobre circuitos eléctricos y dispositivos electrónicos)."
            )

    api_key = None
    ollama_model = "llama3.2:3b"
    ollama_embed = "nomic-embed-text"

    if backend_mode == "Online (Google Gemini)":
        if "gemini_api_key" not in st.session_state and not st.session_state.get("gemini_key_invalid"):
            st.session_state.gemini_api_key = _resolve_gemini_api_key()
        api_key = st.session_state.get("gemini_api_key", "")

    show_key_prompt = (backend_mode == "Online (Google Gemini)") and (
        not api_key or st.session_state.get("gemini_key_invalid", False)
    )
    show_config_box = show_key_prompt or (backend_mode != "Online (Google Gemini)")

    if show_config_box:
        with st.container(border=True):
            if show_key_prompt:
                if st.session_state.get("gemini_key_error"):
                    st.error(f"La API Key dejó de funcionar o venció: {st.session_state.gemini_key_error}")
                entered_key = st.text_input(
                    "Google Gemini API Key",
                    type="password",
                    placeholder="Pega tu API Key de Google AI Studio y presiona Enter...",
                )
                if entered_key and entered_key.strip():
                    clean_key = entered_key.strip()
                    st.session_state.gemini_api_key = clean_key
                    st.session_state.gemini_key_invalid = False
                    st.session_state.gemini_key_error = ""
                    st.session_state.rag_signature = None
                    _save_persisted_gemini_api_key(clean_key)
                    api_key = clean_key
                else:
                    st.info("Ingresa tu API Key de Gemini una sola vez para activar el agente.")
                    return
            elif backend_mode != "Online (Google Gemini)":
                available_ollama = ["llama3.2:3b", "llama3.2:1b", "qwen2.5:1.5b", "deepseek-r1:1.5b"]
                try:
                    import ollama as _ollama_pkg

                    listed = [
                        m.model for m in _ollama_pkg.list().models
                        if "embed" not in m.model
                    ]
                    if listed:
                        available_ollama = listed
                except Exception:
                    pass

                col_ol1, col_ol2 = st.columns(2)
                with col_ol1:
                    ollama_model = st.selectbox("Modelo LLM (Ollama)", available_ollama, index=0)
                with col_ol2:
                    ollama_embed = st.text_input("Modelo Embeddings (Ollama)", value="nomic-embed-text")
                st.caption("Requiere Ollama corriendo localmente (`ollama serve`).")

    if not DEFAULT_RAG_PDF.exists():
        st.error(f"No se encontró el manual en: {DEFAULT_RAG_PDF}")
        return
    signature = f"circuits_devices|{DEFAULT_RAG_PDF}|{backend_mode}|{ollama_embed}"

    try:
        embeddings, llm = load_rag_backend(backend_mode, api_key, ollama_model, ollama_embed)
        if st.session_state.get("rag_signature") != signature:
            with st.spinner("Indexando Manual de Circuitos y Dispositivos en ChromaDB..."):
                st.session_state.rag_vectorstore = build_vectorstore(
                    pdf_path=DEFAULT_RAG_PDF,
                    embeddings=embeddings,
                )
                st.session_state.rag_signature = signature
                st.session_state.rag_messages = [
                    {
                        "role": "assistant",
                        "content": (
                            "¡Hola! Soy tu asistente RAG especializado exclusivamente en "
                            "**Circuitos y Dispositivos**. ¿Qué deseas consultar del manual?"
                        ),
                    }
                ]
            if show_key_prompt:
                st.rerun()
    except Exception as exc:
        if backend_mode == "Online (Google Gemini)" and _is_api_key_error(exc):
            _clear_persisted_gemini_api_key()
            st.session_state.gemini_api_key = ""
            st.session_state.gemini_key_invalid = True
            st.session_state.gemini_key_error = str(exc)
            st.rerun()
        st.error(f"Error al inicializar el agente RAG: {exc}")
        return

    if "rag_messages" not in st.session_state:
        st.session_state.rag_messages = [
            {
                "role": "assistant",
                "content": (
                    "¡Hola! Soy tu asistente RAG especializado exclusivamente en "
                    "**Circuitos y Dispositivos**. ¿Qué deseas consultar del manual?"
                ),
            }
        ]

    for msg in st.session_state.rag_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    query = st.chat_input("Escribe tu pregunta sobre Circuitos y Dispositivos...")
    if query:
        st.session_state.rag_messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Consultando el manual..."):
                try:
                    res = arnes(query, st.session_state.rag_vectorstore, llm)
                    reply = res["answer"]
                    if res["pages"]:
                        reply += f"\n\n*Páginas consultadas: {', '.join(res['pages'])}*"
                    elif res.get("blocked"):
                        reply += "\n\n*Consulta filtrada por el arnés de dominio (solo Circuitos y Dispositivos).*"
                except Exception as exc:
                    if backend_mode == "Online (Google Gemini)" and _is_api_key_error(exc):
                        _clear_persisted_gemini_api_key()
                        st.session_state.gemini_api_key = ""
                        st.session_state.gemini_key_invalid = True
                        st.session_state.gemini_key_error = str(exc)
                        st.rerun()
                    reply = f"Error al consultar el agente: {exc}"
                st.markdown(reply)
        st.session_state.rag_messages.append({"role": "assistant", "content": reply})


def main():
    with st.container(border=True):
        module = st.radio(
            "Módulo activo",
            [
                "Módulos 1 y 2 · Clasificador MNIST",
                "Módulo 3 · Regresión No Lineal (Coseno)",
                "Módulo 4 · Series de Tiempo (RNN / LSTM / GRU)",
                "Módulo 5 · Agente RAG (PDF + Arnés)",
            ],
            horizontal=True,
        )

    if module == "Módulo 3 · Regresión No Lineal (Coseno)":
        render_cosine_regression_module()
        return
    if module == "Módulo 4 · Series de Tiempo (RNN / LSTM / GRU)":
        render_time_series_module()
        return
    if module == "Módulo 5 · Agente RAG (PDF + Arnés)":
        render_rag_module()
        return

    st.title("Clasificador de Dígitos MNIST")
    st.caption("Teoría de Aprendizaje de Máquinas (TAM) · Comparación entre Red Densa (MLP) y Red Convolucional (CNN 2D)")

    is_cnn, uploaded_file = render_controls()
    model = load_keras_model(MODEL_CONV_PATH if is_cnn else MODEL_DENSE_PATH)

    if uploaded_file is None:
        st.info("Selecciona una imagen o captura un dígito con la cámara en el panel superior para ejecutar la clasificación.")
        return

    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    cv_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if cv_img is None:
        st.error("No se pudo decodificar la imagen.")
        return

    digit_item, bin_img = preprocess_opencv_single_digit(cv_img)
    if digit_item is None:
        st.warning("No se detectó un dígito claro. Intenta con una imagen de mayor contraste.")
        return

    canvas_float = digit_item["canvas"].astype(np.float32)
    model_input = canvas_float.reshape(1, 28, 28, 1) if is_cnn else canvas_float.reshape(1, 784)

    pred_probs = model.predict(model_input, verbose=0)[0]
    pred_digit = int(np.argmax(pred_probs))
    conf = float(pred_probs[pred_digit]) * 100

    annotated_img = cv_img.copy()
    x, y, w, h = digit_item["box"]
    cv2.rectangle(annotated_img, (x, y), (x + w, y + h), (0, 220, 0), 3)
    cv2.putText(
        annotated_img,
        f"{pred_digit} ({conf:.1f}%)",
        (x, max(25, y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 220, 0),
        2,
    )

    render_kpi_strip(pred_digit, conf, is_cnn)

    tab_pred, tab_cv, tab_cnn = st.tabs([
        "📊 Predicción y Probabilidades",
        "🔬 Pipeline OpenCV",
        "🧠 Inspección CNN",
    ])

    with tab_pred:
        render_prediction_tab(annotated_img, pred_probs)

    with tab_cv:
        render_opencv_tab(annotated_img, bin_img, digit_item["canvas"], pred_digit)

    with tab_cnn:
        render_cnn_tab(model, model_input, is_cnn)


if __name__ == "__main__":
    main()
