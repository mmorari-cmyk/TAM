"""Streamlit application for MNIST classification (Dense MLP and 2D CNN) with OpenCV preprocessing."""

from pathlib import Path
import cv2
import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_DENSE_PATH = BASE_DIR / "mnist_model.keras"
MODEL_CONV_PATH = BASE_DIR / "mnist_model_conv.keras"

st.set_page_config(
    page_title="TAM - Clasificador MNIST (Densa & CNN)",
    page_icon="🔢",
    layout="wide",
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


def render_cnn_inspection(model, model_input):
    """Display learned 3x3 filters and intermediate feature maps for Conv2D layers."""
    st.markdown("---")
    st.subheader("Inspección Convolucional: Filtros y Feature Maps")
    conv_layers = [
        layer for layer in model.layers
        if isinstance(layer, keras.layers.Conv2D)
    ]
    if not conv_layers:
        return

    with st.expander("Ver Filtros (Kernels) y Mapas de Características", expanded=True):
        tab_filt, tab_c1, tab_c2 = st.tabs([
            "Filtros Aprendidos (conv1)",
            "Feature Maps - Capa 1 (32 mapas)",
            "Feature Maps - Capa 2 (64 mapas)",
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
            st.caption(f"32 mapas de {y_c1.shape[1]}x{y_c1.shape[2]} píxeles")
            fig_c1, axes = plt.subplots(4, 8, figsize=(10, 5))
            for idx, ax in enumerate(axes.flat):
                if idx < y_c1.shape[-1]:
                    ax.imshow(y_c1[0, :, :, idx], cmap="gray")
                ax.axis("off")
            fig_c1.tight_layout()
            st.pyplot(fig_c1)
            plt.close(fig_c1)

        if len(conv_layers) > 1:
            with tab_c2:
                model_c2 = keras.Model(inputs=model.inputs, outputs=conv_layers[1].output)
                y_c2 = model_c2.predict(model_input, verbose=0)
                st.caption(f"64 mapas de {y_c2.shape[1]}x{y_c2.shape[2]} píxeles (tras MaxPooling)")
                fig_c2, axes = plt.subplots(8, 8, figsize=(10, 10))
                for idx, ax in enumerate(axes.flat):
                    if idx < y_c2.shape[-1]:
                        ax.imshow(y_c2[0, :, :, idx], cmap="gray")
                    ax.axis("off")
                fig_c2.tight_layout()
                st.pyplot(fig_c2)
                plt.close(fig_c2)


def main():
    st.title("Clasificador de Dígitos MNIST (Módulos 1 & 2)")
    st.caption("Teoría de Aprendizaje de Máquinas (TAM) — Red Densa (MLP) vs Red Convolucional (CNN 2D)")

    st.sidebar.header("Arquitectura del Modelo")
    model_choice = st.sidebar.selectbox(
        "Seleccionar Red:",
        [
            "Convolucional (CNN - 2 Conv [32, 64])",
            "Densa (MLP - Capas Ocultas [64, 64])",
        ],
        index=0,
    )
    is_cnn = "CNN" in model_choice
    model = load_keras_model(MODEL_CONV_PATH if is_cnn else MODEL_DENSE_PATH)

    st.sidebar.header("Opciones de Entrada")
    input_mode = st.sidebar.radio("Fuente de Imagen:", ["Subir Foto de Cuaderno", "Tomar Foto con Cámara"])
    if input_mode == "Subir Foto de Cuaderno":
        uploaded_file = st.sidebar.file_uploader("Elegí una imagen (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"])
    else:
        uploaded_file = st.sidebar.camera_input("Capturá el dígito con tu cámara")

    if uploaded_file is None:
        st.info("Subí una foto o tomá una con la cámara desde la barra lateral para probar el modelo.")
        return

    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    cv_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if cv_img is None:
        st.error("No se pudo decodificar la imagen.")
        return

    digit_item, bin_img = preprocess_opencv_single_digit(cv_img)
    if digit_item is None:
        st.warning("No se detectó un dígito claro. Probá con mayor contraste.")
        return

    canvas_float = digit_item["canvas"].astype(np.float32)
    model_input = canvas_float.reshape(1, 28, 28, 1) if is_cnn else canvas_float.reshape(1, 784)

    pred_probs = model.predict(model_input, verbose=0)[0]
    pred_digit = int(np.argmax(pred_probs))
    conf = float(pred_probs[pred_digit]) * 100

    annotated_img = cv_img.copy()
    x, y, w, h = digit_item["box"]
    cv2.rectangle(annotated_img, (x, y), (x + w, y + h), (0, 220, 0), 3)
    cv2.putText(annotated_img, f"{pred_digit} ({conf:.1f}%)", (x, max(25, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 0), 2)

    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("Dígito Detectado", f"{pred_digit}")
    col_m2.metric("Confianza", f"{conf:.1f}%")
    col_m3.metric("Arquitectura Activa", "CNN 2D" if is_cnn else "MLP Densa")

    st.markdown("---")
    col1, col2, col3 = st.columns([1.2, 1, 1])
    col1.subheader("1. Detección Original")
    col1.image(cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB), use_container_width=True)
    col2.subheader("2. Máscara OpenCV")
    col2.image(bin_img, use_container_width=True, caption="Binarización")
    col3.subheader("3. Entrada 28x28")
    col3.image(digit_item["canvas"], width=220, caption=f"Centrado por masa ({pred_digit})")

    st.subheader("Distribución de Probabilidades (0 al 9)")
    df_probs = pd.DataFrame({"Dígito": [str(d) for d in range(10)], "Probabilidad (%)": pred_probs * 100})
    st.bar_chart(df_probs.set_index("Dígito"))

    if is_cnn:
        render_cnn_inspection(model, model_input)


if __name__ == "__main__":
    main()
