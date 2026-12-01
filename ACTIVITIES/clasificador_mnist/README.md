# Clasificador MNIST — Módulos 1 y 2 (TAM)

Aplicación web en **Streamlit** para clasificación de dígitos manuscritos (`0–9`) utilizando **OpenCV** y dos arquitecturas en **Keras / TensorFlow**:

- **Módulo 1 — Red Densa (MLP):** Entrada vectorizada de `784` píxeles (`mnist_model.keras`, `55,050` parámetros).
- **Módulo 2 — Red Convolucional (CNN 2D):** Dos bloques `Conv2D` + `MaxPooling2D` con visualización de filtros aprendidos y *feature maps* (`mnist_model_conv.keras`, `50,186` parámetros).

## Archivos del módulo

- `app_streamlit.py`: Interfaz interactiva en Streamlit con preprocesamiento OpenCV.
- `train_mnist.py`: Script de entrenamiento y evaluación de ambos modelos.
- `mnist_model.keras`: Pesos entrenados de la Red Densa.
- `mnist_model_conv.keras`: Pesos entrenados de la CNN 2D.
- `requirements.txt`: Dependencias para ejecución local o en Streamlit Cloud.

## Ejecución local

```bash
.venv/bin/streamlit run app_streamlit.py
```

## Despliegue en Streamlit Community Cloud

1. Ingresar a [share.streamlit.io](https://share.streamlit.io) con GitHub.
2. Seleccionar el repositorio `mmorari-cmyk/TAM`, rama `main`.
3. Indicar como archivo principal: `ACTIVITIES/clasificador_mnist/app_streamlit.py`.
