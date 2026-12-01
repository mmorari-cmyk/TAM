# Clasificador MNIST — TAM

App en **Streamlit** para clasificar dígitos (`0–9`) usando **OpenCV** y **Keras / TensorFlow**.

- **Demo en vivo:** [Abrir en Streamlit]([https://altium-pcb-designs-pquqbygyuryd3vngd2m59r.streamlit.app](https://y4lkprdikorh6qsqxutdo6.streamlit.app/))
- **Modelos:** Red Densa MLP (`mnist_model.keras`, `55,050` params) y CNN 2D (`mnist_model_conv.keras`, `50,186` params).

## Archivos

- `app_streamlit.py`: Interfaz Streamlit y preprocesamiento OpenCV.
- `train_mnist.py`: Entrenamiento y evaluación.
- `requirements.txt`: Dependencias.

## Ejecución y despliegue

- **Local:** `.venv/bin/streamlit run app_streamlit.py`
- **Streamlit Cloud:** Repo `mmorari-cmyk/TAM` · Rama `main` · Archivo `ACTIVITIES/clasificador_mnist/app_streamlit.py`
