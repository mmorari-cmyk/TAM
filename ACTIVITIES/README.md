# Enlace Streamlit — Trabajo en Grupo (Jair Telpiz & Nathalia Mora)

Este documento enlaza la aplicación desplegada en **Streamlit Community Cloud** y el repositorio de nuestro trabajo en grupo para **Teoría de Aprendizaje de Máquinas (TAM) — Universidad Nacional de Colombia**.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://jairt20-tam-2026-2-streamlit-app-82vlb5.streamlit.app)

---

## Integrantes

- **Hernan Jair Telpiz Cuaran**
- **Marlyn Nathalia Mora Riascos**

---

## Enlaces del Proyecto Grupal (Jair Telpiz)

- **Aplicación en vivo (Streamlit Cloud):** [Abrir Proyecto TAM en Streamlit](https://jairt20-tam-2026-2-streamlit-app-82vlb5.streamlit.app)
- **Repositorio GitHub:** [JairT20/TAM-2026-2 — clasificador_mnist](https://github.com/JairT20/TAM-2026-2/tree/main/actividades/clasificador_mnist)
- **Cuaderno de referencia:** [ministcode.ipynb](https://github.com/JairT20/TAM-2026-2/blob/main/actividades/clasificador_mnist/ministcode.ipynb)

---

## Módulos Integrados en la App Grupal

| Módulo | Objetivo | Tecnología / Modelos |
| :--- | :--- | :--- |
| **1. MNIST Densa (MLP)** | Clasificación de dígitos manuscritos (`0–9`) | Keras + OpenCV (`mnist_model.keras`) |
| **2. MNIST CNN 2D** | Clasificación espacial e inspección de filtros y *feature maps* | `Conv2D` + `MaxPooling2D` (`mnist_model_conv.keras`) |
| **3. Regresión Coseno** | Aproximación no lineal continua de $y = \cos(2\pi f x)$ | Red `3×64 selu` (`modelos/modelo_coseno_regresion.keras`) |
| **4. Series de Tiempo** | Pronóstico multi-paso (1000 → 200) sobre tendencia + estacionalidad + ruido | DNN, CNN 1D, SimpleRNN, LSTM, GRU |
| **5. Agente RAG Dual** | Consulta sobre PDF con Skill y Arnés de dominio | LangChain `AgentExecutor` + ChromaDB (Online Gemini / Local Ollama) |

---

📌 Toda la información y código fuente están disponibles en [`clasificador_mnist`](./clasificador_mnist) y la visualización en Streamlit:
👉 [Abrir aplicación en Streamlit](https://y4lkprdikorh6qsqxutdo6.streamlit.app/)
