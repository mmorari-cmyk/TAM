# STREAMLIT FINAL — TAM (Proyecto Unificado)

Aplicación web en **Streamlit** con 5 módulos (**DENSAS, CNN 2D, REGRESIÓN, SERIES DE TIEMPO y AGENTES**) y cuaderno unificado (`TAM_Proyecto_Unificado.ipynb`) para **Teoría de Aprendizaje de Máquinas (TAM)**.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://y4lkprdikorh6qsqxutdo6.streamlit.app/)

- **Demo en vivo (este repositorio):** [Abrir en Streamlit](https://y4lkprdikorh6qsqxutdo6.streamlit.app/)
- **Enlace Streamlit del compañero de grupo (Jair Telpiz):** Ver [STREAMLIT_JAIR.md](STREAMLIT_JAIR.md)

---

## Integrantes del Grupo

- **Marlyn Nathalia Mora Riascos** (`mmorari-cmyk/TAM`)
- **Hernan Jair Telpiz Cuaran** (`JairT20/TAM-2026-2`)

---

## Contenido del Cuaderno Unificado (`TAM_Proyecto_Unificado.ipynb`)

1. **Sección 1 — MNIST Red Densa (MLP):** Entrada vectorizada de `784` píxeles (`mnist_model.keras`, capas `[64, 64]`).
2. **Sección 2 — MNIST Red Convolucional (CNN 2D):** Dos bloques `Conv2D` + `MaxPooling2D` (`[32, 64]`) con visualización de filtros aprendidos y *feature maps* (`mnist_model_conv.keras`).
3. **Sección 3 — Regresión No Lineal (Coseno):** Red `3×64 selu` para aproximar $y = \cos(2\pi f x)$ (`modelos/modelo_coseno_regresion.keras`).
4. **Sección 4 — Series de Tiempo Complejas:** Comparación entre **DNN, CNN 1D, SimpleRNN, LSTM y GRU** (predicción directa y simulación autorregresiva recursiva).
5. **Sección 5 — Agente RAG Dual Generalizado:** LangChain `AgentExecutor` + ChromaDB con soporte Online (Gemini) / Local (Ollama), `skill.md` y **Arnés de dominio (`arnes`)** adaptable a cualquier PDF.

---

## Ejecución y Despliegue

- **Local:** `.venv/bin/streamlit run app_streamlit.py`
- **Streamlit Cloud:** Repo `mmorari-cmyk/TAM` · Rama `main` · Archivo `ACTIVITIES/clasificador_mnist/app_streamlit.py`
