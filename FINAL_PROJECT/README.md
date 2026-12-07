# Plataforma Inteligente de Selección y Evaluación Técnica — TAM

**Presentado por:** Juan Diego Restrepo, Stefania García y Nathalia Mora  
**Materia:** Teoría del Aprendizaje de Máquinas (TAM) — Universidad Nacional de Colombia

---

## Estructura del Proyecto

```text
FINAL_PROJECT/
├── app.py                              # Portada ejecutiva y navegación principal
├── requirements.txt                    # Dependencias para ejecución local y en la nube
├── skill_evaluador.md                  # Reglas e instrucciones del agente evaluador
├── etapas/
│   ├── etapa_1_ingesta.py              # Etapas 0–1: PDF → Markdown y extracción de metadatos
│   ├── etapa_2_modelo_ml.py            # Etapa 2: Matriz X, Keras (sigmoide), Random Forest y XAI
│   ├── etapa_3_4_pruebas.py            # Etapas 3–4: SVG dinámico, 35s, MCQ, SJT y Tablero
│   ├── invitaciones.py                 # Tokens, PIN de 6 dígitos y despacho de invitaciones
│   └── tema_ui.py                      # Estilos CSS y componentes visuales corporativos
├── pages/
│   ├── 1_Etapa_1_Vacantes_y_CVs.py     # Publicación de vacante y carga individual/masiva de CVs
│   ├── 2_Etapa_2_Filtro_ML.py          # Ranking ML, incertidumbre y explicabilidad (XAI)
│   ├── 3_Etapa_3_4_Pruebas.py          # Prueba visual + MCQ (3 opciones, 35s) + SJT
│   └── 4_Etapa_5_Tablero_Jefe.py       # Tablero ejecutivo final para el Jefe (clave: 7777)
├── data/
│   ├── modelos/                        # Pesos persistidos (Keras .keras y Random Forest .joblib)
│   └── vacantes/                       # Vacantes registradas (vacante.md / vacante.json)
└── documentacion/                      # Vacantes de ejemplo y hojas de vida de prueba
```

---

## 1. Ejecución en Local (con Ollama)

En entorno local el sistema usa **Ollama** (`nomic-embed-text` para embeddings y `llama3.2:1b` para traducción bilingüe, casos visuales y preguntas).

**Cada vez que reinicies tu computador**, corré estas 3 líneas para prender el servidor local y abrir `http://localhost:8501`:

```bash
sudo systemctl start ollama
source /home/nathalia/.venvs/tam_rag/bin/activate
cd /home/nathalia/Documentos/PROYECTO-FINAL_TAM && streamlit run app.py
```

*(Solo la primera vez en un computador nuevo instalás dependencias con `pip install -r requirements.txt` después de activar el entorno virtual).*

---

    ## 2. Ejecución Online (Streamlit Community Cloud + Gemini API)
                                                                             
    En la nube, como no corre Ollama local, la app detecta automáticamente
    `GEMINI_API_KEY` (o usa sus respaldos locales determinísticos `TF-IDF +  
    SVD` si no hay clave).                                                   
    
    1. Ir a https://share.streamlit.io → **Create app** → **Deploy a public
    app from GitHub**.                                                       
    2. Configurar:    
       - **Repository:** `mmorari-cmyk/TAM`
       - **Branch:** `main`
       - **Main file path:** `FINAL_PROJECT/app.py`
    3. En **App settings → Secrets**, agregar tu API key de Google AI Studio:
       ```toml
       GEMINI_API_KEY = "tu_api_key_aqui" 
  
  4. Guardar cambios (Save changes) y abrir el enlace público: finalproject-
  6kolhfb6xjcixqxpzkvzfq.streamlit.app
  https://finalproject-6kolhfb6xjcixqxpzkvzfq.streamlit.app/.


## 3. Flujo Git para Actualizar el Repositorio

```bash
cd /home/nathalia/TAM

# Ver estado de archivos modificados
git status

# Agregar cambios y crear commit convencional
git add FINAL_PROJECT
git commit -m "feat(final-project): update project files"

# Sincronizar cambios remotos antes de subir
git pull --rebase origin main

# Subir a GitHub
git push origin main
```
