# Plataforma Inteligente de Selección y Evaluación Técnica — TAM

**Presentado por:** Juan Diego Restrepo, Stefania García y Nathalia Mora  
**Materia:** Teoría del Aprendizaje de Máquinas (TAM) — Universidad Nacional de Colombia  
**Aplicación en vivo:** [Abrir en Streamlit](https://finalproject-6kolhfb6xjcixqxpzkvzfq.streamlit.app/)

---

## Estructura del Proyecto (explicado fácil)

Imagina que esta app es una **fábrica inteligente de contratación** con varias oficinas conectadas:

```text
FINAL_PROJECT/
├── app.py                              # La puerta de entrada principal de la aplicación
├── requirements.txt                    # La lista de herramientas que necesita el computador para funcionar
├── skill_evaluador.md                  # El manual de reglas que sigue el robot evaluador
├── etapas/                             # El "cerebro" donde ocurre toda la magia (no se ve en pantalla)
│   ├── etapa_1_ingesta.py              # Lee los PDFs de las hojas de vida y los convierte en texto ordenado
│   ├── etapa_2_modelo_ml.py            # Compara cada CV con el puesto usando Inteligencia Artificial
│   ├── etapa_3_4_pruebas.py            # Crea los dibujos, preguntas de tiempo (35s) y casos prácticos
│   ├── invitaciones.py                 # Genera códigos secretos (PIN de 6 dígitos) para invitar candidatos
│   └── tema_ui.py                      # Pone los colores, botones y diseño bonito de la página
├── pages/                              # Las "pantallas" que ve la persona en el navegador
│   ├── 1_Etapa_1_Vacantes_y_CVs.py     # Pantalla 1: donde se publica el empleo y se suben las hojas de vida
│   ├── 2_Etapa_2_Filtro_ML.py          # Pantalla 2: donde la IA califica y explica quién encaja mejor
│   ├── 3_Etapa_3_4_Pruebas.py          # Pantalla 3: donde el candidato hace su examen práctico
│   └── 4_Etapa_5_Tablero_Jefe.py       # Pantalla 4: el resumen final secreto para el Jefe (clave: 7777)
├── data/                               # El "archivador" donde se guarda todo para no perderlo
│   ├── modelos/                        # Los "cerebros ya entrenados" de la IA listos para usar
│   └── vacantes/                       # Las ofertas de trabajo guardadas
└── documentacion/                      # Carpeta con ejemplos de empleos y hojas de vida para probar
```

### ¿Cómo trabajan juntas estas carpetas?
1. **`pages/`** es lo que ves y tocas en la pantalla (los botones y formularios).
2. **`etapas/`** es lo que hace el trabajo pesado por detrás (leer PDFs, calcular puntajes, armar exámenes).
3. **`data/`** guarda los resultados y los modelos entrenados para no empezar de cero cada vez.
4. **`documentacion/`** tiene los datos reales con los que se entrenó y se prueba el sistema.

---

## ¿Cómo funciona el Modelo de IA? (Etapa 2)

En lugar de leer las hojas de vida "a ojo", el sistema convierte cada CV y la vacante en **4 números** (entre `0` y `1`):

1. **Similitud global:** qué tanto se parece el CV completo a la vacante (usando embeddings de Ollama en local o Gemini en la nube).
2. **Similitud por secciones:** qué tanto coincide el CV con cada bloque o requisito específico de la vacante.
3. **Cobertura de términos:** qué porcentaje de las palabras clave de la vacante aparecen en el CV.
4. **Profundidad del CV:** qué tan detallado es el CV según su extensión (normalizado respecto a `450` palabras).

Con esos 4 números trabajan **dos modelos entrenados** sobre `600` pares reales construidos a partir de `documentacion/UpdatedResumeDataSet.csv`:

* **Red Neuronal (Keras — `keras_afinidad.keras`):** una red sencilla (`4 → 16 ReLU → Dropout 0.15 → 1 Sigmoide`) que predice la **probabilidad de afinidad** (`0%` a `100%`) para armar el ranking y filtrar quién supera el umbral mínimo (por defecto `70%`). *Accuracy de validación: `0.9333`.*
* **Bosque Aleatorio (Random Forest — `rf_incertidumbre.joblib`):** `50` árboles de decisión (`max_depth=4`) que votan en paralelo para medir la **incertidumbre** (qué tanto discrepan entre sí). Si un candidato no alcanza el umbral pero tiene incertidumbre alta, no se descarta: pasa a la **Etapa 3** para demostrar su nivel en las pruebas prácticas. *Accuracy de validación: `0.925`.*

Además, el módulo genera **explicabilidad (XAI)** mostrando qué requisitos cumplió el candidato, cuáles le faltaron y preguntas sugeridas para la entrevista.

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

En la nube, como no corre Ollama local, la app detecta automáticamente `GEMINI_API_KEY` (y si ningún motor de embeddings está disponible o falla, muestra una notificación en pantalla).

1. Ir a [share.streamlit.io](https://share.streamlit.io) → **Create app** → **Deploy a public app from GitHub**.
2. Configurar:
   - **Repository:** `mmorari-cmyk/TAM`
   - **Branch:** `main`
   - **Main file path:** `FINAL_PROJECT/app.py`
3. En **App settings → Secrets**, agregar tu API key de Google AI Studio:
   ```toml
   GEMINI_API_KEY = "tu_api_key_aqui"
   ```
4. Guardar cambios (*Save changes*) y abrir el enlace público: [finalproject-6kolhfb6xjcixqxpzkvzfq.streamlit.app](https://finalproject-6kolhfb6xjcixqxpzkvzfq.streamlit.app/).

---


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
