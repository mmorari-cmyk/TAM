import streamlit as st

from etapas.etapa_1_ingesta import INDEX_PATH, load_all_vacancies, load_json_list
from etapas.tema_ui import apply_corporate_theme, render_hero_banner, render_sidebar_brand


def render_home_page() -> None:
    """Render the executive landing page explaining problem, solution, architecture, and credits."""
    apply_corporate_theme()
    render_hero_banner(
        title="Plataforma Inteligente de Selección y Evaluación Técnica",
        subtitle=(
            "Automatizamos el filtrado de hojas de vida, medimos afinidad e incertidumbre con Machine Learning "
            "y validamos criterio real anti-IA para entregar al Jefe solo los mejores finalistas. "
            "Presentado por: Juan Diego Restrepo, Stefania García y Nathalia Mora."
        ),
        badge="SOLUCIÓN EMPRESARIAL DE TALENTO · TAM",
    )

    vacancies = load_all_vacancies()
    active_count = sum(1 for v in vacancies if v.get("estado") == "activa")
    valid_vacancy_ids = {v.get("vacante_id") for v in vacancies}
    total_apps = sum(
        1 for e in load_json_list(INDEX_PATH) if e.get("vacante_id") in valid_vacancy_ids
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Vacantes Activas", active_count)
    col2.metric("Vacantes Registradas", len(vacancies))
    col3.metric("Hojas de Vida Procesadas", total_apps)

    st.divider()

    prob_col, sol_col = st.columns(2)
    with prob_col:
        with st.container(border=True):
            st.markdown("### El Problema y la Necesidad")
            st.write(
                "- **Saturación en selección:** revisar cientos de hojas de vida manualmente consume horas y genera sesgos.\n"
                "- **Filtros ciegos:** comparar solo palabras clave descarta talento con potencial o deja pasar CVs inflados.\n"
                "- **Trampa con IA en pruebas:** las evaluaciones teóricas tradicionales permiten copiar respuestas con ChatGPT sin demostrar criterio real."
            )
    with sol_col:
        with st.container(border=True):
            st.markdown("### Qué Resuelve Nuestra Plataforma")
            st.write(
                "- **Velocidad y objetividad:** transforma PDFs de vacantes y CVs a Markdown estructurado para compararlos matemáticamente.\n"
                "- **Certeza e interpretabilidad (XAI):** combina Red Neuronal (afinidad) + Random Forest (incertidumbre) para explicar cada decisión.\n"
                "- **Cero carga operativa para el Jefe:** el gerente sube la vacante y recibe únicamente un tablero limpio con finalistas verificados."
            )

    st.subheader("¿Cómo Funciona? Arquitectura en 5 Etapas")
    s1, s2, s3 = st.columns(3)
    with s1:
        with st.container(border=True):
            st.markdown("#### 1. Vacante e Ingesta (Etapas 0–1)")
            st.write(
                "El Jefe publica la vacante en PDF. Los candidatos o el equipo cargan hojas de vida (individuales o en lote) "
                "y el sistema las convierte a Markdown limpio."
            )
    with s2:
        with st.container(border=True):
            st.markdown("#### 2. Núcleo ML + XAI (Etapa 2)")
            st.write(
                "Construye la matriz normalizada `X`, calcula probabilidad de ajuste con **Keras (sigmoide)**, "
                "mide incertidumbre con **Random Forest** y genera preguntas XAI sobre brechas."
            )
    with s3:
        with st.container(border=True):
            st.markdown("#### 3. Filtro Práctico Anti-IA (Etapa 3)")
            st.write(
                "Evalúa criterio real adaptado a la vacante: diagrama técnico del incidente, selección de diagnóstico "
                "y orden de pasos de ingeniería en **35 segundos**, más preguntas rápidas."
            )

    s4, s5 = st.columns(2)
    with s4:
        with st.container(border=True):
            st.markdown("#### 4. Juicio Situacional y Ética (Etapa 4 · SJT)")
            st.write(
                "Enfrenta al candidato a dilemas reales de calidad, cumplimiento y honestidad técnica propios del cargo "
                "(sin preguntas genéricas)."
            )
    with s5:
        with st.container(border=True):
            st.markdown("#### 5. Tablero Ejecutivo Final (Etapa 5)")
            st.write(
                "Consolida Nota ML, Incertidumbre, Diagnóstico Práctico, SJT, Veredicto Final y una **pregunta trampa** "
                "lista para validar al candidato en entrevista."
            )

    st.info("**Presentado por:** Juan Diego Restrepo · Stefania García · Nathalia Mora")

    st.page_link(
        "pages/1_Etapa_1_Vacantes_y_CVs.py",
        label="Comenzar: Ir a Gestión de Vacantes y Hojas de Vida →",
        icon="📄",
    )


def main() -> None:
    """Configure custom sidebar navigation without showing 'app'."""
    st.set_page_config(
        page_title="Plataforma de Selección de Talento — TAM",
        layout="wide",
    )
    render_sidebar_brand()
    home_page = st.Page(render_home_page, title="Inicio", icon="🏠", default=True)
    ingest_page = st.Page(
        "pages/1_Etapa_1_Vacantes_y_CVs.py",
        title="Vacantes y Hojas de Vida",
        icon="📄",
    )
    eval_page = st.Page(
        "pages/2_Etapa_2_Filtro_ML.py",
        title="Evaluación Técnica (TAM)",
        icon="📊",
    )
    candidate_eval_page = st.Page(
        "pages/3_Etapa_3_4_Pruebas.py",
        title="Evaluación Candidato (3 y 4)",
        icon="🛠️",
    )
    board_page = st.Page(
        "pages/4_Etapa_5_Tablero_Jefe.py",
        title="Tablero Final",
        icon="✅",
    )
    st.navigation([home_page, ingest_page, eval_page, candidate_eval_page, board_page]).run()


if __name__ == "__main__":
    main()
