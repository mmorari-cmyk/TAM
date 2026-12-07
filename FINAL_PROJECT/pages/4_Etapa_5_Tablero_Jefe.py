import streamlit as st

from etapas.etapa_3_4_pruebas import build_consolidated_board
from etapas.etapa_1_ingesta import INDEX_PATH, load_all_vacancies, load_json_list
from etapas.tema_ui import apply_corporate_theme, render_hero_banner


def _require_boss_login() -> bool:
    """Protect the executive board behind Boss Portal password authentication."""
    if st.session_state.get("boss_authenticated", False):
        return True
    st.subheader("Acceso restringido — Portal Jefe")
    with st.form("boss_board_login"):
        password = st.text_input("Contraseña", type="password")
        submitted = st.form_submit_button("Ingresar")
    if submitted:
        if password == "7777":
            st.session_state["boss_authenticated"] = True
            st.rerun()
        else:
            st.error("Contraseña incorrecta.")
    return False


def main() -> None:
    """Render Stage 5: Finalists-only executive decision board for hiring managers."""
    try:
        st.set_page_config(page_title="Tablero Final — TAM", layout="wide")
    except st.errors.StreamlitAPIException:
        pass

    apply_corporate_theme()
    render_hero_banner(
        title="Tablero Consolidado de Finalistas",
        subtitle="Muestra únicamente a los candidatos que aprobaron las Etapas 2, 3 y 4, listos para decisión del Jefe.",
        badge="ETAPA 5 · FINALISTAS",
    )

    if not _require_boss_login():
        return

    vacancies = load_all_vacancies()
    if not vacancies:
        st.info("No hay vacantes registradas.")
        return

    vacancy_options = {f"{v['cargo']} ({v['vacante_id']})": v for v in vacancies}
    selected_label = st.selectbox("Seleccione la vacante", options=list(vacancy_options.keys()))
    vacancy_id = vacancy_options[selected_label]["vacante_id"]

    total_applicants = sum(1 for e in load_json_list(INDEX_PATH) if e.get("vacante_id") == vacancy_id)
    finalists = build_consolidated_board(vacancy_id, finalists_only=True)
    recommended = sum(1 for r in finalists if r["Veredicto Final"] == "Recomendado para Contratación")

    m1, m2, m3 = st.columns(3)
    m1.metric("Postulantes Totales", total_applicants)
    m2.metric("Finalistas Aptos", len(finalists))
    m3.metric("Recomendados para Contratación", recommended)

    if not finalists:
        st.info("Aún no hay candidatos que hayan completado y aprobado las Etapas 2, 3 y 4 en esta vacante.")
        return

    st.subheader("Candidatos Finalistas")
    display_rows = [{k: v for k, v in r.items() if k != "postulacion_id"} for r in finalists]
    st.dataframe(display_rows, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
