import json
import streamlit as st

from etapas.etapa_2_modelo_ml import evaluate_vacancy_candidates
from etapas.etapa_1_ingesta import DATA_DIR, INDEX_PATH, load_all_vacancies, load_json_list
from etapas.invitaciones import load_invitations
from etapas.tema_ui import apply_corporate_theme, render_hero_banner


def load_saved_evaluations(vacancy_id: str) -> list[dict]:
    """Load previously computed evaluacion_tam.json files for a vacancy."""
    index_entries = load_json_list(INDEX_PATH)
    loaded: list[dict] = []
    for entry in index_entries:
        if entry.get("vacante_id") != vacancy_id:
            continue
        eval_path = DATA_DIR / "postulaciones" / entry["postulacion_id"] / "evaluacion_tam.json"
        if eval_path.is_file():
            loaded.append(json.loads(eval_path.read_text(encoding="utf-8")))
    loaded.sort(key=lambda item: item.get("afinidad", 0.0), reverse=True)
    return loaded


def main() -> None:
    """Render Stage 2: TAM mathematical filtering (.md vs .md) with Keras and XAI."""
    try:
        st.set_page_config(page_title="Evaluación Técnica — TAM", layout="wide")
    except st.errors.StreamlitAPIException:
        pass

    apply_corporate_theme()
    render_hero_banner(
        title="Evaluación Matemática de Afinidad e Incertidumbre",
        subtitle="Comparación semántica directa vacante.md vs. cv.md con Red Neuronal (Keras) y Random Forest",
        badge="ETAPA 2 · NÚCLEO TAM",
    )

    vacancies = load_all_vacancies()
    if not vacancies:
        st.info("No hay vacantes registradas. Publique una primero en Vacantes y Hojas de Vida.")
        return

    vacancy_options = {f"{v['cargo']} ({v['vacante_id']})": v for v in vacancies}
    selected_label = st.selectbox(
        "Seleccione la vacante a evaluar",
        options=list(vacancy_options.keys()),
    )
    selected_vacancy = vacancy_options[selected_label]
    vacancy_id = selected_vacancy["vacante_id"]
    current_threshold = float(selected_vacancy.get("umbral_minimo", 0.70))
    st.caption(f"Umbral mínimo configurado por el Jefe para avanzar al Filtro 2: **{current_threshold}**")

    if st.button("Ejecutar Evaluación TAM (.md vs .md)", type="primary"):
        try:
            with st.spinner("Calculando matriz X, afinidad en Keras e incertidumbre en Random Forest..."):
                results, backend = evaluate_vacancy_candidates(vacancy_id)
        except RuntimeError as exc:
            st.toast(f"Fallo en embeddings: {exc}", icon="⚠️")
            st.error(f"No se pudo completar la evaluación porque falló el motor de embeddings: {exc}")
        else:
            if not results:
                st.warning("No hay hojas de vida cargadas para esta vacante.")
            else:
                st.success(f"Evaluación completada para {len(results)} candidatos ({backend}).")

    evaluations = load_saved_evaluations(vacancy_id)
    if not evaluations:
        st.info("Presione el botón superior para evaluar a los candidatos de esta vacante.")
        return

    approved = sum(1 for e in evaluations if e["veredicto_filtro_1"] == "aprobado_filtro_1")
    review = sum(
        1 for e in evaluations if e["veredicto_filtro_1"] in ("pasa_por_incertidumbre", "revision_manual")
    )
    rejected = sum(1 for e in evaluations if e["veredicto_filtro_1"] == "descartado_filtro_1")

    m1, m2, m3 = st.columns(3)
    m1.metric("Pasan Directo al Filtro 3", approved)
    m2.metric("Pasan a Filtro 3 (Duda / Incertidumbre)", review)
    m3.metric("Descartados", rejected)

    st.subheader("Ranking de Candidatos")
    table_rows = [
        {
            "Candidato": e["nombre"],
            "Correo": e.get("correo", "") or "—",
            "Teléfono": e.get("telefono", "") or "—",
            "Afinidad (%)": round(e["afinidad"] * 100, 1),
            "Incertidumbre": round(e["incertidumbre"], 3),
            "Veredicto": e["veredicto_filtro_1"],
            "Términos clave encontrados": ", ".join(e["xai"]["terminos_coincidentes"][:6]),
        }
        for e in evaluations
    ]
    st.dataframe(table_rows, width="stretch", hide_index=True)

    st.subheader("Explicabilidad (XAI) por Candidato")
    preview_map = {f"{e['nombre']} ({round(e['afinidad'] * 100, 1)}%)": e for e in evaluations[:50]}
    chosen_key = st.selectbox("Inspeccionar detalle XAI", options=list(preview_map.keys()))
    chosen = preview_map[chosen_key]
    xai = chosen["xai"]

    with st.container(border=True):
        st.markdown(f"**{chosen['nombre']}** — Veredicto: `{chosen['veredicto_filtro_1']}`")
        st.write(
            f"Similitud global `.md` vs `.md`: **{xai['similitud_global']:.2f}** | "
            f"Similitud por secciones: **{xai['similitud_secciones']:.2f}** | "
            f"Cobertura de términos: **{xai['cobertura_terminos']:.2f}**"
        )
        st.write("**Coincidencias:**", ", ".join(xai["terminos_coincidentes"]) or "Ninguna")
        st.write("**Brechas detectadas:**", ", ".join(xai["terminos_faltantes"]) or "Ninguna")
        if xai.get("diagnostico"):
            st.info(f"**Diagnóstico XAI:** {xai['diagnostico']}")

    invitations = load_invitations(vacancy_id)
    if invitations:
        st.subheader("Bandeja de Invitaciones Automáticas (Etapas 3 y 4)")
        st.caption(f"Se generaron {len(invitations)} invitaciones para candidatos habilitados.")
        inv_rows = [
            {
                "Candidato": inv["nombre"],
                "Correo": inv["correo"],
                "PIN": inv.get("pin", "—"),
                "Estado envío": inv["estado_envio"],
                "Link Evaluación": inv.get("link_evaluacion", inv.get("link_etapa_3", "")),
            }
            for inv in invitations
        ]
        st.dataframe(inv_rows, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
