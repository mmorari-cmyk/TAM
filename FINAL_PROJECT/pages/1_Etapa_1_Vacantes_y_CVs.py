import io
import json
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

import streamlit as st

from etapas.etapa_1_ingesta import (
    DATA_DIR,
    INDEX_PATH,
    VACANCIES_DIR,
    convert_pdf_bytes_to_markdown,
    delete_application,
    delete_vacancy_and_applications,
    extract_candidate_metadata,
    generate_id,
    has_duplicate_application,
    load_active_vacancies,
    load_all_vacancies,
    load_json_list,
    save_application_record,
    save_json,
)
from etapas.tema_ui import apply_corporate_theme, render_hero_banner


def render_vacancy_stage() -> None:
    """Render Stage 0: vacancy creation from PDF and status management."""
    st.header("Etapa 0: Gestión de Vacantes (Portal Jefe)")
    st.write("Suba el PDF del cargo y confirme los requisitos técnicos de la vacante.")

    if "vacancy_saved_id" in st.session_state:
        st.session_state.pop("vacancy_saved_id")
        st.success("Publicación de la vacante lista.")

    with st.form("vacancy_form"):
        role_title = st.text_input("Nombre del cargo", value="Ingeniero de Sistemas Embebidos")
        vacancy_pdf = st.file_uploader(
            "PDF descriptivo de la vacante",
            type=["pdf"],
            key="vacancy_pdf_uploader",
        )
        min_threshold = st.slider(
            "Umbral mínimo de afinidad para avanzar al Filtro 2",
            min_value=0.0,
            max_value=1.0,
            value=0.70,
            step=0.05,
        )
        submitted = st.form_submit_button("Publicar vacante")

    if submitted:
        if not role_title.strip() or vacancy_pdf is None:
            st.error("Debe indicar el nombre del cargo y subir el PDF de la vacante.")
            return

        vacancy_id = generate_id("vac")
        vacancy_dir = VACANCIES_DIR / vacancy_id
        vacancy_dir.mkdir(parents=True, exist_ok=True)

        pdf_bytes = vacancy_pdf.getvalue()
        (vacancy_dir / "vacante_original.pdf").write_bytes(pdf_bytes)

        with st.spinner("Convirtiendo PDF de la vacante a Markdown..."):
            vacancy_md = convert_pdf_bytes_to_markdown(pdf_bytes)
        (vacancy_dir / "vacante.md").write_text(vacancy_md, encoding="utf-8")

        vacancy_payload = {
            "vacante_id": vacancy_id,
            "cargo": role_title.strip(),
            "estado": "activa",
            "fecha_creacion": datetime.now().isoformat(timespec="seconds"),
            "umbral_minimo": min_threshold,
            "duplicados_omitidos": 0,
            "ruta_md": f"data/vacantes/{vacancy_id}/vacante.md",
        }
        save_json(vacancy_dir / "vacante.json", vacancy_payload)
        st.session_state["vacancy_saved_id"] = vacancy_id
        st.rerun()

    _render_registered_vacancies()


def _render_registered_vacancies() -> None:
    """Render registered vacancy cards with applicant counts, skill chips, and actions."""
    existing = load_all_vacancies()
    if not existing:
        return

    counts_by_vacancy = Counter(
        entry.get("vacante_id", "") for entry in load_json_list(INDEX_PATH)
    )

    st.subheader("Vacantes registradas")
    for vacancy in existing:
        is_active = vacancy.get("estado") == "activa"
        pill_class = "status-active" if is_active else "status-closed"
        pill_text = "ACTIVA" if is_active else "CERRADA"
        applicant_count = counts_by_vacancy.get(vacancy["vacante_id"], 0)
        dup_count = int(vacancy.get("duplicados_omitidos", 0))

        with st.container(border=True):
            col_info, col_action, col_delete = st.columns([3.5, 1, 1])
            col_info.markdown(
                f"**{vacancy['cargo']}** &nbsp; "
                f"<span class='status-pill {pill_class}'>{pill_text}</span> &nbsp; "
                f"<span class='count-pill'>{applicant_count} postulante(s)</span> &nbsp; "
                f"<span class='count-pill'>{dup_count} duplicado(s)</span><br>"
                f"<span style='color:#64748B;font-size:0.82rem;'>Umbral: {vacancy['umbral_minimo']} · "
                f"Comparación directa sobre vacante.md</span>",
                unsafe_allow_html=True,
            )
            next_status = "cerrada" if is_active else "activa"
            button_label = "Cerrar" if is_active else "Reabrir"
            if col_action.button(button_label, key=f"toggle_{vacancy['vacante_id']}", width="stretch"):
                vacancy["estado"] = next_status
                save_json(VACANCIES_DIR / vacancy["vacante_id"] / "vacante.json", vacancy)
                st.rerun()
            if col_delete.button("Eliminar", key=f"delete_{vacancy['vacante_id']}", width="stretch"):
                delete_vacancy_and_applications(vacancy["vacante_id"])
                st.rerun()


def process_pdf_items(pdf_items: list[tuple[str, bytes]], vacancy_id: str) -> None:
    """Convert and store PDF (filename, bytes) pairs without manual forms."""
    index_entries = load_json_list(INDEX_PATH)
    processed_rows: list[dict] = []
    skipped_duplicates = 0
    skipped_no_email = 0
    failed_pdfs = 0

    progress = st.progress(0, text="Extrayendo información de las hojas de vida...")
    total = len(pdf_items)

    for idx, (filename, pdf_bytes) in enumerate(pdf_items, start=1):
        try:
            markdown_text = convert_pdf_bytes_to_markdown(pdf_bytes)
            metadata = extract_candidate_metadata(markdown_text, Path(filename).stem, pdf_bytes=pdf_bytes)
        except Exception:
            failed_pdfs += 1
            progress.progress(idx / total, text=f"Procesando {idx}/{total} hojas de vida...")
            continue

        if not metadata.get("correo"):
            skipped_no_email += 1
        elif has_duplicate_application(index_entries, metadata["correo"], vacancy_id):
            skipped_duplicates += 1
        else:
            entry = save_application_record(
                vacancy_id=vacancy_id,
                markdown_text=markdown_text,
                metadata=metadata,
                source_type="pdf",
                pdf_bytes=pdf_bytes,
            )
            index_entries.append(entry)
            processed_rows.append(entry)
        progress.progress(idx / total, text=f"Procesando {idx}/{total} hojas de vida...")

    save_json(INDEX_PATH, index_entries)
    vacancy_json_path = VACANCIES_DIR / vacancy_id / "vacante.json"
    if vacancy_json_path.is_file():
        vacancy_data = json.loads(vacancy_json_path.read_text(encoding="utf-8"))
        vacancy_data["duplicados_omitidos"] = int(vacancy_data.get("duplicados_omitidos", 0)) + skipped_duplicates
        save_json(vacancy_json_path, vacancy_data)

    st.success(
        f"Se procesaron {len(processed_rows)} hojas de vida. "
        f"Duplicados omitidos: {skipped_duplicates}. "
        f"Descartados sin correo: {skipped_no_email}."
        + (f" PDFs con error de lectura: {failed_pdfs}." if failed_pdfs else "")
    )
    if processed_rows:
        st.dataframe(processed_rows[:25], width="stretch", hide_index=True)


def render_boss_received_applications() -> None:
    """Display received applications with clean columns and quick CV preview."""
    st.divider()
    st.subheader("Hojas de Vida Recibidas")

    all_vacancies = load_all_vacancies()
    if not all_vacancies:
        st.info("Publique una vacante para visualizar las hojas de vida recibidas.")
        return

    index_entries = load_json_list(INDEX_PATH)
    filter_options = {"Todas las vacantes": None}
    for vacancy in all_vacancies:
        filter_options[f"{vacancy['cargo']} ({vacancy['vacante_id']})"] = vacancy["vacante_id"]

    selected_filter = st.selectbox(
        "Filtrar por vacante",
        options=list(filter_options.keys()),
        key="boss_received_filter",
    )
    target_vacancy_id = filter_options[selected_filter]
    filtered = [
        entry
        for entry in index_entries
        if target_vacancy_id is None or entry.get("vacante_id") == target_vacancy_id
    ]

    if not filtered:
        st.info("Aún no hay hojas de vida registradas para esta selección.")
        return

    st.caption(f"Mostrando {len(filtered)} hoja(s) de vida recibida(s).")
    table_rows = [
        {
            "Candidato": e.get("nombre", ""),
            "Correo": e.get("correo", "") or "—",
            "Teléfono": e.get("telefono", "") or "—",
            "Origen": str(e.get("fuente", "")).upper(),
            "Fecha": e.get("fecha_postulacion", ""),
        }
        for e in filtered
    ]
    st.dataframe(table_rows, width="stretch", hide_index=True)

    delete_options = {
        f"{e.get('nombre', 'Sin nombre')} — {e.get('correo') or 'Sin correo'} ({e.get('postulacion_id', '')})": e.get(
            "postulacion_id", ""
        )
        for e in filtered
        if e.get("postulacion_id")
    }
    if delete_options:
        selected_to_delete = st.multiselect(
            "Seleccionar hojas de vida a eliminar",
            options=list(delete_options.keys()),
            key="boss_delete_applications_select",
        )
        if selected_to_delete and st.button(
            "Eliminar hojas de vida seleccionadas",
            key="btn_delete_selected_applications",
        ):
            for label in selected_to_delete:
                delete_application(delete_options[label])
            st.rerun()


def extract_pdfs_from_uploads(uploaded_files: list) -> list[tuple[str, bytes]]:
    """Collect (filename, bytes) from uploaded PDFs and ZIP archives."""
    pdf_items: list[tuple[str, bytes]] = []
    for uploaded in uploaded_files:
        raw_bytes = uploaded.getvalue()
        if uploaded.name.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as archive:
                for member in sorted(archive.namelist()):
                    if member.lower().endswith(".pdf") and not member.startswith("__MACOSX"):
                        pdf_items.append((Path(member).name, archive.read(member)))
        else:
            pdf_items.append((uploaded.name, raw_bytes))
    return pdf_items


def render_boss_batch_upload() -> None:
    """Allow the Boss to optionally load a folder, ZIP archive, or multiple PDFs."""
    with st.expander("Carga Masiva de Hojas de Vida en PDF", expanded=False):
        active_vacancies = load_active_vacancies()
        if not active_vacancies:
            st.info("Publique o active al menos una vacante arriba para poder cargarle hojas de vida.")
            return

        vacancy_options = {f"{v['cargo']} ({v['vacante_id']})": v for v in active_vacancies}
        selected_label = st.selectbox(
            "Vacante a la que corresponden las hojas de vida",
            options=list(vacancy_options.keys()),
            key="boss_batch_vacancy_select",
        )
        vacancy_id = vacancy_options[selected_label]["vacante_id"]

        folder_path_str = st.text_input(
            "Ruta de carpeta local con PDFs (ej. /home/nathalia/Documentos/hojas_de_vida_400_pdf)",
            key="boss_pdf_folder_path",
        )
        if folder_path_str.strip() and st.button("Procesar carpeta de PDFs", key="btn_boss_folder_batch"):
            folder = Path(folder_path_str.strip())
            if not folder.is_dir():
                st.error("La ruta indicada no es una carpeta válida.")
            else:
                pdf_files = sorted(folder.rglob("*.pdf"))
                if not pdf_files:
                    st.warning("No se encontraron archivos PDF en esa carpeta.")
                else:
                    pdf_items = [(p.name, p.read_bytes()) for p in pdf_files]
                    process_pdf_items(pdf_items, vacancy_id)

        uploaded_files = st.file_uploader(
            "O suba una carpeta comprimida (.zip) o múltiples PDFs",
            type=["pdf", "zip"],
            accept_multiple_files=True,
            key="batch_pdf_uploader",
        )
        if uploaded_files and st.button("Procesar archivos seleccionados", key="btn_boss_pdf_batch"):
            pdf_items = extract_pdfs_from_uploads(uploaded_files)
            if not pdf_items:
                st.warning("No se encontraron PDFs dentro de los archivos subidos.")
            else:
                process_pdf_items(pdf_items, vacancy_id)


def render_cv_ingestion_stage() -> None:
    """Render Stage 1: applicant portal uploading one PDF directly."""
    st.header("Postulación de Candidatos")
    st.write("Seleccione una vacante activa, revise los requisitos y adjunte su hoja de vida en PDF.")

    active_vacancies = load_active_vacancies()
    if not active_vacancies:
        st.info("No hay vacantes activas en este momento. El Jefe debe publicar una primero.")
        return

    vacancy_options = {f"{v['cargo']} ({v['vacante_id']})": v for v in active_vacancies}
    selected_label = st.selectbox(
        "Vacante activa a la que se postula",
        options=list(vacancy_options.keys()),
        key="applicant_vacancy_select",
    )
    selected_vacancy = vacancy_options[selected_label]

    vacancy_md_path = DATA_DIR.parent / selected_vacancy.get("ruta_md", "")
    if vacancy_md_path.is_file():
        with st.expander("Descripción de la vacante seleccionada", expanded=True):
            st.markdown(vacancy_md_path.read_text(encoding="utf-8"))

    uploaded_pdf = st.file_uploader(
        "Suba su hoja de vida en PDF (los datos se extraen automáticamente)",
        type=["pdf"],
        accept_multiple_files=False,
        key="single_pdf_uploader",
    )
    if uploaded_pdf is not None and st.button("Enviar mi hoja de vida", key="btn_single_pdf"):
        process_pdf_items([(uploaded_pdf.name, uploaded_pdf.getvalue())], selected_vacancy["vacante_id"])


def render_boss_portal() -> None:
    """Protect the Boss Portal behind password authentication before rendering."""
    if not st.session_state.get("boss_authenticated", False):
        st.subheader("Acceso restringido — Portal Jefe")
        with st.form("boss_login_form"):
            password = st.text_input("Contraseña", type="password")
            login_submitted = st.form_submit_button("Ingresar")
        if login_submitted:
            if password == "7777":
                st.session_state["boss_authenticated"] = True
                st.rerun()
            else:
                st.error("Contraseña incorrecta.")
        return

    if st.button("Cerrar sesión Jefe", key="btn_boss_logout"):
        st.session_state["boss_authenticated"] = False
        st.rerun()

    render_vacancy_stage()
    render_boss_received_applications()
    render_boss_batch_upload()


def main() -> None:
    """Render Boss Portal and Applicant Portal tabs."""
    try:
        st.set_page_config(page_title="Etapas 0 y 1 — Registro y CV", layout="wide")
    except st.errors.StreamlitAPIException:
        pass
    apply_corporate_theme()
    render_hero_banner(
        title="Gestión de Vacantes e Ingesta de Hojas de Vida",
        subtitle="Publique vacantes desde PDF, reciba postulaciones individuales o cargue archivos masivos",
        badge="GESTIÓN DE TALENTO · TAM",
    )

    all_vacancies = load_all_vacancies()
    active_count = sum(1 for v in all_vacancies if v.get("estado") == "activa")
    valid_vacancy_ids = {v.get("vacante_id") for v in all_vacancies}
    total_cvs = sum(
        1 for e in load_json_list(INDEX_PATH) if e.get("vacante_id") in valid_vacancy_ids
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("Vacantes Activas", active_count)
    m2.metric("Vacantes Totales", len(all_vacancies))
    m3.metric("CVs Procesados (.md)", total_cvs)

    tab_boss, tab_applicant = st.tabs(
        ["Portal Jefe — Vacantes y CVs", "Portal Postulante"]
    )
    with tab_boss:
        render_boss_portal()
    with tab_applicant:
        render_cv_ingestion_stage()


if __name__ == "__main__":
    main()
