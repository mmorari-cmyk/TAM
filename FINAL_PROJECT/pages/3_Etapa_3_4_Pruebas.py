import time
from typing import Callable
import streamlit as st

from etapas.etapa_3_4_pruebas import (
    STAGE3_TIME_LIMIT_SEC,
    evaluate_stage3_mcq,
    evaluate_stage3_practical,
    evaluate_stage4_sjt_mcq,
    generate_stage3_mcq,
    generate_stage3_visual_case,
    generate_stage4_sjt_mcq,
    get_completed_stage_result,
    render_diagnostic_svg,
    resolve_invited_candidate,
)
from etapas.tema_ui import apply_corporate_theme, render_hero_banner

PER_QUESTION_LIMIT_SEC = 35.0
VISUAL_LIMIT_SEC = STAGE3_TIME_LIMIT_SEC


def _get_authenticated_candidate() -> dict | None:
    """Authenticate candidate once via secret ?token= URL param or Correo + PIN."""
    token_param = str(st.query_params.get("token", "")).strip()
    if token_param:
        found = resolve_invited_candidate(token=token_param)
        if found is not None:
            st.session_state["candidate_auth"] = {"token": token_param}
            return found

    saved = st.session_state.get("candidate_auth")
    if isinstance(saved, dict):
        found = resolve_invited_candidate(**saved)
        if found is not None:
            return found

    with st.form("access_candidate_eval_form"):
        email_in = st.text_input("Correo electrónico de postulación", placeholder="ejemplo@correo.com")
        pin_in = st.text_input("PIN de 6 dígitos enviado en su invitación", type="password")
        submitted = st.form_submit_button("Ingresar a mi Evaluación", type="primary")

    if submitted:
        found = resolve_invited_candidate(email=email_in, pin=pin_in)
        if found is None:
            st.error("Correo o PIN inválido, o no cuenta con invitación activa.")
            return None
        st.session_state["candidate_auth"] = {"email": email_in, "pin": pin_in}
        st.rerun()
    return None


def _advance_or_finish_seq(
    prefix: str,
    vacancy_id: str,
    post_id: str,
    questions: list[dict],
    current_idx: int,
    answer: str,
    q_time: float,
    evaluator_fn: Callable,
) -> None:
    """Record one MCQ answer (or empty if timed out) and advance or save stage."""
    items_key = f"{prefix}_items_{post_id}"
    engine_key = f"{prefix}_engine_{post_id}"
    idx_key = f"{prefix}_idx_{post_id}"
    q_start_key = f"{prefix}_q_start_{post_id}"
    answers_key = f"{prefix}_answers_{post_id}"
    times_key = f"{prefix}_times_{post_id}"

    st.session_state[answers_key][questions[current_idx]["id"]] = answer
    st.session_state[times_key].append(q_time)

    if current_idx < len(questions) - 1:
        st.session_state[idx_key] = current_idx + 1
        st.session_state[q_start_key] = time.time()
    else:
        all_answers = st.session_state.pop(answers_key)
        all_times = st.session_state.pop(times_key)
        st.session_state.pop(items_key, None)
        st.session_state.pop(engine_key, None)
        st.session_state.pop(idx_key, None)
        st.session_state.pop(q_start_key, None)
        evaluator_fn(
            vacancy_id=vacancy_id,
            postulacion_id=post_id,
            questions=questions,
            selected_answers=all_answers,
            elapsed_sec=sum(all_times),
            per_question_times=all_times,
        )


@st.fragment(run_every=1)
def _render_live_timer(
    prefix: str,
    vacancy_id: str,
    post_id: str,
    questions: list[dict],
    current_idx: int,
    evaluator_fn: Callable,
) -> None:
    """Live 1-second countdown that auto-discards and advances when 35s elapse."""
    q_start_key = f"{prefix}_q_start_{post_id}"
    if q_start_key not in st.session_state:
        return
    elapsed_q = time.time() - st.session_state[q_start_key]
    remaining = max(0.0, PER_QUESTION_LIMIT_SEC - elapsed_q)

    if remaining > 0.0:
        st.info(f"Tiempo restante en esta pregunta: **{remaining:.0f} s / {PER_QUESTION_LIMIT_SEC:.0f} s**")
    else:
        st.warning("Tiempo agotado (35s): pregunta descartada. Avanzando...")
        _advance_or_finish_seq(
            prefix, vacancy_id, post_id, questions, current_idx, "", PER_QUESTION_LIMIT_SEC, evaluator_fn
        )
        st.rerun(scope="app")


def _render_sequential_mcq_flow(
    prefix: str,
    title: str,
    start_btn_label: str,
    finish_btn_label: str,
    vacancy_id: str,
    post_id: str,
    generator_fn: Callable,
    evaluator_fn: Callable,
) -> None:
    """Shared 1-by-1 timed MCQ flow (35s per question with auto-discard)."""
    st.subheader(title)
    items_key = f"{prefix}_items_{post_id}"
    engine_key = f"{prefix}_engine_{post_id}"
    idx_key = f"{prefix}_idx_{post_id}"
    q_start_key = f"{prefix}_q_start_{post_id}"
    answers_key = f"{prefix}_answers_{post_id}"
    times_key = f"{prefix}_times_{post_id}"

    if items_key not in st.session_state:
        st.warning(
            "Las preguntas se generan al iniciar y aparecen una tras otra (35s máximo por pregunta; "
            "si vence el tiempo, se descarta y pasa a la siguiente)."
        )
        if st.button(start_btn_label, type="primary", key=f"start_{prefix}_{post_id}"):
            with st.spinner("Generando preguntas adaptadas a la vacante..."):
                questions, engine = generator_fn()
            st.session_state[items_key] = questions
            st.session_state[engine_key] = engine
            st.session_state[idx_key] = 0
            st.session_state[answers_key] = {}
            st.session_state[times_key] = []
            st.session_state[q_start_key] = time.time()
            st.rerun()
        return

    questions: list[dict] = st.session_state[items_key]
    current_idx: int = st.session_state[idx_key]
    q = questions[current_idx]

    st.progress((current_idx + 1) / len(questions), text=f"Pregunta {current_idx + 1} de {len(questions)}")
    _render_live_timer(prefix, vacancy_id, post_id, questions, current_idx, evaluator_fn)

    st.caption(f"Generador: **{st.session_state.get(engine_key, 'Agente Local')}**")
    st.markdown(f"#### {current_idx + 1}. [{q.get('tipo', 'Evaluación')}]")
    st.write(q["pregunta"])

    is_last = current_idx == len(questions) - 1
    btn_label = finish_btn_label if is_last else "Siguiente pregunta →"

    with st.form(f"form_{prefix}_{post_id}_{current_idx}"):
        options_map = q["opciones"]
        choice = st.radio(
            label="Seleccione una opción",
            options=list(options_map.keys()),
            format_func=lambda k, opts=options_map: f"{k}) {opts[k]}",
            key=f"radio_{prefix}_{post_id}_{current_idx}",
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button(btn_label, type="primary")

    if submitted:
        q_time = time.time() - st.session_state[q_start_key]
        chosen = "" if q_time > PER_QUESTION_LIMIT_SEC else choice
        _advance_or_finish_seq(
            prefix, vacancy_id, post_id, questions, current_idx, chosen, q_time, evaluator_fn
        )
        st.rerun()


@st.fragment(run_every=1)
def _render_visual_timer(vacancy_id: str, post_id: str) -> None:
    """Live 1-second countdown (40s) for Stage 3 visual diagnosis block."""
    start_key = f"vis_start_{post_id}"
    case_key = f"vis_case_{post_id}"
    if start_key not in st.session_state:
        return
    elapsed = time.time() - st.session_state[start_key]
    remaining = max(0.0, VISUAL_LIMIT_SEC - elapsed)
    if remaining > 0.0:
        st.info(f"Tiempo restante en diagnóstico visual: **{remaining:.0f} s / {VISUAL_LIMIT_SEC:.0f} s**")
    else:
        st.warning(f"Tiempo agotado ({VISUAL_LIMIT_SEC:.0f}s): diagnóstico visual cerrado. Pasando a selección múltiple...")
        st.session_state.pop(start_key, None)
        case_data = st.session_state.pop(case_key, None)
        st.session_state.pop(f"vis_engine_{post_id}", None)
        evaluate_stage3_practical(
            vacancy_id=vacancy_id,
            postulacion_id=post_id,
            diag_answer="",
            steps_order=[],
            elapsed_sec=VISUAL_LIMIT_SEC + 1.0,
            case_data=case_data,
        )
        st.rerun(scope="app")


def _render_visual_diagnosis_block(vacancy_id: str, post_id: str) -> None:
    """Render Stage 3 Block 1: 40s visual fault diagnosis + engineering step ordering."""
    st.subheader(f"Parte 1A · Diagnóstico Visual y Orden de Pasos ({VISUAL_LIMIT_SEC:.0f} s)")
    start_key = f"vis_start_{post_id}"
    case_key = f"vis_case_{post_id}"
    engine_key = f"vis_engine_{post_id}"

    if start_key not in st.session_state:
        st.warning(
            f"Al iniciar verás un diagrama de falla adaptado a la vacante y tendrás **{VISUAL_LIMIT_SEC:.0f} segundos** para elegir "
            "tu diagnóstico y ordenar los 4 pasos de ingeniería."
        )
        if st.button(f"Iniciar Diagnóstico Visual ({VISUAL_LIMIT_SEC:.0f} s)", type="primary", key=f"btn_vis_{post_id}"):
            with st.spinner("Generando caso visual adaptado a la vacante..."):
                case_data, vis_engine = generate_stage3_visual_case(vacancy_id, post_id)
                render_diagnostic_svg(case_data, f"{vacancy_id}_{post_id}")
            st.session_state[case_key] = case_data
            st.session_state[engine_key] = vis_engine
            st.session_state[start_key] = time.time()
            st.rerun()
        return

    case_data = st.session_state[case_key]
    _render_visual_timer(vacancy_id, post_id)
    st.caption(f"Generador del caso: **{st.session_state.get(engine_key, 'Local')}**")
    svg_path = render_diagnostic_svg(case_data, f"{vacancy_id}_{post_id}")
    st.image(str(svg_path), caption="Diagrama técnico del incidente — Basado en la vacante", width="stretch")
    contexto_escenario = case_data.get("contexto_escenario") or ""
    alerta_sintoma = case_data.get("alerta_sintoma") or ""
    if contexto_escenario or alerta_sintoma:
        st.info(
            f"**Contexto del incidente:** {contexto_escenario}\n\n"
            f"**Síntoma observado:** {alerta_sintoma}"
        )

    shuffled_default = list(reversed(case_data.get("pasos_correctos", [])))
    diag_opts = case_data.get("diagnostico_opciones", {})
    with st.form(f"form_vis_{post_id}"):
        st.markdown("**¿Cuál es el diagnóstico técnico probable según el diagrama?**")
        diag_choice = st.radio(
            label="Diagnóstico técnico",
            options=list(diag_opts.keys()),
            format_func=lambda k, opts=diag_opts: f"{k}) {opts[k]}",
            key=f"vis_diag_radio_{post_id}",
            label_visibility="collapsed",
        )
        st.markdown("**Ordená los 4 pasos de ingeniería (del primero al último):**")
        cols = st.columns(2)
        chosen_steps: list[str] = []
        for idx_step in range(len(shuffled_default)):
            with cols[idx_step % 2]:
                step_val = st.selectbox(
                    f"Paso {idx_step + 1}",
                    options=shuffled_default,
                    index=idx_step,
                    key=f"vis_step_{post_id}_{idx_step}",
                )
                chosen_steps.append(step_val)
        submitted = st.form_submit_button("Enviar diagnóstico y continuar a MCQ →", type="primary")

    if submitted:
        elapsed = time.time() - st.session_state.pop(start_key, time.time())
        saved_case = st.session_state.pop(case_key, case_data)
        st.session_state.pop(engine_key, None)
        evaluate_stage3_practical(
            vacancy_id=vacancy_id,
            postulacion_id=post_id,
            diag_answer=diag_choice or "",
            steps_order=chosen_steps,
            elapsed_sec=elapsed,
            case_data=saved_case,
        )
        st.rerun()


def _render_completion_report(candidate: dict, stage3_res: dict, stage4_res: dict) -> None:
    """Show final confirmation, report summary, and next-step instructions for the candidate."""
    st.success("Tu evaluación completa fue registrada y enviada al Tablero del Jefe de Selección.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Prueba Técnica Práctica", f"{round(stage3_res['puntaje_practico'] * 100, 1)}%")
    c2.metric("Criterio y Ética (SJT)", f"{round(stage4_res['puntaje_sjt'] * 100, 1)}%")
    c3.metric("Tiempo Parte 1", f"{stage3_res.get('tiempo_diagnostico_seg', 0)} s")

    with st.container(border=True):
        st.markdown("### ¿Qué pasa ahora?")
        st.write(
            f"1. Tu reporte ya quedó consolidado junto con el análisis de tu hoja de vida para el equipo de contratación.\n"
            f"2. El Jefe revisará únicamente a los candidatos finalistas que superaron todas las etapas.\n"
            f"3. Si avanzas a la entrevista final, recibirás una notificación en **{candidate.get('correo', 'tu correo')}**.\n"
            f"4. Ya puedes cerrar esta ventana; solo se permite un intento por postulación."
        )


def main() -> None:
    """Render unified candidate evaluation flow (Login once -> Stage 3 MCQ -> Stage 4 SJT MCQ -> Report)."""
    try:
        st.set_page_config(page_title="Evaluación Técnica y SJT — TAM", layout="wide")
    except st.errors.StreamlitAPIException:
        pass

    apply_corporate_theme()
    render_hero_banner(
        title="Evaluación Técnica y Juicio Situacional",
        subtitle="Ingresa una sola vez con tu invitación para completar la Prueba Práctica y el Juicio Situacional (SJT).",
        badge="ETAPAS 3 Y 4 · EVALUACIÓN",
    )

    candidate = _get_authenticated_candidate()
    if candidate is None:
        return

    post_id = candidate["postulacion_id"]
    vacancy_id = candidate["vacante_id"]
    st.caption(f"Candidato verificado: **{candidate['nombre']}** ({candidate.get('correo', '')})")

    stage3_visual = get_completed_stage_result(post_id, "puntaje_visual_pasos")
    stage3_res = get_completed_stage_result(post_id, "puntaje_practico")
    stage4_res = get_completed_stage_result(post_id, "puntaje_sjt")

    if stage3_visual is None:
        _render_visual_diagnosis_block(vacancy_id, post_id)
    elif stage3_res is None:
        st.success(
            f"Parte 1A completada — Diagnóstico visual y pasos: **{round(stage3_visual['puntaje_visual_pasos'] * 100, 1)}%**"
        )
        _render_sequential_mcq_flow(
            prefix="mcq",
            title="Parte 1B · Prueba Técnica Rápida (3 opciones · 35 s)",
            start_btn_label="Iniciar Preguntas Técnicas (Pregunta 1)",
            finish_btn_label="Finalizar Parte 1 y continuar al SJT →",
            vacancy_id=vacancy_id,
            post_id=post_id,
            generator_fn=lambda: generate_stage3_mcq(vacancy_id, post_id),
            evaluator_fn=evaluate_stage3_mcq,
        )
    elif stage4_res is None:
        st.success(
            f"Parte 1 completada — Puntaje Técnico: **{round(stage3_res['puntaje_practico'] * 100, 1)}%** "
            f"({stage3_res.get('retroalimentacion_practica', '')})"
        )
        st.divider()
        _render_sequential_mcq_flow(
            prefix="sjt",
            title="Parte 2 · Juicio Situacional de Ingeniería (SJT · Selección Múltiple)",
            start_btn_label="Iniciar Juicio Situacional (Pregunta 1)",
            finish_btn_label="Finalizar y enviar reporte al Jefe",
            vacancy_id=vacancy_id,
            post_id=post_id,
            generator_fn=lambda: generate_stage4_sjt_mcq(vacancy_id),
            evaluator_fn=evaluate_stage4_sjt_mcq,
        )
    else:
        _render_completion_report(candidate, stage3_res, stage4_res)


if __name__ == "__main__":
    main()
