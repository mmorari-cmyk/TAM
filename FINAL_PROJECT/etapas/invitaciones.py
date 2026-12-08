import os
import secrets
import smtplib
from datetime import datetime
from email.message import EmailMessage

from etapas.etapa_1_ingesta import VACANCIES_DIR, load_json_list, save_json

BASE_APP_URL = os.getenv("TAM_BASE_URL", "http://localhost:8501")


def _get_smtp_config() -> tuple[str, int, str, str] | None:
    """Read optional SMTP credentials from environment variables."""
    host = os.getenv("SMTP_HOST", "").strip()
    user = os.getenv("SMTP_USER", "").strip()
    password = os.getenv("SMTP_PASS", "").strip()
    port = int(os.getenv("SMTP_PORT", "587"))
    if host and user and password:
        return host, port, user, password
    return None


def _send_smtp_email(
    smtp_cfg: tuple[str, int, str, str],
    to_email: str,
    subject: str,
    body: str,
) -> tuple[bool, str]:
    """Send one plain-text invitation email over STARTTLS SMTP."""
    host, port, user, password = smtp_cfg
    msg = EmailMessage()
    msg["From"] = user
    msg["To"] = to_email
    msg["Subject"] = subject
    msg.set_content(body)
    try:
        with smtplib.SMTP(host, port, timeout=10) as server:
            server.starttls()
            server.login(user, password)
            server.send_message(msg)
        return True, "enviado_smtp"
    except Exception as exc:
        return False, f"error_smtp: {exc}"


def dispatch_stage2_invitations(
    vacancy_id: str,
    vacancy_title: str,
    evaluations: list[dict],
) -> list[dict]:
    """Generate and optionally send email invitations for candidates passing Stage 2."""
    eligible = [
        e for e in evaluations
        if e.get("veredicto_filtro_1") in ("aprobado_filtro_1", "pasa_por_incertidumbre", "revision_manual")
        and e.get("correo", "").strip()
    ]
    smtp_cfg = _get_smtp_config()
    existing_by_post = {
        inv["postulacion_id"]: inv
        for inv in load_invitations(vacancy_id)
        if inv.get("postulacion_id")
    }
    invitations: list[dict] = []

    for item in eligible:
        post_id = item["postulacion_id"]
        email = item["correo"].strip()
        prev = existing_by_post.get(post_id)
        same_email = bool(prev and prev.get("correo", "").strip().lower() == email.lower())

        if same_email and prev.get("pin") and prev.get("token"):
            pin = prev["pin"]
            token = prev["token"]
        else:
            pin = f"{secrets.randbelow(900000) + 100000}"
            token = secrets.token_urlsafe(12)

        link_eval = f"{BASE_APP_URL}/Etapa_3_4_Pruebas?token={token}"

        subject = f"Invitación a Evaluación Técnica y SJT — {vacancy_title}"
        body = (
            f"Hola {item.get('nombre', '')},\n\n"
            f"Has avanzado a la siguiente fase del proceso para el cargo: {vacancy_title}.\n\n"
            f"Ingresa aquí para completar tu Prueba Técnica Práctica y Juicio Situacional: {link_eval}\n\n"
            f"Si ingresas manualmente, usa tu correo y este PIN de verificación: {pin}\n"
        )

        if same_email and prev.get("estado_envio") == "enviado_smtp":
            status = "enviado_smtp"
            sent_at = prev.get("fecha_envio", datetime.now().isoformat(timespec="seconds"))
        elif smtp_cfg is not None:
            _, status = _send_smtp_email(smtp_cfg, email, subject, body)
            sent_at = datetime.now().isoformat(timespec="seconds")
        else:
            status = "simulado_local"
            sent_at = datetime.now().isoformat(timespec="seconds")

        invitations.append(
            {
                "postulacion_id": post_id,
                "vacante_id": vacancy_id,
                "nombre": item.get("nombre", ""),
                "correo": email,
                "pin": pin,
                "token": token,
                "veredicto_filtro_1": item.get("veredicto_filtro_1", ""),
                "link_evaluacion": link_eval,
                "estado_envio": status,
                "fecha_envio": sent_at,
            }
        )

    out_path = VACANCIES_DIR / vacancy_id / "invitaciones.json"
    save_json(out_path, invitations)
    return invitations


def load_invitations(vacancy_id: str) -> list[dict]:
    """Load saved Stage 2 email invitations for a vacancy."""
    return load_json_list(VACANCIES_DIR / vacancy_id / "invitaciones.json")
