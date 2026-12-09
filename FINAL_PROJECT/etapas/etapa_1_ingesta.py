import json
import re
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import pymupdf
import pymupdf4llm

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
VACANCIES_DIR = DATA_DIR / "vacantes"
APPLICATIONS_DIR = DATA_DIR / "postulaciones"
INDEX_PATH = APPLICATIONS_DIR / "index.json"

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(
    r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)?\d{3,4}[\s.-]?\d{4}"
)
PORTFOLIO_RE = re.compile(
    r"https?://(?:www\.)?(?:github\.com|linkedin\.com)/[^\s)>\]]+"
)


def generate_id(prefix: str) -> str:
    """Generate a sortable unique ID with a short random suffix."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{timestamp}_{uuid4().hex[:4]}"


def clean_extracted_markdown(markdown_text: str) -> str:
    """Repair PDF hyphenation (including bold splits) and strip <br> table tags."""
    # Rejoin words split across lines or <br> inside narrow PDF table cells.
    cleaned = re.sub(
        r"(\w)-\s*(?:\*\*\s*)?(?:<br\s*/?>|\n)\s*(?:\*\*)?(\w)",
        r"\1\2",
        markdown_text,
    )
    return re.sub(r"\s*<br\s*/?>\s*", " ", cleaned)


def convert_pdf_bytes_to_markdown(pdf_bytes: bytes) -> str:
    """Convert raw PDF bytes to clean structured Markdown using pymupdf4llm."""
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=True) as tmp_file:
        tmp_file.write(pdf_bytes)
        tmp_file.flush()
        raw_md = pymupdf4llm.to_markdown(tmp_file.name)
    return clean_extracted_markdown(raw_md)


def save_json(path: Path, payload: object) -> None:
    """Write a JSON-serializable payload to disk with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_json_list(path: Path) -> list[dict]:
    """Load a JSON list from disk, returning an empty list if missing."""
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else []


def load_all_vacancies() -> list[dict]:
    """Read all vacancy definitions sorted from newest to oldest."""
    if not VACANCIES_DIR.exists():
        return []
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(VACANCIES_DIR.glob("*/vacante.json"), reverse=True)
    ]


def load_active_vacancies() -> list[dict]:
    """Return only vacancies currently marked as active."""
    return [v for v in load_all_vacancies() if v.get("estado") == "activa"]


GENERIC_CV_HEADERS = {
    "curriculum vitae",
    "resume",
    "cv",
    "hoja de vida",
    "personal information",
    "career objective",
    "objective",
    "summary",
    "profile",
    "education",
    "educational qualification",
    "experience",
    "professional experience",
    "name",
    "name:",
}
MONTH_YEAR_RE = re.compile(
    r"^(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|ene|abr|ago|dic)[a-z]*\s+\d{4}$",
    re.IGNORECASE,
)


def _clean_candidate_name_line(raw_line: str) -> str:
    """Normalize a Markdown header line and extract a clean candidate name if valid."""
    rejoined = re.sub(r"\s*\*\*([A-Za-zÀ-ÿ])\*\*\s*", r"\1", raw_line)
    without_tags = re.sub(r"<[^>]+>", "", rejoined)
    cleaned = re.sub(r"[#*_`>|]", "", without_tags).strip()
    if not cleaned:
        return ""
    if cleaned.lower().rstrip(":") in GENERIC_CV_HEADERS or MONTH_YEAR_RE.match(cleaned):
        return ""
    if re.search(r"cur+ic+ul+um|^c\.?\s*v\.?$", cleaned, re.IGNORECASE):
        return ""

    # Trim trailing contact/role details (URLs, emails, comma-separated titles).
    head = re.split(r"(?:www\.|https?://|\S+@\S+|,|\bemail\b|\bmob\b|\baddress\b)", cleaned, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    head = re.sub(r"\s{2,}", " ", head).strip(" :-–—")
    if not head or len(head) > 60 or not any(ch.isalpha() for ch in head):
        return ""
    if head.lower() in GENERIC_CV_HEADERS or len(head.split()) > 6:
        return ""
    return head


def extract_mailto_from_pdf_bytes(pdf_bytes: bytes) -> str:
    """Extract the first valid email from PDF mailto: link annotations."""
    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            for page in doc:
                for link in page.get_links():
                    uri = str(link.get("uri", "")).strip()
                    if uri.lower().startswith("mailto:"):
                        candidate = uri.split(":", 1)[1].split("?")[0].strip()
                        match = EMAIL_RE.search(candidate)
                        if match:
                            return match.group(0).lower()
    except Exception:
        pass
    return ""


def extract_candidate_metadata(
    markdown_text: str,
    fallback_name: str,
    pdf_bytes: bytes | None = None,
) -> dict[str, str]:
    """Extract name, email, phone, and portfolio URL from resume text and PDF links."""
    email_match = EMAIL_RE.search(markdown_text)
    email = email_match.group(0).lower() if email_match else ""
    if not email and pdf_bytes is not None:
        email = extract_mailto_from_pdf_bytes(pdf_bytes)

    phone_match = PHONE_RE.search(markdown_text)
    portfolio_match = PORTFOLIO_RE.search(markdown_text)

    candidate_name = ""
    non_empty_lines = [line for line in markdown_text.splitlines() if line.strip()][:20]
    for raw_line in non_empty_lines:
        candidate_name = _clean_candidate_name_line(raw_line)
        if candidate_name:
            break

    return {
        "nombre": candidate_name or fallback_name,
        "correo": email,
        "telefono": phone_match.group(0).strip() if phone_match else "",
        "enlace_portafolio": portfolio_match.group(0) if portfolio_match else "",
    }


def has_duplicate_application(
    index_entries: list[dict],
    email: str,
    vacancy_id: str,
) -> bool:
    """Check whether a non-empty email already exists for the same vacancy."""
    normalized_email = email.strip().lower()
    if not normalized_email:
        return False
    return any(
        entry.get("correo", "").strip().lower() == normalized_email
        and entry.get("vacante_id") == vacancy_id
        for entry in index_entries
    )


def save_application_record(
    vacancy_id: str,
    markdown_text: str,
    metadata: dict[str, str],
    source_type: str,
    pdf_bytes: bytes | None = None,
    category: str = "",
) -> dict:
    """Persist one candidate application folder and return its index summary."""
    postulacion_id = generate_id("post")
    application_dir = APPLICATIONS_DIR / postulacion_id
    application_dir.mkdir(parents=True, exist_ok=True)

    if pdf_bytes is not None:
        (application_dir / "cv_original.pdf").write_bytes(pdf_bytes)
    (application_dir / "cv.md").write_text(markdown_text, encoding="utf-8")

    timestamp = datetime.now().isoformat(timespec="seconds")
    profile_payload = {
        "postulacion_id": postulacion_id,
        "vacante_id": vacancy_id,
        "nombre": metadata["nombre"],
        "correo": metadata["correo"],
        "telefono": metadata["telefono"],
        "enlace_portafolio": metadata["enlace_portafolio"],
        "fuente": source_type,
        "fecha_postulacion": timestamp,
        "estado": "ingestado",
        "ruta_cv_md": f"data/postulaciones/{postulacion_id}/cv.md",
    }
    save_json(application_dir / "perfil.json", profile_payload)

    return {
        "postulacion_id": postulacion_id,
        "vacante_id": vacancy_id,
        "nombre": metadata["nombre"],
        "correo": metadata["correo"],
        "telefono": metadata["telefono"],
        "fuente": source_type,
        "fecha_postulacion": timestamp,
        "estado": "ingestado",
    }


def prune_orphaned_applications() -> int:
    """Remove index entries and post_* folders whose vacancy no longer exists."""
    existing_vacancies = {
        path.parent.name
        for path in VACANCIES_DIR.glob("*/vacante.json")
    } if VACANCIES_DIR.exists() else set()

    index_entries = load_json_list(INDEX_PATH)
    kept_entries: list[dict] = []
    removed = 0
    for entry in index_entries:
        if entry.get("vacante_id") in existing_vacancies:
            kept_entries.append(entry)
        else:
            removed += 1
            post_id = entry.get("postulacion_id", "")
            if post_id:
                app_folder = APPLICATIONS_DIR / post_id
                if app_folder.exists():
                    shutil.rmtree(app_folder)

    if APPLICATIONS_DIR.exists():
        for app_folder in APPLICATIONS_DIR.glob("post_*"):
            if not app_folder.is_dir():
                continue
            perfil_path = app_folder / "perfil.json"
            if perfil_path.is_file():
                try:
                    vac_id = json.loads(perfil_path.read_text(encoding="utf-8")).get("vacante_id")
                except Exception:
                    vac_id = None
                if vac_id not in existing_vacancies:
                    shutil.rmtree(app_folder)
                    removed += 1

    if removed or len(kept_entries) != len(index_entries):
        save_json(INDEX_PATH, kept_entries)
    return removed


def delete_vacancy_and_applications(vacancy_id: str) -> None:
    """Delete a vacancy folder and all candidate applications linked to it."""
    vacancy_folder = VACANCIES_DIR / vacancy_id
    if vacancy_folder.exists():
        shutil.rmtree(vacancy_folder)

    index_entries = load_json_list(INDEX_PATH)
    kept_entries: list[dict] = []
    for entry in index_entries:
        if entry.get("vacante_id") == vacancy_id:
            post_id = entry.get("postulacion_id", "")
            if post_id:
                app_folder = APPLICATIONS_DIR / post_id
                if app_folder.exists():
                    shutil.rmtree(app_folder)
        else:
            kept_entries.append(entry)
    save_json(INDEX_PATH, kept_entries)
    prune_orphaned_applications()


def delete_application(postulacion_id: str) -> bool:
    """Delete one candidate application folder, its index entry, and any invitation."""
    app_folder = APPLICATIONS_DIR / postulacion_id
    existed = app_folder.exists()
    if existed:
        shutil.rmtree(app_folder)

    index_entries = load_json_list(INDEX_PATH)
    kept_entries = [e for e in index_entries if e.get("postulacion_id") != postulacion_id]
    if len(kept_entries) != len(index_entries):
        existed = True
        save_json(INDEX_PATH, kept_entries)

    invitations_path = DATA_DIR / "invitaciones.json"
    if invitations_path.is_file():
        inv_entries = load_json_list(invitations_path)
        kept_inv = [i for i in inv_entries if i.get("postulacion_id") != postulacion_id]
        if len(kept_inv) != len(inv_entries):
            save_json(invitations_path, kept_inv)

    return existed
