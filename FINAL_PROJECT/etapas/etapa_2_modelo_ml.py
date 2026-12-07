import csv
import hashlib
import json
import os
import re
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

from etapas.etapa_1_ingesta import DATA_DIR, INDEX_PATH, VACANCIES_DIR, load_json_list, save_json
from etapas.invitaciones import dispatch_stage2_invitations

MODELS_DIR = DATA_DIR / "modelos"
KERAS_MODEL_PATH = MODELS_DIR / "keras_afinidad.keras"
RF_MODEL_PATH = MODELS_DIR / "rf_incertidumbre.joblib"
MODEL_META_PATH = MODELS_DIR / "model_meta.json"
EMBED_CACHE_PATH = MODELS_DIR / "embed_cache.joblib"
DATASET_CSV_PATH = Path(__file__).resolve().parent.parent / "documentacion" / "UpdatedResumeDataSet.csv"
STOPWORDS_ES_EN = {
    "para", "como", "pero", "sobre", "entre", "desde", "hasta", "donde", "cuando",
    "esta", "este", "estos", "estas", "una", "unos", "unas", "con", "sin", "por",
    "las", "los", "del", "que", "and", "the", "for", "with", "from", "that", "this",
    "have", "has", "are", "was", "were", "will", "can", "all", "not", "you", "your",
    "job", "description", "role", "position", "company", "work", "working", "related",
    "fields", "execute", "ensure", "ensuring", "reading", "plans", "ability", "strong",
    "cargo", "empresa", "puesto", "trabajo", "funciones", "requisitos", "objetivo",
}


def _detect_language(text: str) -> str:
    """Detect whether a document is primarily Spanish ('es') or English ('en')."""
    lower = text.lower()
    es_hits = sum(
        1 for w in (" para ", " con ", " los ", " las ", " experiencia ", " diseño ", " cargo ")
        if w in lower
    )
    en_hits = sum(
        1 for w in (" the ", " and ", " with ", " for ", " experience ", " skills ", " work ")
        if w in lower
    )
    return "es" if es_hits > en_hits else "en"


def _read_gemini_api_key() -> str:
    """Read GEMINI_API_KEY or GOOGLE_API_KEY from environment or Streamlit secrets."""
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    if not key:
        try:
            import streamlit as st

            key = str(st.secrets.get("GEMINI_API_KEY", "") or st.secrets.get("GOOGLE_API_KEY", ""))
        except Exception:
            key = ""
    return key.strip()


def _translate_text(text: str, target_lang_name: str) -> str | None:
    """Translate Markdown text once with local ChatOllama or cloud Gemini if available."""
    sys_msg = (
        "You are a technical translator. Translate the job description accurately "
        "preserving technical terms and Markdown structure. Return only the translation."
    )
    human_msg = f"Translate to {target_lang_name}:\n\n{text[:4000]}"
    try:
        import ollama

        models_info = ollama.list()
        available = [m.model for m in getattr(models_info, "models", [])]
        chat_model = next((m for m in available if "embed" not in m and "nomic" not in m), None)
        if chat_model:
            llm = ChatOllama(model=chat_model, temperature=0.1)
            translated = str(llm.invoke([("system", sys_msg), ("human", human_msg)]).content).strip()
            if len(translated) > 50:
                return translated
    except Exception:
        pass

    api_key = _read_gemini_api_key()
    if api_key:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=api_key, temperature=0.1)
            translated = str(llm.invoke([("system", sys_msg), ("human", human_msg)]).content).strip()
            if len(translated) > 50:
                return translated
        except Exception:
            pass
    return None


def _translate_terms_to_spanish(terms: list[str]) -> dict[str, str]:
    """Translate extracted English vacancy keywords back to Spanish once via Ollama or Gemini."""
    if not terms:
        return {}
    prompt = (
        "Traduce al español cada término técnico de esta lista como un diccionario JSON exacto "
        '{"term_en": "término_es"}. Lista: ' + json.dumps(terms, ensure_ascii=False)
    )
    try:
        import ollama

        models_info = ollama.list()
        available = [m.model for m in getattr(models_info, "models", [])]
        chat_model = next((m for m in available if "embed" not in m and "nomic" not in m), None)
        if chat_model:
            llm = ChatOllama(model=chat_model, temperature=0.0, format="json")
            parsed = json.loads(str(llm.invoke([("human", prompt)]).content))
            if isinstance(parsed, dict):
                return {str(k).lower(): str(v).strip() for k, v in parsed.items() if isinstance(v, str) and v.strip()}
    except Exception:
        pass

    api_key = _read_gemini_api_key()
    if api_key:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=api_key, temperature=0.0)
            raw = str(llm.invoke([("human", prompt + " Devuelve SOLO el JSON.")]).content)
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict):
                    return {str(k).lower(): str(v).strip() for k, v in parsed.items() if isinstance(v, str) and v.strip()}
        except Exception:
            pass
    return {}


def _split_markdown_blocks(md_text: str) -> list[str]:
    """Split a Markdown document into semantic chunks using LangChain splitter."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
        separators=["\n## ", "\n### ", "\n\n", "\n", " "],
    )
    chunks = [c.strip() for c in splitter.split_text(md_text) if len(c.strip()) > 30]
    return chunks or [md_text.strip()]


def _extract_key_terms(md_text: str, limit: int = 25) -> list[str]:
    """Extract representative domain keywords from vacancy Markdown."""
    tokens = re.findall(r"[A-Za-zÀ-ÿ0-9+#.-]{3,}", md_text.lower())
    freq: dict[str, int] = {}
    for tok in tokens:
        if tok in STOPWORDS_ES_EN or tok.isdigit():
            continue
        freq[tok] = freq.get(tok, 0) + 1
    ranked = sorted(freq.items(), key=lambda item: item[1], reverse=True)
    return [term for term, _ in ranked[:limit]]


def _get_ollama_embeddings() -> tuple[object, str] | tuple[None, None]:
    """Return OllamaEmbeddings locally, or GoogleGenerativeAIEmbeddings in cloud if API key is set."""
    try:
        import ollama

        models_info = ollama.list()
        available = [m.model for m in getattr(models_info, "models", [])]
        if available:
            embed_model = next(
                (m for m in available if "nomic" in m or "embed" in m),
                available[0],
            )
            return OllamaEmbeddings(model=embed_model, client_kwargs={"timeout": 10.0}), embed_model
    except Exception:
        pass

    api_key = _read_gemini_api_key()
    if api_key:
        try:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            return (
                GoogleGenerativeAIEmbeddings(model="models/text-embedding-004", google_api_key=api_key),
                "Gemini text-embedding-004",
            )
        except Exception:
            pass
    return None, None


def _embed_with_cache(
    texts: list[str],
    embedder: object,
    embed_model: str | None,
    cache_path: Path = EMBED_CACHE_PATH,
    max_chars: int = 2500,
) -> list[list[float]] | None:
    """Embed texts using a disk cache keyed by model and SHA-256 of truncated text."""
    cache: dict[str, list[float]] = {}
    if cache_path.is_file():
        try:
            loaded = joblib.load(cache_path)
            if isinstance(loaded, dict):
                cache = loaded
        except Exception:
            cache = {}

    model_tag = embed_model or "embed"
    truncated = [t[:max_chars] for t in texts]
    keys = [f"{model_tag}::{hashlib.sha256(t.encode('utf-8')).hexdigest()}" for t in truncated]

    missing_pairs: list[tuple[str, str]] = []
    seen_missing: set[str] = set()
    for key, text in zip(keys, truncated):
        if key not in cache and key not in seen_missing:
            seen_missing.add(key)
            missing_pairs.append((key, text))

    if missing_pairs:
        new_vectors = embedder.embed_documents([text for _, text in missing_pairs])
        if len(new_vectors) != len(missing_pairs):
            return None
        for (key, _), vec in zip(missing_pairs, new_vectors):
            cache[key] = list(vec)
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(cache, cache_path, compress=3)
        except Exception:
            pass

    return [cache[key] for key in keys]


def compute_semantic_vectors(
    texts: list[str],
    embedder: OllamaEmbeddings | None = None,
    embed_model: str | None = None,
) -> tuple[np.ndarray, str]:
    """Project Markdown texts into a metric space (OllamaEmbeddings or TF-IDF + SVD fallback)."""
    if embedder is not None:
        try:
            vectors = _embed_with_cache(texts, embedder, embed_model)
            if vectors is not None and len(vectors) == len(texts):
                return np.array(vectors, dtype=np.float32), f"ChromaDB + OllamaEmbeddings ({embed_model})"
        except Exception:
            pass

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=3000)
    tfidf_matrix = vectorizer.fit_transform(texts)
    n_components = min(64, tfidf_matrix.shape[0] - 1, tfidf_matrix.shape[1] - 1)
    if n_components >= 2:
        svd = TruncatedSVD(n_components=n_components, random_state=42)
        return svd.fit_transform(tfidf_matrix), "Proyección Semántica (TF-IDF + SVD · Respaldo local)"
    return tfidf_matrix.toarray(), "TF-IDF Vectorizado (Respaldo local)"


def _build_vacancy_chroma_index(
    vacancy_blocks: list[str],
    embedder: OllamaEmbeddings | None,
) -> Chroma | None:
    """Index vacancy chunks in an in-memory Chroma vector store when Ollama is active."""
    if embedder is None:
        return None
    try:
        docs = [
            Document(page_content=block, metadata={"bloque": idx + 1})
            for idx, block in enumerate(vacancy_blocks)
        ]
        return Chroma.from_documents(
            documents=docs,
            embedding=embedder,
            collection_name="tam_vacante_activa",
        )
    except Exception:
        return None


def _term_in_text(term: str, text_lower: str) -> bool:
    """Check whether a keyword appears as a standalone token in lowercased text."""
    pattern = rf"(?<![A-Za-zÀ-ÿ0-9_+#]){re.escape(term)}(?![A-Za-zÀ-ÿ0-9_+#])"
    return bool(re.search(pattern, text_lower))


def _score_candidate_against_vacancy(
    cv_md: str,
    sim_global_val: float,
    sim_blocks_row: np.ndarray,
    vacancy_terms: list[str],
    vacancy_blocks: list[str] | None = None,
) -> tuple[list[float], dict]:
    """Compute the 4 normalized features and base XAI dictionary for one CV."""
    cv_lower = cv_md.lower()
    matched = [t for t in vacancy_terms if _term_in_text(t, cv_lower)]
    missing = [t for t in vacancy_terms if not _term_in_text(t, cv_lower)]

    global_score = float(np.clip(sim_global_val, 0.0, 1.0))
    block_score = float(np.clip(np.mean(sim_blocks_row), 0.0, 1.0))
    term_coverage = len(matched) / max(len(vacancy_terms), 1)
    depth_score = float(np.clip(len(cv_md.split()) / 450.0, 0.0, 1.0))

    rag_blocks: list[str] = []
    if vacancy_blocks and len(sim_blocks_row) == len(vacancy_blocks):
        top_indices = np.argsort(sim_blocks_row)[::-1][: min(2, len(vacancy_blocks))]
        rag_blocks = [
            f"[Bloque {int(b_idx) + 1}] {vacancy_blocks[int(b_idx)][:180].strip()}..."
            for b_idx in top_indices
        ]

    feature_vec = [global_score, block_score, term_coverage, depth_score]
    xai_item = {
        "similitud_global": round(global_score, 4),
        "similitud_secciones": round(block_score, 4),
        "cobertura_terminos": round(term_coverage, 4),
        "profundidad_cv": round(depth_score, 4),
        "terminos_coincidentes": matched[:10],
        "terminos_faltantes": missing[:8],
        "bloques_chroma": rag_blocks,
    }
    return feature_vec, xai_item


def build_feature_matrix(
    vacancy_md: str,
    candidate_mds: list[str],
) -> tuple[np.ndarray, list[dict], str]:
    """Build normalized feature matrix X comparing each cv.md against vacante.md."""
    vacancy_terms = _extract_key_terms(vacancy_md, limit=25)
    vacancy_blocks = _split_markdown_blocks(vacancy_md)
    embedder, embed_model = _get_ollama_embeddings()

    all_texts = [vacancy_md] + vacancy_blocks + candidate_mds
    vectors, backend_name = compute_semantic_vectors(all_texts, embedder, embed_model)

    vec_vacancy = vectors[0:1]
    vec_blocks = vectors[1 : 1 + len(vacancy_blocks)]
    vec_candidates = vectors[1 + len(vacancy_blocks) :]

    sim_global = cosine_similarity(vec_candidates, vec_vacancy).ravel()
    sim_blocks = cosine_similarity(vec_candidates, vec_blocks)

    features: list[list[float]] = []
    xai_details: list[dict] = []

    for idx, cv_md in enumerate(candidate_mds):
        feat, xai_item = _score_candidate_against_vacancy(
            cv_md=cv_md,
            sim_global_val=float(sim_global[idx]),
            sim_blocks_row=sim_blocks[idx],
            vacancy_terms=vacancy_terms,
            vacancy_blocks=vacancy_blocks,
        )
        features.append(feat)
        xai_details.append(xai_item)

    return np.array(features, dtype=np.float32), xai_details, backend_name


def _build_training_dataset_from_csv() -> tuple[np.ndarray, np.ndarray, str]:
    """Build real labeled (vacancy_profile, resume) feature pairs from UpdatedResumeDataSet.csv."""
    if not DATASET_CSV_PATH.is_file():
        rng = np.random.default_rng(42)
        x_synth = rng.uniform(0.0, 1.0, size=(800, 4)).astype(np.float32)
        weighted = 0.40 * x_synth[:, 0] + 0.25 * x_synth[:, 1] + 0.25 * x_synth[:, 2] + 0.10 * x_synth[:, 3]
        y_synth = (weighted >= 0.44).astype(np.float32)
        return x_synth, y_synth, "Sintético (respaldo)"

    by_cat: dict[str, list[str]] = {}
    with DATASET_CSV_PATH.open("r", encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            cat = (row.get("Category") or "").strip()
            resume = (row.get("Resume") or "").strip()
            if cat and len(resume) > 80:
                by_cat.setdefault(cat, []).append(resume)

    rng = np.random.default_rng(42)
    pair_profiles: list[tuple[str, list[str], list[str], list[str], int]] = []
    all_cats = [c for c, items in by_cat.items() if len(items) >= 4]

    for cat in all_cats:
        resumes = by_cat[cat]
        # Use first 2 resumes to synthesize the target vacancy profile; keep the rest for evaluation.
        profile_text = "\n\n".join(resumes[:2])
        vac_terms = _extract_key_terms(profile_text, limit=25)
        vac_blocks = _split_markdown_blocks(profile_text)[:4]

        positives = resumes[2:14]
        other_cats = [c for c in all_cats if c != cat]
        negatives: list[str] = []
        for _ in range(len(positives)):
            neg_cat = other_cats[int(rng.integers(0, len(other_cats)))]
            neg_pool = by_cat[neg_cat]
            negatives.append(neg_pool[int(rng.integers(0, len(neg_pool)))])

        for pos_cv in positives:
            pair_profiles.append((profile_text, vac_blocks, vac_terms, pos_cv, 1))
        for neg_cv in negatives:
            pair_profiles.append((profile_text, vac_blocks, vac_terms, neg_cv, 0))

    # Vectorize all unique texts once with TF-IDF + SVD for fast, reproducible offline training.
    unique_texts: list[str] = []
    text_to_idx: dict[str, int] = {}

    def _register(t: str) -> int:
        if t not in text_to_idx:
            text_to_idx[t] = len(unique_texts)
            unique_texts.append(t)
        return text_to_idx[t]

    for prof, blocks, _, cv_text, _ in pair_profiles:
        _register(prof)
        for b in blocks:
            _register(b)
        _register(cv_text)

    vectors, _ = compute_semantic_vectors(unique_texts, embedder=None, embed_model=None)
    x_rows: list[list[float]] = []
    y_rows: list[float] = []

    for prof, blocks, vac_terms, cv_text, label in pair_profiles:
        v_prof = vectors[text_to_idx[prof] : text_to_idx[prof] + 1]
        v_blocks = np.vstack([vectors[text_to_idx[b]] for b in blocks])
        v_cv = vectors[text_to_idx[cv_text] : text_to_idx[cv_text] + 1]

        sim_g = float(cosine_similarity(v_cv, v_prof)[0, 0])
        sim_b = cosine_similarity(v_cv, v_blocks).ravel()
        feat, _ = _score_candidate_against_vacancy(
            cv_md=cv_text,
            sim_global_val=sim_g,
            sim_blocks_row=sim_b,
            vacancy_terms=vac_terms,
        )
        x_rows.append(feat)
        y_rows.append(float(label))

    return np.array(x_rows, dtype=np.float32), np.array(y_rows, dtype=np.float32), "UpdatedResumeDataSet.csv"


def get_model_status() -> dict:
    """Return metadata for the persisted Stage 2 models if they exist on disk."""
    if KERAS_MODEL_PATH.is_file() and RF_MODEL_PATH.is_file() and MODEL_META_PATH.is_file():
        try:
            meta = json.loads(MODEL_META_PATH.read_text(encoding="utf-8"))
            meta["persisted"] = True
            return meta
        except Exception:
            pass
    return {"persisted": False}


def load_or_train_models(force_retrain: bool = False) -> tuple[object, RandomForestClassifier, dict]:
    """Load persisted Keras + Random Forest models from data/modelos, or train and save them."""
    import tensorflow as tf

    if not force_retrain and KERAS_MODEL_PATH.is_file() and RF_MODEL_PATH.is_file():
        try:
            keras_model = tf.keras.models.load_model(KERAS_MODEL_PATH)
            rf_model = joblib.load(RF_MODEL_PATH)
            meta = get_model_status()
            meta["loaded_from_disk"] = True
            return keras_model, rf_model, meta
        except Exception:
            pass

    x_data, y_data, source_name = _build_training_dataset_from_csv()
    x_train, x_val, y_train, y_val = train_test_split(
        x_data, y_data, test_size=0.20, random_state=42, stratify=y_data
    )

    inputs = tf.keras.layers.Input(shape=(4,), name="matriz_x")
    hidden = tf.keras.layers.Dense(16, activation="relu")(inputs)
    dropped = tf.keras.layers.Dropout(0.15)(hidden)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="sigmoide_afinidad")(dropped)
    keras_model = tf.keras.Model(inputs=inputs, outputs=outputs)
    keras_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    keras_model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=30,
        batch_size=32,
        verbose=0,
    )
    _, keras_val_acc = keras_model.evaluate(x_val, y_val, verbose=0)
    keras_val_probs = keras_model.predict(x_val, verbose=0).ravel()
    keras_val_auc = float(roc_auc_score(y_val, keras_val_probs))

    rf_model = RandomForestClassifier(
        n_estimators=50,
        max_depth=4,
        min_samples_leaf=10,
        random_state=42,
    )
    rf_model.fit(x_train, y_train.astype(int))
    rf_val_acc = float(rf_model.score(x_val, y_val.astype(int)))
    rf_val_probs = rf_model.predict_proba(x_val)[:, 1]
    rf_val_auc = float(roc_auc_score(y_val.astype(int), rf_val_probs))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    keras_model.save(KERAS_MODEL_PATH)
    joblib.dump(rf_model, RF_MODEL_PATH)

    meta = {
        "persisted": True,
        "loaded_from_disk": False,
        "source": source_name,
        "n_samples": int(len(x_data)),
        "keras_val_accuracy": round(float(keras_val_acc), 4),
        "keras_val_auc": round(keras_val_auc, 4),
        "rf_val_accuracy": round(rf_val_acc, 4),
        "rf_val_auc": round(rf_val_auc, 4),
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_json(MODEL_META_PATH, meta)
    return keras_model, rf_model, meta


def _build_xai_recommendation(
    affinity: float,
    uncertainty: float,
    uncertainty_high: bool,
    verdict: str,
    xai_item: dict,
) -> tuple[str, list[str]]:
    """Build a human-readable XAI diagnosis and targeted interview questions."""
    missing = xai_item.get("terminos_faltantes", [])
    matched = xai_item.get("terminos_coincidentes", [])
    depth = float(xai_item.get("profundidad_cv", 0.0))

    reasons: list[str] = []
    if uncertainty_high:
        reasons.append(f"incertidumbre alta ({uncertainty:.3f}) entre los árboles del Random Forest")
    else:
        reasons.append(f"certeza estable (incertidumbre {uncertainty:.3f})")

    if missing:
        reasons.append(f"brechas en requisitos clave: {', '.join(missing[:4])}")
    if depth < 0.35:
        reasons.append("descripción breve de proyectos/experiencia en el CV")

    if verdict == "aprobado_filtro_1":
        diagnosis = f"Encaja bien ({round(affinity * 100, 1)}% afinidad) con " + "; ".join(reasons) + "."
    elif verdict == "pasa_por_incertidumbre":
        diagnosis = (
            f"Pasa a validación práctica en Filtro 3 ({round(affinity * 100, 1)}% afinidad): "
            + "; ".join(reasons)
            + "."
        )
    else:
        diagnosis = f"No alcanza el umbral ({round(affinity * 100, 1)}% afinidad): " + "; ".join(reasons) + "."

    questions: list[str] = []
    for term in missing[:2]:
        questions.append(
            f"¿Tenés experiencia práctica o proyectos reales aplicando **{term}**? Describí un problema que hayas resuelto con ello."
        )
    if matched:
        questions.append(
            f"Mencionás **{matched[0]}** en tu hoja de vida: ¿qué rol técnico específico cumpliste y cómo validaste los resultados?"
        )
    return diagnosis, questions


def classify_stage2_verdict(
    affinity: float,
    uncertainty: float,
    threshold: float,
    unc_cutoff: float,
) -> tuple[str, bool]:
    """Classify Stage 2 verdict from affinity and RF uncertainty without discarding high-affinity uncertain CVs."""
    uncertainty_high = uncertainty >= unc_cutoff
    medium_threshold = max(threshold - 0.05, 0.45)

    if affinity >= threshold and not uncertainty_high:
        return "aprobado_filtro_1", False
    if affinity >= medium_threshold and uncertainty_high:
        return "pasa_por_incertidumbre", True
    return "descartado_filtro_1", uncertainty_high


def evaluate_vacancy_candidates(vacancy_id: str) -> tuple[list[dict], str]:
    """Evaluate all cv.md files for a vacancy using Keras + Random Forest uncertainty."""
    vacancy_dir = VACANCIES_DIR / vacancy_id
    vacancy_json = json.loads((vacancy_dir / "vacante.json").read_text(encoding="utf-8"))
    vacancy_md = (vacancy_dir / "vacante.md").read_text(encoding="utf-8")
    threshold = float(vacancy_json.get("umbral_minimo", 0.70))

    index_entries = load_json_list(INDEX_PATH)
    target_entries = [e for e in index_entries if e.get("vacante_id") == vacancy_id]
    if not target_entries:
        return [], "Sin postulantes"

    candidate_mds: list[str] = []
    valid_entries: list[dict] = []
    for entry in target_entries:
        cv_path = DATA_DIR / "postulaciones" / entry["postulacion_id"] / "cv.md"
        if cv_path.is_file():
            candidate_mds.append(cv_path.read_text(encoding="utf-8"))
            valid_entries.append(entry)

    if not valid_entries:
        return [], "Sin archivos cv.md"

    vac_lang = _detect_language(vacancy_md)
    cv_langs = [_detect_language(cv[:1500]) for cv in candidate_mds]

    x_matrix = np.zeros((len(valid_entries), 4), dtype=np.float32)
    xai_list: list[dict] = [{} for _ in valid_entries]
    backend_names: list[str] = []
    translated_used = False

    for lang_code, lang_name in (("es", "Spanish"), ("en", "English")):
        indices = [i for i, lang in enumerate(cv_langs) if lang == lang_code]
        if not indices:
            continue

        group_vacancy_md = vacancy_md
        if lang_code != vac_lang:
            translated = _translate_text(vacancy_md, lang_name)
            if translated:
                group_vacancy_md = translated
                translated_used = True

        group_mds = [candidate_mds[i] for i in indices]
        group_x, group_xai, group_backend = build_feature_matrix(group_vacancy_md, group_mds)
        if vac_lang == "es" and lang_code != "es":
            unique_terms = sorted(
                {
                    t
                    for item in group_xai
                    for t in (item.get("terminos_coincidentes", []) + item.get("terminos_faltantes", []))
                }
            )
            term_map = _translate_terms_to_spanish(unique_terms)
            if term_map:
                for item in group_xai:
                    item["terminos_coincidentes"] = [
                        term_map.get(t.lower(), t) for t in item.get("terminos_coincidentes", [])
                    ]
                    item["terminos_faltantes"] = [
                        term_map.get(t.lower(), t) for t in item.get("terminos_faltantes", [])
                    ]
        backend_names.append(group_backend)
        for pos, orig_idx in enumerate(indices):
            x_matrix[orig_idx] = group_x[pos]
            xai_list[orig_idx] = group_xai[pos]

    backend_name = backend_names[0] if backend_names else "Sin datos"
    if translated_used:
        backend_name = f"{backend_name} + Cruce bilingüe"
    keras_model, rf_model, _ = load_or_train_models()

    keras_probs = keras_model.predict(x_matrix, verbose=0).ravel()
    tree_votes = np.array([tree.predict_proba(x_matrix)[:, 1] for tree in rf_model.estimators_])
    rf_uncertainty = np.std(tree_votes, axis=0)
    unc_cutoff = (
        max(float(np.percentile(rf_uncertainty, 85)), 0.15)
        if len(valid_entries) >= 5
        else 0.22
    )

    results: list[dict] = []
    for idx, entry in enumerate(valid_entries):
        affinity = float(np.clip(keras_probs[idx], 0.0, 1.0))
        uncertainty = float(np.clip(rf_uncertainty[idx], 0.0, 1.0))

        verdict, uncertainty_high = classify_stage2_verdict(
            affinity=affinity,
            uncertainty=uncertainty,
            threshold=threshold,
            unc_cutoff=unc_cutoff,
        )

        diagnosis, suggested_questions = _build_xai_recommendation(
            affinity=affinity,
            uncertainty=uncertainty,
            uncertainty_high=uncertainty_high,
            verdict=verdict,
            xai_item=xai_list[idx],
        )
        xai_payload = {
            **xai_list[idx],
            "diagnostico": diagnosis,
            "preguntas_sugeridas": suggested_questions,
        }

        eval_payload = {
            "postulacion_id": entry["postulacion_id"],
            "vacante_id": vacancy_id,
            "nombre": entry.get("nombre", ""),
            "correo": entry.get("correo", ""),
            "telefono": entry.get("telefono", ""),
            "afinidad": round(affinity, 4),
            "incertidumbre": round(uncertainty, 4),
            "veredicto_filtro_1": verdict,
            "backend_vectorial": backend_name,
            "xai": xai_payload,
        }
        eval_path = DATA_DIR / "postulaciones" / entry["postulacion_id"] / "evaluacion_tam.json"
        save_json(eval_path, eval_payload)
        entry["estado"] = verdict
        results.append(eval_payload)

    save_json(INDEX_PATH, index_entries)
    results.sort(key=lambda item: item["afinidad"], reverse=True)
    dispatch_stage2_invitations(
        vacancy_id=vacancy_id,
        vacancy_title=vacancy_json.get("cargo", vacancy_id),
        evaluations=results,
    )
    return results, backend_name
