import hashlib
import json
import os
import random
import re
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from etapas.etapa_1_ingesta import DATA_DIR, INDEX_PATH, VACANCIES_DIR, load_json_list, save_json
from etapas.etapa_2_modelo_ml import _get_ollama_embeddings, _read_gemini_api_key

SKILL_PATH = Path(__file__).resolve().parent.parent / "skill_evaluador.md"
RESOURCES_DIR = DATA_DIR / "recursos"
DEFAULT_DIAGNOSTIC_SVG = RESOURCES_DIR / "falla_placa_diagnostico.svg"

OFF_TOPIC_KEYWORDS = ("capital de", "presidente", "chiste", "receta", "clima", "horoscopo")
STAGE3_TIME_LIMIT_SEC = 40.0
STAGE3_FALLBACK_STEPS = [
    "Medir variables base y reproducir la anomalía en entorno controlado",
    "Inspeccionar el componente o módulo con mayor degradación",
    "Aislar la etapa afectada para descartar fallos en cascada",
    "Aplicar corrección y validar estabilidad bajo carga nominal",
]


def _extract_vacancy_keywords(vacancy_id: str, limit: int = 8) -> tuple[str, str, list[str]]:
    """Return (cargo, vacante_md_excerpt, top_keywords) for any uploaded vacancy."""
    vac_json_path = VACANCIES_DIR / vacancy_id / "vacante.json"
    vac_md_path = VACANCIES_DIR / vacancy_id / "vacante.md"
    cargo = "Cargo Técnico"
    if vac_json_path.is_file():
        cargo = json.loads(vac_json_path.read_text(encoding="utf-8")).get("cargo", cargo)
    vac_md = vac_md_path.read_text(encoding="utf-8") if vac_md_path.is_file() else cargo

    stopwords = {
        "para", "como", "pero", "sobre", "entre", "desde", "hasta", "donde", "cuando",
        "esta", "este", "estos", "estas", "una", "unos", "unas", "con", "sin", "por",
        "las", "los", "del", "que", "and", "the", "for", "with", "from", "that", "this",
        "experiencia", "requisitos", "cargo", "perfil", "manejo", "conocimientos",
        "buscamos", "requerimos", "empresa", "area", "área", "trabajo", "equipo",
    }
    tokens = re.findall(r"[A-Za-zÀ-ÿ0-9+#.-]{3,}", vac_md.lower())
    freq: dict[str, int] = {}
    for tok in tokens:
        if tok in stopwords or tok.isdigit():
            continue
        freq[tok] = freq.get(tok, 0) + 1
    ranked = [w for w, _ in sorted(freq.items(), key=lambda x: x[1], reverse=True)[:limit]]
    return cargo, vac_md[:1500], ranked or ["sistema", "diagnostico", "calidad", "proceso"]


def _fallback_visual_case(vacancy_id: str, seed_idx: int = 0) -> dict:
    """Build a domain-adapted visual diagnostic case from vacante.md with distinct variants per candidate."""
    cargo, vac_md, keywords = _extract_vacancy_keywords(vacancy_id, limit=12)
    lower_all = f"{cargo} {vac_md}".lower()
    is_hardware = any(k in lower_all for k in ("embebid", "firmware", "pcb", "stm32", "ldo", "microcontrolador", "electr"))

    if is_hardware:
        hw_scenarios = [
            {
                "titulo_diagrama": f"BANCO DE PRUEBAS · {cargo.upper()}",
                "layout_variant": 0,
                "contexto_escenario": (
                    f"En el banco de pruebas de {cargo}, el equipo alimentado a 12V dejó de iniciar tras una prueba de carga. "
                    "El regulador LDO U2 pasa de 12V a 5V para alimentar el microcontrolador."
                ),
                "nodos": [
                    {"nombre": "Fuente 12V", "estado": "IN: 12.0V OK", "nivel": "ok"},
                    {"nombre": "LDO U2 (5V)", "estado": "Temp: 112 °C · OUT: 1.8V", "nivel": "warn"},
                    {"nombre": "MCU / Carga", "estado": "No arranca", "nivel": "err"},
                ],
                "alerta_sintoma": "C4 en línea de 5V presenta sobrecalentamiento y baja impedancia a GND.",
                "diagnostico_opciones": {
                    "A": "Corto o baja impedancia en C4 que sobrecarga el LDO U2, cae la salida a 1.8V e impide el arranque del MCU.",
                    "B": "Fallo en la fuente principal de 12V que entrega voltaje insuficiente antes de entrar al regulador LDO U2.",
                    "C": "Error de programación en el firmware del MCU STM32 que no afecta la temperatura ni el voltaje de salida de U2.",
                },
                "diagnostico_correcto": "A",
                "pasos_correctos": [
                    "Medir voltaje de entrada y salida",
                    "Inspeccionar componente con sobrecalentamiento (C4 / LDO)",
                    "Aislar la carga (desconectar MCU o retirar C4)",
                    "Reemplazar componente dañado y verificar 5V estables",
                ],
                "contexto_trampa": "la línea de alimentación 5V y el componente C4 / regulador LDO",
            },
            {
                "titulo_diagrama": f"DIAGNÓSTICO BUS I2C · {cargo.upper()}",
                "layout_variant": 1,
                "contexto_escenario": (
                    f"Durante la validación de telemetría para {cargo}, el microcontrolador maestro intenta leer un sensor I2C, "
                    "pero el bus queda bloqueado en nivel bajo y la lectura falla por timeout."
                ),
                "nodos": [
                    {"nombre": "MCU Maestro", "estado": "SCL activo · Timeout", "nivel": "warn"},
                    {"nombre": "Bus I2C (SDA/SCL)", "estado": "SDA fijo en 0.2V", "nivel": "err"},
                    {"nombre": "Sensor Esclavo", "estado": "Sin respuesta ACK", "nivel": "warn"},
                ],
                "alerta_sintoma": "Resistencia pull-up de SDA abierta o pin SDA en corto impide liberar el bus.",
                "diagnostico_opciones": {
                    "A": "La línea SDA está forzada a nivel bajo por falta de pull-up o corto en el bus, impidiendo generar condiciones START/ACK.",
                    "B": "El cristal externo del MCU oscila al doble de frecuencia y acelera el reloj del bus por encima del límite.",
                    "C": "El puerto UART de depuración está desconectado y bloquea físicamente la línea SDA del sensor.",
                },
                "diagnostico_correcto": "A",
                "pasos_correctos": [
                    "Medir tensión en reposo de SDA y SCL con multímetro",
                    "Capturar tramas de reloj y datos con analizador lógico",
                    "Desconectar esclavos o revisar resistencias pull-up de 3.3V",
                    "Restaurar pull-up y verificar trama ACK válida",
                ],
                "contexto_trampa": "el bloqueo en bajo de la línea SDA del bus I2C",
            },
            {
                "titulo_diagrama": f"FALLA DE POTENCIA · {cargo.upper()}",
                "layout_variant": 2,
                "contexto_escenario": (
                    f"En pruebas de campo para {cargo}, el sistema opera bien en vacío, pero cada vez que se activa el actuador de salida "
                    "el microcontrolador se reinicia por brown-out."
                ),
                "nodos": [
                    {"nombre": "Batería / Fuente", "estado": "Caída a 3.1V en pico", "nivel": "err"},
                    {"nombre": "Etapa Driver", "estado": "Pico 2.4A al conmutar", "nivel": "warn"},
                    {"nombre": "MCU Control", "estado": "Reset Brown-Out", "nivel": "warn"},
                ],
                "alerta_sintoma": "Caída transitoria de tensión al conmutar carga inductiva dispara reset del MCU.",
                "diagnostico_opciones": {
                    "A": "Pico de corriente en el driver provoca caída de tensión en la fuente y dispara el detector de brown-out del MCU.",
                    "B": "El sensor de temperatura interno del MCU está descalibrado y apaga el sistema por software.",
                    "C": "Falta memoria Flash disponible para almacenar el bootloader del microcontrolador.",
                },
                "diagnostico_correcto": "A",
                "pasos_correctos": [
                    "Medir con osciloscopio la caída de riel durante la conmutación",
                    "Cuantificar corriente pico del actuador y resistencia de pista",
                    "Agregar capacitancia de desacoplo/bulk y diodo flyback",
                    "Verificar estabilidad del riel sin resets bajo carga máxima",
                ],
                "contexto_trampa": "el reset por brown-out ante picos de corriente en la etapa driver",
            },
            {
                "titulo_diagrama": f"RUIDO EN ADQUISICIÓN · {cargo.upper()}",
                "layout_variant": 0,
                "contexto_escenario": (
                    f"En el módulo de instrumentación de {cargo}, las lecturas del convertidor ADC oscilan ±15% cuando arranca el motor cercano, "
                    "aunque la señal de entrada del sensor es estable."
                ),
                "nodos": [
                    {"nombre": "Sensor Analógico", "estado": "Señal DC estable OK", "nivel": "ok"},
                    {"nombre": "Pista / Filtro RC", "estado": "Acople EMI 180 mVpp", "nivel": "err"},
                    {"nombre": "ADC 12-bit", "estado": "Muestras ruidosas", "nivel": "warn"},
                ],
                "alerta_sintoma": "Interferencia electromagnética acoplada en la entrada analógica degrada la conversión ADC.",
                "diagnostico_opciones": {
                    "A": "Acople de ruido EMI sobre la ruta analógica y retorno de tierra compartido contamina la lectura del ADC.",
                    "B": "El cable USB del programador limita la resolución del ADC a solo 4 bits efectivos.",
                    "C": "La frecuencia de muestreo es demasiado baja para una señal DC constante.",
                },
                "diagnostico_correcto": "A",
                "pasos_correctos": [
                    "Observar espectro de ruido en pin del ADC con osciloscopio",
                    "Separar tierras analógica/digital y revisar lazo de retorno",
                    "Ajustar filtro RC pasabajos y apantallar cableado del sensor",
                    "Confirmar dispersión de muestras dentro de tolerancia nominal",
                ],
                "contexto_trampa": "el acople EMI y retorno de tierra en la etapa analógica del ADC",
            },
        ]
        chosen = hw_scenarios[seed_idx % len(hw_scenarios)]
        chosen["palabras_clave"] = ["corto", "bus", "voltaje", "impedancia", "osciloscopio", "ruido", "carga", "aislar"]
        return chosen

    # Rotate focus keywords and pick among 4 distinct operational/software fault topologies.
    n_kw = max(len(keywords), 1)
    focus_1 = keywords[(seed_idx + 0) % n_kw]
    focus_2 = keywords[(seed_idx + 1) % n_kw]
    focus_3 = keywords[(seed_idx + 2) % n_kw]

    sw_scenarios = [
        {
            "titulo_diagrama": f"CUELLO DE BOTELLA · {cargo.upper()}",
            "layout_variant": 0,
            "contexto_escenario": (
                f"Durante la operación normal del área de {cargo}, el módulo {focus_1} entrega solicitudes estables hacia {focus_2}, "
                f"pero bajo picos de demanda se satura {focus_2} y termina provocando fallos intermitentes en {focus_3}."
            ),
            "nodos": [
                {"nombre": f"Ingesta ({focus_1})", "estado": "Tasa nominal OK", "nivel": "ok"},
                {"nombre": f"Proceso ({focus_2})", "estado": "Cola saturada 96%", "nivel": "warn"},
                {"nombre": f"Salida ({focus_3})", "estado": "Timeouts intermitentes", "nivel": "err"},
            ],
            "alerta_sintoma": f"Saturación en {focus_2} al operar con picos de demanda en {cargo}.",
            "diagnostico_opciones": {
                "A": f"Fallo en la ingesta inicial ({focus_1}) aunque la tasa de entrada se mantiene dentro de lo nominal.",
                "B": f"Cuello de botella interno en {focus_2} que satura la cola de trabajo y provoca timeouts en {focus_3}.",
                "C": f"Problema puramente visual en {focus_3} sin relación con la saturación medida en {focus_2}.",
            },
            "diagnostico_correcto": "B",
            "pasos_correctos": [
                f"Medir latencia y tasa de entrada desde {focus_1}",
                f"Inspeccionar cola, CPU y bloqueos dentro de {focus_2}",
                f"Aislar {focus_2} con prueba de carga controlada",
                f"Optimizar procesamiento y validar estabilidad en {focus_3}",
            ],
            "contexto_trampa": f"el cuello de botella entre {focus_2} y {focus_3} en {cargo}",
        },
        {
            "titulo_diagrama": f"DESINCRONIZACIÓN DE DATOS · {cargo.upper()}",
            "layout_variant": 1,
            "contexto_escenario": (
                f"En el flujo de {cargo}, los cambios registrados en {focus_1} se guardan en la base principal, "
                f"pero el tablero de {focus_3} sigue mostrando información vieja proveniente de la caché de {focus_2}."
            ),
            "nodos": [
                {"nombre": f"Origen ({focus_1})", "estado": "Escritura confirmada", "nivel": "ok"},
                {"nombre": f"Caché ({focus_2})", "estado": "TTL vencido / Stale", "nivel": "err"},
                {"nombre": f"Tablero ({focus_3})", "estado": "Datos desactualizados", "nivel": "warn"},
            ],
            "alerta_sintoma": f"La caché en {focus_2} no se invalida tras actualizar registros en {focus_1}.",
            "diagnostico_opciones": {
                "A": f"Falla de invalidación de caché en {focus_2} que sirve datos obsoletos hacia {focus_3} pese a confirmarse en {focus_1}.",
                "B": f"Error de escritura en {focus_1} que pierde los datos antes de llegar al almacenamiento.",
                "C": f"Falla de conectividad física en el monitor del usuario final de {focus_3}.",
            },
            "diagnostico_correcto": "A",
            "pasos_correctos": [
                f"Verificar en base de datos que {focus_1} persistió el cambio",
                f"Comparar marcas de tiempo entre almacenamiento y caché de {focus_2}",
                f"Corregir evento de invalidación de caché en {focus_2}",
                f"Confirmar consistencia inmediata en el tablero de {focus_3}",
            ],
            "contexto_trampa": f"la inconsistencia de caché en {focus_2} hacia {focus_3}",
        },
        {
            "titulo_diagrama": f"BLOQUEO DE INTEGRACIÓN · {cargo.upper()}",
            "layout_variant": 2,
            "contexto_escenario": (
                f"Al ejecutar cierres operativos en {cargo}, el servicio externo conectado a {focus_1} tarda más de 30s en responder "
                f"y deja hilos bloqueados que terminan tumbando las tareas de {focus_2} y {focus_3}."
            ),
            "nodos": [
                {"nombre": f"API Externa ({focus_1})", "estado": "Latencia > 30s", "nivel": "err"},
                {"nombre": f"Orquestador ({focus_2})", "estado": "Pool de hilos agotado", "nivel": "warn"},
                {"nombre": f"Cierre ({focus_3})", "estado": "Proceso abortado", "nivel": "warn"},
            ],
            "alerta_sintoma": f"Ausencia de timeout y circuit breaker frente a {focus_1} agota el pool de {focus_2}.",
            "diagnostico_opciones": {
                "A": f"Las llamadas sin timeout hacia {focus_1} agotan los hilos de {focus_2} e impiden completar {focus_3}.",
                "B": f"Exceso de velocidad de respuesta en {focus_1} que desborda la pantalla de {focus_3}.",
                "C": f"Error tipográfico en el título del reporte final de {focus_3}.",
            },
            "diagnostico_correcto": "A",
            "pasos_correctos": [
                f"Medir tiempos de respuesta y códigos de error de {focus_1}",
                f"Revisar hilos bloqueados y conexiones abiertas en {focus_2}",
                f"Configurar timeout estricto, reintentos y circuit breaker",
                f"Validar degradación controlada sin bloquear {focus_3}",
            ],
            "contexto_trampa": f"el agotamiento de hilos en {focus_2} por latencia de {focus_1}",
        },
        {
            "titulo_diagrama": f"FALLA DE VALIDACIÓN · {cargo.upper()}",
            "layout_variant": 0,
            "contexto_escenario": (
                f"Tras una actualización reciente en {cargo}, el módulo {focus_1} comenzó a aceptar registros incompletos "
                f"que provocan excepciones no controladas en {focus_2} e interrumpen la entrega de {focus_3}."
            ),
            "nodos": [
                {"nombre": f"Entrada ({focus_1})", "estado": "Validación omitida", "nivel": "warn"},
                {"nombre": f"Reglas ({focus_2})", "estado": "Excepción Null/Tipo", "nivel": "err"},
                {"nombre": f"Entrega ({focus_3})", "estado": "Lote detenido", "nivel": "warn"},
            ],
            "alerta_sintoma": f"Datos malformados pasan por {focus_1} y disparan excepción en {focus_2}.",
            "diagnostico_opciones": {
                "A": f"Falta de validación de esquema en {focus_1} deja pasar campos nulos que rompen la lógica de {focus_2}.",
                "B": f"El módulo {focus_3} rechaza datos válidos por exceso de memoria RAM disponible.",
                "C": f"La base de datos duplicó automáticamente la capacidad de almacenamiento.",
            },
            "diagnostico_correcto": "A",
            "pasos_correctos": [
                f"Inspeccionar el registro exacto que disparó el error en {focus_2}",
                f"Revisar reglas de validación de entrada en {focus_1}",
                f"Restaurar validación de esquema y manejo de nulos",
                f"Ejecutar pruebas de regresión y reprocesar lote en {focus_3}",
            ],
            "contexto_trampa": f"la falta de validación entre {focus_1} y {focus_2}",
        },
    ]
    chosen = sw_scenarios[seed_idx % len(sw_scenarios)]
    chosen["palabras_clave"] = list(dict.fromkeys(keywords[:6] + ["causa", "aislar", "validar", "métrica", "cuello", "error", "carga"]))
    return chosen


def _shuffle_three_options(opciones: dict[str, str], correcta: str) -> tuple[dict[str, str], str]:
    """Randomly permute A/B/C option texts while keeping the correct answer key accurate."""
    correct_text = opciones.get(correcta, "")
    texts = [opciones[k] for k in ("A", "B", "C") if k in opciones]
    random.shuffle(texts)
    shuffled = {label: text for label, text in zip(("A", "B", "C"), texts)}
    new_correct = next((label for label, text in shuffled.items() if text == correct_text), correcta)
    return shuffled, new_correct


def _randomize_mcq_list(questions: list[dict]) -> list[dict]:
    """Shuffle A/B/C options across a list of MCQ dictionaries."""
    randomized: list[dict] = []
    for q in questions:
        new_opts, new_corr = _shuffle_three_options(q["opciones"], q["correcta"])
        randomized.append({**q, "opciones": new_opts, "correcta": new_corr})
    return randomized


def _is_valid_visual_case_payload(p: object) -> bool:
    """Validate LLM-generated visual case JSON and reject literal placeholder echoes."""
    required = ("titulo", "n1", "e1", "n2", "e2", "n3", "e3", "alerta", "A", "B", "C", "p1", "p2", "p3", "p4")
    if not isinstance(p, dict):
        return False
    if not all(isinstance(p.get(k), str) and p[k].strip() for k in required):
        return False
    if p.get("correcta") not in ("A", "B", "C"):
        return False

    placeholder_tokens = {
        "...", "etapa1", "etapa2", "etapa3", "etapa2_falla", "etapa3_efecto",
        "síntoma corto", "sintoma corto", "opción a", "opción b", "opción c",
        "opcion a", "opcion b", "opcion c", "paso 1", "paso 2", "paso 3", "paso 4",
        "módulo 1", "módulo 2", "módulo 3",
    }
    for key in required:
        val = p[key].strip().lower()
        if val in placeholder_tokens or val.startswith("opción ") or val.startswith("opcion "):
            return False

    options = [p["A"].strip(), p["B"].strip(), p["C"].strip()]
    steps = [p["p1"].strip(), p["p2"].strip(), p["p3"].strip(), p["p4"].strip()]
    if any(len(opt) < 12 for opt in options) or len({opt.lower() for opt in options}) < 3:
        return False
    if any(len(step) < 8 for step in steps) or len({step.lower() for step in steps}) < 4:
        return False
    return True


def generate_stage3_visual_case(vacancy_id: str, postulacion_id: str = "") -> tuple[dict, str]:
    """Generate a distinct Stage 3 visual fault case tailored to the vacancy and candidate."""
    if postulacion_id:
        seed_idx = int(hashlib.md5(f"{vacancy_id}:{postulacion_id}".encode("utf-8")).hexdigest()[:8], 16)
    else:
        seed_idx = random.randint(0, 999)
    fallback_case = _fallback_visual_case(vacancy_id, seed_idx=seed_idx)
    fb_opts, fb_corr = _shuffle_three_options(
        fallback_case["diagnostico_opciones"], fallback_case["diagnostico_correcto"]
    )
    fallback_case["diagnostico_opciones"] = fb_opts
    fallback_case["diagnostico_correcto"] = fb_corr
    cargo, vac_excerpt, keywords = _extract_vacancy_keywords(vacancy_id, limit=10)
    focus_kw = keywords[seed_idx % len(keywords)]
    llm, model_name = get_chat_ollama(json_mode=True, temperature=0.7)
    if llm is None:
        return fallback_case, "Caso Visual Contextual Local (vacante.md)"

    skill_prompt = load_skill_prompt()
    # Flat JSON schema with explicit constraints so small models do not echo placeholder labels.
    prompt = (
        f"Vacante: {cargo}\nFoco técnico de este escenario: {focus_kw}\nContexto de la vacante:\n{vac_excerpt[:850]}\n\n"
        "Crea un caso de falla técnico real, concreto y específico para esta vacante, pensado para diagnosticar en 35 segundos.\n"
        "REGLAS ESTRICTAS:\n"
        "- Escribe nombres técnicos reales de componentes, servicios o etapas en n1, n2, n3.\n"
        "- Escribe un contexto breve (1-2 frases) que explique qué estaba pasando antes de la falla.\n"
        "- Escribe 3 opciones de diagnóstico completas (A, B, C) con al menos 6 palabras cada una; solo una explica la causa raíz.\n"
        "- Escribe 4 pasos reales de ingeniería en orden lógico (p1 a p4).\n"
        "- PROHIBIDO responder con textos genéricos como 'etapa1', 'opción A', 'paso 1' o 'síntoma corto'.\n\n"
        "Devuelve únicamente JSON plano con estas llaves:\n"
        '{"titulo": "<título breve del incidente>", '
        '"contexto": "<qué ocurría en el sistema cuando apareció la falla>", '
        '"n1": "<componente inicial sano>", "e1": "<estado normal>", '
        '"n2": "<componente con anomalía>", "e2": "<síntoma medido>", '
        '"n3": "<componente afectado>", "e3": "<impacto final>", '
        '"alerta": "<resumen claro de la alerta>", '
        '"A": "<diagnóstico completo 1>", "B": "<diagnóstico completo 2>", "C": "<diagnóstico completo 3>", "correcta": "B", '
        '"p1": "<primer paso técnico>", "p2": "<segundo paso>", "p3": "<tercer paso>", "p4": "<paso final de validación>"}'
    )
    try:
        resp = llm.invoke([("system", skill_prompt), ("human", prompt)])
        p = _extract_json_block(str(resp.content))
        if _is_valid_visual_case_payload(p):
            opts, corr = _shuffle_three_options(
                {"A": p["A"].strip(), "B": p["B"].strip(), "C": p["C"].strip()},
                p["correcta"],
            )
            contexto = p.get("contexto", "").strip() if isinstance(p.get("contexto"), str) else ""
            if not contexto:
                contexto = f"Durante la operación de {cargo}, se detectó una anomalía en {p['n2'].strip()} que impactó a {p['n3'].strip()}."
            case_data = {
                "titulo_diagrama": p["titulo"].strip(),
                "layout_variant": seed_idx % 3,
                "contexto_escenario": contexto,
                "nodos": [
                    {"nombre": p["n1"].strip(), "estado": p["e1"].strip(), "nivel": "ok"},
                    {"nombre": p["n2"].strip(), "estado": p["e2"].strip(), "nivel": "warn"},
                    {"nombre": p["n3"].strip(), "estado": p["e3"].strip(), "nivel": "err"},
                ],
                "alerta_sintoma": p["alerta"].strip(),
                "diagnostico_opciones": opts,
                "diagnostico_correcto": corr,
                "pasos_correctos": [p["p1"].strip(), p["p2"].strip(), p["p3"].strip(), p["p4"].strip()],
                "contexto_trampa": f"{p['n2'].strip()} en {cargo}",
            }
            return case_data, f"ChatOllama JSON ({model_name}) + vacante.md"
    except Exception:
        pass
    return fallback_case, "Caso Visual Contextual Local (vacante.md)"


def render_diagnostic_svg(case_data: dict, vacancy_id: str) -> Path:
    """Render an SVG diagnostic diagram adapted to the vacancy's Stage 3 visual case."""
    import html as html_lib
    import textwrap

    RESOURCES_DIR.mkdir(parents=True, exist_ok=True)
    out_svg = RESOURCES_DIR / f"diagnostico_{vacancy_id}.svg"
    palette = {
        "ok": ("#334155", "#94a3b8", "#f8fafc", "#4ade80"),
        "warn": ("#451a03", "#f97316", "#fed7aa", "#fb923c"),
        "err": ("#334155", "#f87171", "#f8fafc", "#fca5a5"),
    }
    raw_title = str(case_data.get("titulo_diagrama", "CASO TÉCNICO")).strip()
    title_lines = textwrap.wrap(raw_title, width=62)[:2] or ["CASO TÉCNICO"]
    title_svg = "".join(
        f'<text x="45" y="{56 + idx * 24}" fill="#e2e8f0" font-family="monospace" font-size="18" font-weight="bold">{html_lib.escape(line)}</text>'
        for idx, line in enumerate(title_lines)
    )

    raw_alerta = str(case_data.get("alerta_sintoma", "")).strip()
    alerta_lines = textwrap.wrap(raw_alerta, width=76)[:2]
    alerta_svg = "".join(
        f'<text x="82" y="{310 + idx * 20}" fill="#fca5a5" font-family="monospace" font-size="14">{html_lib.escape(line)}</text>'
        for idx, line in enumerate(alerta_lines)
    )

    nodos = case_data.get("nodos", [])[:3]
    blocks_svg = []
    x_positions = [45, 315, 585]
    for idx, node in enumerate(nodos):
        x = x_positions[idx]
        fill, stroke, title_col, sub_col = palette.get(node.get("nivel", "ok"), palette["ok"])
        name_lines = textwrap.wrap(str(node.get("nombre", f"Módulo {idx + 1}")).strip(), width=21)[:2]
        state_lines = textwrap.wrap(str(node.get("estado", "")).strip(), width=24)[:2]
        name_svg = "".join(
            f'<text x="{x + 14}" y="{142 + line_i * 19}" fill="{title_col}" font-family="monospace" font-size="15" font-weight="bold">{html_lib.escape(line)}</text>'
            for line_i, line in enumerate(name_lines)
        )
        state_y_base = 188 if len(name_lines) > 1 else 174
        state_svg = "".join(
            f'<text x="{x + 14}" y="{state_y_base + line_i * 17}" fill="{sub_col}" font-family="monospace" font-size="13">{html_lib.escape(line)}</text>'
            for line_i, line in enumerate(state_lines)
        )
        blocks_svg.append(
            f'<rect x="{x}" y="110" width="230" height="125" fill="{fill}" stroke="{stroke}" stroke-width="2.5" rx="8"/>'
            + name_svg
            + state_svg
        )

    variant = int(case_data.get("layout_variant", 0)) % 3
    frame_borders = ["#38bdf8", "#a855f7", "#14b8a6"]
    frame_stroke = frame_borders[variant]
    conn_1_col = "#f87171" if nodos and nodos[0].get("nivel") == "err" else "#38bdf8"
    conn_2_col = "#f87171" if len(nodos) > 1 and nodos[1].get("nivel") in ("warn", "err") else "#38bdf8"
    feedback_arc = ""
    if variant == 1:
        feedback_arc = (
            '<path d="M 700 235 L 700 264 L 430 264 L 430 235" '
            'fill="none" stroke="#a855f7" stroke-width="2.5" stroke-dasharray="6,4"/>'
        )
    elif variant == 2:
        feedback_arc = (
            '<path d="M 160 235 L 160 264 L 700 264 L 700 235" '
            'fill="none" stroke="#14b8a6" stroke-width="2.5" stroke-dasharray="6,4"/>'
        )

    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 390">'
        '<rect width="860" height="390" fill="#0f172a" rx="14"/>'
        f'<rect x="20" y="20" width="820" height="350" fill="#1e293b" stroke="{frame_stroke}" stroke-width="2.5" rx="10"/>'
        + title_svg
        + f'<line x1="275" y1="172" x2="315" y2="172" stroke="{conn_1_col}" stroke-width="4"/>'
        + f'<line x1="545" y1="172" x2="585" y2="172" stroke="{conn_2_col}" stroke-width="4" stroke-dasharray="8,5"/>'
        + feedback_arc
        + "".join(blocks_svg)
        + '<circle cx="58" cy="306" r="11" fill="#ef4444" opacity="0.9"/>'
        + alerta_svg
        + "</svg>"
    )
    out_svg.write_text(svg, encoding="utf-8")
    return out_svg


def get_chat_ollama(json_mode: bool = False, temperature: float = 0.1) -> tuple[object, str] | tuple[None, None]:
    """Return local ChatOllama if running, or cloud Gemini ChatGoogleGenerativeAI if API key is set."""
    try:
        import ollama

        models_info = ollama.list()
        available = [m.model for m in getattr(models_info, "models", [])]
        chat_model = next((m for m in available if "embed" not in m and "nomic" not in m), None)
        if chat_model:
            kwargs = {"format": "json"} if json_mode else {}
            return (
                ChatOllama(
                    model=chat_model,
                    temperature=temperature,
                    num_predict=240,
                    client_kwargs={"timeout": 10.0},
                    **kwargs,
                ),
                chat_model,
            )
    except Exception:
        pass

    api_key = _read_gemini_api_key()
    if api_key:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            kwargs = {"response_mime_type": "application/json"} if json_mode else {}
            return (
                ChatGoogleGenerativeAI(
                    model="gemini-2.5-flash",
                    google_api_key=api_key,
                    temperature=temperature,
                    **kwargs,
                ),
                "Gemini 2.5 Flash (Cloud)",
            )
        except Exception:
            pass
    return None, None


def load_skill_prompt() -> str:
    """Load the evaluator system prompt from skill_evaluador.md."""
    if SKILL_PATH.is_file():
        return SKILL_PATH.read_text(encoding="utf-8").strip()
    return "Eres un evaluador técnico de ingeniería."


def arnes_dominio(candidate_text: str) -> tuple[bool, str]:
    """Verify that candidate input stays within the engineering assessment domain."""
    lower = candidate_text.lower().strip()
    if len(lower) < 10:
        return False, "Respuesta demasiado breve para demostrar criterio técnico."
    if any(bad in lower for bad in OFF_TOPIC_KEYWORDS):
        return False, "La respuesta está fuera del dominio técnico de la evaluación."
    return True, "OK"


@tool
def consultar_vacante_rag(query_y_vacante: str) -> str:
    """Busca requisitos clave en vacante.md usando ChromaDB + OllamaEmbeddings o bloques locales."""
    parts = query_y_vacante.split("::", maxsplit=1)
    vacancy_id = parts[0].strip()
    query = parts[1].strip() if len(parts) > 1 else "requisitos técnicos"
    vacancy_md_path = VACANCIES_DIR / vacancy_id / "vacante.md"
    if not vacancy_md_path.is_file():
        return "Vacante no encontrada."

    vacancy_md = vacancy_md_path.read_text(encoding="utf-8")
    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)
    chunks = [c.strip() for c in splitter.split_text(vacancy_md) if len(c.strip()) > 20]
    try:
        embedder, _ = _get_ollama_embeddings()
        if embedder is not None and chunks:
            docs = [Document(page_content=c, metadata={"bloque": i + 1}) for i, c in enumerate(chunks)]
            chunk_ids = [f"{vacancy_id}_chunk_{i}" for i in range(len(chunks))]
            db = Chroma.from_documents(
                documents=docs,
                embedding=embedder,
                ids=chunk_ids,
                collection_name=f"sjt_{vacancy_id}",
            )
            hits = db.similarity_search(query, k=min(3, len(chunks)))
            return "\n---\n".join(h.page_content for h in hits)
    except Exception:
        pass
    return "\n---\n".join(chunks[:3])


@tool
def registrar_evaluacion_practica(payload_json: str) -> str:
    """Guarda el resultado de las Etapas 3 y 4 en evaluacion_practica.json."""
    data = json.loads(payload_json)
    post_id = data["postulacion_id"]
    out_path = DATA_DIR / "postulaciones" / post_id / "evaluacion_practica.json"
    save_json(out_path, data)
    return f"Evaluación guardada en {out_path}"


def _extract_json_block(raw_text: str) -> dict | None:
    """Parse the first JSON object from an LLM response."""
    match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _rubric_stage3(
    diag_answer: str,
    steps_order: list[str],
    elapsed_sec: float,
    expected_keywords: list[str] | None = None,
    expected_steps: list[str] | None = None,
) -> tuple[float, str]:
    """Deterministic fallback rubric for Stage 3 practical diagnosis and step ordering."""
    lower = diag_answer.lower()
    keywords = expected_keywords or ["causa", "aislar", "validar", "error", "carga", "métrica"]
    steps_ref = expected_steps or STAGE3_FALLBACK_STEPS

    diag_hits = sum(1 for kw in keywords if kw.lower() in lower)
    diag_score = min(diag_hits / 2.5, 1.0)
    time_bonus = 1.0 if elapsed_sec <= STAGE3_TIME_LIMIT_SEC else 0.75

    matches = sum(1 for a, b in zip(steps_order, steps_ref) if a == b)
    order_score = matches / max(len(steps_ref), 1)
    score = round(0.5 * (diag_score * time_bonus) + 0.5 * order_score, 4)
    feedback = (
        f"Diagnóstico: {diag_hits} conceptos clave detectados en {elapsed_sec:.1f}s. "
        f"Orden de pasos de ingeniería: {matches}/{len(steps_ref)} correctos."
    )
    return score, feedback


def _rubric_stage4(sjt_answer: str) -> tuple[float, str]:
    """Deterministic fallback rubric for Stage 4 engineering judgment and ethical trade-off."""
    lower = sjt_answer.lower()
    quality_hits = sum(
        1 for kw in ("calidad", "cliente", "informar", "transparencia", "lote", "reemplazar", "prueba", "norma", "garant", "riesgo")
        if kw in lower
    )
    unsafe_hits = sum(1 for kw in ("ocultar", "enviar igual", "ignorar", "callar", "maquillar") if kw in lower)
    raw = max(0.0, min((quality_hits / 3.0) - 0.35 * unsafe_hits, 1.0))
    score = round(raw, 4)
    feedback = (
        f"Criterio SJT: {quality_hits} indicadores de calidad y honestidad técnica"
        + (" (alerta: lenguaje de riesgo detectado)." if unsafe_hits else ".")
    )
    return score, feedback


def _fallback_mcq_questions(vacancy_id: str, postulacion_id: str) -> list[dict]:
    """Build 3 domain-adapted challenging MCQs from vacancy/CV context if LLM JSON fails."""
    vac_path = VACANCIES_DIR / vacancy_id / "vacante.json"
    cargo = "el cargo técnico"
    if vac_path.is_file():
        cargo = json.loads(vac_path.read_text(encoding="utf-8")).get("cargo", cargo)

    tam_path = DATA_DIR / "postulaciones" / postulacion_id / "evaluacion_tam.json"
    matched_terms: list[str] = []
    if tam_path.is_file():
        matched_terms = json.loads(tam_path.read_text(encoding="utf-8")).get("xai", {}).get("terminos_coincidentes", [])
    focus_skill = matched_terms[0] if matched_terms else "arquitectura del sistema"
    second_skill = matched_terms[1] if len(matched_terms) > 1 else "integración y pruebas"

    return [
        {
            "id": "q1_diagnostico",
            "tipo": "Diagnóstico con síntomas reales",
            "pregunta": (
                f"En un incidente en producción para {cargo}, las pruebas de integración muestran latencia intermitente, "
                f"consumo elevado de recursos y fallas esporádicas en {focus_skill} bajo carga pico. ¿Cuál es la causa raíz más probable?"
            ),
            "opciones": {
                "A": f"Contención de recursos o fuga de estado en {focus_skill} que solo se manifiesta al superar el umbral de concurrencia.",
                "B": f"Desajuste de versión menor en las dependencias auxiliares de {focus_skill} sin impacto en la gestión de concurrencia.",
                "C": f"Error de formato en los registros de auditoría de {focus_skill} que retrasa únicamente la escritura en disco.",
            },
            "correcta": "A",
        },
        {
            "id": "q2_orden_pasos",
            "tipo": "Orden de decisiones paso a paso",
            "pregunta": (
                f"Antes de aplicar un cambio urgente sobre {second_skill} en {cargo}, ¿qué secuencia técnica reduce mejor el riesgo de regresión?"
            ),
            "opciones": {
                "A": "Aplicar el ajuste directo en producción, monitorear métricas 10 minutos, documentar el cambio y luego crear pruebas.",
                "B": "Reproducir el fallo con datos controlados, aislar el módulo afectado, validar con prueba de regresión y desplegar con monitoreo.",
                "C": "Reiniciar el servicio afectado, duplicar la capacidad de cómputo, validar logs generales y cerrar el incidente.",
            },
            "correcta": "B",
        },
        {
            "id": "q3_validacion_cv",
            "tipo": f"Validación práctica de CV ({focus_skill})",
            "pregunta": (
                f"En tu hoja de vida se destaca experiencia en {focus_skill}. Si necesitas verificar que un cambio en {focus_skill} "
                "no degrade la estabilidad del sistema, ¿qué evidencia técnica es más rigurosa?"
            ),
            "opciones": {
                "A": "Confirmar que el proceso compila o inicia sin advertencias en el entorno local del desarrollador.",
                "B": "Revisar visualmente que los archivos modificados coincidan con la guía de estilo del repositorio.",
                "C": "Ejecutar pruebas automatizadas sobre casos límite, medir métricas base antes/después y validar ausencia de efectos colaterales.",
            },
            "correcta": "C",
        },
    ]


def _generate_one_mcq_with_ollama(
    llm: ChatOllama,
    skill_prompt: str,
    q_id: str,
    q_type: str,
    focus_context: str,
    instruction: str,
) -> dict | None:
    """Generate one valid MCQ using ChatOllama in strict JSON mode."""
    prompt = (
        f"Contexto técnico:\n{focus_context}\n\n"
        f"Objetivo de la pregunta ({q_type}): {instruction}\n"
        "Las 3 opciones (A, B, C) deben ser en español, muy similares en longitud y vocabulario técnico, "
        "plausibles y retadoras.\n"
        'Devuelve JSON exacto: {"pregunta": "...", "A": "...", "B": "...", "C": "...", "correcta": "A"}'
    )
    try:
        resp = llm.invoke([("system", skill_prompt), ("human", prompt)])
        parsed = _extract_json_block(str(resp.content))
        if (
            isinstance(parsed, dict)
            and parsed.get("pregunta")
            and all(isinstance(parsed.get(k), str) and parsed[k].strip() for k in ("A", "B", "C"))
            and parsed.get("correcta") in ("A", "B", "C")
        ):
            return {
                "id": q_id,
                "tipo": q_type,
                "pregunta": parsed["pregunta"].strip(),
                "opciones": {k: parsed[k].strip() for k in ("A", "B", "C")},
                "correcta": parsed["correcta"],
            }
    except Exception:
        pass
    return None


def generate_stage3_mcq(vacancy_id: str, postulacion_id: str) -> tuple[list[dict], str]:
    """Generate 3 challenging, closely-worded MCQs from vacante.md (Chroma) + cv.md."""
    vacancy_context = consultar_vacante_rag.invoke(f"{vacancy_id}::requisitos tecnicos diagnostico herramientas")
    cv_path = DATA_DIR / "postulaciones" / postulacion_id / "cv.md"
    cv_excerpt = cv_path.read_text(encoding="utf-8")[:1000] if cv_path.is_file() else ""
    fallback_list = _fallback_mcq_questions(vacancy_id, postulacion_id)

    llm, model_name = get_chat_ollama(json_mode=True, temperature=0.7)
    if llm is None:
        return _randomize_mcq_list(fallback_list), "Generador Contextual Local (Chroma/CV)"

    skill_prompt = load_skill_prompt()
    specs = [
        (
            "q1_diagnostico",
            "Diagnóstico con síntomas reales",
            vacancy_context[:900],
            "Plantea un fallo técnico realista del cargo con síntomas o mediciones concretas y pregunta la causa raíz.",
        ),
        (
            "q2_orden_pasos",
            "Orden de decisiones paso a paso",
            vacancy_context[:900],
            "Plantea un incidente del cargo y pide elegir la secuencia de pasos de ingeniería correcta para resolverlo.",
        ),
        (
            "q3_validacion_cv",
            "Validación práctica de habilidad del CV",
            f"Vacante:\n{vacancy_context[:500]}\n\nCV:\n{cv_excerpt[:600]}",
            "Formula un caso práctico para verificar una habilidad técnica real que el candidato menciona en su CV.",
        ),
    ]

    questions: list[dict] = []
    ollama_hits = 0
    for idx, (q_id, q_type, ctx, instr) in enumerate(specs):
        generated = _generate_one_mcq_with_ollama(llm, skill_prompt, q_id, q_type, ctx, instr)
        if generated is not None:
            questions.append(generated)
            ollama_hits += 1
        else:
            questions.append(fallback_list[idx])

    questions = _randomize_mcq_list(questions)
    if ollama_hits == 3:
        return questions, f"ChromaDB + ChatOllama JSON ({model_name})"
    if ollama_hits > 0:
        return questions, f"ChromaDB + ChatOllama ({ollama_hits}/3) + Respaldo"
    return questions, "Generador Contextual Local (Chroma/CV)"


def evaluate_stage3_mcq(
    vacancy_id: str,
    postulacion_id: str,
    questions: list[dict],
    selected_answers: dict[str, str],
    elapsed_sec: float,
    per_question_times: list[float] | None = None,
) -> dict:
    """Score Stage 3 sequential MCQs with per-question anti-cheating time limits."""
    payload = _load_existing_practical(postulacion_id)
    payload["vacante_id"] = vacancy_id
    payload["tiempo_diagnostico_seg"] = round(elapsed_sec, 1)
    if per_question_times:
        payload["tiempos_por_pregunta_seg"] = [round(t, 1) for t in per_question_times]

    per_q_limit = 35.0
    total_points = 0.0
    correct_count = 0
    discarded_count = 0

    for idx, q in enumerate(questions):
        ans = selected_answers.get(q["id"], "")
        q_time = (
            per_question_times[idx]
            if per_question_times and idx < len(per_question_times)
            else elapsed_sec / max(len(questions), 1)
        )
        if not ans or q_time > per_q_limit:
            discarded_count += 1
            continue
        if ans == q["correcta"]:
            correct_count += 1
            total_points += 1.0

    mcq_score = round(total_points / max(len(questions), 1), 4)
    visual_score = payload.get("puntaje_visual_pasos")
    if visual_score is not None:
        final_score = round(0.5 * float(visual_score) + 0.5 * mcq_score, 4)
        payload["puntaje_mcq_etapa_3"] = mcq_score
    else:
        final_score = mcq_score

    payload["puntaje_practico"] = final_score
    payload["aciertos_mcq"] = f"{correct_count}/{len(questions)}"
    payload["respuestas_mcq"] = selected_answers
    visual_fb = payload.get("retroalimentacion_visual", "")
    mcq_fb = f"MCQ (35s): {correct_count}/{len(questions)} correctas (descartadas: {discarded_count})."
    payload["retroalimentacion_practica"] = f"{visual_fb} | {mcq_fb}".strip(" |")
    payload["motor_etapa_3"] = payload.get("motor_etapa_3", "Diagnóstico Visual + MCQ (35s)")
    registrar_evaluacion_practica.invoke(json.dumps(payload, ensure_ascii=False))
    return payload


def _fallback_sjt_questions(vacancy_id: str) -> list[dict]:
    """Build 2 domain-adapted SJT MCQs with realistic workplace trade-offs."""
    vac_path = VACANCIES_DIR / vacancy_id / "vacante.json"
    cargo = "el cargo"
    if vac_path.is_file():
        cargo = json.loads(vac_path.read_text(encoding="utf-8")).get("cargo", cargo)

    return [
        {
            "id": "sjt1_calidad",
            "tipo": "Compromiso Calidad vs. Entrega",
            "pregunta": (
                f"Como {cargo}, faltan 2 horas para una entrega crítica al cliente principal con multa por retraso, "
                "pero en la última validación detectas una falla intermitente que podría afectar la operación. ¿Qué decides?"
            ),
            "opciones": {
                "A": "Despachar la entrega actual para evitar la multa y programar una corrección silenciosa en el siguiente ciclo.",
                "B": "Reportar de inmediato el hallazgo con evidencia técnica al líder y al cliente, aislar el riesgo y entregar solo lo validado bajo norma.",
                "C": "Ajustar los umbrales de la prueba final para que la validación marque aprobado y cumplir con el horario pactado.",
            },
            "correcta": "B",
        },
        {
            "id": "sjt2_honestidad",
            "tipo": "Honestidad Técnica y Trazabilidad",
            "pregunta": (
                f"Durante una revisión técnica en {cargo}, notas que una métrica clave del reporte está inflada por un error "
                "en los datos de entrada que nadie más advirtió antes de la reunión con gerencia. ¿Cómo procedes?"
            ),
            "opciones": {
                "A": "Presentar el reporte tal como está para no retrasar la aprobación y corregir el script después sin generar alarma.",
                "B": "Omitir esa métrica específica en la presentación y mostrar únicamente los indicadores secundarios favorables.",
                "C": "Informar la anomalía antes de la decisión, mostrar el impacto real corregido y documentar cómo evitar que se repita.",
            },
            "correcta": "C",
        },
    ]


def generate_stage4_sjt_mcq(vacancy_id: str) -> tuple[list[dict], str]:
    """Generate 2 challenging SJT MCQs adapted to the vacancy via Chroma + ChatOllama."""
    vacancy_context = consultar_vacante_rag.invoke(f"{vacancy_id}::responsabilidades calidad etica entrega")
    fallback_list = _fallback_sjt_questions(vacancy_id)

    llm, model_name = get_chat_ollama(json_mode=True, temperature=0.7)
    if llm is None:
        return _randomize_mcq_list(fallback_list), "Generador SJT Contextual Local"

    skill_prompt = load_skill_prompt()
    specs = [
        (
            "sjt1_calidad",
            "Compromiso Calidad vs. Entrega",
            vacancy_context[:900],
            "Plantea un dilema real del cargo entre cumplir una entrega urgente/multa o respetar normas de calidad y seguridad.",
        ),
        (
            "sjt2_honestidad",
            "Honestidad Técnica y Trazabilidad",
            vacancy_context[:900],
            "Plantea un dilema real del cargo donde hay presión por ocultar o suavizar un error técnico frente a gerencia o cliente.",
        ),
    ]

    questions: list[dict] = []
    ollama_hits = 0
    for idx, (q_id, q_type, ctx, instr) in enumerate(specs):
        generated = _generate_one_mcq_with_ollama(llm, skill_prompt, q_id, q_type, ctx, instr)
        if generated is not None:
            questions.append(generated)
            ollama_hits += 1
        else:
            questions.append(fallback_list[idx])

    questions = _randomize_mcq_list(questions)
    if ollama_hits == 2:
        return questions, f"ChromaDB + ChatOllama JSON ({model_name})"
    if ollama_hits > 0:
        return questions, f"ChromaDB + ChatOllama ({ollama_hits}/2) + Respaldo"
    return questions, "Generador SJT Contextual Local"


def evaluate_stage4_sjt_mcq(
    vacancy_id: str,
    postulacion_id: str,
    questions: list[dict],
    selected_answers: dict[str, str],
    elapsed_sec: float,
    per_question_times: list[float] | None = None,
) -> dict:
    """Score Stage 4 SJT MCQs with strict 35s per-question timeout and persist result."""
    payload = _load_existing_practical(postulacion_id)
    payload["vacante_id"] = vacancy_id
    payload["tiempo_sjt_seg"] = round(elapsed_sec, 1)

    per_q_limit = 35.0
    total_points = 0.0
    correct_count = 0
    discarded_count = 0

    for idx, q in enumerate(questions):
        ans = selected_answers.get(q["id"], "")
        q_time = (
            per_question_times[idx]
            if per_question_times and idx < len(per_question_times)
            else elapsed_sec / max(len(questions), 1)
        )
        if not ans or q_time > per_q_limit:
            discarded_count += 1
            continue
        if ans == q["correcta"]:
            correct_count += 1
            total_points += 1.0

    final_score = round(total_points / max(len(questions), 1), 4)
    payload["puntaje_sjt"] = final_score
    payload["aciertos_sjt"] = f"{correct_count}/{len(questions)}"
    payload["respuestas_sjt"] = selected_answers
    payload["retroalimentacion_sjt"] = (
        f"SJT válidos: {correct_count}/{len(questions)} en {elapsed_sec:.1f}s "
        f"(descartadas por tiempo: {discarded_count})."
    )
    payload["motor_etapa_4"] = "SJT Selección Múltiple Secuencial"
    registrar_evaluacion_practica.invoke(json.dumps(payload, ensure_ascii=False))
    return payload


def _load_existing_practical(postulacion_id: str) -> dict:
    """Load existing evaluacion_practica.json if present."""
    path = DATA_DIR / "postulaciones" / postulacion_id / "evaluacion_practica.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"postulacion_id": postulacion_id}


def _build_interview_trap_question(
    diag_answer: str,
    steps_order: list[str],
    trap_context: str = "el caso técnico de la vacante",
) -> str:
    """Generate the Stage 3 interview trap question tailored to the vacancy and candidate answer."""
    first_step = steps_order[0] if steps_order else "tu primer paso"
    excerpt = diag_answer.strip()[:120] if diag_answer.strip() else "el diagnóstico planteado"
    return (
        f"Sobre {trap_context}, indicaste '{excerpt}' y elegiste iniciar por '{first_step}'. "
        "Explicá paso a paso qué evidencia o medición concreta confirmarías primero antes de intervenir."
    )


def evaluate_stage3_practical(
    vacancy_id: str,
    postulacion_id: str,
    diag_answer: str,
    steps_order: list[str],
    elapsed_sec: float,
    case_data: dict | None = None,
) -> dict:
    """Evaluate Stage 3 Block 1 (35s visual MCQ diagnosis + step ordering) for any vacancy."""
    case_info = case_data or _fallback_visual_case(vacancy_id)
    expected_steps = case_info.get("pasos_correctos", STAGE3_FALLBACK_STEPS)
    trap_context = case_info.get("contexto_trampa", "el incidente de la vacante")
    diag_opts = case_info.get("diagnostico_opciones", {})
    correct_opt = case_info.get("diagnostico_correcto", "A")
    diag_clean = (diag_answer or "").strip()
    chosen_text = diag_opts.get(diag_clean, diag_clean)

    payload = _load_existing_practical(postulacion_id)
    payload["vacante_id"] = vacancy_id
    payload["tiempo_visual_seg"] = round(elapsed_sec, 1)
    payload["orden_pasos"] = steps_order
    payload["diagnostico_visual_respuesta"] = f"{diag_clean}: {chosen_text}".strip(": ")
    payload["pregunta_trampa_entrevista"] = _build_interview_trap_question(
        chosen_text, steps_order, trap_context=trap_context
    )

    if elapsed_sec > STAGE3_TIME_LIMIT_SEC or not diag_clean:
        payload["puntaje_visual_pasos"] = 0.0
        payload["retroalimentacion_visual"] = (
            f"Diagnóstico visual descartado por tiempo ({elapsed_sec:.1f}s > {STAGE3_TIME_LIMIT_SEC:.0f}s) o sin respuesta."
        )
        payload["motor_etapa_3"] = f"Temporizador Anti-IA ({STAGE3_TIME_LIMIT_SEC:.0f}s)"
        registrar_evaluacion_practica.invoke(json.dumps(payload, ensure_ascii=False))
        return payload

    diag_ok = diag_clean == correct_opt
    matches = sum(1 for a, b in zip(steps_order, expected_steps) if a == b)
    order_score = matches / max(len(expected_steps), 1)
    score = round(0.5 * (1.0 if diag_ok else 0.0) + 0.5 * order_score, 4)

    payload["puntaje_visual_pasos"] = score
    payload["retroalimentacion_visual"] = (
        f"Diagnóstico visual: {'correcto' if diag_ok else 'incorrecto'} ({elapsed_sec:.1f}s). "
        f"Orden de pasos: {matches}/{len(expected_steps)} correctos."
    )
    payload["motor_etapa_3"] = f"Diagnóstico Visual MCQ + Orden de Pasos ({STAGE3_TIME_LIMIT_SEC:.0f}s)"
    registrar_evaluacion_practica.invoke(json.dumps(payload, ensure_ascii=False))
    return payload


def evaluate_stage4_sjt(
    vacancy_id: str,
    postulacion_id: str,
    sjt_answer: str,
) -> dict:
    """Evaluate Stage 4 (SJT engineering judgment) with ChatOllama + arnés or fallback."""
    payload = _load_existing_practical(postulacion_id)
    payload["vacante_id"] = vacancy_id

    ok_sjt, msg_sjt = arnes_dominio(sjt_answer)
    if not ok_sjt:
        payload["puntaje_sjt"] = 0.0
        payload["retroalimentacion_sjt"] = f"Bloqueado por arnés: {msg_sjt}"
        payload["motor_etapa_4"] = "Arnés de Dominio"
        registrar_evaluacion_practica.invoke(json.dumps(payload, ensure_ascii=False))
        return payload

    vacancy_context = consultar_vacante_rag.invoke(f"{vacancy_id}::calidad etica normas ingenieria")
    skill_prompt = load_skill_prompt()
    llm, model_name = get_chat_ollama()

    score, feedback = _rubric_stage4(sjt_answer)
    engine = "Rúbrica Local + Arnés"

    if llm is not None:
        prompt = (
            f"Contexto de la vacante:\n{vacancy_context[:1200]}\n\n"
            f"ETAPA 4 - Juicio Situacional (SJT): {sjt_answer}\n\n"
            "Responde SOLO un JSON válido con las llaves: "
            "puntaje_sjt (float 0..1), retroalimentacion_sjt (str)."
        )
        try:
            resp = llm.invoke([("system", skill_prompt), ("human", prompt)])
            parsed = _extract_json_block(str(resp.content))
            if parsed and "puntaje_sjt" in parsed:
                score = round(float(max(0.0, min(1.0, parsed["puntaje_sjt"]))), 4)
                feedback = str(parsed.get("retroalimentacion_sjt", feedback))
                engine = f"Agente Local ChatOllama ({model_name}) + skill_evaluador.md"
        except Exception:
            pass

    payload["puntaje_sjt"] = score
    payload["retroalimentacion_sjt"] = feedback
    payload["motor_etapa_4"] = engine
    registrar_evaluacion_practica.invoke(json.dumps(payload, ensure_ascii=False))
    return payload


def resolve_invited_candidate(
    token: str = "",
    email: str = "",
    pin: str = "",
) -> dict | None:
    """Resolve an invited candidate privately by secret ?token= or exact email + PIN."""
    clean_token = token.strip()
    clean_email = email.strip().lower()
    clean_pin = pin.strip()
    if not clean_token and not (clean_email and clean_pin):
        return None

    for inv_path in sorted(VACANCIES_DIR.glob("*/invitaciones.json"), reverse=True):
        vac_id = inv_path.parent.name
        invitations = load_json_list(inv_path)
        for inv in invitations:
            if clean_token and inv.get("token") == clean_token:
                inv.setdefault("vacante_id", vac_id)
                return inv
            if (
                clean_email
                and clean_pin
                and inv.get("correo", "").strip().lower() == clean_email
                and inv.get("pin", "").strip() == clean_pin
            ):
                inv.setdefault("vacante_id", vac_id)
                return inv
    return None


def get_completed_stage_result(postulacion_id: str, score_field: str) -> dict | None:
    """Return saved practical/SJT evaluation if the candidate already completed that stage."""
    existing = _load_existing_practical(postulacion_id)
    if score_field in existing:
        return existing
    return None


def build_consolidated_board(vacancy_id: str, finalists_only: bool = True) -> list[dict]:
    """Consolidate Stage 2 (TAM) and Stages 3-4 (Agent) into Stage 5 final verdict table."""
    index_entries = load_json_list(INDEX_PATH)
    rows: list[dict] = []
    for entry in index_entries:
        if entry.get("vacante_id") != vacancy_id:
            continue
        post_dir = DATA_DIR / "postulaciones" / entry["postulacion_id"]
        tam_path = post_dir / "evaluacion_tam.json"
        prac_path = post_dir / "evaluacion_practica.json"

        tam = json.loads(tam_path.read_text(encoding="utf-8")) if tam_path.is_file() else {}
        prac = json.loads(prac_path.read_text(encoding="utf-8")) if prac_path.is_file() else {}

        afinidad = float(tam.get("afinidad", 0.0))
        incertidumbre = float(tam.get("incertidumbre", 0.0))
        p_prac = prac.get("puntaje_practico")
        p_sjt = prac.get("puntaje_sjt")

        if p_prac is not None and p_sjt is not None:
            score_final = 0.40 * afinidad + 0.35 * float(p_prac) + 0.25 * float(p_sjt)
            if score_final >= 0.70 and float(p_prac) >= 0.60 and float(p_sjt) >= 0.60:
                veredicto_final = "Recomendado para Contratación"
            elif score_final >= 0.55 and float(p_prac) >= 0.50 and float(p_sjt) >= 0.50:
                veredicto_final = "Entrevista Técnica"
            else:
                veredicto_final = "No Avanza"
        else:
            score_final = afinidad
            veredicto_final = tam.get("veredicto_filtro_1", "pendiente")

        if finalists_only and veredicto_final not in ("Recomendado para Contratación", "Entrevista Técnica"):
            continue

        rows.append(
            {
                "postulacion_id": entry["postulacion_id"],
                "Candidato": entry.get("nombre", ""),
                "Correo": entry.get("correo", "") or "—",
                "Teléfono": entry.get("telefono", "") or "—",
                "Nota ML (%)": round(afinidad * 100, 1),
                "Incertidumbre": round(incertidumbre, 3),
                "Diagnóstico Práctico (%)": round(float(p_prac) * 100, 1) if p_prac is not None else None,
                "Criterio y Ética SJT (%)": round(float(p_sjt) * 100, 1) if p_sjt is not None else None,
                "Score Global (%)": round(score_final * 100, 1),
                "Veredicto Final": veredicto_final,
                "Trampa Entrevista": prac.get("pregunta_trampa_entrevista", "—"),
            }
        )

    rows.sort(key=lambda r: r["Score Global (%)"], reverse=True)
    return rows
