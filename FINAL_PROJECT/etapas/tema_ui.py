import html
import streamlit as st

CORPORATE_CSS = """
<style>
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 62%, #2563EB 100%);
        color: #FFFFFF;
        padding: 1.7rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.4rem;
        box-shadow: 0 12px 28px -6px rgba(30, 58, 138, 0.28);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        padding: 0.22rem 0.75rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        margin-bottom: 0.55rem;
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        margin: 0 0 0.3rem 0;
        line-height: 1.25;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        color: rgba(255, 255, 255, 0.88);
        margin: 0;
    }
    .sidebar-brand {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
        color: #FFFFFF;
        padding: 1rem 1.1rem;
        border-radius: 12px;
        margin-bottom: 1rem;
    }
    .sidebar-brand-title {
        font-size: 1.05rem;
        font-weight: 700;
        margin: 0;
    }
    .sidebar-brand-sub {
        font-size: 0.78rem;
        color: rgba(255, 255, 255, 0.78);
        margin: 0.2rem 0 0 0;
    }
    .status-pill {
        display: inline-block;
        padding: 0.16rem 0.62rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .status-active {
        background-color: #DCFCE7;
        color: #166534;
    }
    .status-closed {
        background-color: #E2E8F0;
        color: #475569;
    }
    .count-pill {
        display: inline-block;
        background-color: #DBEAFE;
        color: #1E40AF;
        padding: 0.16rem 0.62rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
    }
    .skill-chip {
        display: inline-block;
        background-color: #EFF6FF;
        color: #1D4ED8;
        border: 1px solid #BFDBFE;
        padding: 0.12rem 0.55rem;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 500;
        margin: 0.2rem 0.25rem 0 0;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #2563EB;
        padding: 0.95rem 1.15rem;
        border-radius: 12px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
    }
    [data-baseweb="tab-list"] {
        gap: 0.5rem;
        background-color: #E2E8F0;
        padding: 0.3rem;
        border-radius: 10px;
    }
    [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 0.45rem 1rem;
        font-weight: 600;
    }
    [aria-selected="true"] {
        background-color: #FFFFFF !important;
        color: #1E3A8A !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.1);
    }
    [data-testid="stFileUploaderDropzone"] {
        background-color: #F8FAFC;
        border: 1.5px dashed #93C5FD;
        border-radius: 12px;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: #2563EB;
        background-color: #EFF6FF;
    }
    .stButton > button, .stFormSubmitButton > button {
        border-radius: 8px;
        font-weight: 600;
    }
</style>
"""


def apply_corporate_theme() -> None:
    """Inject shared corporate SaaS styling across Streamlit pages."""
    st.markdown(CORPORATE_CSS, unsafe_allow_html=True)


def render_sidebar_brand() -> None:
    """Render a clean corporate brand card at the top of the sidebar."""
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">TalentAI · TAM</div>
                <p class="sidebar-brand-sub">Selección Inteligente de Talento</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_hero_banner(title: str, subtitle: str, badge: str) -> None:
    """Render a styled top header banner with escaped text."""
    safe_badge = html.escape(badge)
    safe_title = html.escape(title)
    safe_subtitle = html.escape(subtitle)
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-badge">{safe_badge}</div>
            <div class="hero-title">{safe_title}</div>
            <p class="hero-subtitle">{safe_subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
