from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# =============================================================================
# AgriShift | Agricultural Diversification & Crop Pattern Intelligence
# Presentation-focused Streamlit dashboard. All figures are based on the
# project's existing processed datasets and reports.
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "outputs" / "reports"
MODEL_DIR = BASE_DIR / "models"

st.set_page_config(
    page_title="AgriShift | Agricultural Intelligence",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Theme preference is stored in Streamlit session state, so it persists while
# the user moves between dashboard sections.
if "appearance_mode" not in st.session_state:
    st.session_state["appearance_mode"] = "Light"

THEMES = {
    "Light": {
        "green_dark": "#183326", "ink": "#183326", "ink_2": "#294637",
        "muted": "#5C6F62", "green": "#2F6B49", "green_2": "#44845E",
        "green_pale": "#EAF2E9", "cream": "#F5F7F1", "white": "#FFFFFF",
        "line": "#DCE5DA", "gold": "#B88632", "gold_pale": "#FFF5DF",
        "red": "#A84F42", "red_pale": "#FCEDEA", "blue": "#416F91",
        "blue_pale": "#EAF1F7", "surface": "#FFFFFF", "grid": "#E7ECE5",
        "table_header": "#E7F0E5", "table_even": "#F4F7F2",
        "table_border": "#CBD9CB", "sidebar": "#EDF2E9",
        "sidebar_card": "rgba(255,255,255,.62)", "sidebar_active": "#DCEBDD",
        "sidebar_border": "#DCE5DA", "sidebar_active_border": "#8DB596",
        "button_bg": "#FFFFFF", "button_text": "#24563A",
    },
    "Dark": {
        "green_dark": "#F0F6F1", "ink": "#EDF4EF", "ink_2": "#D8E4DB",
        "muted": "#A9BBAE", "green": "#83C697", "green_2": "#A1D6AF",
        "green_pale": "#243B2B", "cream": "#101914", "white": "#17251D",
        "line": "#34483A", "gold": "#E4BE72", "gold_pale": "#3B321F",
        "red": "#F09A8E", "red_pale": "#3B2725", "blue": "#9BC4E2",
        "blue_pale": "#223747", "surface": "#17251D", "grid": "#33483A",
        "table_header": "#263B2D", "table_even": "#1D2C22",
        "table_border": "#3B5142", "sidebar": "#142019",
        "sidebar_card": "#1B2B21", "sidebar_active": "#294B36",
        "sidebar_border": "#334A3B", "sidebar_active_border": "#6FA981",
        "button_bg": "#203328", "button_text": "#EAF4EC",
    },
}

THEME_MODE = st.session_state["appearance_mode"]
IS_DARK = THEME_MODE == "Dark"
P = THEMES[THEME_MODE]

# A light, high-contrast visual system is enforced for Streamlit and BaseWeb
# widgets, including dropdown popovers and Glide Data Grid tables.
st.markdown(
    f"""
    <style>
    :root {{ color-scheme: {"dark" if IS_DARK else "light"} !important; }}
    html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
        background: {P['cream']} !important;
        color: {P['ink']} !important;
        color-scheme: {"dark" if IS_DARK else "light"} !important;
    }}
    [data-testid="stHeader"] {{ background: rgba(245,247,241,.96) !important; }}
    [data-testid="stToolbar"] {{ right: 1rem; }}
    .block-container {{ max-width: 1480px; padding-top: 1.3rem; padding-bottom: 3rem; }}
    #MainMenu, footer {{ visibility: hidden; }}

    /* Typography — explicit colours prevent inherited low-contrast theme text. */
    /* Set the typeface on page roots and text controls only. Do not force it
       onto every descendant: Streamlit uses its own icon font for expanders,
       anchors and navigation controls. A universal font override turns icon
       ligatures such as keyboard_arrow_right into visible overlapping text. */
    html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"],
    button, input, textarea, select {{
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    [data-testid="stAppViewContainer"] .stMarkdown,
    [data-testid="stAppViewContainer"] .stMarkdown p,
    [data-testid="stAppViewContainer"] .stMarkdown li,
    [data-testid="stAppViewContainer"] .stMarkdown span,
    [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] p,
    [data-testid="stAppViewContainer"] label,
    [data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"] p {{
        color: {P['ink_2']} !important;
        -webkit-text-fill-color: {P['ink_2']} !important;
        opacity: 1 !important;
    }}
    h1, h2, h3, h4 {{ color: {P['ink']} !important; letter-spacing: -.035em; }}
    h1 {{ font-size: 2.15rem !important; font-weight: 800 !important; }}
    h2 {{ font-size: 1.48rem !important; font-weight: 780 !important; }}
    h3 {{ font-size: 1.12rem !important; font-weight: 740 !important; }}
    [data-testid="stCaptionContainer"] p {{ color: {P['muted']} !important; font-size: .83rem !important; }}
    a {{ color: {P['green']} !important; font-weight: 650; }}

    /* Sidebar */
    [data-testid="stSidebar"] {{
        background: #EDF2E9 !important;
        border-right: 1px solid #D6E1D4 !important;
    }}
    [data-testid="stSidebar"] > div:first-child {{ padding-top: 1.2rem; }}
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] small {{
        color: {P['ink_2']} !important;
        -webkit-text-fill-color: {P['ink_2']} !important;
        opacity: 1 !important;
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] > label {{
        color: {P['ink']} !important; font-weight: 750 !important;
    }}
    [data-testid="stSidebar"] [role="radiogroup"] {{ gap: .28rem; }}
    [data-testid="stSidebar"] [role="radiogroup"] label {{
        background: rgba(255,255,255,.62) !important;
        border: 1px solid #DCE5DA !important;
        padding: .52rem .68rem !important;
        border-radius: 10px !important;
        margin-bottom: .15rem !important;
    }}
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
        background: #DCEBDD !important; border-color: #8DB596 !important;
    }}

    /* Inputs and dropdowns: white surfaces, dark text, visible focus. */
    [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stMultiSelect"] [data-baseweb="select"] > div,
    [data-testid="stNumberInput"] [data-baseweb="input"],
    [data-testid="stTextInput"] [data-baseweb="input"],
    [data-testid="stDateInput"] [data-baseweb="input"],
    [data-testid="stTextArea"] textarea {{
        background: #FFFFFF !important;
        border: 1px solid #B7C8B8 !important;
        border-radius: 10px !important;
        color: {P['ink']} !important;
        box-shadow: none !important;
    }}
    [data-testid="stSelectbox"] [data-baseweb="select"] *,
    [data-testid="stMultiSelect"] [data-baseweb="select"] *,
    [data-testid="stNumberInput"] input,
    [data-testid="stTextInput"] input,
    [data-testid="stDateInput"] input,
    [data-testid="stTextArea"] textarea {{
        color: {P['ink']} !important;
        -webkit-text-fill-color: {P['ink']} !important;
        opacity: 1 !important;
    }}
    [data-testid="stSelectbox"] [data-baseweb="select"]:focus-within,
    [data-testid="stNumberInput"]:focus-within,
    [data-testid="stTextInput"]:focus-within {{
        outline: 2px solid #8EB69A !important; outline-offset: 1px;
    }}
    input::placeholder, textarea::placeholder {{ color: #718276 !important; opacity: 1 !important; }}
    [data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"], [role="option"] {{
        background: #FFFFFF !important; color: {P['ink']} !important;
    }}
    [role="option"] *, [data-baseweb="popover"] * {{
        color: {P['ink']} !important; -webkit-text-fill-color: {P['ink']} !important;
    }}
    [data-testid="stNumberInput"] button {{
        background: #EAF2E9 !important; color: {P['ink']} !important; border-color: #B7C8B8 !important;
    }}

    /* Buttons */
    .stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] button {{
        border-radius: 10px !important;
        border: 1px solid #2F6B49 !important;
        background: #FFFFFF !important;
        color: #24563A !important;
        font-weight: 750 !important;
        min-height: 2.65rem;
        transition: transform .14s ease, background .14s ease, box-shadow .14s ease;
    }}
    .stButton > button *, .stDownloadButton > button *, [data-testid="stFormSubmitButton"] button * {{
        color: #24563A !important; -webkit-text-fill-color: #24563A !important;
    }}
    .stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] button[kind="primary"] {{
        background: #2F6B49 !important; color: #FFFFFF !important;
    }}
    .stButton > button[kind="primary"] *, [data-testid="stFormSubmitButton"] button[kind="primary"] * {{
        color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important;
    }}
    .stButton > button:hover, .stDownloadButton > button:hover {{
        transform: translateY(-1px); box-shadow: 0 5px 14px rgba(35,75,48,.12); background: #EDF4EC !important;
    }}

    /* Metric cards and charts */
    [data-testid="stMetric"] {{
        background: #FFFFFF !important; border: 1px solid #DCE5DA !important;
        border-radius: 15px !important; padding: 14px 16px !important;
        box-shadow: 0 3px 12px rgba(32,58,39,.045);
    }}
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {{ color: #526658 !important; opacity: 1 !important; }}
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] * {{ color: #205B3A !important; font-weight: 820 !important; opacity: 1 !important; }}
    [data-testid="stPlotlyChart"] {{
        background: #FFFFFF !important; border: 1px solid #DCE5DA !important;
        border-radius: 16px !important; padding: 7px !important;
        box-shadow: 0 3px 12px rgba(32,58,39,.035);
    }}
    div[data-testid="stDataFrame"], div[data-testid="stDataEditor"] {{
        background: #FFFFFF !important; border: 1px solid #DCE5DA !important;
        border-radius: 13px !important; overflow: hidden !important;
        --gdg-bg-cell: #FFFFFF; --gdg-bg-cell-medium: #F4F7F2;
        --gdg-bg-header: #E6F0E5; --gdg-bg-header-hovered: #DCE9DC;
        --gdg-bg-header-has-focus: #DCE9DC; --gdg-text-dark: #183326;
        --gdg-text-medium: #405446; --gdg-text-light: #596D60;
        --gdg-text-header: #183326; --gdg-text-group-header: #183326;
        --gdg-border-color: #D7E1D6; --gdg-horizontal-border-color: #D7E1D6;
        --gdg-link-color: #185C37;
    }}
    [data-testid="stTabs"] button {{ color: #405446 !important; font-weight: 700 !important; }}
    [data-testid="stTabs"] button[aria-selected="true"] {{ color: #205B3A !important; }}
    [data-testid="stExpander"] {{ background: #FFFFFF !important; border: 1px solid #DCE5DA !important; border-radius: 12px !important; }}
    [data-testid="stExpander"] summary, [data-testid="stExpander"] summary * {{ color: {P['ink']} !important; }}

    /* Custom presentation components */
    .ash-hero {{
        background: linear-gradient(118deg, #173D2B 0%, #276344 56%, #66804B 100%);
        border: 1px solid rgba(255,255,255,.16); border-radius: 22px;
        padding: 30px 34px 28px; margin: .1rem 0 1.15rem;
        box-shadow: 0 12px 28px rgba(29,65,43,.13);
    }}
    .ash-kicker {{ color: #E4F0E4 !important; -webkit-text-fill-color: #E4F0E4 !important;
        font-size: .72rem; letter-spacing: .16em; text-transform: uppercase; font-weight: 850; margin-bottom: .55rem; }}
    .ash-hero-title {{ color:#FFFFFF !important; -webkit-text-fill-color:#FFFFFF !important;
        display:block; font-size:clamp(1.8rem, 3.2vw, 2.55rem) !important;
        font-weight:850 !important; line-height:1.18 !important; letter-spacing:-.025em !important;
        margin:0 0 .72rem !important; padding:0 !important; opacity:1 !important; }}
    .ash-hero p {{ color: #F5FAF3 !important; -webkit-text-fill-color: #F5FAF3 !important;
        font-size: 1rem; line-height: 1.65; max-width: 850px; margin: 0; opacity: 1 !important; }}
    .ash-hero-meta {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:17px; }}
    .ash-chip {{ display:inline-flex; align-items:center; gap:6px; border:1px solid rgba(255,255,255,.28);
        background:rgba(255,255,255,.12); color:#FFFFFF !important; -webkit-text-fill-color:#FFFFFF !important;
        padding:6px 11px; border-radius:999px; font-size:.75rem; font-weight:750; }}
    .ash-page-head {{ display:flex; flex-wrap:wrap; align-items:flex-end; justify-content:space-between; gap:12px; margin: 4px 0 18px; }}
    .ash-page-kicker {{ color:#2D6948 !important; -webkit-text-fill-color:#2D6948 !important;
        text-transform:uppercase; letter-spacing:.15em; font-size:.70rem; font-weight:850; margin-bottom:5px; }}
    .ash-page-title {{ color:#183326 !important; -webkit-text-fill-color:#183326 !important;
        font-size:1.9rem; font-weight:850; letter-spacing:-.04em; line-height:1.15; }}
    .ash-page-subtitle {{ color:#526658 !important; -webkit-text-fill-color:#526658 !important;
        margin-top:7px; line-height:1.55; max-width:850px; font-size:.93rem; }}
    .ash-section-kicker {{ color:#477253 !important; -webkit-text-fill-color:#477253 !important;
        text-transform:uppercase; letter-spacing:.14em; font-size:.68rem; font-weight:850; margin:7px 0 4px; }}
    .ash-card {{ background:#FFFFFF; border:1px solid #DCE5DA; border-radius:16px; padding:17px 19px; height:100%; box-shadow:0 3px 12px rgba(32,58,39,.035); }}
    .ash-card-title {{ color:#183326 !important; -webkit-text-fill-color:#183326 !important; font-size:1.01rem; font-weight:800; margin:0 0 6px; }}
    .ash-card-copy {{ color:#4C6253 !important; -webkit-text-fill-color:#4C6253 !important; font-size:.88rem; line-height:1.55; margin:0; }}
    .ash-notice {{ padding:14px 16px; border-radius:13px; border:1px solid; margin:10px 0 16px; line-height:1.6; }}
    .ash-notice strong {{ display:block; margin-bottom:3px; font-size:.91rem; }}
    .ash-notice p {{ margin:0; font-size:.89rem; }}
    .ash-info {{ background:#EAF2E9 !important; border-color:#C9DCC8 !important; color:#1C432C !important; }}
    .ash-info *, .ash-info p, .ash-info strong {{ color:#1C432C !important; -webkit-text-fill-color:#1C432C !important; }}
    .ash-warning {{ background:#FFF5DF !important; border-color:#E8D5A5 !important; color:#533E12 !important; }}
    .ash-warning *, .ash-warning p, .ash-warning strong {{ color:#533E12 !important; -webkit-text-fill-color:#533E12 !important; }}
    .ash-error {{ background:#FCEDEA !important; border-color:#E8C5BE !important; color:#682F27 !important; }}
    .ash-error *, .ash-error p, .ash-error strong {{ color:#682F27 !important; -webkit-text-fill-color:#682F27 !important; }}
    .ash-result {{ background:linear-gradient(135deg,#183E2B,#2C6B48); border-radius:18px; padding:20px 22px; color:#FFFFFF !important; }}
    .ash-result * {{ color:#FFFFFF !important; -webkit-text-fill-color:#FFFFFF !important; }}
    .ash-result-label {{ text-transform:uppercase; letter-spacing:.12em; font-size:.69rem; font-weight:800; opacity:.88; }}
    .ash-result-value {{ font-size:clamp(1.45rem,2.5vw,2.05rem); font-weight:850; letter-spacing:-.035em; margin-top:5px; }}
    .ash-result-note {{ font-size:.82rem; line-height:1.5; opacity:.92; margin-top:5px; }}
    .ash-footer {{ background:#1B3829; border:1px solid #315B40; color:#F4F8F2 !important;
        -webkit-text-fill-color:#F4F8F2 !important; padding:15px 18px; border-radius:13px;
        margin-top:35px; font-size:.79rem; line-height:1.55; }}
    .ash-footer * {{ color:#F4F8F2 !important; -webkit-text-fill-color:#F4F8F2 !important; }}

    /* Higher-specificity text locks: Markdown's generic theme selectors must
       never override text inside our custom hero, cards, notices or results. */
    [data-testid="stAppViewContainer"] .stMarkdown .ash-hero .ash-kicker {{
        color:#E4F0E4 !important; -webkit-text-fill-color:#E4F0E4 !important; opacity:1 !important;
    }}
    [data-testid="stAppViewContainer"] .stMarkdown .ash-hero .ash-hero-title {{
        color:#FFFFFF !important; -webkit-text-fill-color:#FFFFFF !important; opacity:1 !important;
        display:block !important; line-height:1.18 !important; margin:0 0 .72rem !important;
    }}
    [data-testid="stAppViewContainer"] .stMarkdown .ash-hero p {{
        color:#F5FAF3 !important; -webkit-text-fill-color:#F5FAF3 !important; opacity:1 !important;
    }}
    [data-testid="stAppViewContainer"] .stMarkdown .ash-hero .ash-chip {{
        color:#FFFFFF !important; -webkit-text-fill-color:#FFFFFF !important; opacity:1 !important;
    }}
    [data-testid="stAppViewContainer"] .stMarkdown .ash-page-head .ash-page-kicker {{
        color:#2D6948 !important; -webkit-text-fill-color:#2D6948 !important; opacity:1 !important;
    }}
    [data-testid="stAppViewContainer"] .stMarkdown .ash-page-head .ash-chip {{
        color:#24563A !important; -webkit-text-fill-color:#24563A !important;
        background:#E7F0E5 !important; border:1px solid #C8DCC8 !important; opacity:1 !important;
    }}
    [data-testid="stAppViewContainer"] .stMarkdown .ash-card .ash-card-title {{
        color:#183326 !important; -webkit-text-fill-color:#183326 !important; opacity:1 !important;
    }}
    [data-testid="stAppViewContainer"] .stMarkdown .ash-card p.ash-card-copy {{
        color:#4C6253 !important; -webkit-text-fill-color:#4C6253 !important; opacity:1 !important;
    }}
    [data-testid="stAppViewContainer"] .stMarkdown .ash-notice,
    [data-testid="stAppViewContainer"] .stMarkdown .ash-notice p,
    [data-testid="stAppViewContainer"] .stMarkdown .ash-notice strong {{
        opacity:1 !important; text-shadow:none !important;
    }}
    [data-testid="stAppViewContainer"] .stMarkdown .ash-info,
    [data-testid="stAppViewContainer"] .stMarkdown .ash-info p,
    [data-testid="stAppViewContainer"] .stMarkdown .ash-info strong {{
        color:#1C432C !important; -webkit-text-fill-color:#1C432C !important;
    }}
    [data-testid="stAppViewContainer"] .stMarkdown .ash-warning,
    [data-testid="stAppViewContainer"] .stMarkdown .ash-warning p,
    [data-testid="stAppViewContainer"] .stMarkdown .ash-warning strong {{
        color:#533E12 !important; -webkit-text-fill-color:#533E12 !important;
    }}
    [data-testid="stAppViewContainer"] .stMarkdown .ash-error,
    [data-testid="stAppViewContainer"] .stMarkdown .ash-error p,
    [data-testid="stAppViewContainer"] .stMarkdown .ash-error strong {{
        color:#682F27 !important; -webkit-text-fill-color:#682F27 !important;
    }}
    [data-testid="stAppViewContainer"] .stMarkdown .ash-result,
    [data-testid="stAppViewContainer"] .stMarkdown .ash-result * {{
        color:#FFFFFF !important; -webkit-text-fill-color:#FFFFFF !important; opacity:1 !important;
    }}
    [data-testid="stAppViewContainer"] .stMarkdown .ash-footer,
    [data-testid="stAppViewContainer"] .stMarkdown .ash-footer * {{
        color:#F4F8F2 !important; -webkit-text-fill-color:#F4F8F2 !important; opacity:1 !important;
    }}
    @media (max-width: 760px) {{
        .block-container {{ padding-left:1rem; padding-right:1rem; }}
        .ash-hero {{ padding:23px 21px; }}
        .ash-page-title {{ font-size:1.55rem; }}
    }}

    /* Layout safety patch: prevent text collisions in narrow columns,
       long labels, metric panels, notices, and custom HTML cards. */
    *, *::before, *::after {{ box-sizing:border-box; }}
    [data-testid="stHorizontalBlock"] > [data-testid="column"],
    [data-testid="stVerticalBlock"],
    [data-testid="stMarkdown"],
    .stMarkdown, .stMarkdown > div {{ min-width:0 !important; }}
    .stMarkdown p, .stMarkdown li, .stMarkdown div,
    [data-testid="stCaptionContainer"] p,
    [data-testid="stWidgetLabel"] p {{
        line-height:1.55 !important;
        overflow-wrap:anywhere !important;
        word-break:normal !important;
    }}
    h1, h2, h3, h4 {{
        line-height:1.28 !important;
        letter-spacing:-.015em !important;
        overflow-wrap:anywhere !important;
        word-break:normal !important;
        margin-top:.35em !important;
        margin-bottom:.45em !important;
    }}
    .ash-hero, .ash-page-head, .ash-card, .ash-notice,
    .ash-result, .ash-footer {{
        box-sizing:border-box !important;
        min-width:0 !important;
        max-width:100% !important;
        overflow-wrap:anywhere !important;
    }}
    .ash-hero {{ line-height:1.55 !important; }}
    .ash-hero h1 {{ line-height:1.22 !important; letter-spacing:-.015em !important; }}
    .ash-hero p {{ line-height:1.65 !important; }}
    .ash-hero-meta {{ align-items:flex-start !important; }}
    .ash-chip {{
        max-width:100% !important;
        white-space:normal !important;
        overflow-wrap:anywhere !important;
        line-height:1.35 !important;
    }}
    .ash-page-head {{
        align-items:flex-start !important;
        flex-wrap:wrap !important;
        gap:10px 14px !important;
    }}
    .ash-page-head > div:first-child {{
        flex:1 1 420px !important;
        min-width:0 !important;
        max-width:100% !important;
    }}
    .ash-page-head > .ash-chip {{ flex:0 1 auto !important; }}
    .ash-page-title {{
        font-size:clamp(1.45rem, 2.6vw, 1.9rem) !important;
        line-height:1.28 !important;
        letter-spacing:-.015em !important;
        overflow-wrap:anywhere !important;
    }}
    .ash-page-subtitle {{ line-height:1.65 !important; overflow-wrap:anywhere !important; }}
    .ash-card {{ height:auto !important; min-height:100% !important; }}
    .ash-card > div, .ash-card-title, .ash-card-copy {{ min-width:0 !important; }}
    .ash-card-title {{ line-height:1.38 !important; overflow-wrap:anywhere !important; }}
    .ash-card-copy {{ line-height:1.65 !important; overflow-wrap:anywhere !important; }}
    .ash-notice {{ line-height:1.65 !important; }}
    .ash-notice strong {{ line-height:1.4 !important; }}
    .ash-notice p {{ line-height:1.65 !important; overflow-wrap:anywhere !important; }}
    .ash-result {{ height:100% !important; }}
    .ash-result-label {{ display:block !important; line-height:1.45 !important; }}
    .ash-result-value {{
        font-size:clamp(1.2rem, 2vw, 1.8rem) !important;
        line-height:1.25 !important;
        letter-spacing:-.01em !important;
        overflow-wrap:anywhere !important;
        word-break:normal !important;
        font-variant-numeric:tabular-nums;
    }}
    .ash-result-note {{ line-height:1.55 !important; }}
    .ash-footer {{ line-height:1.65 !important; }}
    [data-testid="stMetric"] {{ min-width:0 !important; height:auto !important; }}
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"] {{
        white-space:normal !important;
        overflow-wrap:anywhere !important;
        line-height:1.3 !important;
    }}
    [data-testid="stDataFrame"], [data-testid="stDataEditor"] {{
        min-width:0 !important;
        max-width:100% !important;
    }}
    [data-testid="stTabs"] button {{
        white-space:normal !important;
        line-height:1.35 !important;
        height:auto !important;
        min-height:2.6rem !important;
    }}
    [data-testid="stExpander"] summary {{ white-space:normal !important; line-height:1.4 !important; }}
    @media (max-width: 900px) {{
        .ash-page-head {{ flex-direction:column !important; align-items:flex-start !important; }}
        .ash-page-head > div:first-child {{ flex-basis:auto !important; }}
        .ash-result-value {{ font-size:1.35rem !important; }}
    }}
    @media (max-width: 600px) {{
        .ash-hero {{ padding:20px 18px !important; }}
        .ash-page-title {{ font-size:1.45rem !important; }}
        .ash-result {{ padding:16px !important; }}
        .ash-result-value {{ font-size:1.25rem !important; }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Utility components
# -----------------------------------------------------------------------------

def notice(kind: str, title: str, message: str) -> None:
    cls = {"info": "ash-info", "warning": "ash-warning", "error": "ash-error"}.get(kind, "ash-info")
    st.markdown(
        f'<div class="ash-notice {cls}"><strong>{html.escape(title)}</strong><p>{html.escape(message)}</p></div>',
        unsafe_allow_html=True,
    )


def page_header(kicker: str, title: str, subtitle: str, badge: str | None = None) -> None:
    badge_html = f'<span class="ash-chip">{html.escape(badge)}</span>' if badge else ""
    st.markdown(
        f'''<div class="ash-page-head"><div>
        <div class="ash-page-kicker">{html.escape(kicker)}</div>
        <div class="ash-page-title">{html.escape(title)}</div>
        <div class="ash-page-subtitle">{html.escape(subtitle)}</div>
        </div>{badge_html}</div>''',
        unsafe_allow_html=True,
    )


def section_label(label: str) -> None:
    st.markdown(f'<div class="ash-section-kicker">{html.escape(label)}</div>', unsafe_allow_html=True)


def card(title: str, body: str) -> None:
    st.markdown(
        f'<div class="ash-card"><div class="ash-card-title">{html.escape(title)}</div><p class="ash-card-copy">{html.escape(body)}</p></div>',
        unsafe_allow_html=True,
    )


def fmt_int(value: Any) -> str:
    try:
        return f"{int(float(value)):,}"
    except (TypeError, ValueError):
        return "—"


def fmt_num(value: Any, digits: int = 2) -> str:
    try:
        number = float(value)
        return f"{number:,.{digits}f}" if np.isfinite(number) else "—"
    except (TypeError, ValueError):
        return "—"


def fmt_pct(value: Any, digits: int = 1) -> str:
    try:
        number = float(value)
        return f"{number * 100:.{digits}f}%" if np.isfinite(number) else "—"
    except (TypeError, ValueError):
        return "—"


def cluster_name(cluster_id: Any, summary: pd.DataFrame) -> str:
    try:
        row = summary.loc[pd.to_numeric(summary["Cluster"], errors="coerce") == int(cluster_id)]
        if not row.empty:
            return str(row.iloc[0]["Interpretation"])
    except (ValueError, TypeError, KeyError):
        pass
    return f"Cluster {cluster_id}"


def chart_theme(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor=P["surface"],
        plot_bgcolor=P["surface"],
        font={"family": "Inter, sans-serif", "color": P["ink_2"], "size": 12},
        margin={"l": 54, "r": 25, "t": 48, "b": 52},
        legend={
            "orientation": "h", "y": 1.13, "x": 0,
            "title": {"text": ""},
            "font": {"color": P["ink_2"], "size": 11},
            "bgcolor": P["surface"],
        },
        hoverlabel={"bgcolor": P["surface"], "font": {"color": P["ink"], "size": 13}},
        hovermode="x unified",
    )
    fig.update_xaxes(
        showgrid=False, zeroline=False, linecolor=P["line"],
        tickfont={"color": P["ink_2"], "size": 11},
        title_font={"color": P["ink"], "size": 12},
    )
    fig.update_yaxes(
        gridcolor=P["grid"], zeroline=False,
        tickfont={"color": P["ink_2"], "size": 11},
        title_font={"color": P["ink"], "size": 12},
    )
    return fig


def styled_table(frame: pd.DataFrame) -> pd.io.formats.style.Styler:
    return (
        frame.style
        .set_table_styles([
            {"selector": "th", "props": [
                ("background-color", P["table_header"]), ("color", P["ink"]),
                ("font-weight", "750"), ("border-bottom", f"1px solid {P['table_border']}"),
            ]},
            {"selector": "td", "props": [
                ("background-color", P["surface"]), ("color", P["ink"]),
                ("border-bottom", f"1px solid {P['table_border']}"),
            ]},
            {"selector": "tbody tr:nth-child(even) td", "props": [("background-color", P["table_even"]) ]},
        ])
        .set_properties(**{"color": P["ink"], "font-size": "0.88rem"})
    )


def moneyless_metric(label: str, value: str, help_text: str = "") -> None:
    # Uses Streamlit's native metric component with explicit contrast styling.
    st.metric(label, value, help=help_text or None)


# -----------------------------------------------------------------------------
# Data loading and integrity checks
# -----------------------------------------------------------------------------

@st.cache_data(show_spinner="Preparing AgriShift insights...")
def load_data() -> dict[str, Any]:
    required = {
        "assignments": DATA_DIR / "district_year_cluster_assignments.csv",
        "diversification": DATA_DIR / "district_year_diversification_features.csv",
        "cluster_summary": REPORT_DIR / "cluster_interpretation.csv",
        "top_crops": REPORT_DIR / "cluster_top_crops.csv",
        "temporal": REPORT_DIR / "temporal_cluster_share_by_year.csv",
        "cluster_evaluation": REPORT_DIR / "cluster_model_evaluation.csv",
        "eda_summary": REPORT_DIR / "eda_summary.csv",
        "metadata": MODEL_DIR / "model_metadata.json",
    }
    missing = [str(path.relative_to(BASE_DIR)) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required project files:\n- " + "\n- ".join(missing))

    data: dict[str, Any] = {
        key: pd.read_csv(path)
        for key, path in required.items()
        if key != "metadata"
    }
    with open(required["metadata"], "r", encoding="utf-8") as handle:
        data["metadata"] = json.load(handle)

    optional = {
        "temporal_metrics": REPORT_DIR / "temporal_all_district_yearly_metrics.csv",
        "regression_metrics": REPORT_DIR / "supervised_regression_metrics.csv",
        "regression_crop_metrics": REPORT_DIR / "supervised_regression_crop_metrics.csv",
        "regression_sensitivity": REPORT_DIR / "supervised_regression_sensitivity_metrics.csv",
        "regression_importance": REPORT_DIR / "supervised_regression_feature_importance.csv",
    }
    for key, path in optional.items():
        data[key] = pd.read_csv(path) if path.is_file() else pd.DataFrame()

    crop_path = DATA_DIR / "crop_portfolio_records.csv"
    data["crop_records"] = pd.read_csv(crop_path) if crop_path.is_file() else pd.DataFrame()

    assignments = data["assignments"].copy()
    features = data["diversification"].copy()
    keys = ["State_Name", "District_Name", "Crop_Year"]
    if not set(keys + ["Cluster"]).issubset(assignments.columns):
        raise ValueError("Cluster assignments must contain State_Name, District_Name, Crop_Year and Cluster.")
    if not set(keys).issubset(features.columns):
        raise ValueError("Diversification features do not contain the expected district-year keys.")

    assignments["Crop_Year"] = pd.to_numeric(assignments["Crop_Year"], errors="coerce")
    assignments["Cluster"] = pd.to_numeric(assignments["Cluster"], errors="coerce")
    features["Crop_Year"] = pd.to_numeric(features["Crop_Year"], errors="coerce")
    data["assignments"] = assignments.dropna(subset=["Crop_Year", "Cluster"]).copy()
    data["diversification"] = features.dropna(subset=["Crop_Year"]).copy()
    data["district_analysis"] = data["assignments"].merge(
        data["diversification"], on=keys, how="left", validate="one_to_one"
    )

    crop_records = data["crop_records"].copy()
    expected_crop_cols = {"State_Name", "District_Name", "Crop_Year", "Season", "Crop", "Area", "Production"}
    if not crop_records.empty and expected_crop_cols.issubset(crop_records.columns):
        for col in ["Crop_Year", "Area", "Production"]:
            crop_records[col] = pd.to_numeric(crop_records[col], errors="coerce")
        crop_records = crop_records[
            crop_records["Crop_Year"].between(1997, 2014)
            & crop_records["Area"].gt(0)
            & crop_records["Production"].ge(0)
            & crop_records[["State_Name", "District_Name", "Season", "Crop"]].notna().all(axis=1)
        ].copy()
        finite = np.isfinite(crop_records["Area"]) & np.isfinite(crop_records["Production"])
        crop_records = crop_records.loc[finite].copy()
        crop_records["Reported_Yield_per_ha"] = crop_records["Production"] / crop_records["Area"]
        crop_records = crop_records[
            np.isfinite(crop_records["Reported_Yield_per_ha"])
            & crop_records["Reported_Yield_per_ha"].ge(0)
        ].copy()
    else:
        crop_records = pd.DataFrame()
    data["crop_records"] = crop_records
    return data


try:
    DATA = load_data()
except Exception as exc:
    st.markdown(
        '<div class="ash-notice ash-error"><strong>AgriShift could not load its data</strong>'
        '<p>Check that the processed datasets, report CSVs and model metadata are present in the project folders.</p></div>',
        unsafe_allow_html=True,
    )
    st.exception(exc)
    st.stop()

assignments: pd.DataFrame = DATA["assignments"]
district_analysis: pd.DataFrame = DATA["district_analysis"]
cluster_summary: pd.DataFrame = DATA["cluster_summary"]
top_crops: pd.DataFrame = DATA["top_crops"]
temporal: pd.DataFrame = DATA["temporal"]
cluster_evaluation: pd.DataFrame = DATA["cluster_evaluation"]
metadata: dict[str, Any] = DATA["metadata"]
crop_records: pd.DataFrame = DATA["crop_records"]


# -----------------------------------------------------------------------------
# Sidebar navigation
# -----------------------------------------------------------------------------

st.sidebar.markdown(
    f'''<div style="display:flex;align-items:center;gap:10px;margin:0 0 4px;">
    <div style="font-size:1.9rem;">🌾</div><div style="font-size:1.52rem;font-weight:850;color:{P['green_dark']};">AgriShift</div></div>
    <div style="color:{P['muted']};font-size:.78rem;line-height:1.45;margin-bottom:13px;">Agricultural Diversification<br>& Crop Pattern Intelligence</div>
    <div style="display:inline-block;background:{P['green_pale']};color:{P['green_dark']};padding:5px 10px;border-radius:30px;font-size:.72rem;font-weight:800;">INDIA · 1997–2014</div>''',
    unsafe_allow_html=True,
)
st.sidebar.markdown("---")
st.sidebar.caption("APPEARANCE")
st.sidebar.radio(
    "Choose dashboard theme",
    ["Light", "Dark"],
    horizontal=True,
    key="appearance_mode",
    label_visibility="collapsed",
)
st.sidebar.markdown("---")
if IS_DARK:
    st.markdown(
        """
        <style>
        :root, html, body { color-scheme: dark !important; background: #101914 !important; }
        html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"],
        [data-testid="stMainBlockContainer"], .main, .block-container {
            background: #101914 !important; color: #EDF4EF !important; color-scheme: dark !important;
        }
        [data-testid="stHeader"], [data-testid="stToolbar"] { background: #101914 !important; }
        [data-testid="stSidebar"] {
            background: #142019 !important; border-right: 1px solid #34483A !important;
        }
        [data-testid="stSidebar"] p, [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] label, [data-testid="stSidebar"] small,
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
            color: #D8E4DB !important; -webkit-text-fill-color: #D8E4DB !important;
            opacity: 1 !important;
        }
        [data-testid="stAppViewContainer"] .stMarkdown,
        [data-testid="stAppViewContainer"] .stMarkdown p,
        [data-testid="stAppViewContainer"] .stMarkdown li,
        [data-testid="stAppViewContainer"] .stMarkdown span,
        [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] p,
        [data-testid="stAppViewContainer"] label,
        [data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"] p,
        [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] {
            color: #D8E4DB !important; -webkit-text-fill-color: #D8E4DB !important;
            opacity: 1 !important;
        }
        [data-testid="stAppViewContainer"] h1, [data-testid="stAppViewContainer"] h2,
        [data-testid="stAppViewContainer"] h3, [data-testid="stAppViewContainer"] h4,
        [data-testid="stAppViewContainer"] h5 {
            color: #F1F6F2 !important; -webkit-text-fill-color: #F1F6F2 !important;
        }
        [data-testid="stAppViewContainer"] a { color: #9BD5AA !important; }
        [data-testid="stCaptionContainer"] p { color: #A9BBAE !important; -webkit-text-fill-color: #A9BBAE !important; }

        /* Both the theme selector and every page navigator remain readable. */
        [data-testid="stSidebar"] [data-testid="stRadio"] > label {
            color: #EAF3EC !important; -webkit-text-fill-color: #EAF3EC !important;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label {
            background: #1B2B21 !important; border: 1px solid #354C3D !important;
            border-radius: 10px !important;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label,
        [data-testid="stSidebar"] [role="radiogroup"] label * {
            color: #E7F0E9 !important; -webkit-text-fill-color: #E7F0E9 !important;
            opacity: 1 !important;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
            background: #294B36 !important; border-color: #75B188 !important;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) * {
            color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important;
        }
        [data-testid="stSidebar"] input[type="radio"] { accent-color: #83C697 !important; }

        /* Form controls, dropdown values, open menus and numeric controls. */
        [data-testid="stSelectbox"] [data-baseweb="select"] > div,
        [data-testid="stMultiSelect"] [data-baseweb="select"] > div,
        [data-testid="stNumberInput"] [data-baseweb="input"],
        [data-testid="stTextInput"] [data-baseweb="input"],
        [data-testid="stDateInput"] [data-baseweb="input"],
        [data-testid="stTextArea"] textarea {
            background: #1D2C22 !important; border: 1px solid #496451 !important;
            color: #F0F6F1 !important; border-radius: 10px !important;
        }
        [data-testid="stSelectbox"] [data-baseweb="select"] *,
        [data-testid="stMultiSelect"] [data-baseweb="select"] *,
        [data-testid="stNumberInput"] input, [data-testid="stTextInput"] input,
        [data-testid="stDateInput"] input, [data-testid="stTextArea"] textarea {
            color: #F0F6F1 !important; -webkit-text-fill-color: #F0F6F1 !important;
            opacity: 1 !important;
        }
        [data-testid="stSelectbox"] svg, [data-testid="stMultiSelect"] svg,
        [data-testid="stNumberInput"] svg, [data-testid="stDateInput"] svg {
            color: #D8E4DB !important; fill: #D8E4DB !important;
        }
        [data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"],
        [role="option"], [data-baseweb="popover"] ul {
            background: #1D2C22 !important; color: #F0F6F1 !important;
        }
        [role="option"] *, [data-baseweb="popover"] * {
            color: #F0F6F1 !important; -webkit-text-fill-color: #F0F6F1 !important;
        }
        input::placeholder, textarea::placeholder { color: #A9BBAE !important; opacity: 1 !important; }
        [data-testid="stNumberInput"] button {
            background: #294332 !important; color: #F0F6F1 !important; border-color: #496451 !important;
        }

        /* Buttons: visible in default, hover, focus and primary states. */
        .stButton > button, .stDownloadButton > button,
        [data-testid="stFormSubmitButton"] button {
            background: #203629 !important; color: #F2F7F3 !important;
            border: 1px solid #6DA47D !important; border-radius: 10px !important;
        }
        .stButton > button *, .stDownloadButton > button *,
        [data-testid="stFormSubmitButton"] button * {
            color: #F2F7F3 !important; -webkit-text-fill-color: #F2F7F3 !important;
        }
        .stButton > button[kind="primary"],
        [data-testid="stFormSubmitButton"] button[kind="primary"] {
            background: #34764D !important; color: #FFFFFF !important; border-color: #83C697 !important;
        }
        .stButton > button[kind="primary"] *,
        [data-testid="stFormSubmitButton"] button[kind="primary"] * {
            color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            background: #2B4935 !important; border-color: #A0D6AE !important;
        }
        button:focus-visible, input:focus-visible, [tabindex]:focus-visible {
            outline: 2px solid #A0D6AE !important; outline-offset: 2px !important;
        }

        /* Metric cards, tables, tabs, expanders and charts. */
        [data-testid="stMetric"] {
            background: #17251D !important; border: 1px solid #34483A !important;
            border-radius: 15px !important; box-shadow: none !important;
        }
        [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] *,
        [data-testid="stMetricDelta"] { color: #B9CBBE !important; opacity: 1 !important; }
        [data-testid="stMetricValue"], [data-testid="stMetricValue"] * {
            color: #9BD5AA !important; -webkit-text-fill-color: #9BD5AA !important;
        }
        [data-testid="stPlotlyChart"] {
            background: #17251D !important; border: 1px solid #34483A !important;
            border-radius: 16px !important;
        }
        div[data-testid="stDataFrame"], div[data-testid="stDataEditor"] {
            background: #17251D !important; border: 1px solid #34483A !important;
            --gdg-bg-cell: #17251D; --gdg-bg-cell-medium: #1D2C22;
            --gdg-bg-header: #263B2D; --gdg-bg-header-hovered: #304A37;
            --gdg-bg-header-has-focus: #304A37; --gdg-text-dark: #EDF4EF;
            --gdg-text-medium: #D8E4DB; --gdg-text-light: #B9CBBE;
            --gdg-text-header: #EDF4EF; --gdg-text-group-header: #EDF4EF;
            --gdg-border-color: #3B5142; --gdg-horizontal-border-color: #3B5142;
            --gdg-link-color: #9BD5AA;
        }
        [data-testid="stTable"] table { background: #17251D !important; color: #EDF4EF !important; }
        [data-testid="stTable"] th { background: #263B2D !important; color: #F1F6F2 !important; }
        [data-testid="stTable"] td { background: #17251D !important; color: #E0EAE2 !important; }
        [data-testid="stTabs"] button { color: #C5D4C9 !important; }
        [data-testid="stTabs"] button[aria-selected="true"] {
            color: #A4D9B1 !important; border-bottom-color: #83C697 !important;
        }
        [data-testid="stExpander"] {
            background: #17251D !important; border: 1px solid #34483A !important;
        }
        [data-testid="stExpander"] summary, [data-testid="stExpander"] summary * {
            color: #EAF2EC !important; -webkit-text-fill-color: #EAF2EC !important;
        }
        [data-testid="stAlert"] { background: #1D2C22 !important; color: #EAF2EC !important; }
        [data-testid="stAlert"] p, [data-testid="stAlert"] span { color: #EAF2EC !important; }

        /* AgriShift custom panels: each has its own matched dark palette. */
        .ash-page-kicker, .ash-section-kicker {
            color: #9BD5AA !important; -webkit-text-fill-color: #9BD5AA !important;
        }
        .ash-page-title, .ash-page-subtitle {
            color: #F0F6F1 !important; -webkit-text-fill-color: #F0F6F1 !important;
        }
        .ash-card { background: #17251D !important; border-color: #34483A !important; box-shadow: none !important; }
        .ash-card-title { color: #F0F6F1 !important; -webkit-text-fill-color: #F0F6F1 !important; }
        .ash-card-copy { color: #C2D0C6 !important; -webkit-text-fill-color: #C2D0C6 !important; }
        .ash-card div[style*="color:#2F6B49"] {
            color: #9BD5AA !important; -webkit-text-fill-color: #9BD5AA !important;
        }
        .ash-chip { background: #263B2D !important; border-color: #496451 !important; color: #EAF4EC !important; -webkit-text-fill-color: #EAF4EC !important; }
        .ash-notice { box-shadow: none !important; }
        .ash-info { background: #1D3828 !important; border-color: #3F684B !important; color: #E5F2E8 !important; }
        .ash-info *, .ash-info p, .ash-info strong { color: #E5F2E8 !important; -webkit-text-fill-color: #E5F2E8 !important; }
        .ash-warning { background: #3A321F !important; border-color: #7B6738 !important; color: #F6E9C5 !important; }
        .ash-warning *, .ash-warning p, .ash-warning strong { color: #F6E9C5 !important; -webkit-text-fill-color: #F6E9C5 !important; }
        .ash-error { background: #3B2725 !important; border-color: #81504A !important; color: #F8E3DF !important; }
        .ash-error *, .ash-error p, .ash-error strong { color: #F8E3DF !important; -webkit-text-fill-color: #F8E3DF !important; }
        .ash-result { background: linear-gradient(135deg,#183E2B,#2C6B48) !important; }
        .ash-result, .ash-result * { color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important; }
        .ash-footer { background: #172A20 !important; border-color: #3A5944 !important; color: #EAF3EC !important; }
        .ash-footer, .ash-footer * { color: #EAF3EC !important; -webkit-text-fill-color: #EAF3EC !important; }
        .ash-hero { background: linear-gradient(118deg,#173D2B 0%,#276344 56%,#536F43 100%) !important; }
        .ash-hero, .ash-hero * { color: #FFFFFF !important; }
        .ash-hero p { color: #F5FAF3 !important; -webkit-text-fill-color: #F5FAF3 !important; }
        .ash-hero .ash-kicker { color: #E4F0E4 !important; -webkit-text-fill-color: #E4F0E4 !important; }
        .ash-page-head .ash-chip { background: #263B2D !important; color: #EAF4EC !important; }

        /* Keep icon glyphs in Streamlit's own icon font; do not override icon fonts. */
        [data-testid="stSidebar"] svg, [data-testid="stAppViewContainer"] svg {
            opacity: 1 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

page = st.sidebar.radio(
    "NAVIGATE",
    [
        "Overview", "District Explorer", "Cluster Profiles", "Historical Trends",
        "Model Evaluation", "Historical Yield Estimator", "Methodology & Data",
    ],
    label_visibility="visible",
)
st.sidebar.markdown("---")
st.sidebar.caption("DATA & METHODS")
st.sidebar.caption("Government of India crop records")
st.sidebar.caption("Python · Pandas · Plotly · Scikit-learn")
st.sidebar.markdown("---")
st.sidebar.caption("Exploratory research dashboard")
st.sidebar.caption("Not a substitute for local agronomic advice.")


# -----------------------------------------------------------------------------
# Page 1 — Overview
# -----------------------------------------------------------------------------

if page == "Overview":
    n_rows = len(assignments)
    n_states = assignments["State_Name"].nunique()
    n_districts = assignments[["State_Name", "District_Name"]].drop_duplicates().shape[0]
    n_clusters = int(assignments["Cluster"].nunique())
    n_crop_features = len(metadata.get("crop_columns", []))
    first_year = int(assignments["Crop_Year"].min())
    last_year = int(assignments["Crop_Year"].max())

    st.markdown(
        f'''<div class="ash-hero">
        <div class="ash-kicker">INDIA AGRICULTURE · DATA INTELLIGENCE</div>
        <div class="ash-hero-title">Understand how India's districts grow.</div>
        <p>Explore historical crop portfolios, uncover districts with similar agricultural patterns,
        and see how diversification has shifted over time. AgriShift turns government crop records
        into a practical, interactive view of India's agricultural landscape.</p>
        <div class="ash-hero-meta"><span class="ash-chip">📊 {n_rows:,} district-year observations</span>
        <span class="ash-chip">🗺️ {n_states} state / UT labels</span>
        <span class="ash-chip">🌱 {n_clusters} discovered profiles</span>
        <span class="ash-chip">📅 {first_year}–{last_year}</span></div>
        </div>''',
        unsafe_allow_html=True,
    )

    section_label("THE PROJECT AT A GLANCE")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("District–year records", fmt_int(n_rows))
    k2.metric("States / UT labels", fmt_int(n_states))
    k3.metric("District groups", fmt_int(n_districts))
    k4.metric("Crop-share features", fmt_int(n_crop_features))

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    left, right = st.columns([1.4, 1], gap="large")
    with left:
        section_label("PATTERNS ACROSS INDIA")
        st.subheader("How crop portfolios are distributed")
        st.caption("Each area shows the share of district–year observations assigned to a cluster.")
        temporal_long = temporal.copy()
        temporal_long["Crop_Year"] = pd.to_numeric(temporal_long["Crop_Year"], errors="coerce")
        temporal_long = temporal_long.melt(id_vars="Crop_Year", var_name="Cluster", value_name="Share")
        temporal_long["Cluster"] = temporal_long["Cluster"].astype(str).map(lambda x: f"Cluster {x}")
        fig = px.area(temporal_long, x="Crop_Year", y="Share", color="Cluster")
        fig.update_yaxes(tickformat=".0%", title="Share of observations")
        fig.update_xaxes(title="Crop year", dtick=2)
        fig.update_layout(hovermode="x unified")
        st.plotly_chart(chart_theme(fig, 390), use_container_width=True)

    with right:
        section_label("CLUSTER SNAPSHOT")
        st.subheader("Six broad crop profiles")
        st.caption("Descriptive patterns, not crop recommendations.")
        profile = cluster_summary.copy()
        profile["Cluster label"] = profile.apply(
            lambda r: f"C{int(r['Cluster'])} · {r['Interpretation']}", axis=1
        )
        profile = profile.sort_values("Observations", ascending=True)
        fig2 = px.bar(profile, x="Observations", y="Cluster label", orientation="h", text="Observations")
        fig2.update_traces(marker_color=P["green"], texttemplate="%{text:,}", textposition="outside", cliponaxis=False)
        fig2.update_xaxes(title="District–year records")
        fig2.update_yaxes(title="")
        st.plotly_chart(chart_theme(fig2, 390), use_container_width=True)

    section_label("EXPLORE THE PROJECT")
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        card("01 · Discover", "Use crop-area shares and K-Means clustering to reveal broad agricultural portfolio patterns.")
    with c2:
        card("02 · Compare", "Compare crop richness, evenness and concentration across district groups and crop profiles.")
    with c3:
        card("03 · Track", "Explore how cluster representation and diversification indicators changed from 1997 to 2014.")
    notice("info", "What AgriShift does", "AgriShift describes historical crop patterns. It does not forecast future harvests or recommend what farmers should grow.")


# -----------------------------------------------------------------------------
# Page 2 — District Explorer
# -----------------------------------------------------------------------------

elif page == "District Explorer":
    page_header("INTERACTIVE EXPLORATION", "Explore a district", "Filter historical observations and inspect crop-diversification indicators and cluster assignments.", "LIVE FILTERS")
    all_states = sorted(district_analysis["State_Name"].dropna().astype(str).unique().tolist())
    state_default = all_states.index("Punjab") if "Punjab" in all_states else 0
    f1, f2, f3 = st.columns([1.2, 1.3, 1], gap="medium")
    with f1:
        state_choice = st.selectbox("State / Union Territory", ["All states"] + all_states, index=0)
    state_filtered = district_analysis if state_choice == "All states" else district_analysis[district_analysis["State_Name"].astype(str) == state_choice]
    district_options = sorted(state_filtered["District_Name"].dropna().astype(str).unique().tolist())
    with f2:
        district_choice = st.selectbox("District", ["All districts"] + district_options, index=0)
    min_year = int(district_analysis["Crop_Year"].min())
    max_year = int(district_analysis["Crop_Year"].max())
    with f3:
        year_choice = st.selectbox("Crop year", ["All years"] + list(range(min_year, max_year + 1)), index=0)

    filtered = state_filtered.copy()
    if district_choice != "All districts":
        filtered = filtered[filtered["District_Name"].astype(str) == district_choice]
    if year_choice != "All years":
        filtered = filtered[filtered["Crop_Year"] == int(year_choice)]

    total_options = len(district_analysis)
    st.caption(f"Showing **{len(filtered):,}** of **{total_options:,}** district–year records for the current selection.")
    if filtered.empty:
        notice("warning", "No matching records", "Try a broader state, district or year selection.")
    else:
        if district_choice != "All districts":
            latest = filtered.sort_values("Crop_Year").iloc[-1]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Latest year", fmt_int(latest["Crop_Year"]))
            m2.metric("Assigned cluster", f"C{int(latest['Cluster'])}")
            m3.metric("Crop richness", fmt_num(latest.get("crop_richness"), 1))
            m4.metric("Leading crop share", fmt_pct(latest.get("top_1_crop_share")))
            metric_lookup = {
                "Crop richness": "crop_richness",
                "Normalized evenness": "normalized_shannon_evenness",
                "Crop concentration (HHI)": "hhi_concentration",
                "Effective number of crops": "effective_number_of_crops",
                "Top crop area share": "top_1_crop_share",
                "Top 3 crop area share": "top_3_crop_share",
            }
            available = {label: col for label, col in metric_lookup.items() if col in filtered.columns}
            if available:
                indicator = st.selectbox("Historical indicator", list(available.keys()))
                trend = filtered.sort_values("Crop_Year")
                fig = px.line(trend, x="Crop_Year", y=available[indicator], markers=True)
                fig.update_traces(line={"color": P["green"], "width": 3}, marker={"size": 8, "color": P["gold"]})
                fig.update_xaxes(title="Crop year", dtick=1)
                fig.update_yaxes(title=indicator)
                st.plotly_chart(chart_theme(fig, 340), use_container_width=True)
            st.markdown(f"**Interpreted crop pattern:** {cluster_name(latest['Cluster'], cluster_summary)}")
        else:
            cluster_dist = filtered["Cluster"].value_counts(normalize=True).sort_index().rename("Share").reset_index()
            cluster_dist.columns = ["Cluster", "Share"]
            cluster_dist["Profile"] = cluster_dist["Cluster"].map(lambda x: cluster_name(x, cluster_summary))
            fig = px.bar(cluster_dist, x="Profile", y="Share", color="Profile", text=cluster_dist["Share"].map(lambda x: f"{x:.1%}"))
            fig.update_traces(textposition="outside", cliponaxis=False, showlegend=False)
            fig.update_yaxes(tickformat=".0%", title="Share of filtered observations")
            st.plotly_chart(chart_theme(fig, 320), use_container_width=True)

        display_cols = [c for c in [
            "State_Name", "District_Name", "Crop_Year", "Cluster", "crop_richness",
            "normalized_shannon_evenness", "hhi_concentration", "effective_number_of_crops",
            "top_1_crop_share", "top_3_crop_share",
        ] if c in filtered.columns]
        with st.expander("View filtered records", expanded=(district_choice != "All districts")):
            st.dataframe(filtered[display_cols].sort_values(["State_Name", "District_Name", "Crop_Year"]), use_container_width=True, hide_index=True)
        st.download_button(
            "⬇ Download filtered district data",
            data=filtered[display_cols].to_csv(index=False).encode("utf-8"),
            file_name="agrishift_district_explorer.csv",
            mime="text/csv",
        )


# -----------------------------------------------------------------------------
# Page 3 — Cluster Profiles
# -----------------------------------------------------------------------------

elif page == "Cluster Profiles":
    page_header("PATTERN DISCOVERY", "Six crop portfolio profiles", "Choose a cluster to explore its leading crops, crop mix and diversification characteristics.", "6 PROFILES")
    cluster_ids = sorted(pd.to_numeric(cluster_summary["Cluster"], errors="coerce").dropna().astype(int).unique().tolist())
    chosen_cluster = st.selectbox(
        "Select a cluster profile",
        cluster_ids,
        format_func=lambda x: f"Cluster {x} · {cluster_name(x, cluster_summary)}",
    )
    selected = cluster_summary.loc[pd.to_numeric(cluster_summary["Cluster"], errors="coerce") == int(chosen_cluster)].iloc[0]
    a, b, c, d = st.columns(4)
    a.metric("District–year observations", fmt_int(selected["Observations"]))
    b.metric("Average crop richness", fmt_num(selected["crop_richness"], 1))
    c.metric("Effective crop count", fmt_num(selected["effective_number_of_crops"], 1))
    d.metric("Leading crop share", fmt_pct(selected["top_1_crop_share"]))

    st.markdown(f"### {selected['Interpretation']}")
    st.write(selected["Description"])
    top = top_crops[pd.to_numeric(top_crops["Cluster"], errors="coerce") == int(chosen_cluster)].sort_values("Rank").head(10).copy()
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        section_label("CROP COMPOSITION")
        st.subheader("Top crops in this profile")
        top = top.sort_values("Mean_Area_Share", ascending=True)
        fig = px.bar(top, x="Mean_Area_Share", y="Crop", orientation="h", text=top["Mean_Area_Share"].map(lambda x: f"{x:.1%}"))
        fig.update_traces(marker_color=P["green_2"], textposition="outside", cliponaxis=False)
        fig.update_xaxes(title="Mean share of reported crop area", tickformat=".0%")
        fig.update_yaxes(title="")
        st.plotly_chart(chart_theme(fig, 405), use_container_width=True)
    with right:
        section_label("PROFILE CHARACTERISTICS")
        card("Top three crops", str(selected["Top_3_Crops"]))
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        card("Crop evenness", f"Normalized Shannon evenness: {fmt_num(selected['normalized_shannon_evenness'], 3)}")
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        card("Crop concentration", f"HHI concentration: {fmt_num(selected['hhi_concentration'], 3)} · Top-three crop share: {fmt_pct(selected['top_3_crop_share'])}")
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        notice("info", "How to read this profile", "These values describe the cluster average. Individual districts assigned to this cluster can differ from the average profile.")

    with st.expander("Compare all six cluster profiles"):
        compare_cols = ["Cluster", "Interpretation", "Observations", "crop_richness", "normalized_shannon_evenness", "hhi_concentration", "effective_number_of_crops", "top_1_crop_share"]
        st.dataframe(styled_table(cluster_summary[compare_cols].copy()), use_container_width=True, hide_index=True)


# -----------------------------------------------------------------------------
# Page 4 — Historical Trends
# -----------------------------------------------------------------------------

elif page == "Historical Trends":
    page_header("CHANGE OVER TIME", "How agricultural patterns shifted", "Explore how the mix of district crop portfolios and diversification indicators changed from 1997 to 2014.", "1997–2014")
    trend_tab, diversity_tab = st.tabs(["Cluster representation", "Diversification indicators"])
    with trend_tab:
        section_label("SHARE OF DISTRICT–YEAR OBSERVATIONS")
        temporal_long = temporal.copy()
        temporal_long["Crop_Year"] = pd.to_numeric(temporal_long["Crop_Year"], errors="coerce")
        temporal_long = temporal_long.melt(id_vars="Crop_Year", var_name="Cluster", value_name="Share")
        temporal_long["Cluster"] = temporal_long["Cluster"].astype(str).map(lambda x: f"Cluster {x}")
        fig = px.area(temporal_long, x="Crop_Year", y="Share", color="Cluster")
        fig.update_yaxes(title="Share of district–year observations", tickformat=".0%")
        fig.update_xaxes(title="Crop year", dtick=1)
        st.plotly_chart(chart_theme(fig, 435), use_container_width=True)
        st.caption("The chart describes the share of observations assigned to each cluster in each year; it does not track fixed district boundaries.")
    with diversity_tab:
        yearly = DATA["temporal_metrics"]
        if yearly.empty:
            notice("warning", "Trend report unavailable", "Run Notebook 06 to generate the yearly diversification metrics report.")
        else:
            metric_lookup = {
                "Mean crop richness": "crop_richness_mean",
                "Mean normalized evenness": "normalized_shannon_evenness_mean",
                "Mean crop concentration (HHI)": "hhi_concentration_mean",
            }
            available = {label: col for label, col in metric_lookup.items() if col in yearly.columns}
            selected_label = st.selectbox("Choose a diversification indicator", list(available.keys()))
            fig = px.line(yearly, x="Crop_Year", y=available[selected_label], markers=True)
            fig.update_traces(line={"color": P["green"], "width": 3}, marker={"size": 8, "color": P["gold"]})
            fig.update_xaxes(title="Crop year", dtick=1)
            fig.update_yaxes(title=selected_label)
            st.plotly_chart(chart_theme(fig, 370), use_container_width=True)
            with st.expander("View yearly indicator data"):
                st.dataframe(styled_table(yearly), use_container_width=True, hide_index=True)
            st.caption("Yearly averages use all available district observations in each year. The set of districts can vary over time.")


# -----------------------------------------------------------------------------
# Page 5 — Model Evaluation
# -----------------------------------------------------------------------------

elif page == "Model Evaluation":
    page_header("MACHINE LEARNING", "Model evaluation", "Review the quality of crop-pattern clustering and the separate experimental crop-production regression workflow.", "MODEL INSIGHTS")
    cluster_tab, regression_tab = st.tabs(["K-Means clustering", "Production regression"])
    with cluster_tab:
        best_cluster_row = cluster_evaluation.loc[cluster_evaluation["silhouette_score"].idxmax()]
        a, b, c = st.columns(3)
        a.metric("Selected number of clusters", fmt_int(best_cluster_row["k"]))
        b.metric("Best silhouette score", fmt_num(best_cluster_row["silhouette_score"], 3))
        c.metric("District–year observations", fmt_int(len(assignments)))
        st.caption("The selected solution has moderate separation. Cluster labels represent broad patterns rather than perfectly distinct groups.")
        fig = px.line(cluster_evaluation, x="k", y="silhouette_score", markers=True, text="silhouette_score")
        fig.update_traces(line={"color": P["green"], "width": 3}, marker={"size": 9, "color": P["gold"]}, texttemplate="%{text:.3f}", textposition="top center")
        fig.update_xaxes(title="Number of clusters (k)", dtick=1)
        fig.update_yaxes(title="Silhouette score")
        st.plotly_chart(chart_theme(fig, 350), use_container_width=True)
        st.dataframe(styled_table(cluster_evaluation), use_container_width=True, hide_index=True)

    with regression_tab:
        regression_metrics = DATA["regression_metrics"]
        if regression_metrics.empty:
            notice("info", "Regression report not found", "Complete Notebook 09 to generate the supervised regression evaluation reports.")
        else:
            tests = regression_metrics[regression_metrics["Dataset"].astype(str).str.lower() == "test"].copy()
            st.markdown("### Crop-production regression · experimental")
            st.caption("These models estimate historical crop-record production. They are not future-year or climate-aware forecasts.")
            if not tests.empty:
                display_metrics = tests[["Model", "MAE", "RMSE", "R2"]].copy()
                display_metrics = display_metrics.rename(columns={"R2": "R²"})
                st.dataframe(styled_table(display_metrics), use_container_width=True, hide_index=True)
                rf = tests[tests["Model"].astype(str).str.contains("Random Forest", case=False, na=False)]
                if not rf.empty:
                    row = rf.iloc[0]
                    a, b, c = st.columns(3)
                    a.metric("Random Forest test R²", fmt_num(row["R2"], 3))
                    b.metric("Test MAE", fmt_int(row["MAE"]))
                    c.metric("Test RMSE", fmt_int(row["RMSE"]))
            sensitivity = DATA["regression_sensitivity"]
            if not sensitivity.empty:
                st.markdown("#### Sensitivity check")
                st.dataframe(styled_table(sensitivity), use_container_width=True, hide_index=True)
                st.caption("The Coconut-only records have much larger absolute production values and materially affect overall error metrics.")
            crop_metrics = DATA["regression_crop_metrics"]
            if not crop_metrics.empty:
                st.markdown("#### Crop-wise prediction error")
                st.caption("WAPE compares total absolute error with total actual production. Record counts help interpret smaller crop groups.")
                sort_col = "WAPE_%" if "WAPE_%" in crop_metrics.columns else ("WAPE" if "WAPE" in crop_metrics.columns else None)
                crop_view = crop_metrics.sort_values(sort_col, ascending=False).head(15) if sort_col else crop_metrics.head(15)
                visible = [c for c in ["Crop", "Records", "MAE", "RMSE", "Median_APE_%", "WAPE_%", "WAPE"] if c in crop_view.columns]
                st.dataframe(styled_table(crop_view[visible]), use_container_width=True, hide_index=True)
            notice("warning", "Interpret the score carefully", "R² is not a classification accuracy percentage. The current Random Forest is the best candidate in this experiment, but crop-wise errors and high-magnitude records mean it is not a validated farmer-facing forecasting service.")


# -----------------------------------------------------------------------------
# Page 6 — Historical Yield Estimator
# -----------------------------------------------------------------------------

elif page == "Historical Yield Estimator":
    page_header("FARM PLANNING REFERENCE", "Historical crop-yield benchmark", "Explore what past crop records suggest for a selected location, crop, season and planning year.", "HISTORICAL REFERENCE")
    notice("info", "What this tool provides", "A historical yield benchmark calculated as reported production divided by reported cultivated area. It is a planning reference, not a prediction of a future harvest.")

    if crop_records.empty:
        notice("error", "Historical crop records unavailable", "The file data/processed/crop_portfolio_records.csv is missing or does not contain the required fields. Complete Notebook 03 first.")
        st.stop()

    positive_records = crop_records[crop_records["Area"].gt(0) & crop_records["Production"].gt(0)].copy()
    positive_records["Reported_Yield_per_ha"] = positive_records["Production"] / positive_records["Area"]
    positive_records = positive_records[np.isfinite(positive_records["Reported_Yield_per_ha"]) & positive_records["Reported_Yield_per_ha"].gt(0)].copy()
    if positive_records.empty:
        notice("warning", "No positive historical yield records", "The source file does not contain positive production observations suitable for a yield benchmark.")
        st.stop()

    minimum_records = 5
    zero_total = int(crop_records["Production"].eq(0).sum())
    crop_counts = positive_records.groupby("Crop").size()
    available_crops = sorted(crop_counts[crop_counts >= minimum_records].index.astype(str).tolist())
    if not available_crops:
        notice("warning", "Not enough historical records", "No crop currently meets the five-record minimum for a benchmark.")
        st.stop()

    default_state = "Punjab" if "Punjab" in set(crop_records["State_Name"].astype(str)) else sorted(crop_records["State_Name"].astype(str).unique())[0]
    states = sorted(crop_records["State_Name"].astype(str).unique().tolist())
    default_state_index = states.index(default_state)
    default_crop = "Wheat" if "Wheat" in available_crops else available_crops[0]
    default_crop_index = available_crops.index(default_crop)

    st.markdown("### 1 · Describe your planning context")
    with st.form("historical_yield_form", clear_on_submit=False):
        c1, c2, c3 = st.columns(3, gap="medium")
        with c1:
            state = st.selectbox("State / Union Territory", states, index=default_state_index)
        state_rows = crop_records[crop_records["State_Name"].astype(str) == state]
        district_options = sorted(state_rows["District_Name"].astype(str).unique().tolist())
        default_district = "Amritsar" if state == "Punjab" and "Amritsar" in district_options else district_options[0]
        with c2:
            district = st.selectbox("District", district_options, index=district_options.index(default_district))
        with c3:
            crop = st.selectbox("Crop", available_crops, index=default_crop_index)

        c4, c5, c6 = st.columns(3, gap="medium")
        with c4:
            season_options_all = sorted(positive_records.loc[positive_records["Crop"].astype(str) == crop, "Season"].astype(str).unique().tolist())
            default_season = "Rabi" if "Rabi" in season_options_all else season_options_all[0]
            season = st.selectbox("Season", season_options_all, index=season_options_all.index(default_season))
        with c5:
            latest_year = int(positive_records["Crop_Year"].max())
            planning_year = int(st.number_input("Year you are planning for", min_value=1997, max_value=2100, value=2030, step=1, help=f"The dataset ends in {latest_year}. Later years use historical records only."))
        with c6:
            area = float(st.number_input("Planned cultivated area (hectares)", min_value=0.01, max_value=1_000_000.0, value=5.0, step=0.5))

        submitted = st.form_submit_button("Calculate historical yield reference", type="primary", use_container_width=True)

    if submitted:
        history = positive_records[positive_records["Crop_Year"] <= planning_year].copy()
        crop_history = history[history["Crop"].astype(str) == crop].copy()
        season_history = crop_history[crop_history["Season"].astype(str) == season].copy()
        local = season_history[(season_history["State_Name"].astype(str) == state) & (season_history["District_Name"].astype(str) == district)]
        state_season = season_history[season_history["State_Name"].astype(str) == state]
        local_all = crop_history[(crop_history["State_Name"].astype(str) == state) & (crop_history["District_Name"].astype(str) == district)]
        state_all = crop_history[crop_history["State_Name"].astype(str) == state]
        candidates = [
            (local, f"{district}, {state} · {season}"),
            (state_season, f"{state} · {season}"),
            (season_history, f"India-wide · {season}"),
            (local_all, f"{district}, {state} · all seasons"),
            (state_all, f"{state} · all seasons"),
            (crop_history, "India-wide · all seasons"),
        ]
        benchmark = None
        scope = None
        for candidate, candidate_scope in candidates:
            if len(candidate) >= minimum_records:
                benchmark, scope = candidate, candidate_scope
                break

        if benchmark is None:
            notice("warning", "Insufficient historical evidence", f"There are fewer than {minimum_records} positive records for {crop} at every available geographic and seasonal level. No benchmark is shown.")
        else:
            yields = benchmark["Reported_Yield_per_ha"].dropna()
            median_yield = float(yields.median())
            q1_yield = float(yields.quantile(.25))
            q3_yield = float(yields.quantile(.75))
            estimated = median_yield * area
            low = q1_yield * area
            high = q3_yield * area
            used_from, used_to = int(benchmark["Crop_Year"].min()), int(benchmark["Crop_Year"].max())
            selected_zero = int(crop_records[(crop_records["Crop"].astype(str) == crop) & (crop_records["Season"].astype(str) == season) & (crop_records["Production"] == 0)].shape[0])

            st.markdown("### 2 · Your historical reference")
            result_cols = st.columns(3, gap="medium")
            with result_cols[0]:
                st.markdown(f'''<div class="ash-result"><div class="ash-result-label">Median historical yield</div><div class="ash-result-value">{median_yield:,.2f}</div><div class="ash-result-note">tonnes per hectare</div></div>''', unsafe_allow_html=True)
            with result_cols[1]:
                st.markdown(f'''<div class="ash-result"><div class="ash-result-label">Estimated production reference</div><div class="ash-result-value">{estimated:,.2f}</div><div class="ash-result-note">tonnes for {area:,.2f} hectares</div></div>''', unsafe_allow_html=True)
            with result_cols[2]:
                st.markdown(f'''<div class="ash-result"><div class="ash-result-label">Historical reference range</div><div class="ash-result-value">{low:,.2f}–{high:,.2f}</div><div class="ash-result-note">tonnes · 25th to 75th percentile</div></div>''', unsafe_allow_html=True)

            if planning_year > latest_year:
                notice("warning", "Future-year limitation", f"You selected {planning_year}, but the available crop dataset ends in {latest_year}. This result uses historical records from {used_from}–{used_to}; it is not a forecast for {planning_year}. Future weather, soil, irrigation, seed variety and crop management are not modelled.")
            else:
                notice("info", "Historical planning context", f"Records available up to {planning_year} were considered. The selected benchmark uses {used_from}–{used_to} within the scope: {scope}.")

            st.markdown(f"**Selected context:** {crop} · {season} · {district}, {state} · planning year {planning_year} · {area:,.2f} hectares.")
            st.caption(f"Benchmark scope: {scope} · {len(yields):,} positive records · historical years {used_from}–{used_to}. Zero-production records excluded from the yield calculation: {selected_zero:,} for this crop/season; {zero_total:,} across all loaded records.")

            yearly = benchmark.groupby("Crop_Year", as_index=False)["Reported_Yield_per_ha"].median().sort_values("Crop_Year")
            yearly = yearly.rename(columns={"Reported_Yield_per_ha": "Median yield (tonnes/ha)"})
            fig = px.line(yearly, x="Crop_Year", y="Median yield (tonnes/ha)", markers=True)
            fig.update_traces(line={"color": P["green"], "width": 3}, marker={"size": 8, "color": P["gold"]})
            fig.update_xaxes(title="Historical crop year", dtick=1)
            fig.update_yaxes(title="Median yield (tonnes/ha)")
            st.plotly_chart(chart_theme(fig, 340), use_container_width=True)

            export = pd.DataFrame([{
                "State": state, "District": district, "Crop": crop, "Season": season,
                "Planning_Year": planning_year, "Planned_Area_ha": area,
                "Benchmark_Scope": scope, "Positive_Historical_Records": len(yields),
                "Reference_Year_Start": used_from, "Reference_Year_End": used_to,
                "Median_Yield_tonnes_per_ha": median_yield,
                "Estimated_Production_tonnes": estimated,
                "Q1_Production_tonnes": low, "Q3_Production_tonnes": high,
            }])
            st.download_button(
                "⬇ Download this historical reference",
                data=export.to_csv(index=False).encode("utf-8"),
                file_name="agrishift_historical_yield_reference.csv",
                mime="text/csv",
            )

    notice("warning", "Please interpret this result carefully", f"The available crop dataset ends in {int(positive_records['Crop_Year'].max())}. Future planning years use past records only. AgriShift does not currently include climate, irrigation, soil or seed-variety inputs, and this historical reference should not be used alone for financial or farming decisions.")


# -----------------------------------------------------------------------------
# Page 7 — Methodology & Data
# -----------------------------------------------------------------------------

elif page == "Methodology & Data":
    page_header("PROJECT TRANSPARENCY", "Methodology & data", "See where the information comes from, how the analysis was built and what the results can and cannot tell us.", "REPRODUCIBLE WORKFLOW")
    left, right = st.columns(2, gap="large")
    with left:
        section_label("DATA SOURCE")
        st.markdown("### Government of India · Open Government Data")
        st.write("District-wise, season-wise crop production statistics covering historical records from 1997 onward.")
        st.markdown("[Open the dataset catalogue ↗](https://www.data.gov.in/catalog/district-wise-season-wise-crop-production-statistics-0)")
        st.markdown("### Analysis coverage")
        st.write(f"The main clustering and temporal analysis covers **{int(assignments['Crop_Year'].min())}–{int(assignments['Crop_Year'].max())}**, with **{len(assignments):,} district–year observations** across **{assignments['State_Name'].nunique()} state / UT labels**.")
    with right:
        section_label("ANALYTICAL WORKFLOW")
        workflow = [
            ("01", "Inspect & clean", "Validate source structure, missing values, duplicates and numeric ranges."),
            ("02", "Engineer features", "Create crop-area shares, diversification and concentration indicators."),
            ("03", "Discover patterns", "Apply a square-root Hellinger transformation and K-Means clustering."),
            ("04", "Interpret & track", "Profile crop portfolios and compare historical cluster representation."),
            ("05", "Evaluate models", "Compare experimental regression candidates using held-out metrics and crop-wise checks."),
        ]
        for number, title, description in workflow:
            st.markdown(f'''<div class="ash-card" style="display:flex;gap:13px;margin-bottom:9px;padding:13px 15px;">
            <div style="font-size:1.05rem;font-weight:850;color:#2F6B49;min-width:28px;">{number}</div>
            <div><div class="ash-card-title">{html.escape(title)}</div><p class="ash-card-copy">{html.escape(description)}</p></div></div>''', unsafe_allow_html=True)

    section_label("IMPORTANT INTERPRETATION NOTES")
    notes = [
        ("Descriptive analysis", "Cluster membership describes similarity in reported crop portfolios; it does not establish why a district follows a particular pattern."),
        ("Reported crop area", "Crop area summed across seasons is gross reported crop area, not necessarily unique physical land area."),
        ("Uneven 2015 coverage", "2015 has severely incomplete national coverage and is excluded from the main clustering and temporal comparisons."),
        ("Not a crop recommendation", "Cluster profiles are descriptive summaries, not recommendations for what farmers should grow."),
        ("Experimental regression", "The crop-production regression uses historical crop records. It is not a future-year or climate-aware forecast."),
        ("Yield benchmark", "The estimator derives a historical reference from positive reported production divided by reported area; geographic scope may widen when local history is sparse."),
    ]
    for title, message in notes:
        with st.expander(title):
            st.write(message)

    snapshot = pd.DataFrame({
        "Project item": ["Original crop records", "Main analysis period", "District–year observations", "State / UT labels", "District groups", "K-Means clusters", "Crop-share features"],
        "Value": ["246,091", "1997–2014", fmt_int(len(assignments)), fmt_int(assignments["State_Name"].nunique()), fmt_int(assignments[["State_Name", "District_Name"]].drop_duplicates().shape[0]), fmt_int(assignments["Cluster"].nunique()), fmt_int(len(metadata.get("crop_columns", [])))],
    })
    st.dataframe(styled_table(snapshot), use_container_width=True, hide_index=True)


# -----------------------------------------------------------------------------
# Footer
# -----------------------------------------------------------------------------

st.markdown(
    '<div class="ash-footer"><strong>AgriShift</strong> · Agricultural Diversification & Crop Pattern Intelligence in India<br>'
    '<span style="font-weight:500;opacity:.92;">Historical analysis · 1997–2014 · Built with Python, Pandas, Plotly and Scikit-learn</span></div>',
    unsafe_allow_html=True,
)
