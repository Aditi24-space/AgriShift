from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# -----------------------------------------------------------------------------
# AgriShift — interactive dashboard
# -----------------------------------------------------------------------------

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

# Consistent palette and layout. All charts use the same visual language.
COLORS = {
    "ink": "#20352B",
    "muted": "#69786E",
    "green": "#326B4B",
    "green_dark": "#244E38",
    "green_light": "#E8F0E8",
    "cream": "#F6F7F1",
    "card": "#FFFFFF",
    "line": "#E3E9E1",
    "gold": "#C79A45",
    "red": "#B65F4B",
}

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
      html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
      [data-testid="stAppViewContainer"] { background: #F6F7F1; color: #1F3328; color-scheme: light; }
      [data-testid="stHeader"] { background: rgba(246,247,241,0.96); }
      [data-testid="stSidebar"] { background: #EEF2EA; border-right: 1px solid #D7E0D5; color: #1F3328; }
      [data-testid="stSidebar"] > div:first-child { padding-top: 1.2rem; }
      .block-container { max-width: 1460px; padding-top: 1.55rem; padding-bottom: 3rem; }

      /* High-contrast defaults for Streamlit text and markdown. */
      [data-testid="stAppViewContainer"],
      [data-testid="stAppViewContainer"] .stMarkdown,
      [data-testid="stAppViewContainer"] .stMarkdown p,
      [data-testid="stAppViewContainer"] .stMarkdown li,
      [data-testid="stAppViewContainer"] .stCaption,
      [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] p,
      [data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"] p,
      [data-testid="stAppViewContainer"] label,
      [data-testid="stAppViewContainer"] small { color: #263D2F !important; }

      /* Higher-specificity overrides: prevent global markdown rules from
         washing out custom hero copy, captions, cards and section labels. */
      [data-testid="stAppViewContainer"] .stMarkdown p.hero-copy {
        color: #F7FAF6 !important;
        -webkit-text-fill-color: #F7FAF6 !important;
        opacity: 1 !important;
        font-size: 1rem !important;
        line-height: 1.65 !important;
      }
      [data-testid="stAppViewContainer"] .stMarkdown .hero-kicker {
        color: #E7F2E8 !important;
        -webkit-text-fill-color: #E7F2E8 !important;
        opacity: 1 !important;
      }
      [data-testid="stAppViewContainer"] .stMarkdown .hero-title {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        opacity: 1 !important;
      }
      [data-testid="stAppViewContainer"] .stMarkdown .section-eyebrow {
        color: #244B34 !important;
        -webkit-text-fill-color: #244B34 !important;
        opacity: 1 !important;
      }
      [data-testid="stAppViewContainer"] .stMarkdown .soft-card h3 {
        color: #183A27 !important;
        -webkit-text-fill-color: #183A27 !important;
      }
      [data-testid="stAppViewContainer"] .stMarkdown .soft-card p {
        color: #293F32 !important;
        -webkit-text-fill-color: #293F32 !important;
        opacity: 1 !important;
      }
      [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] p {
        color: #405446 !important;
        -webkit-text-fill-color: #405446 !important;
        opacity: 1 !important;
      }
      [data-testid="stAppViewContainer"] .stMarkdown .footer {
        color: #F2F6F1 !important;
        -webkit-text-fill-color: #F2F6F1 !important;
        opacity: 1 !important;
      }
      [data-testid="stSidebar"],
      [data-testid="stSidebar"] p,
      [data-testid="stSidebar"] label,
      [data-testid="stSidebar"] span,
      [data-testid="stSidebar"] small,
      [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { color: #2C4033 !important; }

      h1, h2, h3, h4 { color: #1D3327 !important; font-family: 'Manrope', sans-serif; letter-spacing: -0.035em; }
      h1 { font-size: 2.25rem !important; font-weight: 800 !important; }
      h2 { font-size: 1.38rem !important; font-weight: 750 !important; }
      h3 { font-size: 1.05rem !important; font-weight: 700 !important; }
      a, [data-testid="stMarkdownContainer"] a { color: #185C37 !important; font-weight: 650; }
      code, pre { color: #253B2D !important; }

      /* Form controls: readable text, placeholders, select menus and options. */
      [data-baseweb="input"] input,
      [data-baseweb="textarea"] textarea,
      [data-baseweb="select"] div,
      [data-baseweb="select"] input,
      [data-testid="stNumberInput"] input,
      [data-testid="stTextInput"] input,
      [data-testid="stTextArea"] textarea,
      [data-testid="stDateInput"] input {
        color: #1F3328 !important;
        -webkit-text-fill-color: #1F3328 !important;
        background-color: #FFFFFF !important;
      }
      input::placeholder, textarea::placeholder { color: #66776B !important; opacity: 1 !important; }
      [role="listbox"], [role="option"], [data-baseweb="popover"], [data-baseweb="menu"] {
        color: #1F3328 !important; background-color: #FFFFFF !important;
      }
      [role="option"] * { color: #1F3328 !important; }
      [data-testid="stRadio"] label, [data-testid="stCheckbox"] label { color: #263D2F !important; }

      [data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #DCE5DA; border-radius: 16px; padding: 16px 18px; box-shadow: 0 3px 12px rgba(35,62,43,.035); }
      [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * { color: #405448 !important; font-size: .82rem; }
      [data-testid="stMetricValue"], [data-testid="stMetricValue"] * { color: #1F5637 !important; font-family: 'Manrope', sans-serif; font-weight: 800; }
      [data-testid="stMetricDelta"] { color: #385744 !important; }
      div[data-testid="stPlotlyChart"] { background: #FFFFFF; border: 1px solid #DCE5DA; border-radius: 16px; padding: 8px; }
      /* Streamlit's data grid uses Glide Data Grid variables; set them explicitly
         so tables remain readable even when the browser/Streamlit theme is dark. */
      div[data-testid="stDataFrame"],
      div[data-testid="stDataEditor"] {
        background: #FFFFFF !important;
        border: 1px solid #DCE5DA;
        border-radius: 14px;
        overflow: hidden;
        --gdg-bg-cell: #FFFFFF;
        --gdg-bg-cell-medium: #F4F7F2;
        --gdg-bg-header: #E8F0E8;
        --gdg-bg-header-hovered: #DCE9DC;
        --gdg-bg-header-has-focus: #DCE9DC;
        --gdg-border-color: #D7E1D6;
        --gdg-horizontal-border-color: #D7E1D6;
        --gdg-text-dark: #20352B;
        --gdg-text-medium: #405446;
        --gdg-text-light: #596D60;
        --gdg-text-header: #20352B;
        --gdg-text-group-header: #20352B;
        --gdg-link-color: #185C37;
      }
      [data-testid="stAlert"] { border-radius: 13px; background-color: #EEF5ED !important; border: 1px solid #D2E1D0 !important; }
      [data-testid="stAlert"] p,
      [data-testid="stAlert"] span,
      [data-testid="stAlert"] li,
      [data-testid="stAlert"] [data-testid="stMarkdownContainer"] * {
        color: #20352B !important;
        -webkit-text-fill-color: #20352B !important;
        opacity: 1 !important;
      }
      /* Explicit page copy colours for the two information-dense pages. */
      .evaluation-copy, .yield-copy { color: #20352B !important; -webkit-text-fill-color: #20352B !important; }
      .evaluation-muted, .yield-muted { color: #405446 !important; -webkit-text-fill-color: #405446 !important; }

      .hero { background: linear-gradient(120deg, #193F2B 0%, #245C3A 58%, #52764B 100%); border-radius: 22px; padding: 30px 34px; color: #FFFFFF; margin: 4px 0 22px 0; box-shadow: 0 12px 30px rgba(36,78,56,.14); }
      .hero-kicker { text-transform: uppercase; letter-spacing: .16em; font-size: .72rem; font-weight: 700; color: #F0F6EF !important; margin-bottom: 9px; }
      .hero-title { font-family: 'Manrope', sans-serif; font-size: 2.2rem; line-height: 1.15; font-weight: 800; color: #FFFFFF !important; margin: 0 0 10px 0; }
      .hero-copy { color: #F4F8F2 !important; font-size: .98rem; max-width: 820px; line-height: 1.6; margin: 0; }
      .section-eyebrow { color: #405E48 !important; text-transform: uppercase; letter-spacing: .13em; font-weight: 800; font-size: .70rem; margin: 6px 0 5px 0; }
      .soft-card { background: #FFFFFF; border: 1px solid #DCE5DA; border-radius: 16px; padding: 18px 20px; height: 100%; }
      .soft-card h3 { color: #1D3327 !important; margin: 0 0 7px 0; }
      .soft-card p { color: #344A3B !important; margin: 0; line-height: 1.55; font-size: .91rem; }
      .pill { display: inline-block; background: #E3EEE3; color: #205533 !important; padding: 5px 10px; border-radius: 99px; font-size: .74rem; font-weight: 800; margin: 0 5px 6px 0; }
      .sidebar-brand { font-family: 'Manrope', sans-serif; font-size: 1.42rem; color: #1F5637 !important; font-weight: 800; margin-bottom: 2px; }
      .sidebar-caption { color: #435B4A !important; font-size: .78rem; line-height: 1.45; margin-bottom: 15px; }
      .footer { color: #F2F6F1 !important; background: #20382A; font-size: .80rem; line-height: 1.5; border: 1px solid #31553D; border-radius: 12px; padding: 14px 18px; margin-top: 34px; }
      .stButton > button, .stDownloadButton > button { border-radius: 10px; border: 1px solid #245C3A; background: #FFFFFF; color: #1D4D31 !important; font-weight: 750; }
      .stButton > button p, .stDownloadButton > button p { color: #1D4D31 !important; }
      .stButton > button:hover, .stDownloadButton > button:hover { background: #E3EEE3; border-color: #1D4D31; color: #173E28 !important; }
      [data-testid="stTabs"] button, [data-testid="stTab"] { color: #314A39 !important; }
      [data-testid="stTabs"] button[aria-selected="true"] { color: #174C2D !important; }
      @media (max-width: 750px) { .hero { padding: 23px; } .hero-title { font-size: 1.75rem; } }
    </style>
    """,
    unsafe_allow_html=True,
)

# Contrast lock: this block is intentionally loaded after the base stylesheet.
# It forces readable light surfaces for Streamlit widgets, alert containers,
# metrics and data grids even when the browser previously used a dark theme.
st.markdown(
    """
    <style>
      html, body, [data-testid="stAppViewContainer"] { color-scheme: light !important; }
      [data-testid="stAppViewContainer"] { background: #F6F7F1 !important; }
      [data-testid="stAppViewContainer"] .section-eyebrow {
        color: #244B34 !important; -webkit-text-fill-color: #244B34 !important;
        opacity: 1 !important; font-weight: 800 !important; letter-spacing: .13em !important;
      }
      [data-testid="stAppViewContainer"] .yield-copy,
      [data-testid="stAppViewContainer"] .evaluation-copy {
        color: #24392D !important; -webkit-text-fill-color: #24392D !important;
        opacity: 1 !important; font-size: 1rem !important; line-height: 1.65 !important;
      }
      [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] p {
        color: #526457 !important; -webkit-text-fill-color: #526457 !important;
        opacity: 1 !important;
      }
      [data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"],
      [data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"] *,
      [data-testid="stAppViewContainer"] label,
      [data-testid="stAppViewContainer"] label * {
        color: #24392D !important; -webkit-text-fill-color: #24392D !important;
        opacity: 1 !important;
      }
      [data-testid="stSelectbox"] [data-baseweb="select"] > div,
      [data-testid="stMultiSelect"] [data-baseweb="select"] > div {
        background: #FFFFFF !important; border: 1px solid #B8C8BA !important;
        color: #20352B !important; box-shadow: none !important;
      }
      [data-testid="stSelectbox"] [data-baseweb="select"] *,
      [data-testid="stMultiSelect"] [data-baseweb="select"] * {
        color: #20352B !important; -webkit-text-fill-color: #20352B !important;
      }
      [data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"],
      [role="option"] {
        background: #FFFFFF !important; color: #20352B !important;
      }
      [role="option"] * { color: #20352B !important; -webkit-text-fill-color: #20352B !important; }
      [data-testid="stNumberInput"] input,
      [data-testid="stTextInput"] input,
      [data-testid="stTextArea"] textarea,
      [data-testid="stDateInput"] input {
        background: #FFFFFF !important; color: #20352B !important;
        -webkit-text-fill-color: #20352B !important; border-color: #B8C8BA !important;
      }
      [data-testid="stNumberInput"] button {
        background: #EDF3EC !important; color: #20352B !important;
        border-color: #B8C8BA !important;
      }
      [data-testid="stNumberInput"] button * { color: #20352B !important; fill: #20352B !important; }
      .stButton > button[kind="primary"] {
        background: #245C3A !important; border: 1px solid #245C3A !important;
        color: #FFFFFF !important; min-height: 2.8rem !important;
      }
      .stButton > button[kind="primary"] *,
      .stButton > button[kind="primary"] p {
        color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important;
      }
      .stButton > button:not([kind="primary"]), .stDownloadButton > button {
        background: #FFFFFF !important; border: 1px solid #245C3A !important;
        color: #1D4D31 !important;
      }
      .stButton > button:not([kind="primary"]) *, .stDownloadButton > button * {
        color: #1D4D31 !important; -webkit-text-fill-color: #1D4D31 !important;
      }
      [data-testid="stMetric"] { background: #FFFFFF !important; border-color: #D4DFD3 !important; }
      [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] *,
      [data-testid="stMetricValue"], [data-testid="stMetricValue"] * {
        opacity: 1 !important;
      }
      div[data-testid="stDataFrame"], div[data-testid="stDataEditor"] {
        background: #FFFFFF !important;
        --gdg-bg-cell: #FFFFFF; --gdg-bg-cell-medium: #F4F7F2;
        --gdg-bg-header: #E7F0E6; --gdg-bg-header-hovered: #DCE9DC;
        --gdg-bg-header-has-focus: #DCE9DC; --gdg-text-dark: #20352B;
        --gdg-text-medium: #405446; --gdg-text-light: #596D60;
        --gdg-text-header: #20352B; --gdg-text-group-header: #20352B;
        --gdg-border-color: #D7E1D6; --gdg-horizontal-border-color: #D7E1D6;
      }
      .ash-notice {
        display: flex; align-items: flex-start; gap: 12px;
        width: 100%; box-sizing: border-box; padding: 15px 17px;
        margin: 10px 0 16px; border-radius: 12px; border: 1px solid;
        opacity: 1 !important; line-height: 1.6 !important;
      }
      .ash-notice, .ash-notice * {
        opacity: 1 !important; text-shadow: none !important;
        -webkit-text-fill-color: currentColor !important;
      }
      .ash-notice--info { background: #EAF2EA !important; border-color: #BFD2BF !important; color: #203D2A !important; }
      .ash-notice--warning { background: #FFF4DA !important; border-color: #E6CF91 !important; color: #493711 !important; }
      .ash-notice--error { background: #FCECE9 !important; border-color: #E4BDB5 !important; color: #612D25 !important; }
      .ash-notice__icon { flex: 0 0 26px; width: 26px; height: 26px; border-radius: 50%;
        display: inline-flex; align-items: center; justify-content: center;
        font-weight: 800; font-size: .9rem; background: rgba(0,0,0,.07); }
      .ash-notice__title { font-size: .91rem; font-weight: 800; margin: 0 0 3px; }
      .ash-notice__text { font-size: .91rem; font-weight: 500; margin: 0; overflow-wrap: anywhere; }
      .ash-notice--info .ash-notice__title, .ash-notice--info .ash-notice__text,
      .ash-notice--info .ash-notice__icon { color: #203D2A !important; }
      .ash-notice--warning .ash-notice__title, .ash-notice--warning .ash-notice__text,
      .ash-notice--warning .ash-notice__icon { color: #493711 !important; }
      .ash-notice--error .ash-notice__title, .ash-notice--error .ash-notice__text,
      .ash-notice--error .ash-notice__icon { color: #612D25 !important; }
      @media (max-width: 750px) { .ash-notice { padding: 13px 14px; } }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Data loading and validation
# -----------------------------------------------------------------------------

@st.cache_data(show_spinner="Loading AgriShift datasets...")
def load_dashboard_data() -> dict[str, object]:
    required_paths = {
        "assignments": DATA_DIR / "district_year_cluster_assignments.csv",
        "diversification": DATA_DIR / "district_year_diversification_features.csv",
        "cluster_summary": REPORT_DIR / "cluster_interpretation.csv",
        "top_crops": REPORT_DIR / "cluster_top_crops.csv",
        "temporal": REPORT_DIR / "temporal_cluster_share_by_year.csv",
        "cluster_evaluation": REPORT_DIR / "cluster_model_evaluation.csv",
        "eda_summary": REPORT_DIR / "eda_summary.csv",
        "cluster_metadata": MODEL_DIR / "model_metadata.json",
    }
    missing = [str(path.relative_to(BASE_DIR)) for path in required_paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Required project files are missing:\n- " + "\n- ".join(missing))

    data: dict[str, object] = {
        key: pd.read_csv(path)
        for key, path in required_paths.items()
        if key != "cluster_metadata"
    }
    with open(required_paths["cluster_metadata"], "r", encoding="utf-8") as handle:
        data["cluster_metadata"] = json.load(handle)

    optional_reports = {
        "temporal_metrics": REPORT_DIR / "temporal_all_district_yearly_metrics.csv",
        "regression_metrics": REPORT_DIR / "supervised_regression_metrics.csv",
        "regression_crop_metrics": REPORT_DIR / "supervised_regression_crop_metrics.csv",
        "regression_sensitivity": REPORT_DIR / "supervised_regression_sensitivity_metrics.csv",
        "regression_importance": REPORT_DIR / "supervised_regression_feature_importance.csv",
    }
    for key, path in optional_reports.items():
        data[key] = pd.read_csv(path) if path.exists() else pd.DataFrame()

    # Source records power the historical yield benchmark. This is deliberately
    # separate from the experimental regression model and does not claim to
    # forecast future weather-driven outcomes.
    crop_records_path = DATA_DIR / "crop_portfolio_records.csv"
    data["crop_records"] = (
        pd.read_csv(crop_records_path)
        if crop_records_path.exists()
        else pd.DataFrame()
    )

    assignments = data["assignments"].copy()
    features = data["diversification"].copy()
    keys = ["State_Name", "District_Name", "Crop_Year"]
    required_assignment_columns = keys + ["Cluster"]
    required_feature_columns = keys
    if not set(required_assignment_columns).issubset(assignments.columns):
        raise ValueError(f"District assignment file must contain: {required_assignment_columns}")
    if not set(required_feature_columns).issubset(features.columns):
        raise ValueError(f"Diversification file must contain: {required_feature_columns}")

    assignments["Crop_Year"] = pd.to_numeric(assignments["Crop_Year"], errors="coerce")
    assignments["Cluster"] = pd.to_numeric(assignments["Cluster"], errors="coerce")
    features["Crop_Year"] = pd.to_numeric(features["Crop_Year"], errors="coerce")
    data["assignments"] = assignments.dropna(subset=["Crop_Year", "Cluster"]).copy()
    data["diversification"] = features.dropna(subset=["Crop_Year"]).copy()

    data["district_analysis"] = data["assignments"].merge(
        data["diversification"], on=keys, how="left", validate="one_to_one"
    )
    return data


try:
    DATA = load_dashboard_data()
except Exception as exc:
    notice_box("error", "AgriShift could not load its project data.")
    st.exception(exc)
    notice_box("info", "Check that the processed datasets and reports are present in the repository, then restart the app.")
    st.stop()

assignments: pd.DataFrame = DATA["assignments"]
district_analysis: pd.DataFrame = DATA["district_analysis"]
cluster_summary: pd.DataFrame = DATA["cluster_summary"]
top_crops: pd.DataFrame = DATA["top_crops"]
temporal: pd.DataFrame = DATA["temporal"]
cluster_evaluation: pd.DataFrame = DATA["cluster_evaluation"]
eda_summary: pd.DataFrame = DATA["eda_summary"]
metadata: dict = DATA["cluster_metadata"]
crop_records: pd.DataFrame = DATA["crop_records"].copy()

# Prepare valid historical observations for the farmer-facing benchmark page.
# Production / Area gives a reported yield rate for each source record.
if not crop_records.empty:
    required_crop_columns = [
        "State_Name", "District_Name", "Crop_Year", "Season", "Crop", "Area", "Production"
    ]
    if set(required_crop_columns).issubset(crop_records.columns):
        for column in ["Crop_Year", "Area", "Production"]:
            crop_records[column] = pd.to_numeric(crop_records[column], errors="coerce")
        crop_records = crop_records[
            crop_records["Crop_Year"].between(1997, 2014)
            & crop_records["Area"].gt(0)
            & crop_records["Production"].ge(0)
            & crop_records[["State_Name", "District_Name", "Season", "Crop"]].notna().all(axis=1)
        ].copy()
        crop_records = crop_records[
            crop_records["Area"].map(lambda value: pd.notna(value) and value not in [float("inf"), float("-inf")])
            & crop_records["Production"].map(lambda value: pd.notna(value) and value not in [float("inf"), float("-inf")])
        ].copy()
        crop_records["Reported_Yield_per_ha"] = crop_records["Production"] / crop_records["Area"]
        crop_records = crop_records[
            crop_records["Reported_Yield_per_ha"].notna()
            & crop_records["Reported_Yield_per_ha"].ge(0)
            & crop_records["Reported_Yield_per_ha"].lt(float("inf"))
        ].copy()
    else:
        crop_records = pd.DataFrame()


def fmt_int(value: object) -> str:
    try:
        return f"{int(float(value)):,}"
    except (TypeError, ValueError):
        return "—"


def fmt_pct(value: object, digits: int = 1) -> str:
    try:
        return f"{float(value) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return "—"


def cluster_name(cluster_id: object) -> str:
    try:
        row = cluster_summary.loc[cluster_summary["Cluster"] == int(cluster_id)]
        if not row.empty:
            return str(row.iloc[0]["Interpretation"])
    except (ValueError, TypeError, KeyError):
        pass
    return f"Cluster {cluster_id}"


def section_header(kicker: str, title: str, subtitle: str | None = None) -> None:
    safe_kicker = html.escape(kicker)
    st.markdown(
        f'<div class="section-eyebrow" style="color:#244B34 !important; -webkit-text-fill-color:#244B34 !important; opacity:1 !important;">{safe_kicker}</div>',
        unsafe_allow_html=True,
    )
    st.header(title)
    if subtitle:
        st.caption(subtitle)




def notice_box(kind: str, message: str, title: str | None = None) -> None:
    """Render an accessible notice with fixed, high-contrast foreground/background colours."""
    styles = {
        "info": ("i", "Information", "ash-notice--info", "status"),
        "warning": ("!", "Please note", "ash-notice--warning", "status"),
        "error": ("×", "Attention", "ash-notice--error", "alert"),
    }
    icon, default_title, css_class, role = styles.get(kind, styles["info"])
    safe_title = html.escape(title or default_title)
    safe_message = html.escape(str(message)).replace("\n", "<br>")
    st.markdown(
        f"""<div class="ash-notice {css_class}" role="{role}">
          <span class="ash-notice__icon" aria-hidden="true">{icon}</span>
          <div><div class="ash-notice__title">{safe_title}</div>
          <p class="ash-notice__text">{safe_message}</p></div>
        </div>""",
        unsafe_allow_html=True,
    )


def make_chart_theme(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "DM Sans, sans-serif", "color": "#24392D", "size": 13},
        margin={"l": 54, "r": 28, "t": 48, "b": 54},
        legend={
            "orientation": "h", "y": 1.13, "x": 0,
            "title": {"text": ""},
            "font": {"color": "#24392D", "size": 11},
            "bgcolor": "rgba(255,255,255,0.92)",
        },
        hoverlabel={"bgcolor": "#FFFFFF", "font": {"color": "#172A20", "size": 13}},
    )
    fig.update_xaxes(
        showgrid=False, zeroline=False, linecolor="#B9C8BA",
        tickfont={"color": "#344A3B", "size": 11},
        title_font={"color": "#263D2F", "size": 12},
    )
    fig.update_yaxes(
        gridcolor="#E0E7DF", zeroline=False,
        tickfont={"color": "#344A3B", "size": 11},
        title_font={"color": "#263D2F", "size": 12},
    )
    return fig


def readable_table(frame: pd.DataFrame) -> "pd.io.formats.style.Styler":
    """Apply explicit high-contrast styling to pandas tables rendered by Streamlit."""
    return (
        frame.style
        .set_table_styles([
            {"selector": "th", "props": [
                ("background-color", "#E8F0E8"),
                ("color", "#20352B"),
                ("font-weight", "700"),
                ("border-bottom", "1px solid #CBD9CB"),
            ]},
            {"selector": "td", "props": [
                ("background-color", "#FFFFFF"),
                ("color", "#20352B"),
                ("border-bottom", "1px solid #E5EBE3"),
            ]},
            {"selector": "tbody tr:nth-child(even) td", "props": [
                ("background-color", "#F4F7F2"),
            ]},
        ])
        .set_properties(**{"color": "#20352B", "font-size": "0.9rem"})
    )


# -----------------------------------------------------------------------------
# Navigation
# -----------------------------------------------------------------------------

st.sidebar.markdown('<div class="sidebar-brand">🌾 AgriShift</div>', unsafe_allow_html=True)
st.sidebar.markdown(
    '<div class="sidebar-caption">Agricultural Diversification<br> & Crop Pattern Intelligence</div>',
    unsafe_allow_html=True,
)
st.sidebar.markdown('<span class="pill">India · 1997–2014</span>', unsafe_allow_html=True)
page = st.sidebar.radio(
    "EXPLORE THE PROJECT",
    [
        "Overview",
        "District Explorer",
        "Cluster Profiles",
        "Historical Trends",
        "Model Evaluation",
        "Historical Yield Estimator",
        "Methodology & Data",
    ],
    label_visibility="visible",
)
st.sidebar.divider()
st.sidebar.caption("Built with Python · Pandas · Scikit-learn · Streamlit")
st.sidebar.caption("Exploratory research dashboard — not an advisory tool")


# -----------------------------------------------------------------------------
# Page 1 — Overview
# -----------------------------------------------------------------------------

if page == "Overview":
    st.markdown(
        """
        <div class="hero">
          <div class="hero-kicker">India agriculture · data intelligence</div>
          <div class="hero-title">Understand how India's districts grow.</div>
          <p class="hero-copy">Explore historical crop portfolios, discover districts with similar agricultural patterns,
          and follow how those patterns change over time. AgriShift turns district-level crop records into an
          interactive view of agricultural diversification.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    n_rows = len(assignments)
    n_states = assignments["State_Name"].nunique()
    n_districts = assignments[["State_Name", "District_Name"]].drop_duplicates().shape[0]
    n_clusters = int(assignments["Cluster"].nunique())
    first_year = int(assignments["Crop_Year"].min())
    last_year = int(assignments["Crop_Year"].max())
    n_crop_features = len(metadata.get("crop_columns", []))

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("District–year observations", fmt_int(n_rows))
    k2.metric("State / UT labels", fmt_int(n_states))
    k3.metric("District groups", fmt_int(n_districts))
    k4.metric("Crop-pattern clusters", fmt_int(n_clusters))

    left, right = st.columns([1.35, 1])
    with left:
        section_header("THE BIG PICTURE", "How crop patterns are distributed", "Share of district–year observations assigned to each K-Means cluster.")
        temporal_long = temporal.copy()
        temporal_long["Crop_Year"] = pd.to_numeric(temporal_long["Crop_Year"], errors="coerce")
        temporal_long = temporal_long.melt(id_vars="Crop_Year", var_name="Cluster", value_name="Share")
        temporal_long["Cluster"] = temporal_long["Cluster"].astype(str).map(lambda x: f"Cluster {x}")
        fig = px.area(temporal_long, x="Crop_Year", y="Share", color="Cluster")
        fig.update_yaxes(tickformat=".0%", title="Share of observations")
        fig.update_xaxes(title="Crop year", dtick=2)
        st.plotly_chart(make_chart_theme(fig, 390), use_container_width=True)

    with right:
        section_header("CLUSTER SNAPSHOT", "Six broad crop profiles", "The names summarise dominant patterns; they are descriptive, not recommendations.")
        profile = cluster_summary.sort_values("Observations", ascending=True).copy()
        profile["Cluster label"] = profile.apply(lambda r: f"C{int(r['Cluster'])} · {r['Interpretation']}", axis=1)
        fig = px.bar(profile, x="Observations", y="Cluster label", orientation="h", text="Observations")
        fig.update_traces(marker_color=COLORS["green"], texttemplate="%{text:,}", textposition="outside", cliponaxis=False)
        fig.update_xaxes(title="District–year observations")
        fig.update_yaxes(title="")
        st.plotly_chart(make_chart_theme(fig, 390), use_container_width=True)

    st.markdown("<div class='section-eyebrow'>PROJECT AT A GLANCE</div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("<div class='soft-card'><h3>01 · Discover</h3><p>Use district-level crop-area shares to identify broad crop portfolio patterns with K-Means clustering.</p></div>", unsafe_allow_html=True)
    with c2:
        st.markdown("<div class='soft-card'><h3>02 · Compare</h3><p>Explore how crop richness, evenness and concentration differ across district groups.</p></div>", unsafe_allow_html=True)
    with c3:
        st.markdown("<div class='soft-card'><h3>03 · Track</h3><p>Review changes in cluster representation and diversification indicators between 1997 and 2014.</p></div>", unsafe_allow_html=True)

    notice_box("info", "AgriShift is an exploratory analytics project. It describes historical crop patterns; it does not predict future harvests or recommend what farmers should grow.")


# -----------------------------------------------------------------------------
# Page 2 — District Explorer
# -----------------------------------------------------------------------------

elif page == "District Explorer":
    section_header("INTERACTIVE EXPLORATION", "Explore a district", "Filter the historical records and inspect a district's crop-diversification indicators and cluster assignments.")

    all_states = sorted(district_analysis["State_Name"].dropna().astype(str).unique().tolist())
    f1, f2, f3 = st.columns([1.2, 1.2, 1])
    with f1:
        state_choice = st.selectbox("State / UT", ["All states"] + all_states)
    state_filtered = district_analysis if state_choice == "All states" else district_analysis[district_analysis["State_Name"].astype(str) == state_choice]
    district_choices = sorted(state_filtered["District_Name"].dropna().astype(str).unique().tolist())
    with f2:
        district_choice = st.selectbox("District", ["All districts"] + district_choices)
    min_year = int(district_analysis["Crop_Year"].min())
    max_year = int(district_analysis["Crop_Year"].max())
    with f3:
        year_choice = st.selectbox("Year", ["All years"] + list(range(min_year, max_year + 1)), index=0)

    filtered = state_filtered.copy()
    if district_choice != "All districts":
        filtered = filtered[filtered["District_Name"].astype(str) == district_choice]
    if year_choice != "All years":
        filtered = filtered[filtered["Crop_Year"] == int(year_choice)]

    st.caption(f"Showing **{len(filtered):,}** district–year records")
    metric_candidates = [
        "crop_richness",
        "normalized_shannon_evenness",
        "hhi_concentration",
        "effective_number_of_crops",
        "top_1_crop_share",
        "top_3_crop_share",
    ]
    available_metrics = [c for c in metric_candidates if c in filtered.columns]

    if district_choice != "All districts" and not filtered.empty:
        latest = filtered.sort_values("Crop_Year").iloc[-1]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Latest year", fmt_int(latest["Crop_Year"]))
        m2.metric("Assigned pattern", f"Cluster {int(latest['Cluster'])}")
        m3.metric("Crop richness", f"{latest.get('crop_richness', float('nan')):.1f}" if pd.notna(latest.get("crop_richness")) else "—")
        m4.metric("Top crop share", fmt_pct(latest.get("top_1_crop_share")))

        if available_metrics:
            label_map = {
                "crop_richness": "Crop richness",
                "normalized_shannon_evenness": "Normalized evenness",
                "hhi_concentration": "Crop concentration (HHI)",
                "effective_number_of_crops": "Effective number of crops",
                "top_1_crop_share": "Top crop area share",
                "top_3_crop_share": "Top 3 crop area share",
            }
            metric_choice = st.selectbox("Indicator to plot over time", available_metrics, format_func=lambda x: label_map.get(x, x))
            trend = filtered.sort_values("Crop_Year")
            fig = px.line(trend, x="Crop_Year", y=metric_choice, markers=True)
            fig.update_traces(line={"color": COLORS["green"], "width": 3}, marker={"size": 8})
            fig.update_xaxes(title="Crop year", dtick=1)
            fig.update_yaxes(title=label_map.get(metric_choice, metric_choice))
            st.plotly_chart(make_chart_theme(fig, 330), use_container_width=True)

        st.markdown(f"**Interpreted crop pattern:** {cluster_name(latest['Cluster'])}")

    if not filtered.empty:
        display_columns = [c for c in [
            "State_Name", "District_Name", "Crop_Year", "Cluster", "crop_richness",
            "normalized_shannon_evenness", "hhi_concentration", "effective_number_of_crops",
            "top_1_crop_share", "top_3_crop_share"
        ] if c in filtered.columns]
        st.dataframe(filtered[display_columns].sort_values(["State_Name", "District_Name", "Crop_Year"]), use_container_width=True, hide_index=True)
        st.download_button(
            "Download filtered district data",
            data=filtered[display_columns].to_csv(index=False).encode("utf-8"),
            file_name="agrishift_district_explorer.csv",
            mime="text/csv",
        )
    else:
        notice_box("warning", "No records match these filters.")


# -----------------------------------------------------------------------------
# Page 3 — Cluster Profiles
# -----------------------------------------------------------------------------

elif page == "Cluster Profiles":
    section_header("PATTERN DISCOVERY", "Six crop portfolio profiles", "Choose a cluster to inspect its leading crops and diversification characteristics.")
    cluster_ids = sorted(cluster_summary["Cluster"].astype(int).unique().tolist())
    chosen_cluster = st.selectbox(
        "Choose a cluster",
        cluster_ids,
        format_func=lambda x: f"Cluster {x} · {cluster_name(x)}",
    )
    selected = cluster_summary.loc[cluster_summary["Cluster"].astype(int) == int(chosen_cluster)].iloc[0]
    a, b, c, d = st.columns(4)
    a.metric("Observations", fmt_int(selected["Observations"]))
    b.metric("Average crop richness", f"{selected['crop_richness']:.1f}")
    c.metric("Effective crop count", f"{selected['effective_number_of_crops']:.1f}")
    d.metric("Top crop share", fmt_pct(selected["top_1_crop_share"]))

    st.markdown(f"### {selected['Interpretation']}")
    st.write(selected["Description"])
    top = top_crops[top_crops["Cluster"].astype(int) == int(chosen_cluster)].sort_values("Rank").head(10).copy()
    left, right = st.columns([1.25, 1])
    with left:
        fig = px.bar(top.sort_values("Mean_Area_Share"), x="Mean_Area_Share", y="Crop", orientation="h", text=top.sort_values("Mean_Area_Share")["Mean_Area_Share"].map(lambda x: f"{x:.1%}"))
        fig.update_traces(marker_color=COLORS["green"], textposition="outside", cliponaxis=False)
        fig.update_xaxes(title="Mean share of reported crop area", tickformat=".0%")
        fig.update_yaxes(title="")
        st.plotly_chart(make_chart_theme(fig, 390), use_container_width=True)
    with right:
        st.markdown("#### What defines this profile?")
        st.markdown(f"<span class='pill'>Cluster {int(chosen_cluster)}</span><span class='pill'>{fmt_int(selected['Observations'])} observations</span>", unsafe_allow_html=True)
        st.write(f"**Top three crops:** {selected['Top_3_Crops']}")
        st.write(f"**Normalized evenness:** {selected['normalized_shannon_evenness']:.3f}")
        st.write(f"**HHI concentration:** {selected['hhi_concentration']:.3f}")
        st.write(f"**Top-three crop share:** {fmt_pct(selected['top_3_crop_share'])}")
        st.caption("These are average cluster characteristics. A district assigned to this cluster may differ from the average profile.")

    st.markdown("#### Compare all cluster profiles")
    compare = cluster_summary[["Cluster", "Interpretation", "Observations", "crop_richness", "normalized_shannon_evenness", "hhi_concentration", "effective_number_of_crops", "top_1_crop_share"]].copy()
    st.dataframe(compare, use_container_width=True, hide_index=True)


# -----------------------------------------------------------------------------
# Page 4 — Historical Trends
# -----------------------------------------------------------------------------

elif page == "Historical Trends":
    section_header("CHANGE OVER TIME", "How agricultural patterns shifted", "Historical comparisons use 1997–2014. Incomplete 2015 coverage is excluded from the clustering analysis.")

    temporal_long = temporal.copy()
    temporal_long["Crop_Year"] = pd.to_numeric(temporal_long["Crop_Year"], errors="coerce")
    temporal_long = temporal_long.melt(id_vars="Crop_Year", var_name="Cluster", value_name="Share")
    temporal_long["Cluster"] = temporal_long["Cluster"].astype(str).map(lambda x: f"Cluster {x}")

    st.markdown("#### Cluster representation by year")
    fig = px.area(temporal_long, x="Crop_Year", y="Share", color="Cluster")
    fig.update_yaxes(title="Share of district–year observations", tickformat=".0%")
    fig.update_xaxes(title="Crop year", dtick=1)
    st.plotly_chart(make_chart_theme(fig, 410), use_container_width=True)

    yearly = DATA["temporal_metrics"]
    if not yearly.empty:
        st.markdown("#### Diversification indicators over time")
        metric_lookup = {
            "Mean crop richness": "crop_richness_mean",
            "Mean normalized evenness": "normalized_shannon_evenness_mean",
            "Mean crop concentration (HHI)": "hhi_concentration_mean",
        }
        options = {label: column for label, column in metric_lookup.items() if column in yearly.columns}
        if options:
            chosen_label = st.selectbox("Select historical indicator", list(options.keys()))
            fig2 = px.line(yearly, x="Crop_Year", y=options[chosen_label], markers=True)
            fig2.update_traces(line={"color": COLORS["green"], "width": 3}, marker={"size": 7})
            fig2.update_xaxes(title="Crop year", dtick=1)
            fig2.update_yaxes(title=chosen_label)
            st.plotly_chart(make_chart_theme(fig2, 330), use_container_width=True)
            st.caption("Yearly averages use all available district observations in each year; the districts represented can vary over time.")
        st.dataframe(yearly, use_container_width=True, hide_index=True)
    else:
        notice_box("warning", "The yearly diversification report is not available in this repository version.")


# -----------------------------------------------------------------------------
# Page 5 — Model Evaluation
# -----------------------------------------------------------------------------

elif page == "Model Evaluation":
    section_header("MACHINE LEARNING", "Model evaluation", "AgriShift includes unsupervised crop-pattern discovery and an experimental supervised production-regression workflow.")
    st.markdown('<p class="evaluation-copy">Review clustering separation and compare the experimental regression models using their held-out test results.</p>', unsafe_allow_html=True)

    best_cluster_row = cluster_evaluation.loc[cluster_evaluation["silhouette_score"].idxmax()]
    c1, c2, c3 = st.columns(3)
    c1.metric("Selected K-Means clusters", fmt_int(best_cluster_row["k"]))
    c2.metric("Best silhouette score", f"{best_cluster_row['silhouette_score']:.3f}")
    c3.metric("Clustering observations", fmt_int(len(assignments)))
    st.caption("The silhouette score indicates moderate separation in this dataset; the six groups are broad patterns, not perfectly distinct categories.")

    fig = px.line(cluster_evaluation, x="k", y="silhouette_score", markers=True)
    fig.update_traces(line={"color": COLORS["green"], "width": 3}, marker={"size": 9})
    fig.update_xaxes(title="Number of clusters (k)", dtick=1)
    fig.update_yaxes(title="Silhouette score")
    st.plotly_chart(make_chart_theme(fig, 300), use_container_width=True)

    regression_metrics = DATA["regression_metrics"]
    if not regression_metrics.empty:
        st.markdown("#### Supervised crop-production regression — experimental")
        test_metrics = regression_metrics[regression_metrics["Dataset"].astype(str).str.lower() == "test"].copy()
        if not test_metrics.empty:
            display_metrics = test_metrics[["Model", "MAE", "RMSE", "R2"]].copy()
            st.dataframe(readable_table(display_metrics), use_container_width=True, hide_index=True)
            rf = test_metrics[test_metrics["Model"].str.contains("Random Forest", case=False, na=False)]
            if not rf.empty:
                rf_row = rf.iloc[0]
                r1, r2, r3 = st.columns(3)
                r1.metric("Random Forest test R²", f"{rf_row['R2']:.3f}")
                r2.metric("Test MAE", f"{rf_row['MAE']:,.0f}")
                r3.metric("Test RMSE", f"{rf_row['RMSE']:,.0f}")
        sensitivity = DATA["regression_sensitivity"]
        if not sensitivity.empty:
            st.markdown("#### Sensitivity to very high Coconut production values")
            st.dataframe(readable_table(sensitivity), use_container_width=True, hide_index=True)
        crop_metrics = DATA["regression_crop_metrics"]
        if not crop_metrics.empty:
            st.markdown("#### Crop-wise prediction error")
            st.caption("WAPE is shown alongside record counts so that small crops and large-volume crops can be interpreted in context.")
            crop_view = crop_metrics.sort_values("WAPE_%", ascending=False).head(15) if "WAPE_%" in crop_metrics.columns else crop_metrics.head(15)
            visible = [c for c in ["Crop", "Records", "MAE", "RMSE", "Median_APE_%", "WAPE_%"] if c in crop_view.columns]
            st.dataframe(readable_table(crop_view[visible]), use_container_width=True, hide_index=True)
        notice_box("warning", "The regression model is an experimental candidate, not a validated forecasting service. R² is not an accuracy percentage. Overall scores are strongly affected by high-magnitude crop records, especially Coconut; use the crop-wise and sensitivity results as context.")
    else:
        notice_box("info", "The supervised regression reports are not present yet. Complete Notebook 09 to generate them.")


# -----------------------------------------------------------------------------
# Page 6 — Historical Yield Estimator
# -----------------------------------------------------------------------------

elif page == "Historical Yield Estimator":
    section_header(
        "FARM PLANNING REFERENCE",
        "Historical crop-yield benchmark",
        "Estimate a reference yield from positive historical production records. This is a historical comparison, not a future forecast.",
    )
    st.markdown('<p class="yield-copy">Enter the crop and location details below. The result is calculated from comparable historical records where enough observations are available.</p>', unsafe_allow_html=True)

    if crop_records.empty:
        notice_box("error", 
            "The crop portfolio source file was not found or does not contain the required columns. "
            "Expected: data/processed/crop_portfolio_records.csv. Complete Notebook 03 to generate it."
        )
        st.stop()

    # A zero-production record is not evidence of a positive realised yield.
    # Keep it visible as a data-quality count, but do not let it pull a useful
    # production benchmark down to zero.
    positive_yield_records = crop_records[
        crop_records["Area"].gt(0) & crop_records["Production"].gt(0)
    ].copy()
    positive_yield_records["Reported_Yield_per_ha"] = (
        positive_yield_records["Production"] / positive_yield_records["Area"]
    )
    positive_yield_records = positive_yield_records[
        np.isfinite(positive_yield_records["Reported_Yield_per_ha"])
        & positive_yield_records["Reported_Yield_per_ha"].gt(0)
    ].copy()

    zero_production_count = int(crop_records["Production"].eq(0).sum())
    MIN_BENCHMARK_RECORDS = 5

    notice_box("info", 
        "This tool uses historical reported production divided by reported area. "
        "Zero-production records are counted separately and excluded from yield benchmarks, "
        "because they would otherwise make an unproductive or unreported record look like a normal yield. "
        "At least five positive historical records are required for a benchmark."
    )

    if positive_yield_records.empty:
        notice_box("warning", "There are no positive historical production records available to calculate a yield benchmark.")
        st.stop()

    # Only offer crops with enough positive-output records somewhere in the
    # historical dataset. This prevents unsupported zero-yield choices.
    crop_counts = positive_yield_records.groupby("Crop").size()
    available_crops = sorted(crop_counts[crop_counts >= MIN_BENCHMARK_RECORDS].index.astype(str).tolist())
    if not available_crops:
        notice_box("warning", "No crop has the minimum number of positive historical records required for a benchmark.")
        st.stop()

    a, b = st.columns(2)
    with a:
        estimator_state = st.selectbox(
            "State / Union Territory",
            sorted(crop_records["State_Name"].astype(str).unique()),
            key="yield_state",
        )
    state_crop_records = crop_records[crop_records["State_Name"].astype(str) == estimator_state]
    with b:
        district_options = sorted(state_crop_records["District_Name"].astype(str).unique())
        estimator_district = st.selectbox(
            "District",
            district_options,
            key="yield_district",
        )

    c, d = st.columns(2)
    with c:
        estimator_crop = st.selectbox("Crop", available_crops, key="yield_crop")
    with d:
        planning_year = int(
            st.number_input(
                "Year you are planning for",
                min_value=1997,
                max_value=2100,
                value=2030,
                step=1,
                help=(
                    "Choose a historical or future year. For years after the dataset ends, "
                    "AgriShift will show a historical reference only—not a year-specific forecast."
                ),
                key="yield_planning_year",
            )
        )

    crop_positive_records = positive_yield_records[
        positive_yield_records["Crop"].astype(str) == estimator_crop
    ].copy()
    # Prefer seasons with at least five positive national records. If no
    # individual season meets that count, show all seasons with positive data;
    # the calculation below can transparently widen to crop-wide history.
    season_counts = crop_positive_records.groupby("Season").size()
    season_options = sorted(season_counts[season_counts >= MIN_BENCHMARK_RECORDS].index.astype(str).tolist())
    if not season_options:
        season_options = sorted(crop_positive_records["Season"].astype(str).unique().tolist())
    with d:
        estimator_season = st.selectbox("Season", season_options, key="yield_season")

    planned_area = st.number_input(
        "Planned cultivated area (hectares)",
        min_value=0.01,
        max_value=1_000_000.0,
        value=1.0,
        step=0.5,
        help="Enter the area you plan to cultivate. The historical yield benchmark is scaled to this area.",
    )

    if st.button("Calculate yield reference", type="primary", use_container_width=True):
        latest_data_year = int(positive_yield_records["Crop_Year"].max())
        # Only use records available on or before the requested planning year.
        # For future years this is all available history, not a forecast model.
        history_available_by_year = positive_yield_records[
            positive_yield_records["Crop_Year"] <= planning_year
        ].copy()
        selected_crop_history = history_available_by_year[
            history_available_by_year["Crop"].astype(str) == estimator_crop
        ].copy()
        matching = selected_crop_history[
            selected_crop_history["Season"].astype(str) == estimator_season
        ].copy()
        crop_all_seasons = selected_crop_history.copy()

        if planning_year > latest_data_year:
            notice_box("warning", 
                f"You selected {planning_year}, but the crop dataset ends in {latest_data_year}. "
                "The result below is a historical reference using available records up to "
                f"{latest_data_year}; it is NOT a forecast of production in {planning_year}. "
                "Future weather, soil conditions, irrigation, seed variety and crop management are not modelled."
            )

        local_exact = matching[
            (matching["State_Name"].astype(str) == estimator_state)
            & (matching["District_Name"].astype(str) == estimator_district)
        ]
        state_exact = matching[matching["State_Name"].astype(str) == estimator_state]
        local_all_seasons = crop_all_seasons[
            (crop_all_seasons["State_Name"].astype(str) == estimator_state)
            & (crop_all_seasons["District_Name"].astype(str) == estimator_district)
        ]
        state_all_seasons = crop_all_seasons[
            crop_all_seasons["State_Name"].astype(str) == estimator_state
        ]

        benchmark_candidates = [
            (local_exact, f"{estimator_district}, {estimator_state} · selected season"),
            (state_exact, f"{estimator_state} · selected season"),
            (matching, "India-wide · selected season"),
            (local_all_seasons, f"{estimator_district}, {estimator_state} · all recorded seasons"),
            (state_all_seasons, f"{estimator_state} · all recorded seasons"),
            (crop_all_seasons, "India-wide · all recorded seasons"),
        ]

        benchmark_rows = None
        benchmark_scope = None
        for candidate_rows, candidate_scope in benchmark_candidates:
            if len(candidate_rows) >= MIN_BENCHMARK_RECORDS:
                benchmark_rows = candidate_rows
                benchmark_scope = candidate_scope
                break

        if benchmark_rows is None:
            notice_box("warning", 
                f"There are not enough positive historical records for {estimator_crop} "
                f"to calculate a reliable reference (minimum {MIN_BENCHMARK_RECORDS}). "
                "Please select a crop with more historical observations."
            )
            st.stop()

        yield_values = benchmark_rows["Reported_Yield_per_ha"].dropna()
        if yield_values.empty or not yield_values.gt(0).any():
            notice_box("warning", "No positive yield observations are available for this selection. Please choose another crop.")
            st.stop()

        median_yield = float(yield_values.median())
        lower_yield = float(yield_values.quantile(0.25))
        upper_yield = float(yield_values.quantile(0.75))
        estimated_production = median_yield * float(planned_area)
        lower_production = lower_yield * float(planned_area)
        upper_production = upper_yield * float(planned_area)
        zero_in_selected_scope = int(
            crop_records[
                (crop_records["Crop"].astype(str) == estimator_crop)
                & (crop_records["Season"].astype(str) == estimator_season)
                & crop_records["Production"].eq(0)
            ].shape[0]
        )

        st.markdown(f"### Historical yield reference for {planning_year}")
        x1, x2, x3 = st.columns(3)
        x1.metric("Median historical yield", f"{median_yield:,.2f} tonnes/ha")
        x2.metric("Reference production", f"{estimated_production:,.2f} tonnes")
        x3.metric("Historical reference range", f"{lower_production:,.2f}–{upper_production:,.2f} tonnes")

        reference_start_year = int(benchmark_rows["Crop_Year"].min())
        reference_end_year = int(benchmark_rows["Crop_Year"].max())
        st.caption(
            f"Requested planning year: {planning_year} · Benchmark scope: {benchmark_scope} · "
            f"{len(yield_values):,} positive-production records · historical records "
            f"{reference_start_year}–{reference_end_year}."
        )
        st.write(
            f"For **{planned_area:,.2f} hectares** of **{estimator_crop}** in the planning context of "
            f"**{planning_year}**, the historical median yield reference implies approximately "
            f"**{estimated_production:,.2f} tonnes**. This is a historical baseline, not a forecast for that year."
        )
        st.caption(
            f"Zero-production records for this crop and selected season (not used in the yield calculation): "
            f"{zero_in_selected_scope:,}. Zero-production records across the loaded historical dataset: "
            f"{zero_production_count:,}."
        )

        st.markdown("#### Historical yield observations used")
        yearly_yield = (
            benchmark_rows.groupby("Crop_Year", as_index=False)["Reported_Yield_per_ha"]
            .median()
            .rename(columns={"Reported_Yield_per_ha": "Median_yield_tonnes_per_ha"})
            .sort_values("Crop_Year")
        )
        fig = px.line(
            yearly_yield,
            x="Crop_Year",
            y="Median_yield_tonnes_per_ha",
            markers=True,
            labels={"Crop_Year": "Crop year", "Median_yield_tonnes_per_ha": "Median reported yield (tonnes/ha)"},
        )
        fig.update_traces(line={"color": COLORS["green"], "width": 3}, marker={"size": 8})
        fig.update_xaxes(dtick=1)
        st.plotly_chart(make_chart_theme(fig, 320), use_container_width=True)
        st.dataframe(readable_table(yearly_yield), use_container_width=True, hide_index=True)

        estimate_export = pd.DataFrame([{
            "State": estimator_state,
            "District": estimator_district,
            "Crop": estimator_crop,
            "Selected_Season": estimator_season,
            "Benchmark_Scope": benchmark_scope,
            "Planned_Area_ha": planned_area,
            "Positive_Historical_Records": len(yield_values),
            "Zero_Production_Records_Excluded_Selected_Crop_Season": zero_in_selected_scope,
            "Planning_Year": planning_year,
            "Reference_Year_Start": reference_start_year,
            "Reference_Year_End": reference_end_year,
            "Median_Yield_tonnes_per_ha": median_yield,
            "Estimated_Production_tonnes": estimated_production,
            "Lower_Quartile_Production_tonnes": lower_production,
            "Upper_Quartile_Production_tonnes": upper_production,
        }])
        st.download_button(
            "Download this estimate",
            data=estimate_export.to_csv(index=False).encode("utf-8"),
            file_name="agrishift_historical_yield_benchmark.csv",
            mime="text/csv",
        )

    notice_box("warning", 
        "AgriShift accepts a planning year, including future years such as 2030, but the available crop dataset ends in 2014. "
        "For a future year, the displayed value is only a historical yield baseline based on past records—not a prediction of that year's harvest. "
        "The current dataset has no future weather, soil, irrigation, seed-variety or crop-management inputs. "
        "Do not use this result alone to make a farming or financial decision."
    )


# -----------------------------------------------------------------------------
# Page 7 — Methodology and Data
# -----------------------------------------------------------------------------

elif page == "Methodology & Data":
    section_header("PROJECT TRANSPARENCY", "Methodology & data notes", "A concise guide to the data, workflow and boundaries of what AgriShift can conclude.")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Data source")
        st.write("District-wise, season-wise crop production statistics from the Government of India's Open Government Data Platform.")
        st.markdown("[Open the dataset catalogue](https://www.data.gov.in/catalog/district-wise-season-wise-crop-production-statistics-0)")
        st.markdown("#### Analysis scope")
        st.write(f"The clustering analysis covers **{int(assignments['Crop_Year'].min())}–{int(assignments['Crop_Year'].max())}**, with **{fmt_int(len(assignments))} district–year observations** across **{fmt_int(assignments['State_Name'].nunique())} state/UT labels**.")
        st.write(f"The K-Means model uses **{fmt_int(len(metadata.get('crop_columns', [])))} crop-share features** after a square-root Hellinger transformation.")
    with right:
        st.markdown("#### Analytical workflow")
        st.markdown("1. Inspect and clean the source crop records.\n2. Engineer district–year crop portfolio shares and diversification indicators.\n3. Apply K-Means clustering to identify broad portfolio patterns.\n4. Profile clusters using their leading crops and diversification metrics.\n5. Compare cluster representation and indicators over time.\n6. Evaluate a separate experimental crop-production regression workflow.")

    st.markdown("#### Important interpretation notes")
    notes = [
        "The analysis is descriptive. Cluster membership does not establish why a district follows a particular crop pattern.",
        "Crop area summed across seasons is gross reported crop area, not unique physical land area.",
        "2015 has severely incomplete national coverage and is excluded from the main clustering and temporal comparisons.",
        "Cluster labels are summaries of average profiles. They are not recommendations for what farmers should grow.",
        "The regression workflow estimates historical crop-record production from state, year, season, crop and reported area. It is not a future-year forecast.",
        "Production values and unusual high-magnitude crop records should be interpreted with the source's reporting conventions in mind.",
    ]
    for note in notes:
        st.markdown(f"- {note}")

    st.markdown("#### Project snapshot")
    summary = pd.DataFrame({
        "Item": ["Source records", "Clustering period", "District–year observations", "States / UT labels", "District groups", "Clusters", "Crop-share features"],
        "Value": ["246,091 original crop records", "1997–2014", fmt_int(len(assignments)), fmt_int(assignments["State_Name"].nunique()), fmt_int(assignments[["State_Name", "District_Name"]].drop_duplicates().shape[0]), fmt_int(assignments["Cluster"].nunique()), fmt_int(len(metadata.get("crop_columns", [])))],
    })
    st.dataframe(summary, use_container_width=True, hide_index=True)


# -----------------------------------------------------------------------------
# Footer
# -----------------------------------------------------------------------------

st.markdown(
    "<div class='footer'>AgriShift · Agricultural Diversification & Crop Pattern Intelligence in India · Historical analysis, 1997–2014</div>",
    unsafe_allow_html=True,
)
