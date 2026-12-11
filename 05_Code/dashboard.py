# dashboard.py  --  HydroPulse-SVR: Streamlit Interactive Dashboard
#
# Prediction target: next-month KRS reservoir inflow deficit (%)
#                    used as a hydropower-risk indicator.
# (No actual power-generation data is available for KRS.)
#
# Run:  streamlit run dashboard.py

import os
import re
import json
import math
import base64
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import joblib

from config import (
    BASE_DIR, MODELS_DIR, KRS_FRL_FT,
    SVR_MODEL_PATH, SCALER_PATH, DATA_OUT_PATH,
    METRICS_PATH, PRED_PATH, FEATURE_COLS, TARGET_COL,
)

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="HydroPulse-SVR | KRS Basin Risk Console",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="auto",   # open on desktop, collapsed on phones (no full-screen overlay on load)
)

# ============================================================
# SESSION STATE — navigation & theme
# ============================================================
PAGES = [
    "Overview",
    "ENSO Analysis",
    "Reservoir & Rainfall",
    "Model Performance",
    "Deficit Prediction",
    "Risk Analysis",
]

if "current_theme" not in st.session_state:
    # the theme survives a browser reload via ?theme=dark|light (read once per session)
    try:
        _qp_theme = str(st.query_params.get("theme", "")).lower()
    except Exception:
        _qp_theme = ""
    st.session_state["current_theme"] = "Dark" if _qp_theme == "dark" else "Light"
if "current_page" not in st.session_state:
    st.session_state["current_page"] = "Overview"
if "top_nav_radio" not in st.session_state:
    st.session_state["top_nav_radio"] = "Overview"
if "chat_open" not in st.session_state:
    st.session_state["chat_open"] = False

def sync_page_from_top():
    val = st.session_state.get("top_nav_radio", "Overview")
    st.session_state["current_page"] = val

def toggle_theme():
    st.session_state["current_theme"] = (
        "Dark" if st.session_state["current_theme"] == "Light" else "Light"
    )
    try:
        st.query_params["theme"] = st.session_state["current_theme"].lower()
    except Exception:
        pass   # persistence is a convenience; never break the toggle

is_dark = st.session_state["current_theme"] == "Dark"

# page -> widget key of its top-nav button (shared by the navbar and the active-tab CSS)
NAV_KEYS = {
    "Overview":             "nav_Overview",
    "ENSO Analysis":        "nav_ENSO_Analysis",
    "Reservoir & Rainfall": "nav_Reservoir",
    "Model Performance":    "nav_Model_Perf",
    "Deficit Prediction":   "nav_Deficit_Pred",
    "Risk Analysis":        "nav_Risk_Analysis",
}
_ACTIVE_NAV_KEY = NAV_KEYS.get(st.session_state.get("current_page", "Overview"), "nav_Overview")
_ACTIVE_NAV_CSS = (
    f"div.st-key-{_ACTIVE_NAV_KEY} button, div.st-key-{_ACTIVE_NAV_KEY} button:hover {{"
    " color: var(--navy) !important; font-weight: 700 !important;"
    " border-bottom: 2px solid var(--navy) !important; background: transparent !important; }"
    f" div.st-key-{_ACTIVE_NAV_KEY} button p {{ color: var(--navy) !important; font-weight: 700 !important; }}"
)

# ============================================================
# CSS — single block, all styles
# ============================================================
_NAVY        = "#5ba3d9"   if is_dark else "#1a3a5c"
_NAVY_DARK   = "#7bbfe8"   if is_dark else "#0f2d4a"
_SAFFRON     = "#f0b45d"   if is_dark else "#c7882a"
_FOREST      = "#3ddc84"   if is_dark else "#1a6e3c"
_CRIMSON     = "#f87171"   if is_dark else "#9b1d2a"
_BG_APP      = "#0d1117"   if is_dark else "#f5f7fa"
_BG_CARD     = "#161b22"   if is_dark else "#ffffff"
_BG_SUBTLE   = "#1f242c"   if is_dark else "#f0f2f5"
_BORDER      = "#30363d"   if is_dark else "#dee2e6"
_BORDER_ACC  = "#485260"   if is_dark else "#c6cdd4"
_TEXT_PRI    = "#f0f6fc"   if is_dark else "#1a2332"
_TEXT_SEC    = "#c9d1d9"   if is_dark else "#3d5166"
_TEXT_MUT    = "#9aa4af"   if is_dark else "#566576"   # >= 4.5:1 on card/app/subtle backgrounds (WCAG AA)
# Risk-tier colours: one palette for badges, gauge, donut, KPI accents (text-safe in both themes)
_RISK_LOW    = _FOREST
_RISK_MOD    = "#f0b45d"   if is_dark else "#946010"
_RISK_HIGH   = "#e07b30"   if is_dark else "#b04a08"
_RISK_SEVERE = _CRIMSON
# ENSO phase colours (shared by every chart that shows phases)
ENSO_PHASE_COLORS = {
    "Strong El Niño":   "#f0524a" if is_dark else "#c0392b",
    "Weak–Moderate El Niño": "#f59a82" if is_dark else "#e8604c",
    "Neutral":          "#f0b45d" if is_dark else "#c7882a",
    "Weak–Moderate La Niña": "#7cc0f5" if is_dark else "#4c9be8",
    "Strong La Niña":   "#3b86d6" if is_dark else "#1a5276",
}
_BLUE_LINK   = "#58a6ff"   if is_dark else "#1a5276"
_NAVBAR_BG   = "#161b22"   if is_dark else "#ffffff"
_SIDEBAR_BG  = "#161b22"   if is_dark else "#ffffff"

_THEME_ICON_SVG = (
    "data:image/svg+xml;charset=utf-8,%3Csvg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='%23f0f6fc' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='5'/%3E%3Cline x1='12' y1='1' x2='12' y2='3'/%3E%3Cline x1='12' y1='21' x2='12' y2='23'/%3E%3Cline x1='4.22' y1='4.22' x2='5.64' y2='5.64'/%3E%3Cline x1='18.36' y1='18.36' x2='19.78' y2='19.78'/%3E%3Cline x1='1' y1='12' x2='3' y2='12'/%3E%3Cline x1='21' y1='12' x2='23' y2='12'/%3E%3Cline x1='4.22' y1='19.78' x2='5.64' y2='18.36'/%3E%3Cline x1='18.36' y1='5.64' x2='19.78' y2='4.22'/%3E%3C/svg%3E"
    if is_dark else
    "data:image/svg+xml;charset=utf-8,%3Csvg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='%231a3a5c' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z'/%3E%3C/svg%3E"
)

_CHAT_NAV_ICON_SVG = (
    "data:image/svg+xml;charset=utf-8,%3Csvg xmlns='http://www.w3.org/2000/svg' width='18' height='18' viewBox='0 0 24 24' fill='none' stroke='%23f0f6fc' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 6V2H8'/%3E%3Cpath d='m8 18-4 4V8a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2Z'/%3E%3Ccircle cx='9' cy='12' r='1' fill='%23f0f6fc'/%3E%3Ccircle cx='15' cy='12' r='1' fill='%23f0f6fc'/%3E%3C/svg%3E"
    if is_dark else
    "data:image/svg+xml;charset=utf-8,%3Csvg xmlns='http://www.w3.org/2000/svg' width='18' height='18' viewBox='0 0 24 24' fill='none' stroke='%231a3a5c' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 6V2H8'/%3E%3Cpath d='m8 18-4 4V8a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2Z'/%3E%3Ccircle cx='9' cy='12' r='1' fill='%231a3a5c'/%3E%3Ccircle cx='15' cy='12' r='1' fill='%231a3a5c'/%3E%3C/svg%3E"
)

_CHAT_ICON_SVG = "data:image/svg+xml;charset=utf-8,%3Csvg xmlns='http://www.w3.org/2000/svg' width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='%23ffffff' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z'/%3E%3C/svg%3E"

_DARK_EXTRA_CSS = ""
if is_dark:
    # Streamlit's own widgets (canvas dataframes, alerts, number inputs) ship with the light theme;
    # adapt them here so the dark console has no bright patches.
    _DARK_EXTRA_CSS = """
[data-testid="stDataFrame"] { filter: invert(0.93) hue-rotate(180deg); }
[data-testid="stAlert"] { background: var(--bg-subtle) !important; border: 1px solid var(--border) !important; }
[data-testid="stAlert"] p, [data-testid="stAlert"] div { color: var(--text-primary) !important; }
[data-testid="stForm"] { background: transparent; border-color: var(--border) !important; }
[data-testid="stNumberInput"] input, [data-baseweb="input"], [data-baseweb="base-input"] { background-color: var(--bg-card) !important; }
[data-testid="stSlider"] [data-testid="stTickBarMin"], [data-testid="stSlider"] [data-testid="stTickBarMax"] { color: var(--text-secondary) !important; }
"""

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:ital,wght@0,300;0,400;0,500;0,600;0,700;1,400&display=swap');

/* ── Reset & Base ── */
html, body, [class*="css"], [class*="st-"] {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Arial, sans-serif;
}}
/* Icon spans must keep Streamlit's Material Symbols font, otherwise ligature names
   such as "keyboard_double_arrow_left" render as raw text. */
[data-testid="stIconMaterial"],
span[class*="material-symbols"],
.material-icons, .material-symbols-rounded, .material-symbols-outlined {{
    font-family: "Material Symbols Rounded", "Material Symbols Outlined", "Material Icons" !important;
    font-feature-settings: "liga" !important;
    letter-spacing: normal !important;
    text-transform: none !important;
    white-space: nowrap !important;
}}
html {{ scroll-behavior: smooth; -webkit-text-size-adjust: 100%; }}
.hp-sr-only {{
    position: absolute !important; width: 1px !important; height: 1px !important;
    margin: -1px !important; padding: 0 !important; overflow: hidden !important;
    clip: rect(0 0 0 0) !important; white-space: nowrap !important; border: 0 !important;
}}

:root {{
    --navy: {_NAVY};
    --navy-dark: {_NAVY_DARK};
    --saffron: {_SAFFRON};
    --forest: {_FOREST};
    --crimson: {_CRIMSON};
    --bg-app: {_BG_APP};
    --bg-card: {_BG_CARD};
    --bg-subtle: {_BG_SUBTLE};
    --border: {_BORDER};
    --border-accent: {_BORDER_ACC};
    --text-primary: {_TEXT_PRI};
    --text-secondary: {_TEXT_SEC};
    --text-muted: {_TEXT_MUT};
    --blue-link: {_BLUE_LINK};
    --navbar-bg: {_NAVBAR_BG};
    --sidebar-bg: {_SIDEBAR_BG};
    --on-navy: {"#0d1117" if is_dark else "#ffffff"};
}}

/* ── App Background ── */
.stApp {{
    background-color: var(--bg-app) !important;
    color: var(--text-primary);
}}

/* ── Main container ── */
.block-container {{
    padding-top: 0.5rem !important;
    padding-bottom: 2rem !important;
    max-width: 1400px;
}}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {{
    background-color: var(--sidebar-bg) !important;
    border-right: 1px solid var(--border) !important;
}}
section[data-testid="stSidebar"] .block-container {{
    padding-top: 1.2rem;
}}
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] div {{
    color: var(--text-primary) !important;
}}

/* ── Hide default Streamlit elements ── */
#MainMenu, footer, [data-testid="stMainMenu"], [data-testid="stToolbarActions"], [data-testid="stDecoration"],
[data-testid="stAppDeployButton"], .stDeployButton {{
    display: none !important;
}}
/* Keep the header element alive (it hosts the sidebar expand control) but make it invisible chrome */
header[data-testid="stHeader"] {{
    background: transparent !important;
    height: 0 !important;
    min-height: 0 !important;
    overflow: visible !important;
}}
/* Sidebar collapse / expand controls: always visible, styled like the rest of the console */
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stExpandSidebarButton"],
[data-testid="stExpandSidebarButton"] button {{
    color: var(--text-secondary) !important;
}}
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapseButton"] * {{
    visibility: visible !important;
}}
[data-testid="stExpandSidebarButton"] *, [data-testid="stSidebarCollapseButton"] * {{
    color: var(--text-primary) !important;
}}
[data-testid="stExpandSidebarButton"] {{
    box-shadow: 0 1px 4px rgba(0,0,0,0.18);
    position: fixed !important; top: 10px; left: 10px; z-index: 1000;
    background: var(--bg-card) !important; border: 1px solid var(--border-accent) !important;
    border-radius: 8px !important; min-width: 40px; min-height: 40px;
    align-items: center; justify-content: center;
}}
/* leave room for the (fixed) sidebar-open button so it never covers the brand on small screens */
@media (max-width: 900px) {{
    .stApp:has([data-testid="stExpandSidebarButton"]) .block-container {{ padding-top: 3.4rem !important; }}
}}

/* ── Top Nav Bar ── */
.hp-navbar {{
    background: var(--navbar-bg);
    border-bottom: 1px solid var(--border);
    padding: 0 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    height: 56px;
    margin-bottom: 0;
    position: sticky;
    top: 0;
    z-index: 999;
}}
.hp-navbar-brand {{
    display: flex;
    flex-direction: column;
    line-height: 1.2;
    flex-shrink: 0;
    white-space: nowrap;
    padding: 2px 0;
}}
.hp-navbar-brand .brand-main {{
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 0.96rem;
    font-weight: 700;
    color: var(--navy);
    letter-spacing: -0.01em;
}}
.hp-navbar-brand .brand-sub {{
    font-size: 0.75rem;
    font-weight: 500;
    color: var(--text-muted);
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding-left: 21px;
}}

/* ── Institutional project header (Overview) ── */
.hp-proj {{
    background: var(--bg-card); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px 22px; margin-bottom: 14px; box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}}
.hp-proj-grid {{ display: grid; grid-template-columns: auto minmax(0, 1fr) auto; align-items: center; gap: 18px; }}
.hp-proj-logo {{
    background: #ffffff; padding: 6px 14px; border-radius: 8px; border: 1px solid rgba(0,0,0,0.08);
    display: flex; align-items: center; justify-content: center; box-shadow: 0 1px 3px rgba(0,0,0,0.03);
}}
.hp-proj-logo img {{ height: 50px; width: auto; max-width: 100%; object-fit: contain; display: block; }}
.hp-proj-logo-l img {{ max-width: 220px; }}
.hp-proj-logo-r img {{ max-width: 140px; }}
.hp-proj-text {{ text-align: center; padding: 0 8px; min-width: 0; }}
.hp-proj-title {{ font-size: 1.02rem; font-weight: 700; color: var(--navy); line-height: 1.35; margin-bottom: 5px; letter-spacing: -0.2px; }}
.hp-proj-guide {{ font-size: 0.88rem; font-weight: 600; color: var(--text-primary); margin-bottom: 6px; }}
.hp-proj-guide span {{ color: var(--crimson); }}
.hp-proj-team {{
    display: inline-flex; align-items: center; justify-content: center; flex-wrap: wrap; gap: 2px 14px;
    font-size: 0.82rem; font-weight: 500; color: var(--text-secondary); background: var(--bg-subtle);
    padding: 4px 16px; border-radius: 20px; border: 1px solid var(--border);
}}
.hp-proj-team .hp-dot {{ color: var(--border-accent); opacity: 0.8; }}
@media (max-width: 760px) {{
    .hp-proj {{ padding: 12px 14px; }}
    .hp-proj-grid {{ grid-template-columns: 1fr 1fr; gap: 10px 12px; }}
    .hp-proj-logo-l {{ order: 1; justify-self: start; }}
    .hp-proj-logo-r {{ order: 2; justify-self: end; }}
    .hp-proj-text {{ order: 3; grid-column: 1 / -1; padding: 0; }}
    .hp-proj-logo {{ padding: 4px 10px; }}
    .hp-proj-logo img {{ height: 38px; }}
    .hp-proj-title {{ font-size: 0.95rem; }}
    .hp-proj-team {{ flex-direction: column; gap: 2px; border-radius: 12px; padding: 6px 14px; }}
    .hp-proj-team .hp-dot {{ display: none; }}
}}

/* ── Page Header (breadcrumb strip) ── */
.hp-page-header {{
    padding: 14px 0 12px 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 20px;
    display: flex;
    align-items: flex-start;
    gap: 12px;
}}
.hp-page-header-accent {{
    width: 3px;
    min-height: 36px;
    background: var(--navy);
    border-radius: 2px;
    flex-shrink: 0;
    margin-top: 2px;
}}
.hp-page-header-text .page-title {{
    font-size: 1.15rem;
    font-weight: 700;
    color: var(--text-primary);
    letter-spacing: -0.02em;
    margin: 0;
    line-height: 1.3;
}}
.hp-page-header-text .page-desc {{
    font-size: 0.82rem;
    color: var(--text-muted);
    margin: 2px 0 0 0;
    line-height: 1.45;
}}

/* ── KPI Cards ── */
.hp-kpi-card {{
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 14px 14px 14px 18px;
    display: flex;
    align-items: stretch;
    gap: 0;
    transition: box-shadow 180ms ease;
    position: relative;
    overflow: hidden;
}}
.hp-kpi-card:hover {{
    box-shadow: 0 4px 12px rgba(0,0,0,0.09);
}}
.hp-kpi-accent {{
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 3px;
    border-radius: 6px 0 0 6px;
}}
.hp-kpi-body {{
    flex: 1;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 4px;
}}
.hp-kpi-label {{
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.06em;
    line-height: 1.25;
}}
.hp-kpi-value {{
    font-size: 1.35rem;
    font-weight: 700;
    color: var(--text-primary);
    letter-spacing: -0.02em;
    line-height: 1.1;
}}
.hp-kpi-sub {{
    font-size: 0.78rem;
    color: var(--text-muted);
    line-height: 1.35;
}}

/* ── Section heading ── */
.hp-section-title {{
    font-size: 0.82rem;
    font-weight: 700;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin: 0 0 12px 0;
    padding-bottom: 6px;
    border-bottom: 1px solid var(--border);
}}

/* ── Generic white card ── */
.hp-card {{
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 20px;
    margin-bottom: 16px;
}}

/* ── Risk badge ── */
.hp-risk-badge {{
    display: inline-block;
    padding: 3px 10px;
    border-radius: 3px;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}}

/* ── Metrics table ── */
.hp-metrics-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
}}
.hp-metrics-table th {{
    background: var(--bg-subtle);
    color: var(--text-muted);
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    font-size: 0.75rem;
    padding: 8px 12px;
    border: 1px solid var(--border);
    text-align: left;
}}
.hp-metrics-table td {{
    padding: 7px 12px;
    border: 1px solid var(--border);
    color: var(--text-primary);
    vertical-align: middle;
}}
.hp-metrics-table tr:nth-child(even) td {{
    background: var(--bg-subtle);
}}
.hp-metrics-table .best-cell {{
    font-weight: 700;
    color: var(--forest);
}}
.hp-metrics-table .model-highlight td:first-child {{
    border-left: 3px solid var(--saffron);
    font-weight: 600;
}}

/* ── Callout ── */
.hp-callout {{
    border: 1px solid var(--border);
    border-left: 3px solid var(--saffron);
    background: var(--bg-subtle);
    border-radius: 4px;
    padding: 10px 14px;
    font-size: 0.82rem;
    color: var(--text-secondary);
    margin: 12px 0;
    line-height: 1.55;
}}
.hp-callout strong {{
    color: var(--text-primary);
}}

/* ── Prediction result card ── */
.hp-pred-card {{
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 22px 20px;
    text-align: center;
}}
.hp-pred-value {{
    font-size: 2.4rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1;
}}
.hp-pred-label {{
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-top: 4px;
}}

/* ── Footer ── */
.hp-footer {{
    border-top: 1px solid var(--border);
    padding: 14px 0 6px;
    margin-top: 28px;
    font-size: 0.78rem;
    line-height: 1.5;
    color: var(--text-muted);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
}}

/* ── Universal Contrast & Dark Mode Fixes ── */
p, span, div, label, li, th, td, h1, h2, h3, h4, h5, h6 {{
    color: var(--text-primary);
}}
div[data-testid="stMarkdownContainer"] p,
div[data-testid="stMarkdownContainer"] span {{
    color: var(--text-primary);
}}
.stSelectbox label, .stSlider label, .stTextInput label {{
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    color: var(--text-secondary) !important;
}}
div[data-baseweb="select"] {{
    background-color: var(--bg-card) !important;
    border-color: var(--border) !important;
}}
div[data-baseweb="select"] div {{
    color: var(--text-primary) !important;
}}
div[data-baseweb="popover"], div[data-baseweb="menu"], ul[role="listbox"] {{
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
}}
/* Tooltips (st.help / help= on buttons) use Streamlit's light-theme surface; without this
   the dark theme gets light text on a light box. */
[data-testid="stTooltipContent"],
[data-testid="stTooltipContent"] > div {{
    background-color: var(--bg-card) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
}}
[data-testid="stTooltipContent"] p, [data-testid="stTooltipContent"] span {{
    color: var(--text-primary) !important;
}}
li[role="option"] {{
    background-color: var(--bg-card) !important;
    color: var(--text-primary) !important;
}}
li[role="option"]:hover, li[role="option"][aria-selected="true"] {{
    background-color: var(--bg-subtle) !important;
    color: var(--navy) !important;
}}
input[type="text"], input[type="number"], textarea {{
    background-color: var(--bg-card) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border) !important;
}}

/* ── Top navigation (brand | page buttons | action icons) ── */
.st-key-hp_navbar {{
    container-type: inline-size;
    container-name: hpnav;
    margin-bottom: 2px;
}}
.st-key-hp_navbar [data-testid="stHorizontalBlock"] {{
    flex-wrap: nowrap !important;
    align-items: center !important;
    gap: 2px 4px !important;
}}
.st-key-hp_navbar [data-testid="stColumn"] {{
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: 0 !important;
}}
.st-key-hp_navbar [data-testid="stColumn"]:nth-child(1) {{ margin-right: auto; }}
.st-key-hp_navbar [data-testid="stColumn"]:nth-child(8) {{ margin-left: auto; }}
.st-key-hp_navbar [data-testid="stElementContainer"] {{ width: auto !important; }}

div[class*="st-key-nav_"] button {{
    background: transparent !important;
    border: none !important;
    border-radius: 0 !important;
    padding: 8px 12px !important;
    font-size: 0.84rem !important;
    font-weight: 500 !important;
    color: var(--text-secondary) !important;
    cursor: pointer !important;
    border-bottom: 2px solid transparent !important;
    transition: color 140ms ease, border-color 140ms ease !important;
    white-space: nowrap !important;
    width: auto !important;
    text-align: center !important;
    line-height: 1.25 !important;
    min-height: 40px !important;
    box-shadow: none !important;
}}
div[class*="st-key-nav_"] button:hover {{
    color: var(--navy) !important;
    border-bottom: 2px solid var(--border-accent) !important;
    background: transparent !important;
    box-shadow: none !important;
}}
div[class*="st-key-nav_"] button [data-testid="stMarkdownContainer"] {{
    overflow: visible !important; text-overflow: clip !important; white-space: inherit !important;
}}
div[class*="st-key-nav_"] button p {{
    color: inherit !important;
    font-size: inherit !important;
    font-weight: inherit !important;
    margin: 0 !important;
    white-space: inherit !important;
    overflow: visible !important;
    text-overflow: clip !important;
}}
{_ACTIVE_NAV_CSS}

/* Narrow containers (tablet, phone, or desktop with the sidebar open): two-row nav */
@container hpnav (max-width: 1060px) {{
    .st-key-hp_navbar [data-testid="stHorizontalBlock"] {{ flex-wrap: wrap !important; }}
    .st-key-hp_navbar [data-testid="stColumn"]:nth-child(1) {{
        order: 0; margin-right: 0; flex: 1 1 calc(100% - 90px) !important;
    }}
    .st-key-hp_navbar [data-testid="stColumn"]:nth-child(8),
    .st-key-hp_navbar [data-testid="stColumn"]:nth-child(9) {{ order: 1; margin-left: 0; }}
    .st-key-hp_navbar [data-testid="stColumn"]:nth-child(n+2):nth-child(-n+7) {{
        order: 2; flex: 1 1 auto !important;
    }}
    .st-key-hp_navbar [data-testid="stColumn"]:nth-child(n+2):nth-child(-n+7) [data-testid="stElementContainer"],
    .st-key-hp_navbar [data-testid="stColumn"]:nth-child(n+2):nth-child(-n+7) [data-testid="stButton"] {{
        width: 100% !important;
    }}
    .st-key-hp_navbar div[class*="st-key-nav_"] button {{
        width: 100% !important; padding: 8px 6px !important; font-size: 0.8rem !important;
    }}
}}
/* Phone: 3 x 2 grid, labels may wrap onto two lines instead of being cut off */
@container hpnav (max-width: 640px) {{
    .st-key-hp_navbar [data-testid="stColumn"]:nth-child(n+2):nth-child(-n+7) {{
        flex: 1 1 calc(33.333% - 4px) !important; min-width: 0 !important;
    }}
    .st-key-hp_navbar div[class*="st-key-nav_"] button {{
        white-space: normal !important; min-height: 46px !important; padding: 6px 4px !important;
    }}
}}

/* ── Top Nav Action Buttons: Chat & Theme Toggles (icon-only, label kept for screen readers) ── */
div[class*="st-key-chat_toggle_btn"],
div[class*="st-key-theme_toggle_btn"] {{
    display: flex !important;
    justify-content: center !important;
    align-items: center !important;
}}
div[class*="st-key-chat_toggle_btn"] button,
div[class*="st-key-theme_toggle_btn"] button {{
    width: 38px !important;
    height: 38px !important;
    min-width: 38px !important;
    max-width: 38px !important;
    border-radius: 50% !important;
    padding: 0 !important;
    margin: 0 auto !important;
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-accent) !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.06) !important;
    cursor: pointer !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    transition: border-color 140ms ease, background-color 140ms ease !important;
    color: transparent !important;
    background-repeat: no-repeat !important;
    background-position: center !important;
    background-size: 18px 18px !important;
    position: relative !important;
}}
div[class*="st-key-chat_toggle_btn"] button {{
    background-image: url("{_CHAT_NAV_ICON_SVG}") !important;
}}
div[class*="st-key-theme_toggle_btn"] button {{
    background-image: url("{_THEME_ICON_SVG}") !important;
}}
div[class*="st-key-chat_toggle_btn"] button:hover,
div[class*="st-key-theme_toggle_btn"] button:hover {{
    border-color: var(--navy) !important;
    background-color: var(--bg-subtle) !important;
}}
/* visually hide the label text but keep it in the accessibility tree */
div[class*="st-key-chat_toggle_btn"] button > *,
div[class*="st-key-theme_toggle_btn"] button > * {{
    position: absolute !important; width: 1px !important; height: 1px !important;
    margin: -1px !important; padding: 0 !important; overflow: hidden !important;
    clip: rect(0 0 0 0) !important; white-space: nowrap !important; border: 0 !important;
}}

/* ── Keyboard focus: visible ring on every interactive control ── */
.stApp button:focus-visible,
.stApp a:focus-visible,
.stApp summary:focus-visible,
.stApp [role="tab"]:focus-visible,
.stApp [role="radio"]:focus-visible,
.stApp [role="option"]:focus-visible,
.stApp [data-baseweb="select"] > div:focus-within,
.stApp [data-baseweb="input"]:focus-within,
.stApp input:focus-visible,
.stApp textarea:focus-visible,
.stApp [role="slider"]:focus-visible {{
    outline: 2px solid var(--navy) !important;
    outline-offset: 2px !important;
    box-shadow: 0 0 0 4px rgba(26, 58, 92, 0.18) !important;
}}
.stApp [role="slider"]:focus-visible {{ border-radius: 50% !important; }}
div[class*="st-key-nav_"] button:focus:not(:focus-visible) {{ outline: none !important; box-shadow: none !important; }}

/* ── ChatGPT-Style Slide-Out Chatbot Sidebar ── */
.hp-chat-sidebar-backdrop {{
    position: fixed !important;
    top: 0 !important;
    left: 0 !important;
    width: 100vw !important;
    height: 100vh !important;
    background: rgba(0, 0, 0, 0.35) !important;
    z-index: 999990 !important;
    backdrop-filter: blur(2px) !important;
    pointer-events: none !important;
}}

div[class*="st-key-chat_sidebar_panel"],
.hp-chat-sidebar-panel {{
    position: fixed !important;
    top: 0 !important;
    right: 0 !important;
    width: 440px !important;
    max-width: 100vw !important;
    height: 100vh !important;
    height: 100dvh !important;
    background-color: var(--bg-card) !important;
    border-left: 1px solid var(--border) !important;
    box-shadow: -8px 0 32px rgba(0, 0, 0, 0.30) !important;
    z-index: 999999 !important;
    display: flex !important;
    flex-direction: column !important;
    gap: 8px !important;
    padding: 16px 18px calc(16px + env(safe-area-inset-bottom, 0px)) !important;
    animation: hpSlideInRight 0.22s cubic-bezier(0.16, 1, 0.3, 1) forwards !important;
    overflow: hidden !important;
    overscroll-behavior: contain;
}}
/* header / suggestions / form keep their size; the message list takes the remaining height,
   so the input box is always on screen (also above the phone keyboard area) */
div[class*="st-key-chat_sidebar_panel"] > [data-testid="stLayoutWrapper"],
div[class*="st-key-chat_sidebar_panel"] > [data-testid="stElementContainer"] {{ flex: 0 0 auto; min-width: 0; }}
div[class*="st-key-chat_sidebar_panel"] > [data-testid="stLayoutWrapper"]:has(> [data-testid="stVerticalBlock"]) {{
    flex: 1 1 200px; min-height: 140px; display: flex; flex-direction: column;
}}
div[class*="st-key-chat_sidebar_panel"] > [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"] {{
    flex: 1 1 auto; height: auto !important; max-height: none !important; min-height: 0;
    overflow-y: auto !important; overscroll-behavior: contain;
}}
div[class*="st-key-chat_sidebar_panel"] [data-testid="stExpanderDetails"] {{
    max-height: 34vh; overflow-y: auto; overscroll-behavior: contain;
}}
div[class*="st-key-chat_sidebar_panel"] div[data-testid="stExpander"] {{ margin-top: 4px !important; margin-bottom: 4px !important; }}
div[class*="st-key-chat_sidebar_panel"] [data-testid="stHorizontalBlock"] {{ flex-wrap: nowrap !important; gap: 8px !important; }}
div[class*="st-key-chat_sidebar_panel"] [data-testid="stColumn"] {{ min-width: 0 !important; }}
div[class*="st-key-chat_sidebar_panel"] [data-testid="stForm"] {{ border: none !important; padding: 0 !important; }}
div[class*="st-key-chat_sidebar_panel"] [data-testid="stChatMessage"] {{ overflow-wrap: break-word; min-width: 0; }}
div[class*="st-key-chat_sidebar_panel"] .katex-display {{ overflow-x: auto; overflow-y: hidden; }}
@media (max-width: 640px) {{
    div[class*="st-key-chat_sidebar_panel"] {{ width: 100vw !important; border-left: none !important; padding: 12px 12px calc(12px + env(safe-area-inset-bottom, 0px)) !important; }}
    div[class*="st-key-chat_sidebar_panel"] input {{ font-size: 16px !important; }}   /* avoids iOS zoom-on-focus */
    .st-key-chat_sidebar_close_btn button {{ width: 40px !important; height: 40px !important; min-width: 40px !important; }}
    /* background page must not scroll while the full-screen assistant is open */
    .stApp:has([class*="st-key-chat_sidebar_panel"]) [data-testid="stMain"] {{ overflow: hidden !important; }}
}}

@keyframes hpSlideInRight {{
    from {{
        transform: translateX(100%);
    }}
    to {{
        transform: translateX(0);
    }}
}}

.st-key-chat_sidebar_close_btn button {{
    width: 34px !important;
    height: 34px !important;
    min-width: 34px !important;
    border-radius: 6px !important;
    padding: 0 !important;
    background: var(--bg-subtle) !important;
    border: 1px solid var(--border) !important;
    color: var(--text-primary) !important;
    font-size: 0.92rem !important;
    cursor: pointer !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    transition: all 140ms ease !important;
}}
.st-key-chat_sidebar_close_btn button:hover {{
    background: var(--border) !important;
    color: var(--navy) !important;
}}

div[class*="st-key-chat_sidebar_panel"] div[data-testid="stChatMessage"],
.hp-chat-sidebar-panel div[data-testid="stChatMessage"] {{
    background-color: var(--bg-subtle) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    padding: 10px 12px !important;
    margin-bottom: 8px !important;
}}

div[class*="st-key-chat_pill_"] button {{
    background: var(--bg-subtle) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
    padding: 6px 12px !important;
    font-size: 0.8rem !important;
    color: var(--text-secondary) !important;
    text-align: left !important;
    line-height: 1.25 !important;
    margin: 2px 0 !important;
    box-shadow: none !important;
}}
div[class*="st-key-chat_pill_"] button:hover {{
    border-color: var(--navy) !important;
    color: var(--navy) !important;
    background: var(--bg-card) !important;
}}

div[data-testid="stFormSubmitButton"] button {{
    background-color: var(--navy) !important;
    color: var(--on-navy) !important;
    border: none !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    padding: 7px 12px !important;
    border-radius: 6px !important;
}}
div[data-testid="stFormSubmitButton"] button:hover {{
    background-color: var(--navy-dark) !important;
    color: var(--on-navy) !important;
}}
div[data-testid="stFormSubmitButton"] button p {{
    color: var(--on-navy) !important;
}}

/* ── Diagnostic Expander: Clean Horizontal Alignment & No Text Overlap ── */
div[data-testid="stExpander"] {{
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
    background: var(--bg-card) !important;
    margin-top: 14px !important;
    margin-bottom: 12px !important;
    overflow: hidden !important;
}}

div[data-testid="stExpander"] details summary {{
    list-style: none !important;
    display: flex !important;
    flex-direction: row !important;
    align-items: center !important;
    padding: 11px 16px !important;
    cursor: pointer !important;
    font-size: 0.86rem !important;
    font-weight: 600 !important;
    color: var(--text-primary) !important;
    background-color: var(--bg-card) !important;
    transition: background-color 140ms ease !important;
    user-select: none !important;
}}

div[data-testid="stExpander"] details summary::-webkit-details-marker {{
    display: none !important;
}}

div[data-testid="stExpander"] details summary span[data-testid="stExpanderIcon"],
div[data-testid="stExpander"] details summary [data-testid="stIconMaterial"],
div[data-testid="stExpander"] details summary svg {{
    display: none !important;
    visibility: hidden !important;
    width: 0 !important;
    height: 0 !important;
    font-size: 0 !important;
    opacity: 0 !important;
}}

/* Hide any leading span that contains icon text such as _arrow_right */
div[data-testid="stExpander"] details summary > span:first-child:not(:last-child) {{
    display: none !important;
    visibility: hidden !important;
    width: 0 !important;
    height: 0 !important;
    font-size: 0 !important;
}}

div[data-testid="stExpander"] details summary::before {{
    content: "\\25B6" !important;
    font-size: 0.70rem !important;
    color: var(--text-muted) !important;
    margin-right: 10px !important;
    display: inline-block !important;
    line-height: 1 !important;
    flex-shrink: 0 !important;
    transition: transform 140ms ease, color 140ms ease !important;
}}

div[data-testid="stExpander"] details[open] summary::before {{
    content: "\\25BC" !important;
    color: var(--navy) !important;
}}

div[data-testid="stExpander"] details summary:hover {{
    background-color: var(--bg-subtle) !important;
}}

div[data-testid="stExpander"] details summary:hover::before {{
    color: var(--navy) !important;
}}

div[data-testid="stExpander"] details summary p {{
    margin: 0 !important;
    padding: 0 !important;
    display: inline-block !important;
    font-size: 0.86rem !important;
    font-weight: 600 !important;
    color: var(--text-primary) !important;
    line-height: 1.2 !important;
}}

div[data-testid="stExpander"] details[open] summary {{
    border-bottom: 1px solid var(--border) !important;
}}

div[data-testid="stExpander"] div[data-testid="stExpanderDetails"] {{
    padding: 12px 16px !important;
}}
div[data-testid="stExpander"] div[data-testid="stExpanderDetails"] [data-testid="stMarkdownContainer"] p,
div[data-testid="stExpander"] div[data-testid="stExpanderDetails"] [data-testid="stMarkdownContainer"] li {{
    font-size: 0.84rem !important; line-height: 1.55 !important; color: var(--text-secondary) !important;
}}
/* ── Shared widgets: metrics, tabs, captions, downloads, selects ── */
[data-testid="stMetric"] {{
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 10px 14px;
}}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p, [data-testid="stMetricLabel"] div {{
    font-size: 0.78rem !important;
    color: var(--text-muted) !important;
    font-weight: 600 !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
}}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div {{
    font-size: 1.35rem !important;
    font-weight: 700 !important;
    color: var(--text-primary) !important;
    letter-spacing: -0.02em;
}}
[data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid var(--border); }}
button[role="tab"] {{ padding: 10px 14px !important; }}
button[role="tab"] p {{ color: var(--text-secondary) !important; font-weight: 600 !important; font-size: 0.88rem !important; }}
button[role="tab"][aria-selected="true"] p {{ color: var(--navy) !important; }}
[data-baseweb="tab-highlight"] {{ background-color: var(--navy) !important; }}
[data-baseweb="tab-border"] {{ background-color: var(--border) !important; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{
    color: var(--text-muted) !important;
    font-size: 0.8rem !important;
    line-height: 1.5 !important;
}}
[data-testid="stDownloadButton"] button,
div[class*="st-key-chat_sidebar_clear_btn"] button {{
    background: var(--bg-card) !important;
    border: 1px solid var(--border-accent) !important;
    border-radius: 6px !important;
    box-shadow: none !important;
}}
[data-testid="stDownloadButton"] button p,
div[class*="st-key-chat_sidebar_clear_btn"] button p {{ color: var(--text-primary) !important; font-size: 0.84rem !important; }}
[data-testid="stDownloadButton"] button:hover,
div[class*="st-key-chat_sidebar_clear_btn"] button:hover {{ border-color: var(--navy) !important; background: var(--bg-subtle) !important; }}
div[data-baseweb="select"] > div {{
    background-color: var(--bg-card) !important;
    border-color: var(--border-accent) !important;
}}
[data-testid="stSelectbox"] svg, [data-baseweb="select"] svg {{ fill: var(--text-secondary) !important; }}
/* Streamlit >= 1.4x selectbox (react-aria combobox) + its dropdown */
[data-testid="stSelectbox"] [role="group"] {{
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-accent) !important;
    border-radius: 6px !important;
}}
[data-testid="stSelectbox"] input {{ color: var(--text-primary) !important; background-color: transparent !important; border: none !important; }}
[data-testid="stSelectbox"] button, [data-testid="stSelectbox"] button svg {{ color: var(--text-secondary) !important; }}
[data-testid="stSelectboxVirtualDropdown"], [role="listbox"] {{
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-accent) !important;
    border-radius: 6px !important;
}}
[role="option"] {{ color: var(--text-primary) !important; background-color: transparent !important; }}
[role="option"] * {{ color: inherit !important; }}
[role="option"]:hover, [role="option"][aria-selected="true"], [role="option"][data-focused="true"], [role="option"][data-focus-visible="true"] {{
    background-color: var(--bg-subtle) !important; color: var(--navy) !important;
}}
[data-testid="stRadio"] label p {{ font-size: 0.86rem !important; }}
[data-testid="stSlider"] label p {{ font-size: 0.82rem !important; }}
[data-testid="stAlert"] {{ border-radius: 6px !important; }}
[data-testid="stAlert"] p {{ font-size: 0.86rem !important; }}
[data-testid="stDataFrame"] {{ border: 1px solid var(--border); border-radius: 6px; overflow: hidden; }}
[data-testid="stPlotlyChart"] {{ max-width: 100%; overflow: hidden; }}
/* never let a wide chart/table push the page sideways */
[data-testid="stMain"], section.main {{ overflow-x: hidden; }}
[data-testid="stMarkdownContainer"] {{ overflow-wrap: break-word; }}
[data-testid="stMarkdownContainer"] table {{ display: block; overflow-x: auto; max-width: 100%; }}
[data-testid="stMarkdownContainer"] th, [data-testid="stMarkdownContainer"] td {{ white-space: nowrap; }}
.hp-kpi-card, .hp-pred-card {{ overflow-wrap: break-word; }}
{_DARK_EXTRA_CSS}

/* ── Equal-height KPI / metric cards within a row ── */
div[data-testid="stHorizontalBlock"]:has(.hp-kpi-card),
div[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) {{ align-items: stretch !important; }}
div[data-testid="stColumn"]:has(.hp-kpi-card),
div[data-testid="stColumn"]:has([data-testid="stMetric"]) {{ display: flex; flex-direction: column; }}
div[data-testid="stColumn"]:has(.hp-kpi-card) > div[data-testid="stVerticalBlock"],
div[data-testid="stColumn"]:has([data-testid="stMetric"]) > div[data-testid="stVerticalBlock"] {{ flex: 1 1 auto; }}
div[data-testid="stColumn"]:has(.hp-kpi-card) [data-testid="stElementContainer"],
div[data-testid="stColumn"]:has(.hp-kpi-card) [data-testid="stMarkdown"],
div[data-testid="stColumn"]:has(.hp-kpi-card) [data-testid="stMarkdown"] > div,
div[data-testid="stColumn"]:has(.hp-kpi-card) [data-testid="stMarkdownContainer"],
div[data-testid="stColumn"]:has([data-testid="stMetric"]) [data-testid="stElementContainer"] {{
    flex: 1 1 auto; display: flex !important; flex-direction: column; align-items: stretch !important; width: 100%;
}}
div[data-testid="stColumn"]:has(.hp-kpi-card) .hp-kpi-card,
div[data-testid="stColumn"]:has([data-testid="stMetric"]) [data-testid="stMetric"] {{ flex: 1 1 auto; }}

/* ── Responsive ── */
@media (min-width: 641px) and (max-width: 1000px) {{
    /* six KPI cards: 3 per row on tablets */
    div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"]:nth-child(6) .hp-kpi-card) {{ flex-wrap: wrap !important; row-gap: 12px !important; }}
    div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"]:nth-child(6) .hp-kpi-card) > div[data-testid="stColumn"] {{
        flex: 1 1 calc(33.333% - 12px) !important; min-width: calc(33.333% - 12px) !important;
    }}
}}
@media (max-width: 640px) {{
    .block-container {{ padding-left: 0.9rem !important; padding-right: 0.9rem !important; }}
    /* KPI cards and metrics: two per row on phones (Streamlit would stack them one per row) */
    div[data-testid="stHorizontalBlock"]:has(.hp-kpi-card),
    div[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) {{ flex-wrap: wrap !important; gap: 10px !important; }}
    div[data-testid="stHorizontalBlock"]:has(.hp-kpi-card) > div[data-testid="stColumn"],
    div[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > div[data-testid="stColumn"] {{
        flex: 1 1 calc(50% - 10px) !important; min-width: calc(50% - 10px) !important; width: calc(50% - 10px) !important;
    }}
    .hp-kpi-value {{ font-size: 1.2rem; }}
    .hp-page-header {{ padding: 10px 0 10px 0; margin-bottom: 14px; }}
    .hp-page-header-text .page-title {{ font-size: 1.05rem; }}
    .hp-pred-value {{ font-size: 2rem; }}
    .hp-footer {{ flex-direction: column; align-items: flex-start; }}
    /* charts: let vertical swipes scroll the page instead of being captured as a drag */
    [data-testid="stPlotlyChart"] .nsewdrag, [data-testid="stPlotlyChart"] .draglayer * {{ touch-action: pan-y !important; }}
    [data-testid="stSidebar"] {{ max-width: 88vw; }}
}}

/* ── Reduced motion ── */
@media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{
        transition: none !important;
        animation: none !important;
        scroll-behavior: auto !important;
    }}
}}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def oni_to_phase(oni: float) -> str:
    """5-tier ENSO intensity label from ONI. NOAA convention: weak 0.5-0.9, moderate 1.0-1.4,
    strong >= 1.5 (same for La Nina with negative values); weak and moderate are merged here."""
    if pd.isna(oni):
        return "Neutral"
    try:
        val = float(oni)
    except (ValueError, TypeError):
        return "Neutral"
    if val >= 1.5:
        return "Strong El Niño"
    elif val >= 0.5:
        return "Weak–Moderate El Niño"
    elif val <= -1.5:
        return "Strong La Niña"
    elif val <= -0.5:
        return "Weak–Moderate La Niña"
    else:
        return "Neutral"


def deficit_risk(deficit_pct: float):
    """
    Return (category, color_hex, level_int, description) from deficit percentage.
    Positive deficit = below-normal inflow.
    """
    if deficit_pct is None or pd.isna(deficit_pct):
        return ("N/A", _TEXT_MUT, -1, "No prediction available.")
    if deficit_pct < 0:
        return ("Surplus", _FOREST, 0, "Above-normal inflow expected.")
    elif deficit_pct < 20:
        return ("Low Risk", _FOREST, 1, "Inflow within 20% of normal.")
    elif deficit_pct < 40:
        return ("Moderate Risk", _RISK_MOD, 2, "Inflow moderately below normal.")
    elif deficit_pct < 60:
        return ("High Risk", _RISK_HIGH, 3, "Significant inflow shortfall likely.")
    else:
        return ("Severe Risk", _CRIMSON, 4, "Severe deficit — critical hydropower risk.")


HIGH_RISK_PCT = 40.0   # deficit_risk(): "High Risk" starts here (levels 3-4)


def _test_info(pred_df):
    """(range_text, n_rows) of the out-of-sample 'test' split in predictions.csv."""
    if pred_df is None or "split" not in pred_df.columns:
        return None, 0
    t = pred_df[pred_df["split"] == "test"]
    if t.empty:
        return None, 0
    return f"{t['date'].min():%b %Y} – {t['date'].max():%b %Y}", len(t)


def _svr_metrics(metrics_df):
    """First SVR row of metrics.csv (a Series) or None."""
    if metrics_df is None or metrics_df.empty or "model" not in metrics_df.columns:
        return None
    rows = metrics_df[metrics_df["model"].astype(str).str.contains("SVR", case=False, na=False)]
    return None if rows.empty else rows.iloc[0]


def _add_pred_traces(fig, d, markers=False):
    """Actual + SVR traces; train/val rows are in-sample (final model is refit on them)."""
    mode = "lines+markers" if markers else "lines"
    fig.add_trace(go.Scatter(
        x=d["date"], y=d[TARGET_COL], mode=mode, name="Actual (next-month deficit)",
        line=dict(color=_NAVY, width=2), marker=dict(size=4),
    ))
    if "svr_pred" not in d.columns:
        return
    if "split" in d.columns:
        parts = [("SVR fit — in-sample (train+val)", d["split"] != "test", "dot"),
                 ("SVR forecast — out-of-sample (test)", d["split"] == "test", "solid")]
    else:
        parts = [("SVR predicted", slice(None), "dot")]
    for name, mask, dash in parts:
        s = d[mask]
        if len(s):
            fig.add_trace(go.Scatter(
                x=s["date"], y=s["svr_pred"], mode=mode, name=name,
                line=dict(color=_SAFFRON, width=1.8, dash=dash),
                marker=dict(size=4, symbol="diamond"),
            ))


def _add_interval_band(fig, d, half_width: float):
    """Subtle 80% split-conformal band (svr_pred +/- half-width) around the out-of-sample (test) forecast only."""
    if "split" not in d.columns or "svr_pred" not in d.columns:
        return False
    s = d[d["split"] == "test"]
    if s.empty:
        return False
    fig.add_trace(go.Scatter(x=s["date"], y=s["svr_pred"] + half_width, mode="lines", line=dict(width=0),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=s["date"], y=s["svr_pred"] - half_width, mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor="rgba(240,180,93,0.16)" if is_dark else "rgba(199,136,42,0.16)",
                             hoverinfo="skip", name="SVR 80% interval"))
    return True


def add_trendline(fig: go.Figure, x_data, y_data, color: str = "#999999", name: str = "Trend") -> go.Figure:
    """Add a vectorized OLS trendline to an existing Plotly figure."""
    try:
        x_clean = pd.to_numeric(pd.Series(x_data), errors="coerce").to_numpy()
        y_clean = pd.to_numeric(pd.Series(y_data), errors="coerce").to_numpy()
        mask = np.isfinite(x_clean) & np.isfinite(y_clean)
        if mask.sum() >= 3:
            xf = x_clean[mask]
            yf = y_clean[mask]
            m, b = np.polyfit(xf, yf, 1)
            x_line = np.linspace(xf.min(), xf.max(), 50)
            fig.add_trace(go.Scatter(
                x=x_line, y=m * x_line + b,
                mode="lines",
                line=dict(color=color, width=1.5, dash="dot"),
                name=name,
                showlegend=True,
                hoverinfo="skip",
            ))
    except Exception:
        pass
    return fig


def _chart_layout(height: int = 360) -> dict:
    """Return common plotly layout kwargs for the current theme (readable in light and dark)."""
    grid = "#30363d" if is_dark else "#e3e8ee"
    axis = dict(
        gridcolor=grid,
        zerolinecolor=grid,
        linecolor=_BORDER_ACC,
        tickfont=dict(size=11, color=_TEXT_SEC),
        title_font=dict(size=12, color=_TEXT_SEC),
        automargin=True,
    )
    return dict(
        template="plotly_dark" if is_dark else "plotly_white",
        paper_bgcolor=_BG_CARD,
        plot_bgcolor="#1c2128" if is_dark else "#f8f9fa",
        height=height,
        font=dict(family="Inter, Segoe UI, Arial, sans-serif", size=12, color=_TEXT_SEC),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
            borderwidth=0,
            font=dict(size=11, color=_TEXT_SEC),
        ),
        margin=dict(l=48, r=16, t=44, b=44),
        xaxis=dict(axis),
        yaxis=dict(axis),
        hoverlabel=dict(bgcolor=_BG_CARD, bordercolor=_BORDER_ACC, font=dict(size=12, color=_TEXT_PRI)),
        modebar=dict(bgcolor="rgba(0,0,0,0)", color=_TEXT_MUT, activecolor=_NAVY),
    )


_PLOT_CONFIG = {"displayModeBar": False, "displaylogo": False, "scrollZoom": False, "responsive": True}


def _plot(fig: go.Figure, alt: str = ""):
    """Render a figure with our own (theme-aware) template; theme=None stops Streamlit re-skinning it."""
    st.plotly_chart(fig, width="stretch", theme=None, config=_PLOT_CONFIG, alt=alt or None)


# ============================================================
# DATA LOADERS
# ============================================================

@st.cache_data(show_spinner=False, ttl=60)
def load_data():
    if not os.path.exists(DATA_OUT_PATH):
        return None
    try:
        df = pd.read_csv(DATA_OUT_PATH, parse_dates=["date"])
        return df.sort_values("date").reset_index(drop=True)
    except Exception:
        return None   # pages show a friendly "data not available" message


@st.cache_data(show_spinner=False, ttl=60)
def load_predictions():
    if not os.path.exists(PRED_PATH):
        return None
    try:
        df = pd.read_csv(PRED_PATH, parse_dates=["date"])
        return df.sort_values("date").reset_index(drop=True)
    except Exception:
        return None


@st.cache_data(show_spinner=False, ttl=60)
def load_metrics():
    if not os.path.exists(METRICS_PATH):
        return None
    try:
        return pd.read_csv(METRICS_PATH)
    except Exception:
        return None


@st.cache_data(show_spinner=False, ttl=60)
def load_ablation():
    path = os.path.join(BASE_DIR, "models", "ablation.csv")
    if not os.path.exists(path):
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


@st.cache_data(show_spinner=False, ttl=60)
def load_eval_csv(fname: str, models_dir: str = MODELS_DIR):
    """An evaluation.py output table (metrics_ci.csv, lead_time.csv, ...) or None if missing/unreadable."""
    path = os.path.join(models_dir, fname)
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path)
        return None if df.empty else df
    except Exception:
        return None


@st.cache_data(show_spinner=False, ttl=60)
def load_conformal(models_dir: str = MODELS_DIR):
    """conformal.json (dict) or None if missing/unreadable/incomplete."""
    path = os.path.join(models_dir, "conformal.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            c = json.load(fh)
        for k in ("level_80_half_width", "level_90_half_width", "n_calibration"):
            c[k] = float(c[k])
        return c
    except Exception:
        return None


def _need_eval(what: str):
    """Friendly message for an evaluation.py output that is not on disk."""
    st.info(f"{what} not available. Run `python evaluation.py` first to generate it.")


@st.cache_resource(show_spinner=False, ttl=60)
def load_model():
    if not os.path.exists(SVR_MODEL_PATH) or not os.path.exists(SCALER_PATH):
        return None, None
    try:
        model = joblib.load(SVR_MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
    except Exception:
        return None, None
    return model, scaler

# ============================================================
# UI COMPONENTS
# ============================================================

def render_navbar():
    """Top navigation bar — single authoritative navigation bar across the site."""
    curr = st.session_state.get("current_page", "Overview")

    # The keyed container lets CSS turn the bar into a one-row (wide) or two-row (narrow) layout
    # with container queries, so nav labels are never truncated.
    with st.container(key="hp_navbar"):
        # Layout: brand + 6 nav buttons + chat action + theme action
        cols = st.columns([2.2, 1.0, 1.1, 1.5, 1.4, 1.4, 1.2, 0.45, 0.45], vertical_alignment="center")

        with cols[0]:
            st.markdown(f"""
        <div class="hp-navbar-brand" style="padding:2px 0;">
            <span class="brand-main">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="{_NAVY}"
                     stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                    <path d="M2 12c2.5-3 5-3 7.5 0s5 3 7.5 0 5-3 7-0.5"></path>
                </svg>
                HydroPulse-SVR
            </span>
            <span class="brand-sub">KRS BASIN RISK CONSOLE</span>
        </div>""", unsafe_allow_html=True)

        for i, page_name in enumerate(PAGES):
            with cols[1 + i]:
                if st.button(page_name, key=NAV_KEYS[page_name], width="stretch",
                             help=None if page_name == curr else f"Go to {page_name}"):
                    st.session_state["current_page"] = page_name
                    st.session_state["top_nav_radio"] = page_name
                    st.rerun()

        with cols[7]:
            if st.button("Open or close the AI assistant", key="chat_toggle_btn", help="AI Assistant"):
                st.session_state["chat_open"] = not st.session_state.get("chat_open", False)
                st.rerun()

        with cols[8]:
            _to = "light" if is_dark else "dark"
            if st.button(f"Switch to {_to} theme", key="theme_toggle_btn", help=f"Switch to {_to} theme"):
                toggle_theme()
                st.rerun()

    st.markdown(
        f'<hr style="margin:0 0 12px 0; border:none; border-top:1px solid {_BORDER};">',
        unsafe_allow_html=True,
    )


def render_page_header(title: str, description: str):
    st.markdown(f"""<div class="hp-page-header">
    <div class="hp-page-header-accent"></div>
    <div class="hp-page-header-text">
        <p class="page-title">{title}</p>
        <p class="page-desc">{description}</p>
    </div>
</div>""", unsafe_allow_html=True)


def kpi_card(label: str, value: str, subtext: str, accent_color: str) -> str:
    return f"""<div class="hp-kpi-card">
    <div class="hp-kpi-accent" style="background:{accent_color};"></div>
    <div class="hp-kpi-body">
        <div class="hp-kpi-label">{label}</div>
        <div class="hp-kpi-value">{value}</div>
        <div class="hp-kpi-sub">{subtext}</div>
    </div>
</div>"""


def section_title(text: str):
    st.markdown(f'<div class="hp-section-title">{text}</div>', unsafe_allow_html=True)


def render_project_presentation_header():
    """Renders the Somaiya institutional project header on the first page (Dashboard Overview)."""
    logo_left_path = os.path.join(BASE_DIR, "assets", "somaiya_logo.png")
    logo_right_path = os.path.join(BASE_DIR, "assets", "somaiya_trust_logo.png")

    b64_left = ""
    b64_right = ""
    if os.path.exists(logo_left_path):
        with open(logo_left_path, "rb") as f:
            b64_left = base64.b64encode(f.read()).decode("ascii")
    if os.path.exists(logo_right_path):
        with open(logo_right_path, "rb") as f:
            b64_right = base64.b64encode(f.read()).decode("ascii")

    html_code = (
        '<div class="hp-proj">'
        '<div class="hp-proj-grid">'
        '<div class="hp-proj-logo hp-proj-logo-l">'
        f'<img src="data:image/png;base64,{b64_left}" alt="Somaiya Vidyavihar logo" />'
        '</div>'
        '<div class="hp-proj-text">'
        '<div class="hp-proj-title">'
        'Project 43: Machine Learning Approach for Predicting Hydropower Generation Deficits during El Niño Years using Support Vector Regression.'
        '</div>'
        '<div class="hp-proj-guide">'
        'Guide Name: <span>Dr. Milind Nemade</span>'
        '</div>'
        '<div class="hp-proj-team">'
        '<span>1. Kinjal Joshi – Roll No. 60</span>'
        '<span class="hp-dot" aria-hidden="true">•</span>'
        '<span>2. Garvit Kanani – Roll No. 61</span>'
        '<span class="hp-dot" aria-hidden="true">•</span>'
        '<span>3. Raj Vitmal – Roll No. 71</span>'
        '</div>'
        '</div>'
        '<div class="hp-proj-logo hp-proj-logo-r">'
        f'<img src="data:image/png;base64,{b64_right}" alt="Somaiya Trust logo" />'
        '</div>'
        '</div>'
        '</div>'
    )
    if hasattr(st, "html"):
        st.html(html_code)
    else:
        st.markdown(html_code, unsafe_allow_html=True)


# ============================================================
# PAGE: OVERVIEW
# ============================================================

def page_overview(df, pred_df, metrics_df):
    render_page_header(
        "Overview — KRS Inflow Deficit Dashboard",
        "Summary of El Niño signals, reservoir conditions, and SVR model predictions for KRS Basin."
    )

    # ── KPI Row ──
    if df is not None and not df.empty:
        latest = df.iloc[-1]
        oni_val = latest.get("ONI", np.nan)
        soi_val = latest.get("SOI", np.nan)
        rain_val = latest.get("rainfall_mm", np.nan)
        inflow_val = latest.get("inflow_mcm", np.nan)
        stor_val = latest.get("storage_pct_frl", np.nan)
        def_val = latest.get("deficit_pct", np.nan)

        oni_phase = oni_to_phase(oni_val) if not np.isnan(oni_val) else "N/A"
        oni_color = _CRIMSON if oni_val >= 0.5 else (_FOREST if oni_val <= -0.5 else _SAFFRON)
        latest_lbl = f"{latest['date']:%b %Y}"

        cols = st.columns(6)
        cards = [
            (cols[0], "ONI Index", f"{oni_val:+.2f}" if not np.isnan(oni_val) else "N/A",
             oni_phase, oni_color),
            (cols[1], "SOI Index", f"{soi_val:+.2f}" if not np.isnan(soi_val) else "N/A",
             "Atmospheric ENSO signal", _NAVY),
            (cols[2], "Rainfall", f"{rain_val:.0f} mm" if not np.isnan(rain_val) else "N/A",
             f"Latest month ({latest_lbl})", _NAVY),
            (cols[3], "Inflow", f"{inflow_val:.1f} MCM" if not np.isnan(inflow_val) else "N/A",
             "Reservoir inflow", _NAVY),
            (cols[4], "Storage", f"{stor_val:.1f}%" if not np.isnan(stor_val) else "N/A",
             "% of FRL", _SAFFRON),
            (cols[5], "Current Deficit", f"{def_val:.1f}%" if not np.isnan(def_val) else "N/A",
             "Inflow deficit this month", deficit_risk(def_val)[1] if not np.isnan(def_val) else _TEXT_MUT),
        ]
        for col, lbl, val, sub, color in cards:
            with col:
                st.markdown(kpi_card(lbl, val, sub, color), unsafe_allow_html=True)
    else:
        st.warning("Master data file not found. Run `data_pipeline.py` to generate data.")

    st.markdown('<div style="margin-top: 14px;"></div>', unsafe_allow_html=True)

    # ── Overview Chart ──
    if pred_df is not None and not pred_df.empty:
        section_title("Actual vs Predicted Inflow Deficit — Full Period")
        fig = go.Figure()
        _conf = load_conformal()
        _band = _add_interval_band(fig, pred_df, _conf["level_80_half_width"]) if _conf else False
        _add_pred_traces(fig, pred_df)
        fig.add_hline(y=0, line_dash="dash", line_color=_TEXT_MUT, line_width=1, opacity=0.5)
        fig.update_layout(
            **_chart_layout(340),
            hovermode="x unified",
            yaxis_title="Next-month deficit % (+ = shortfall)",
            xaxis_title="Forecast origin month<br>(target = following month)",
        )
        _plot(fig, "Line chart of actual next-month inflow deficit and SVR model fit and forecast over the full record"
                   + (", with a shaded 80 percent prediction interval around the out-of-sample forecast" if _band else ""))
        st.caption("Train/val rows are in-sample (the final model is refit on train+val); only the test split is out-of-sample."
                   + (" The shaded band is the approximate 80% prediction interval and covers the test forecast only." if _band else ""))
        if not _conf:
            st.caption("Prediction interval band not shown: `models/conformal.json` not found. Run `python evaluation.py` first.")

    # ── Model Technical Evaluation Table ──
    if metrics_df is not None and not metrics_df.empty:
        _t_rng, _t_n = _test_info(pred_df)
        _t_lbl = f"Held-Out Test Set: {_t_rng}, N={_t_n}" if _t_rng else "Held-Out Test Set"
        st.markdown(f'<div class="hp-section-title" style="margin-top: 18px;">Model Technical Evaluation ({_t_lbl})</div>', unsafe_allow_html=True)
        # Build display dataframe
        display_rows = []
        for _, row in metrics_df.iterrows():
            m_name = str(row.get("model", ""))
            is_svr = "SVR" in m_name
            display_rows.append({
                "Model": ("★ " if is_svr else "  ") + m_name,
                "RMSE": f"{float(row.get('RMSE', 0.0)):.2f}%",
                "MAE": f"{float(row.get('MAE', 0.0)):.2f}%",
                "R²": f"{float(row.get('R2', 0.0)):.3f}",
                "MBE": f"{float(row.get('MBE', 0.0)):+.2f}%",
                "Within ±10 pp": f"{float(row.get('within_10pct', 0.0))*100:.1f}%",
                "Within ±20 pp": f"{float(row.get('within_20pct', 0.0))*100:.1f}%",
            })
        eval_df = pd.DataFrame(display_rows)
        st.dataframe(eval_df, width="stretch", hide_index=True)
        st.caption("★ Operational model  |  Strict chronological split; all metrics are computed on the out-of-sample test split only. "
                   "MBE = mean(predicted − actual); ±N pp = absolute error within N percentage points of deficit.")

    render_footer()


# ============================================================
# PAGE: ENSO ANALYSIS
# ============================================================

def page_enso(df):
    render_page_header(
        "ENSO Analysis",
        "Oceanic Niño Index (ONI) and Southern Oscillation Index (SOI) trends for the KRS study period."
    )

    if df is None or df.empty:
        st.warning("Data not available. Run `data_pipeline.py` first.")
        render_footer()
        return

    # Sidebar year filter
    with st.sidebar:
        st.markdown(f'<div class="hp-section-title">Filters</div>', unsafe_allow_html=True)
        years = sorted(df["date"].dt.year.unique())
        year_range = st.slider(
            "Year range", int(years[0]), int(years[-1]),
            (int(years[0]), int(years[-1])), key="enso_year_slider"
        )

    dff = df[(df["date"].dt.year >= year_range[0]) & (df["date"].dt.year <= year_range[1])].copy()

    # ── ONI Timeline ──
    section_title("ONI Monthly Timeline")
    fig_oni = go.Figure()
    pos = dff[dff["ONI"] >= 0]
    neg = dff[dff["ONI"] < 0]
    fig_oni.add_trace(go.Bar(x=pos["date"], y=pos["ONI"], name="El Niño (+)", marker_color=ENSO_PHASE_COLORS["Weak–Moderate El Niño"]))
    fig_oni.add_trace(go.Bar(x=neg["date"], y=neg["ONI"], name="La Niña (−)", marker_color=ENSO_PHASE_COLORS["Weak–Moderate La Niña"]))
    fig_oni.add_hline(y=0.5, line_dash="dot", line_color=_SAFFRON, line_width=1.2,
                      annotation_text="El Niño threshold", annotation_position="top left",
                      annotation_font=dict(size=11, color=_TEXT_SEC), annotation_bgcolor=_BG_CARD)
    fig_oni.add_hline(y=-0.5, line_dash="dot", line_color=_NAVY, line_width=1.2,
                      annotation_text="La Niña threshold", annotation_position="bottom left",
                      annotation_font=dict(size=11, color=_TEXT_SEC), annotation_bgcolor=_BG_CARD)
    fig_oni.update_layout(**_chart_layout(300), barmode="overlay", hovermode="x unified",
                          yaxis_title="ONI (°C)", xaxis_title="Date")
    _plot(fig_oni, "Bar chart of monthly Oceanic Nino Index with El Nino and La Nina thresholds")

    col1, col2 = st.columns(2)

    # ── SOI bar ──
    with col1:
        section_title("SOI Monthly Distribution")
        fig_soi = go.Figure()
        fig_soi.add_trace(go.Bar(
            x=dff["date"], y=dff["SOI"],
            marker_color=[_CRIMSON if v < 0 else _FOREST for v in dff["SOI"]],  # negative SOI = El Niño-like (dry)
            name="SOI",
            showlegend=False,
        ))
        fig_soi.add_hline(y=0, line_color=_TEXT_MUT, line_width=1)
        fig_soi.update_layout(**_chart_layout(300), hovermode="x unified", yaxis_title="SOI", xaxis_title="Date")
        _plot(fig_soi, "Bar chart of monthly Southern Oscillation Index")

    # ── ONI vs Deficit scatter ──
    with col2:
        section_title("ONI vs Inflow Deficit (Scatter)")
        if "deficit_pct" in dff.columns:
            fig_sc = go.Figure()
            fig_sc.add_trace(go.Scatter(
                x=dff["ONI"], y=dff["deficit_pct"],
                mode="markers",
                marker=dict(
                    size=7, color=dff["ONI"],
                    colorscale="RdBu_r",
                    showscale=True,
                    colorbar=dict(title=dict(text="ONI", font=dict(size=11, color=_TEXT_SEC)), thickness=10, len=0.7,
                                  tickfont=dict(size=11, color=_TEXT_SEC)),
                    line=dict(width=0.5, color=_BORDER_ACC),
                ),
                name="Observations",
                text=dff["date"].dt.strftime("%b %Y"),
                hovertemplate="<b>%{text}</b><br>ONI: %{x:.2f}<br>Deficit: %{y:.1f}%<extra></extra>",
            ))
            fig_sc = add_trendline(fig_sc, dff["ONI"].values, dff["deficit_pct"].values, _SAFFRON, "OLS Trend")
            fig_sc.update_layout(**_chart_layout(300), xaxis_title="ONI (°C)", yaxis_title="Inflow Deficit (%)")
            _plot(fig_sc, "Scatter plot of ONI against inflow deficit with a linear trend line")

    # ── Phase summary ──
    section_title("ENSO Phase Frequency")
    dff["phase"] = dff["ONI"].apply(oni_to_phase)
    phase_cnt = dff["phase"].value_counts().reset_index()
    phase_cnt.columns = ["Phase", "Months"]
    phase_colors = ENSO_PHASE_COLORS
    fig_phase = go.Figure(go.Bar(
        x=phase_cnt["Phase"], y=phase_cnt["Months"],
        marker_color=[phase_colors.get(p, _NAVY) for p in phase_cnt["Phase"]],
        text=phase_cnt["Months"], textposition="outside", cliponaxis=False,
        textfont=dict(size=12, color=_TEXT_PRI),
    ))
    fig_phase.update_layout(**_chart_layout(280), yaxis_title="Months", showlegend=False)
    fig_phase.update_yaxes(range=[0, float(phase_cnt["Months"].max()) * 1.18])
    _plot(fig_phase, "Bar chart counting months in each ENSO phase")

    render_footer()


# ============================================================
# PAGE: RESERVOIR & RAINFALL
# ============================================================

def page_hydrology(df):
    render_page_header(
        "Reservoir & Rainfall Analysis",
        "KRS reservoir inflow, storage levels, and catchment rainfall — monthly time series and climatology."
    )

    if df is None or df.empty:
        st.warning("Data not available. Run `data_pipeline.py` first.")
        render_footer()
        return

    with st.sidebar:
        st.markdown(f'<div class="hp-section-title">Filters</div>', unsafe_allow_html=True)
        years = sorted(df["date"].dt.year.unique())
        year_range = st.slider(
            "Year range", int(years[0]), int(years[-1]),
            (int(years[0]), int(years[-1])), key="hydro_year_slider"
        )

    dff = df[(df["date"].dt.year >= year_range[0]) & (df["date"].dt.year <= year_range[1])].copy()

    # ── 3-panel subplot ──
    section_title("Hydrology Time Series — 3-Panel View")
    fig3 = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=("Rainfall (mm)", "Inflow (MCM)", "Storage (% FRL)"),
    )
    grid_c = "#e9ecef" if not is_dark else "#30363d"

    fig3.add_trace(go.Bar(x=dff["date"], y=dff.get("rainfall_mm"), name="Rainfall",
                          marker_color="#4c9be8"), row=1, col=1)
    fig3.add_trace(go.Scatter(x=dff["date"], y=dff.get("inflow_mcm"), name="Inflow",
                               mode="lines+markers",
                               line=dict(color=_NAVY, width=1.8),
                               marker=dict(size=3)), row=2, col=1)
    if "inflow_lag1_mcm" in dff.columns:
        fig3.add_trace(go.Scatter(x=dff["date"], y=dff["inflow_lag1_mcm"], name="Inflow Lag-1",
                                   mode="lines", line=dict(color=_SAFFRON, width=1.3, dash="dot")), row=2, col=1)
    fig3.add_trace(go.Scatter(x=dff["date"], y=dff.get("storage_pct_frl"), name="Storage %FRL",
                               mode="lines", fill="tozeroy",
                               line=dict(color=_FOREST, width=1.8),
                               fillcolor="rgba(61,220,132,0.14)" if is_dark else "rgba(26,110,60,0.12)"), row=3, col=1)

    layout3 = _chart_layout(500)
    layout3["margin"] = dict(l=48, r=16, t=64, b=44)
    layout3["legend"] = dict(orientation="h", yanchor="bottom", y=1.07, xanchor="left", x=0,
                             bgcolor="rgba(0,0,0,0)", borderwidth=0, font=dict(size=11, color=_TEXT_SEC))
    fig3.update_layout(**layout3, showlegend=True, hovermode="x unified")
    fig3.update_annotations(font=dict(size=12, color=_TEXT_SEC))   # subplot titles
    for i in range(1, 4):
        fig3.update_xaxes(gridcolor=grid_c, linecolor=_BORDER_ACC, tickfont=dict(size=11, color=_TEXT_SEC), row=i, col=1)
        fig3.update_yaxes(gridcolor=grid_c, linecolor=_BORDER_ACC, tickfont=dict(size=11, color=_TEXT_SEC),
                          automargin=True, row=i, col=1)
    _plot(fig3, "Three stacked panels showing monthly rainfall, reservoir inflow and storage percent of full reservoir level")

    col1, col2 = st.columns(2)

    # ── Rainfall vs Inflow scatter ──
    with col1:
        section_title("Rainfall vs Inflow (Scatter)")
        fig_sc = go.Figure()
        fig_sc.add_trace(go.Scatter(
            x=dff.get("rainfall_mm"), y=dff.get("inflow_mcm"),
            mode="markers",
            marker=dict(size=6, color=_NAVY, opacity=0.75, line=dict(width=0.5, color=_BORDER_ACC)),
            text=dff["date"].dt.strftime("%b %Y"),
            hovertemplate="<b>%{text}</b><br>Rainfall: %{x:.0f} mm<br>Inflow: %{y:.1f} MCM<extra></extra>",
            name="Monthly",
        ))
        fig_sc = add_trendline(
            fig_sc,
            dff["rainfall_mm"].values if "rainfall_mm" in dff.columns else [],
            dff["inflow_mcm"].values if "inflow_mcm" in dff.columns else [],
            _SAFFRON, "OLS Trend",
        )
        fig_sc.update_layout(**_chart_layout(300), xaxis_title="Rainfall (mm)", yaxis_title="Inflow (MCM)")
        _plot(fig_sc, "Scatter plot of monthly rainfall against reservoir inflow with a linear trend line")

    # ── Monthly climatology ──
    with col2:
        section_title("Monthly Climatology (Mean ± Std)")
        if "inflow_mcm" in dff.columns:
            clim = dff.groupby(dff["date"].dt.month)["inflow_mcm"].agg(["mean", "std"]).reset_index()
            clim.columns = ["month", "mean", "std"]
            month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
            clim["month_name"] = clim["month"].apply(lambda x: month_names[x-1])
            fig_clim = go.Figure()
            fig_clim.add_trace(go.Bar(
                x=clim["month_name"], y=clim["mean"],
                error_y=dict(type="data", array=clim["std"], visible=True, color=_TEXT_SEC, thickness=1.2),
                marker_color=_NAVY, name="Mean Inflow",
            ))
            fig_clim.update_layout(**_chart_layout(300), yaxis_title="Inflow (MCM)", xaxis_title="Month")
            _plot(fig_clim, "Bar chart of mean monthly inflow by calendar month with standard deviation error bars")

    render_footer()


# ============================================================
# PAGE: MODEL PERFORMANCE
# ============================================================

def _model_notes_md(pred_df, metrics_df) -> str:
    """'Data and model notes' text; every figure is read from metrics.csv / ablation.csv / predictions.csv."""
    notes = []
    _rng, _n = _test_info(pred_df)
    if _n:
        notes.append(f"**Test set:** N = {_n} months ({_rng}) is the only out-of-sample evidence; "
                     "train/val rows are in-sample fits, so these metrics carry wide uncertainty.")
    svr = _svr_metrics(metrics_df)
    if svr is not None and "model" in metrics_df.columns:
        bits = []
        for name in ("LinearRegression", "Ridge"):
            row = metrics_df[metrics_df["model"].astype(str) == name]
            if not row.empty:
                gap = abs(float(row.iloc[0]["RMSE"]) - float(svr["RMSE"])) / max(float(svr["RMSE"]), 1e-9)
                bits.append((name, float(row.iloc[0]["RMSE"]), float(row.iloc[0]["R2"]), gap))
        if bits:
            verb = "are comparable to" if all(b[3] <= 0.10 for b in bits) else "differ from"
            detail = "; ".join(f"{n}: RMSE {r:.2f}%, R² {r2:.3f}" for n, r, r2, _g in bits)
            notes.append(f"**Benchmarks:** Linear and Ridge regression {verb} SVR-RBF "
                         f"(SVR: RMSE {float(svr['RMSE']):.2f}%, R² {float(svr['R2']):.3f}; {detail})"
                         + (", so SVR is not shown to be the better model on this split." if verb.startswith("are") else "."))
    abl = load_ablation()
    if abl is not None and "model" in abl.columns:
        names = abl["model"].astype(str).str.replace(r"\s+", " ", regex=True)
        w = abl[names.str.contains("SVR", case=False) & names.str.contains("with ENSO", case=False)]
        wo = abl[names.str.contains("SVR", case=False) & names.str.contains("no ENSO", case=False)]
        if not w.empty and not wo.empty:
            rw, rn = float(w.iloc[0]["RMSE"]), float(wo.iloc[0]["RMSE"])
            gain = (rn - rw) / rn * 100 if rn else 0.0
            verdict = ("ENSO features add little skill at a 1-month lead" if gain < 3.0
                       else f"ENSO features lower RMSE by {gain:.1f}%")
            notes.append(f"**ENSO ablation (models/ablation.csv):** {verdict} "
                         f"(SVR RMSE {rw:.2f}% with ENSO vs {rn:.2f}% without; "
                         f"R² {float(w.iloc[0]['R2']):.3f} vs {float(wo.iloc[0]['R2']):.3f}).")
    return "\n\n".join(f"- {n}" for n in notes)


# ============================================================
# EXTENDED EVALUATION (Model Performance page) -- every figure comes from models/*.csv|json at runtime
# ============================================================

_MODEL_LABEL = {"LinearRegression": "Linear", "RandomForest": "Random forest", "Persistence (naive)": "Persistence"}


def _mlabel(name) -> str:
    return _MODEL_LABEL.get(str(name), str(name))


def _model_style(name):
    """(colour, marker symbol) per model family; shared by every extended-evaluation chart."""
    n = str(name).lower()
    if "svr" in n:
        return _SAFFRON, "circle"
    if "ridge" in n:
        return _FOREST, "square"
    if "linear" in n:
        return _NAVY, "diamond"
    if "forest" in n:
        return ("#b39ddb" if is_dark else "#6a4c93"), "triangle-up"
    if "persist" in n:
        return _CRIMSON, "x"
    return _TEXT_MUT, "line-ns-open"   # climatology


def _rgba(hex6: str, alpha: float) -> str:
    h = hex6.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def _eval_layout(height: int, legend_below: bool = False, **extra) -> dict:
    """_chart_layout with >= 12 px text, and (optionally) the legend below the plot."""
    lay = _chart_layout(height)
    for ax in ("xaxis", "yaxis"):
        lay[ax]["tickfont"] = dict(size=12, color=_TEXT_SEC)
        lay[ax]["title_font"] = dict(size=12, color=_TEXT_SEC)
    lay["legend"] = dict(lay["legend"], font=dict(size=12, color=_TEXT_SEC))
    if legend_below:
        lay["legend"].update(yref="container", y=0, yanchor="bottom", x=0, xanchor="left")
        lay["margin"] = dict(l=48, r=16, t=24, b=110)
    lay.update(extra)
    return lay


def _fci(v, lo, hi, d: int = 2, sign: bool = False) -> str:
    """'v [lo, hi]' or a dash when any value is missing."""
    if any(pd.isna(x) for x in (v, lo, hi)):
        return "—"
    s = "+" if sign else ""
    return f"{v:{s}.{d}f} [{lo:{s}.{d}f}, {hi:{s}.{d}f}]"


def _excl0(lo, hi) -> bool:
    return bool(lo > 0 or hi < 0)


def _callout(html: str):
    st.markdown(f'<div class="hp-callout">{html}</div>', unsafe_allow_html=True)


def _has(df, cols) -> bool:
    return df is not None and set(cols) <= set(df.columns)


def _names(models) -> str:
    models = [_mlabel(m) for m in models]
    return ", ".join(models[:-1]) + " and " + models[-1] if len(models) > 1 else (models[0] if models else "")


def _hz(h) -> str:
    h = int(h)
    return f"{h} month" + ("" if h == 1 else "s")


def _eval_uncertainty():
    ci = load_eval_csv("metrics_ci.csv")
    pt = load_eval_csv("paired_tests.csv")
    st.caption("How to read this: each dot is the test-set score and each whisker is its 95% bootstrap confidence interval. "
               "Wide whiskers that overlap mean the data cannot separate the models. Skill vs climatology is the share of the "
               "climatology baseline's squared error that a model removes (0 = no better than climatology).")
    need = ["model", "RMSE", "RMSE_lo", "RMSE_hi", "R2", "R2_lo", "R2_hi"]
    if not _has(ci, need):
        _need_eval("`models/metrics_ci.csv`")
    else:
        has_skill = _has(ci, ["skill_vs_climatology", "skill_vs_climatology_lo", "skill_vs_climatology_hi"])
        rows = []
        for _, r in ci.iterrows():
            row = {"Model": ("★ " if "svr" in str(r["model"]).lower() else "  ") + _mlabel(r["model"]),
                   "RMSE [95% CI]": _fci(r["RMSE"], r["RMSE_lo"], r["RMSE_hi"], 1),
                   "R² [95% CI]": _fci(r["R2"], r["R2_lo"], r["R2_hi"], 3)}
            if has_skill:
                lo, hi = r["skill_vs_climatology_lo"], r["skill_vs_climatology_hi"]
                row["Skill vs climatology [95% CI]"] = ("0 (reference)" if lo == 0 and hi == 0 else
                                                        _fci(r["skill_vs_climatology"], lo, hi, 3))
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        fig = make_subplots(rows=2, cols=1, vertical_spacing=0.2,
                            subplot_titles=("Test RMSE, points (lower is better)", "Test R² (higher is better)"))
        labels = [_mlabel(m) for m in ci["model"]]
        for i, (v, lo, hi, fmt) in enumerate([("RMSE", "RMSE_lo", "RMSE_hi", ".1f"), ("R2", "R2_lo", "R2_hi", ".3f")], 1):
            styles = [_model_style(m) for m in ci["model"]]
            fig.add_trace(go.Scatter(
                x=ci[v], y=labels, mode="markers", showlegend=False,
                marker=dict(size=10, color=[s[0] for s in styles], symbol=[s[1] for s in styles],
                            line=dict(width=1.5, color=[s[0] for s in styles])),
                error_x=dict(type="data", symmetric=False, array=(ci[hi] - ci[v]).tolist(),
                             arrayminus=(ci[v] - ci[lo]).tolist(), color=_TEXT_SEC, thickness=1.8, width=5),
                customdata=np.stack([ci[lo], ci[hi]], axis=-1),
                hovertemplate=f"%{{y}}: %{{x:{fmt}}} [%{{customdata[0]:{fmt}}}, %{{customdata[1]:{fmt}}}]<extra></extra>",
            ), row=i, col=1)
            fig.update_yaxes(autorange="reversed", row=i, col=1)
        fig.add_vline(x=0, line_color=_TEXT_MUT, line_width=1, line_dash="dash", row=2, col=1)
        fig.update_layout(**_eval_layout(520))
        fig.update_annotations(font=dict(size=13, color=_TEXT_PRI))
        _plot(fig, "Horizontal whisker chart of test RMSE and R squared with 95 percent confidence intervals for each model "
                   "including the climatology baseline")

        bits = []
        core = ci[~ci["model"].astype(str).str.contains("climatolog", case=False)]
        n_test = f" ({int(ci['n'].iloc[0])} test months)" if "n" in ci.columns and pd.notna(ci["n"].iloc[0]) else ""
        above = core.loc[core["R2_lo"] > 0, "model"].tolist()
        head = ("The R² interval stays above zero only for " + _names(above)) if above else "Every R² interval includes zero"
        bits.append(head + n_test + ", so no model is shown to explain more variance than a constant."
                    if not above else head + n_test + ".")
        if has_skill:
            sk = core.loc[core["skill_vs_climatology_lo"] > 0, "model"].tolist()
            bits.append(("Only " + _names(sk) + " have skill intervals that stay above zero (they beat climatology)."
                         if sk else "No model's skill interval stays above zero, so none is shown to beat climatology."))
        _callout("<strong>Reading:</strong> " + " ".join(bits))

    section_title("Is the SVR different from the others?")
    if not _has(pt, ["comparison", "mean_sq_err_diff", "ci_lo", "ci_hi", "dm_p"]):
        _need_eval("`models/paired_tests.csv`")
        return
    def _pair(c):
        return " vs ".join(_mlabel(p) for p in str(c).split(" vs "))
    st.dataframe(pd.DataFrame({
        "Comparison": [_pair(c) for c in pt["comparison"]],
        "Squared-error difference, SVR minus other [95% CI]": [_fci(r.mean_sq_err_diff, r.ci_lo, r.ci_hi, 0, True) for r in pt.itertuples()],
        "Diebold-Mariano p": [f"{p:.2f}" for p in pt["dm_p"]],
    }), width="stretch", hide_index=True)
    ref = _mlabel(str(pt["comparison"].iloc[0]).split(" vs ")[0])
    sig = pt[pt["dm_p"] < 0.05]
    ci_only = pt[(pt["dm_p"] >= 0.05) & ((pt["ci_lo"] > 0) | (pt["ci_hi"] < 0))]
    imin = pt["dm_p"].idxmin()
    other_min = _pair(pt.loc[imin, "comparison"]).split(" vs ")[-1]
    if sig.empty:
        txt = f"No model differs from {ref} at p &lt; 0.05 (smallest p = {pt.loc[imin, 'dm_p']:.2f}, vs {other_min})."
    else:
        txt = f"Differs from {ref} at p &lt; 0.05: " + ", ".join(_pair(c).split(" vs ")[-1] for c in sig["comparison"]) + "."
    if not ci_only.empty:
        txt += (" The bootstrap interval excludes zero for " + ", ".join(_pair(c).split(" vs ")[-1] for c in ci_only["comparison"])
                + " but the Diebold-Mariano test does not, so treat that as suggestive, not demonstrated.")
    _callout(f"<strong>Reading:</strong> {txt}")
    st.caption("Negative values favour the SVR. An interval that includes zero means the difference is not demonstrated.")


def _eval_lead_time():
    lt = load_eval_csv("lead_time.csv")
    st.caption("How to read this: bars are test scores at each forecast horizon. The dashed line is the climatology baseline "
               "(the zero-skill reference): a model must sit above it to add skill. Hatched bars drop the ENSO inputs.")
    need = ["horizon", "model", "n", "RMSE", "RMSE_lo", "RMSE_hi", "R2", "R2_lo", "R2_hi"]
    if not _has(lt, need):
        _need_eval("`models/lead_time.csv`")
        return
    base = lt[lt["model"].astype(str) != "ENSO_gain"].copy()
    gain = lt[lt["model"].astype(str) == "ENSO_gain"].copy()
    metric = st.radio("Metric", ["R²", "RMSE"], horizontal=True, key="lt_metric", label_visibility="collapsed")
    col, d = ("R2", 3) if metric == "R²" else ("RMSE", 1)
    hs = sorted(base["horizon"].dropna().unique())
    xl = [f"{_hz(h)}<br>n = {int(base.loc[base['horizon'] == h, 'n'].iloc[0])}" for h in hs]
    models = list(dict.fromkeys(base["model"].astype(str)))
    val = base.pivot_table(index="model", columns="horizon", values=col)
    lo = base.pivot_table(index="model", columns="horizon", values=col + "_lo")
    hi = base.pivot_table(index="model", columns="horizon", values=col + "_hi")

    def _row(m, p):
        return [p.loc[m, h] if (m in p.index and h in p.columns) else np.nan for h in hs]

    fig = go.Figure()
    for m in models:
        n = m.lower()
        if "climatolog" in n or "retuned" in n:
            continue
        color = _FOREST if "enso-only" in n else _model_style(m)[0]
        hatched = "no-enso" in n
        fig.add_trace(go.Bar(
            x=xl, y=_row(m, val), name=m,
            marker=dict(color=color, line=dict(color=color, width=1.5),
                        **({"pattern": dict(shape="/", fgcolor=color, bgcolor=_BG_CARD, size=7, solidity=0.5)} if hatched else {})),
            customdata=np.stack([_row(m, lo), _row(m, hi)], axis=-1),
            hovertemplate=f"{m}: %{{y:.{d}f}} [%{{customdata[0]:.{d}f}}, %{{customdata[1]:.{d}f}}]<extra></extra>",
        ))
    clim = [m for m in models if "climatolog" in m.lower()]
    if clim:
        fig.add_trace(go.Scatter(x=xl, y=_row(clim[0], val), mode="lines+markers", name="Climatology (zero-skill baseline)",
                                 line=dict(color=_TEXT_PRI, width=2, dash="dash"), marker=dict(size=8, symbol="line-ew-open", color=_TEXT_PRI),
                                 hovertemplate=f"Climatology: %{{y:.{d}f}}<extra></extra>"))
    fig.update_layout(**_eval_layout(440, legend_below=True, barmode="group",
                                     yaxis_title=("R² (higher is better)" if col == "R2" else "RMSE, percentage points (lower is better)")))
    _plot(fig, f"Grouped bar chart of test {metric} by forecast horizon for each model, with a dashed climatology baseline line")

    def _cell(m, h):
        r = base[(base["model"].astype(str) == m) & (base["horizon"] == h)]
        return "—" if r.empty else _fci(r.iloc[0][col], r.iloc[0][col + "_lo"], r.iloc[0][col + "_hi"], d)
    st.dataframe(pd.DataFrame([{"Model": m, **{_hz(h): _cell(m, h) for h in hs}} for m in models]),
                 width="stretch", hide_index=True)
    st.caption(f"{metric} [95% CI] for every model in `lead_time.csv`; the retuned no-ENSO SVR appears in the table only.")

    section_title("Does ENSO help? Gain in R² from adding ENSO inputs")
    series = [("SVR", "enso_gain_svr"), ("Linear", "enso_gain_linear"), ("SVR (retuned)", "enso_gain_svr_retuned")]
    series = [(lbl, c) for lbl, c in series if _has(gain, [c, c + "_lo", c + "_hi"])]
    if gain.empty or not series:
        _need_eval("The ENSO-gain rows of `models/lead_time.csv`")
        return
    rows, hits, per_model = [], [], {}
    for r in gain.sort_values("horizon").itertuples():
        row = {"Horizon": _hz(r.horizon), "n": int(r.n)}
        for lbl, c in series:
            v, l, h = getattr(r, c), getattr(r, c + "_lo"), getattr(r, c + "_hi")
            row[f"{lbl} gain [95% CI]"] = _fci(v, l, h, 3, True)
            if pd.notna(l) and pd.notna(h):
                per_model.setdefault(lbl, []).append((r.horizon, v, l, h))
                if _excl0(l, h):
                    hits.append((lbl, r.horizon, v, l, h))
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    total = sum(len(v) for v in per_model.values())
    lines = []
    for lbl, items in per_model.items():
        h_ex = [x for x in items if _excl0(x[2], x[3])]
        if not h_ex:
            lines.append(f"{lbl}: ENSO gain <strong>not demonstrated</strong> at any horizon (every interval includes zero).")
        else:
            ok = ", ".join(_hz(x[0]) for x in items if not _excl0(x[2], x[3]))
            ex = ", ".join(f"{_hz(x[0])} ({x[1]:+.3f} [{x[2]:.3f}, {x[3]:.3f}])" for x in h_ex)
            lines.append(f"{lbl}: interval excludes zero at {ex}" + (f"; <strong>not demonstrated</strong> at {ok}" if ok else "") + ".")
    if hits:
        lines.append(f"That is {len(hits)} of {total} intervals and none is adjusted for multiple comparisons, so read it cautiously.")
    _callout("<strong>Reading:</strong> " + " ".join(lines))


def _eval_importance(pred_df):
    fi = load_eval_csv("feature_importance.csv")
    st.caption("How to read this: a long bar means the SVR's test error rises a lot when that input is shuffled, so the model leans on it. "
               "Whiskers are one standard deviation over repeats; grey bars are within one SD of zero, i.e. indistinguishable from noise.")
    if not _has(fi, ["kind", "name", "importance_mean", "importance_std"]):
        _need_eval("`models/feature_importance.csv`")
        return
    _, n_test = _test_info(pred_df)
    reps = int(fi["n_repeats"].iloc[0]) if "n_repeats" in fi.columns and pd.notna(fi["n_repeats"].iloc[0]) else None
    base_rmse = fi["baseline_rmse"].iloc[0] if "baseline_rmse" in fi.columns else np.nan

    def _bars(d, height, alt, pretty=False):
        d = d.sort_values("importance_mean", ascending=False)
        noisy = (d["importance_mean"] - d["importance_std"]) <= 0
        labels = [_GROUP_LABEL.get(str(n), str(n)) if pretty else str(n) for n in d["name"]]
        fig = go.Figure(go.Bar(
            x=d["importance_mean"], y=labels, orientation="h",
            marker=dict(color=[_rgba(_TEXT_MUT, 0.45) if z else _rgba(_NAVY, 0.55) for z in noisy],
                        line=dict(color=[_TEXT_MUT if z else _NAVY for z in noisy], width=1.5)),
            error_x=dict(type="data", array=d["importance_std"].tolist(), color=_TEXT_SEC, thickness=1.8, width=4),
            customdata=d["importance_std"],
            hovertemplate="%{y}: %{x:.2f} ± %{customdata:.2f}<extra></extra>",
        ))
        fig.update_layout(**_eval_layout(height, showlegend=False, xaxis_title="Rise in test RMSE when shuffled (points)"))
        fig.update_yaxes(autorange="reversed")
        fig.add_vline(x=0, line_color=_TEXT_MUT, line_width=1)
        _plot(fig, alt)

    feats = fi[fi["kind"] == "feature"]
    groups = fi[fi["kind"] == "group"]
    if feats.empty:
        _need_eval("The feature rows of `models/feature_importance.csv`")
    else:
        section_title("Importance by input")
        _bars(feats, 40 * len(feats) + 90, "Horizontal bar chart of permutation importance for each model input with standard deviation whiskers")
    if not groups.empty:
        section_title("Importance by input group")
        _bars(groups, 40 * len(groups) + 90, "Horizontal bar chart of permutation importance for each group of inputs with standard deviation whiskers", pretty=True)
        if "features" in groups.columns:
            st.caption("Groups: " + "; ".join(f"{_GROUP_LABEL.get(str(r.name_), str(r.name_))} = {str(r.features).replace(' ', ', ')}"
                                              for r in groups.rename(columns={"name": "name_"}).itertuples()) + ".")
    st.caption(f"Permutation importance on the {str(n_test) + ' ' if n_test else ''}test months: increase in test RMSE when one input is shuffled"
               + (f", mean over {reps} repeats" if reps else "") + (f" (unshuffled test RMSE {base_rmse:.1f})" if pd.notna(base_rmse) else "") + ".")


_GROUP_LABEL = {"inflow_memory": "Inflow memory", "ENSO": "ENSO", "seasonal": "Seasonal", "storage_rain": "Storage and rain"}


def _eval_rolling():
    ro = load_eval_csv("rolling_origin.csv")
    st.caption("How to read this: the model is re-fitted each year and scored on the following 12 months, using only earlier data. "
               "Lines that jump around show how unstable a one-year score is; the pooled column merges all the out-of-sample months.")
    if not _has(ro, ["fold", "model", "n", "RMSE", "R2"]):
        _need_eval("`models/rolling_origin.csv`")
        return
    ro = ro.assign(fold=ro["fold"].astype(str))
    metric = st.radio("Metric", ["R²", "RMSE"], horizontal=True, key="ro_metric", label_visibility="collapsed")
    col, d = ("R2", 3) if metric == "R²" else ("RMSE", 1)
    years = sorted((f for f in ro["fold"].unique() if f.lower() != "pooled"), key=lambda s: (len(s), s))
    pooled = ro[ro["fold"].str.lower() == "pooled"]
    models = list(dict.fromkeys(ro["model"].astype(str)))
    piv = ro.pivot_table(index="model", columns="fold", values=col)
    table = []
    for m in models:
        row = {"Model": ("★ " if "svr" in m.lower() else "  ") + _mlabel(m)}
        for y in years:
            row[y] = f"{piv.loc[m, y]:.{d}f}" if (m in piv.index and y in piv.columns and pd.notna(piv.loc[m, y])) else "—"
        if not pooled.empty:
            pn = int(pooled["n"].iloc[0])
            pv = piv.loc[m, pooled["fold"].iloc[0]] if m in piv.index else np.nan
            row[f"Pooled (n = {pn})"] = "—" if pd.isna(pv) else f"{pv:.{d}f}"
        table.append(row)
    st.dataframe(pd.DataFrame(table), width="stretch", hide_index=True)

    fig = go.Figure()
    for m in models:
        color, sym = _model_style(m)
        clim = "climatolog" in m.lower()
        fig.add_trace(go.Scatter(
            x=years, y=[piv.loc[m, y] if (m in piv.index and y in piv.columns) else np.nan for y in years],
            mode="lines+markers", name=_mlabel(m),
            line=dict(color=color, width=3 if "svr" in m.lower() else 1.8, dash="dash" if clim else "solid"),
            marker=dict(size=8, symbol=sym),
            hovertemplate=f"{_mlabel(m)}: %{{y:.{d}f}}<extra></extra>",
        ))
    if col == "R2":
        fig.add_hline(y=0, line_color=_TEXT_MUT, line_width=1, line_dash="dot")
    fig.update_layout(**_eval_layout(420, legend_below=True, xaxis=dict(type="category", title="Test year", tickfont=dict(size=12, color=_TEXT_SEC),
                                                                     gridcolor=("#30363d" if is_dark else "#e3e8ee")),
                                     yaxis_title=("R² (higher is better)" if col == "R2" else "RMSE, percentage points (lower is better)")))
    _plot(fig, f"Line chart of rolling-origin {metric} for each model across test years")

    ny = ro[ro["fold"].isin(years)].drop_duplicates("fold").set_index("fold")["n"]
    bits = ["Per-year scores are unstable:"]
    yr = ro[ro["fold"].isin(years)]
    rng = yr.groupby("model")["R2"].agg(["min", "max"])
    svr_m = next((m for m in models if "svr" in m.lower()), None)
    if svr_m is not None and svr_m in rng.index:
        bits.append(f"{_mlabel(svr_m)} R² ranges from {rng.loc[svr_m, 'min']:.2f} to {rng.loc[svr_m, 'max']:.2f} across years")
    spread = (rng["max"] - rng["min"])[~rng.index.str.contains("climatolog", case=False)]
    worst = spread.idxmax()
    if worst != svr_m:
        bits.append(f"and {_mlabel(worst)} from {rng.loc[worst, 'min']:.2f} to {rng.loc[worst, 'max']:.2f}")
    txt = " ".join(bits) + "."
    if not pooled.empty and svr_m is not None:
        pr = pooled.set_index(pooled["model"].astype(str))["R2"]
        if svr_m in pr.index:
            rank_p = 1 + int((pr > pr[svr_m]).sum())
            ci = load_eval_csv("metrics_ci.csv")
            extra = ""
            if _has(ci, ["model", "R2"]) and svr_m in set(ci["model"].astype(str)):
                s = ci.set_index(ci["model"].astype(str))["R2"]
                extra = f" (versus {1 + int((s > s[svr_m]).sum())} of {len(s)} on the single test split)"
            txt += f" Pooled over {int(pooled['n'].iloc[0])} months the SVR ranks {rank_p} of {len(pr)} by R²{extra}, so treat the ranking as unsettled."
    st.caption(txt + " Test months per year: " + ", ".join(f"{y}: {int(ny[y])}" for y in years if y in ny.index) + ".")


def _safe_tab(fn, *args):
    """A problem in one tab never blanks the page."""
    try:
        fn(*args)
    except Exception:
        st.info("This section could not be displayed. Run `python evaluation.py` to regenerate its data files.")


def render_extended_evaluation(pred_df):
    section_title("Extended evaluation")
    st.caption("Small-sample diagnostics from `evaluation.py`: confidence intervals, paired tests, lead time, feature importance and rolling-origin checks.")
    t_unc, t_lead, t_imp, t_roll = st.tabs(["Uncertainty", "Lead time", "Feature importance", "Rolling origin"])
    with t_unc:
        _safe_tab(_eval_uncertainty)
    with t_lead:
        _safe_tab(_eval_lead_time)
    with t_imp:
        _safe_tab(_eval_importance, pred_df)
    with t_roll:
        _safe_tab(_eval_rolling)


def render_downloads():
    section_title("Download data")
    c1, c2 = st.columns(2)
    for col, label, path, fname, key in [
        (c1, "Download predictions (CSV)", PRED_PATH, "predictions.csv", "dl_predictions"),
        (c2, "Download metrics (CSV)", os.path.join(MODELS_DIR, "metrics_ci.csv"), "metrics_ci.csv", "dl_metrics_ci"),
    ]:
        with col:
            try:
                with open(path, "rb") as fh:
                    st.download_button(label, fh.read(), file_name=fname, mime="text/csv", key=key)
            except OSError:
                st.caption(f"{fname} not available. Run `python evaluation.py` first.")


def page_model_performance(pred_df, metrics_df):
    _t_rng, _t_n = _test_info(pred_df)
    render_page_header(
        "Model Performance",
        f"SVR-RBF prediction accuracy evaluated on the out-of-sample test set ({_t_rng}, N={_t_n}) vs benchmark models."
        if _t_rng else "SVR-RBF prediction accuracy on the out-of-sample test set vs benchmark models."
    )

    # ── Top KPI cards — live from metrics_df ──
    _svr_rmse = _svr_mae = _svr_r2 = _svr_w20 = None
    _r = _svr_metrics(metrics_df)
    if _r is not None:
        _svr_rmse = f"{float(_r['RMSE']):.2f}%"
        _svr_mae  = f"{float(_r['MAE']):.2f}%"
        _svr_r2   = f"{float(_r['R2']):.3f}"
        _svr_w20  = f"{float(_r['within_20pct']) * 100:.1f}%"

    kpis = [
        ("RMSE",          _svr_rmse or "—", "SVR-RBF test set",               _CRIMSON),
        ("MAE",           _svr_mae  or "—", "Mean absolute error",             _SAFFRON),
        ("R²",            _svr_r2   or "—", "Variance explained",              _NAVY),
        ("Within ±20 pp", _svr_w20  or "—", "Abs. error ≤ 20 percentage points", _FOREST),
    ]
    cols = st.columns(4)
    for col, (lbl, val, sub, color) in zip(cols, kpis):
        with col:
            st.markdown(kpi_card(lbl, val, sub, color), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── View toggle ──
    view_mode = st.radio(
        "View mode",
        ["Test Set (out-of-sample)", "Full Period (train/val in-sample)"],
        horizontal=True,
        key="perf_view_toggle",
        label_visibility="collapsed",
    )

    # ── Actual vs Predicted chart ──
    if pred_df is not None and not pred_df.empty:
        section_title("Actual vs Predicted — Inflow Deficit (%)")
        # Use the 'split' column for accurate period partitioning
        if "Test Set" in view_mode and "split" in pred_df.columns:
            plot_df = pred_df[pred_df["split"] == "test"].copy()
        else:
            plot_df = pred_df.copy()

        fig = go.Figure()
        _add_pred_traces(fig, plot_df, markers=True)
        fig.add_hline(y=0, line_dash="dash", line_color=_TEXT_MUT, line_width=1, opacity=0.4)
        fig.update_layout(
            **_chart_layout(340),
            hovermode="x unified",
            yaxis_title="Next-month deficit % (+ = shortfall)",
            xaxis_title="Forecast origin month<br>(target = following month)",
        )
        _plot(fig, "Line chart comparing actual next-month deficit with SVR predictions")

        # ── Bottom row: metrics table + residuals ──
        col_left, col_right = st.columns([3, 2])

        with col_left:
            section_title("Model Comparison — All Benchmarks")
            if metrics_df is not None:
                # Display with st.dataframe for reliable rendering
                display_rows = []
                for _, row in metrics_df.iterrows():
                    model_name = str(row.iloc[0])
                    is_svr = "SVR" in model_name or "svr" in model_name.lower()
                    r = {"Model": ("★ " if is_svr else "  ") + model_name}
                    for col_name in metrics_df.columns[1:]:
                        val = row[col_name]
                        # friendlier headers; values and number formats are untouched
                        label = {"R2": "R²", "within_10pct": "Within ±10 pp", "within_20pct": "Within ±20 pp"}.get(col_name, col_name)
                        try:
                            fv = float(val)
                            if col_name.startswith("within_"):
                                r[label] = f"{fv * 100:.1f}%"   # stored as a fraction; shown as % like the Overview table
                            elif col_name == "R2":
                                r[label] = f"{fv:.3f}"
                            elif col_name == "MBE":
                                r[label] = f"{fv:+.2f}%"
                            else:
                                r[label] = f"{fv:.2f}%"         # RMSE / MAE in percentage points of deficit
                        except (ValueError, TypeError):
                            r[label] = str(val)
                    display_rows.append(r)
                comp_df = pd.DataFrame(display_rows)
                st.dataframe(comp_df, width="stretch", hide_index=True)
                st.caption("★ = Operational SVR-RBF model")
            else:
                st.info("metrics.csv not found. Run `train_model.py` first.")

        with col_right:
            section_title("Residuals Over Time")
            if "svr_pred" in plot_df.columns and TARGET_COL in plot_df.columns:
                residuals = plot_df[TARGET_COL] - plot_df["svr_pred"]
                fig_res = go.Figure()
                fig_res.add_trace(go.Bar(
                    x=plot_df["date"],
                    y=residuals,
                    marker_color=[_CRIMSON if r > 0 else _FOREST for r in residuals],
                    name="Residual",
                    showlegend=False,
                ))
                fig_res.add_hline(y=0, line_color=_TEXT_MUT, line_width=1)
                fig_res.update_layout(
                    **_chart_layout(300),
                    hovermode="x unified",
                    yaxis_title="Actual − Predicted (%)",
                    xaxis_title="Date",
                )
                _plot(fig_res, "Bar chart of model residuals over time")

    else:
        st.info("Prediction data not available. Run `train_model.py` first.")

    # Callout text is built from metrics.csv / predictions.csv so it never drifts from the model.
    _r = _svr_metrics(metrics_df)
    if _r is not None:
        _others = [
            f"{m['model']} (R²={float(m['R2']):.3f})"
            for _, m in metrics_df.iterrows() if m["model"] != _r["model"]
        ]
        _vs = (" Benchmarks on the same split: " + ", ".join(_others) + ".") if _others else ""
        _on = f" ({_t_rng}, N={_t_n})" if _t_rng else ""
        st.markdown(f"""<div class="hp-callout">
    <strong>Technical Evaluation Note:</strong> On the out-of-sample test set{_on}, the SVR-RBF model achieves <strong>R² = {float(_r['R2']):.3f}</strong>, <strong>RMSE = {float(_r['RMSE']):.2f}%</strong> and <strong>MAE = {float(_r['MAE']):.2f}%</strong>.{_vs} Hyperparameters were tuned with time-ordered cross-validation on pre-test data, and the final model is refit on train+val, so train/val rows in the charts are in-sample fits and are not accuracy evidence. With only {len(pred_df) if pred_df is not None else 'a few'} monthly records, these metrics carry wide uncertainty.
</div>""", unsafe_allow_html=True)

    _notes = _model_notes_md(pred_df, metrics_df)
    if _notes:
        with st.expander("Data and model notes", expanded=False):
            st.markdown(_notes)

    render_extended_evaluation(pred_df)
    render_downloads()

    render_footer()


# ============================================================
# PAGE: DEFICIT PREDICTION
# ============================================================

SCENARIO_PRESETS = {
    "Strong El Niño — Drought": {
        "ONI": 1.8, "SOI": -12.0, "ONI_lag2": 1.5, "ONI_lag3": 1.2,
        "rainfall_mm": 30.0, "inflow_mcm": 50.0, "inflow_lag1_mcm": 60.0,
        "storage_pct_frl": 35.0, "month": 8, "deficit_pct": 65.0,
    },
    "Weak El Niño — Below Normal": {
        "ONI": 0.9, "SOI": -6.0, "ONI_lag2": 0.7, "ONI_lag3": 0.5,
        "rainfall_mm": 80.0, "inflow_mcm": 150.0, "inflow_lag1_mcm": 170.0,
        "storage_pct_frl": 55.0, "month": 6, "deficit_pct": 35.0,
    },
    "Neutral ENSO — Normal Year": {
        "ONI": 0.1, "SOI": 0.5, "ONI_lag2": 0.0, "ONI_lag3": 0.0,
        "rainfall_mm": 160.0, "inflow_mcm": 280.0, "inflow_lag1_mcm": 260.0,
        "storage_pct_frl": 72.0, "month": 7, "deficit_pct": 10.0,
    },
    "Strong La Niña — Surplus": {
        "ONI": -1.6, "SOI": 12.0, "ONI_lag2": -1.4, "ONI_lag3": -1.1,
        "rainfall_mm": 250.0, "inflow_mcm": 480.0, "inflow_lag1_mcm": 500.0,   # 250 mm: inside the observed range (max ~272 mm/month)
        "storage_pct_frl": 90.0, "month": 8, "deficit_pct": -20.0,
    },
    "Post-Monsoon — Moderate Risk": {
        "ONI": 0.5, "SOI": -3.0, "ONI_lag2": 0.3, "ONI_lag3": 0.2,
        "rainfall_mm": 50.0, "inflow_mcm": 100.0, "inflow_lag1_mcm": 200.0,
        "storage_pct_frl": 65.0, "month": 11, "deficit_pct": 28.0,
    },
}

MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December"
]


def page_deficit_prediction(model, scaler):
    render_page_header(
        "Deficit Prediction — What-If Scenario Tool",
        "Adjust ENSO and hydrological inputs to forecast next-month KRS inflow deficit using the trained SVR-RBF model."
    )

    if model is None or scaler is None:
        st.error("⚠️ Model not loaded. Please run `train_model.py` first to generate model files.")
        render_footer()
        return

    # ── Sidebar: scenario preset ──
    with st.sidebar:
        st.markdown(f'<div class="hp-section-title">Scenario Preset</div>', unsafe_allow_html=True)
        preset_choice = st.selectbox(
            "Load preset",
            ["(manual)"] + list(SCENARIO_PRESETS.keys()),
            key="preset_select",
        )

    # "(manual)" starts from a July scenario with a 20% deficit
    preset_vals = dict(SCENARIO_PRESETS.get(preset_choice, {"month": 7, "deficit_pct": 20.0}))

    # Monthly inflow normals (same ones that define deficit_pct in the pipeline)
    _dfn = load_data()
    normals = {}
    if _dfn is not None and "normal_inflow_mcm" in _dfn.columns:
        normals = _dfn.groupby(_dfn["date"].dt.month)["normal_inflow_mcm"].first().to_dict()

    # Presets give ONI/rain/storage/month/deficit; inflow and lag-1 are derived from the preset
    # deficit and the month's normal so the scenario is internally consistent.
    pm = int(preset_vals.get("month", 7))
    if normals.get(pm) and normals.get(12 if pm == 1 else pm - 1):
        rel = 1 - preset_vals["deficit_pct"] / 100.0
        preset_vals["inflow_mcm"] = normals[pm] * rel
        preset_vals["inflow_lag1_mcm"] = normals[12 if pm == 1 else pm - 1] * rel

    # Widget keys carry the preset so choosing a preset actually resets the sliders.
    kx = (["(manual)"] + list(SCENARIO_PRESETS)).index(preset_choice)

    def pv(key, default):
        return float(preset_vals.get(key, default))

    # ── Two-panel layout ──
    col_inputs, col_result = st.columns([2, 1])

    with col_inputs:
        section_title("Input Parameters")
        e1, e2 = st.columns(2)

        with e1:
            st.markdown(f'<div style="font-size:0.75rem;font-weight:700;color:{_TEXT_MUT};text-transform:uppercase;letter-spacing:0.06em;margin-bottom:8px;">ENSO Indices</div>', unsafe_allow_html=True)
            oni    = st.slider("ONI (°C)",          -2.5, 2.5,  pv("ONI", 0.3),      0.05, key=f"s_oni_{kx}")
            soi    = st.slider("SOI",               -20.0, 20.0, pv("SOI", 1.0),      0.5,  key=f"s_soi_{kx}")
            oni_l2 = st.slider("ONI Lag-2 (°C)",   -2.5, 2.5,  pv("ONI_lag2", 0.2),  0.05, key=f"s_oni_l2_{kx}")
            oni_l3 = st.slider("ONI Lag-3 (°C)",   -2.5, 2.5,  pv("ONI_lag3", 0.1),  0.05, key=f"s_oni_l3_{kx}")

        with e2:
            st.markdown(f'<div style="font-size:0.75rem;font-weight:700;color:{_TEXT_MUT};text-transform:uppercase;letter-spacing:0.06em;margin-bottom:8px;">Hydrological Parameters</div>', unsafe_allow_html=True)
            rain   = st.slider("Rainfall (mm)",      0.0, 600.0, pv("rainfall_mm", 150.0),    5.0,  key=f"s_rain_{kx}")
            inflow = st.slider("Inflow (MCM)",        0.0, 3000.0, pv("inflow_mcm", 250.0),    10.0, key=f"s_inflow_{kx}")
            infl1  = st.slider("Inflow Lag-1 (MCM)", 0.0, 3000.0, pv("inflow_lag1_mcm", 240.0), 10.0, key=f"s_infl1_{kx}")
            stor   = st.slider("Storage % FRL",       0.0, 100.0, pv("storage_pct_frl", 70.0),  1.0,  key=f"s_stor_{kx}")

        st.markdown(f'<div style="font-size:0.75rem;font-weight:700;color:{_TEXT_MUT};text-transform:uppercase;letter-spacing:0.06em;margin-top:8px;margin-bottom:8px;">Seasonal Cycle & State</div>', unsafe_allow_html=True)
        h1, h2 = st.columns(2)
        with h1:
            preset_m = int(preset_vals.get("month", 7))
            sel_month = st.selectbox("Calendar Month", MONTH_NAMES, index=preset_m - 1, key=f"s_month_{kx}")
            month_idx = MONTH_NAMES.index(sel_month) + 1
            month_sin = float(np.sin(2 * np.pi * month_idx / 12.0))
            month_cos = float(np.cos(2 * np.pi * month_idx / 12.0))
            st.caption(f"Harmonics: sin = {month_sin:+.2f}, cos = {month_cos:+.2f}")
        with h2:
            def_pct = st.slider("Current Deficit % (autoregressive)", -250.0, 100.0,
                                 pv("deficit_pct", 20.0), 0.5, key=f"s_defpct_{kx}")
        _nrm = normals.get(month_idx)
        if _nrm:
            _implied = (_nrm - inflow) / _nrm * 100.0
            st.caption(f"{sel_month} normal inflow = {_nrm:.0f} MCM, so {inflow:.0f} MCM implies a deficit of {_implied:+.1f}% "
                       f"(deficit_pct is defined as (normal − inflow) / normal × 100).")
            if abs(_implied - def_pct) > 10:
                st.warning(f"Inputs inconsistent: Current Deficit is {def_pct:+.1f}% but inflow implies {_implied:+.1f}%. "
                           "The model was trained on consistent pairs, so treat this prediction with caution.")

    # ── Prediction — Build strictly aligned with FEATURE_COLS ──
    feat_dict = {
        "ONI": oni,
        "SOI": soi,
        "ONI_lag2": oni_l2,
        "ONI_lag3": oni_l3,
        "rainfall_mm": rain,
        "inflow_mcm": inflow,
        "inflow_lag1_mcm": infl1,
        "storage_pct_frl": stor,
        "month_sin": month_sin,
        "month_cos": month_cos,
        "deficit_pct": def_pct,
    }
    feat_df = pd.DataFrame([[feat_dict[c] for c in FEATURE_COLS]], columns=FEATURE_COLS)
    feat_scaled = None
    try:
        feat_scaled = scaler.transform(feat_df)
        prediction  = float(model.predict(feat_scaled)[0])
    except Exception as e:
        prediction = float("nan")
        st.error(f"Prediction error: {e}")

    cat, cat_color, level, cat_desc = deficit_risk(prediction)
    phase = oni_to_phase(oni)

    # Split-conformal prediction interval around the point forecast (models/conformal.json)
    conf = load_conformal()
    iv_html = ""
    if conf and not math.isnan(prediction):
        hw80, hw90 = conf["level_80_half_width"], conf["level_90_half_width"]
        lo80, hi80, lo90, hi90 = prediction - hw80, prediction + hw80, prediction - hw90, prediction + hw90
        cat_lo, cat_hi = deficit_risk(lo80)[0], deficit_risk(hi80)[0]
        iv_html = (f'<div style="font-size:0.95rem;font-weight:600;color:{_TEXT_PRI};margin-top:10px;">'
                   f'Likely range (80%): {lo80:.1f}% to {hi80:.1f}%</div>'
                   f'<div style="font-size:0.78rem;color:{_TEXT_MUT};margin-top:2px;">90% range: {lo90:.1f}% to {hi90:.1f}%</div>')
        if cat_lo != cat_hi:
            iv_html += (f'<div style="font-size:0.78rem;color:{_TEXT_SEC};margin-top:6px;">'
                        f'The 80% range spans tiers {cat_lo} to {cat_hi}.</div>')

    with col_result:
        # Result card
        pred_str = f"{prediction:+.1f}%" if not math.isnan(prediction) else "Error"
        st.markdown(f"""<div class="hp-pred-card" style="border-left: 4px solid {cat_color};">
    <div class="hp-pred-label">Predicted Next-Month Deficit</div>
    <div class="hp-pred-value" style="color:{cat_color}; margin: 12px 0 8px;">{pred_str}</div>
    {iv_html}
    <div style="margin-top:10px;">
        <span class="hp-risk-badge" style="background:{cat_color}20;color:{cat_color};border:1px solid {cat_color}40;">
            {cat}
        </span>
    </div>
    <div style="font-size:0.82rem;color:{_TEXT_MUT};margin-top:10px;line-height:1.5;">{cat_desc}</div>
    <div style="margin-top:12px;padding-top:12px;border-top:1px solid {_BORDER};font-size:0.82rem;line-height:1.6;color:{_TEXT_SEC};">
        <strong>ENSO Phase:</strong> {phase}<br>
        <strong>Inflow Outlook:</strong> {"N/A" if math.isnan(prediction) else ("Below Normal" if prediction > 20 else ("Surplus" if prediction < 0 else "Near Normal"))}
    </div>
</div>""", unsafe_allow_html=True)

        # Gauge
        if not math.isnan(prediction):
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prediction,  # number shows the true value; the dial simply clips at its range
                number=dict(suffix="%", font=dict(size=26, color=_TEXT_PRI)),
                gauge=dict(
                    axis=dict(range=[-60, 100], tickfont=dict(size=11, color=_TEXT_SEC), tickcolor=_BORDER_ACC),
                    bar=dict(color=cat_color, thickness=0.25),
                    bgcolor=_BG_SUBTLE,
                    borderwidth=1,
                    bordercolor=_BORDER,
                    steps=[
                        dict(range=[-60, 0],   color="#173a27" if is_dark else "#e8f5e9"),
                        dict(range=[0, 20],    color="#3a3a1d" if is_dark else "#fff9e6"),
                        dict(range=[20, 40],   color="#40341a" if is_dark else "#fff3cd"),
                        dict(range=[40, 60],   color="#47301a" if is_dark else "#ffe0b2"),
                        dict(range=[60, 100],  color="#472227" if is_dark else "#ffebee"),
                    ],
                    threshold=dict(line=dict(color=_CRIMSON, width=2), thickness=0.75, value=HIGH_RISK_PCT),
                ),
            ))
            fig_g.update_layout(
                paper_bgcolor=_BG_CARD,
                height=200,
                margin=dict(l=44, r=44, t=24, b=12),
                font=dict(family="Inter, Segoe UI, Arial, sans-serif", size=12, color=_TEXT_PRI),
            )
            _plot(fig_g, "Gauge showing the predicted next-month deficit and risk band")

        # Range bar under the gauge: tier bands, 90% whisker, 80% box, point forecast tick (same -60..100 axis as the gauge)
        if conf and not math.isnan(prediction):
            _lo_ax, _hi_ax = -60.0, 100.0
            def _pos(v):
                return max(0.0, min(100.0, (v - _lo_ax) / (_hi_ax - _lo_ax) * 100.0))
            _edges = [-60, 0, 20, 40, 60, 100]
            _alpha = ["38", "66", "66", "66", "66"]
            _cols = [_RISK_LOW, _RISK_LOW, _RISK_MOD, _RISK_HIGH, _RISK_SEVERE]
            _grad = ", ".join(f"{c}{a} {_pos(e0):.2f}% {_pos(e1):.2f}%" for c, a, e0, e1 in zip(_cols, _alpha, _edges[:-1], _edges[1:]))
            _ticks = "".join(
                f'<span style="position:absolute;left:{_pos(t):.2f}%;transform:translateX(-50%);">{t}</span>' for t in (-60, 0, 20, 40, 60, 100))
            _a80, _b80, _a90, _b90, _pp = _pos(lo80), _pos(hi80), _pos(lo90), _pos(hi90), _pos(prediction)
            st.markdown(f"""<div role="img" aria-label="Prediction range bar: point forecast {prediction:.1f}%, 80% range {lo80:.1f}% to {hi80:.1f}%, 90% range {lo90:.1f}% to {hi90:.1f}%"
     style="margin:2px 6px 0 6px;">
  <div style="position:relative;height:26px;">
    <div style="position:absolute;left:0;right:0;top:9px;height:8px;border-radius:4px;background:linear-gradient(to right, {_grad});"></div>
    <div style="position:absolute;left:{_a90:.2f}%;width:{max(_b90-_a90, 0.5):.2f}%;top:12px;height:2px;background:{_TEXT_SEC};"></div>
    <div style="position:absolute;left:{_a80:.2f}%;width:{max(_b80-_a80, 0.5):.2f}%;top:4px;height:18px;border:2px solid {_NAVY};border-radius:3px;background:{_NAVY}33;box-sizing:border-box;"></div>
    <div style="position:absolute;left:{_pp:.2f}%;top:1px;height:24px;width:3px;margin-left:-1.5px;background:{_TEXT_PRI};border-radius:1px;"></div>
  </div>
  <div style="position:relative;height:18px;font-size:0.75rem;color:{_TEXT_MUT};">{_ticks}</div>
</div>
<div style="font-size:0.75rem;color:{_TEXT_MUT};text-align:center;margin-top:2px;">Bar: point forecast (line), 80% range (box), 90% range (whisker); % deficit, axis clipped to {_lo_ax:.0f} to {_hi_ax:.0f}.</div>""",
                        unsafe_allow_html=True)
            _cov = []
            if conf.get("test_coverage_80") is not None and conf.get("test_coverage_90") is not None:
                _cov.append(f"On the held-out test months the 80% interval covered {float(conf['test_coverage_80']) * 100:.1f}% "
                            f"and the 90% interval {float(conf['test_coverage_90']) * 100:.1f}% of outcomes.")
            st.caption(f"Calibrated on {int(conf['n_calibration'])} out-of-sample residuals. " + " ".join(_cov)
                       + " Intervals are approximate: they have the same width for every scenario.")
        elif not conf:
            _need_eval("The prediction interval (`models/conformal.json`)")

    # ── Model Input Diagnostics (11 Features) ──
    with st.expander("Model Input Diagnostics", expanded=False):
        diag_rows = []
        for i, c in enumerate(FEATURE_COLS):
            raw_v = f"{feat_dict[c]:.3f}"
            sc_v = f"{feat_scaled[0][i]:.3f}" if feat_scaled is not None else "—"
            diag_rows.append({
                "Feature Name": c,
                "Raw Input": raw_v,
                "Standardized Z-Score": sc_v,
            })
        diag_df = pd.DataFrame(diag_rows)
        st.dataframe(diag_df, width="stretch", hide_index=True)

    render_footer()


# ============================================================
# PAGE: RISK ANALYSIS
# ============================================================

def page_risk_analysis(df, pred_df):
    render_page_header(
        "Risk Analysis",
        "Deficit risk categorisation, seasonal patterns, and historical El Niño event impacts on KRS Basin."
    )

    if df is None or df.empty:
        st.warning("Data not available. Run `data_pipeline.py` first.")
        render_footer()
        return

    # ── Risk category KPI cards ──
    risk_cats = [
        ("Surplus / Low Risk", "deficit_pct < 20", _RISK_LOW),
        ("Moderate Risk", "20 ≤ deficit < 40", _RISK_MOD),
        ("High Risk", "40 ≤ deficit < 60", _RISK_HIGH),
        ("Severe Risk", "deficit ≥ 60", _RISK_SEVERE),
    ]

    counts = [0, 0, 0, 0]
    if "deficit_pct" in df.columns:
        counts = [
            int((df["deficit_pct"] < 20).sum()),
            int(((df["deficit_pct"] >= 20) & (df["deficit_pct"] < 40)).sum()),
            int(((df["deficit_pct"] >= 40) & (df["deficit_pct"] < 60)).sum()),
            int((df["deficit_pct"] >= 60).sum()),
        ]
        total = int(df["deficit_pct"].notna().sum())
        cols = st.columns(4)
        for col, (lbl, thresh, color), cnt in zip(cols, risk_cats, counts):
            pct = 100 * cnt / total if total > 0 else 0
            with col:
                st.markdown(kpi_card(lbl, f"{cnt} months", f"{pct:.1f}% of record | {thresh}", color), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Heatmap: Month × Year ──
    section_title("Deficit Risk Heatmap — Month × Year")
    if "deficit_pct" in df.columns:
        df2 = df.copy()
        df2["year"]  = df2["date"].dt.year
        df2["month"] = df2["date"].dt.month
        pivot = df2.pivot_table(values="deficit_pct", index="month", columns="year", aggfunc="mean")
        month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
        pivot.index = [month_names[m-1] for m in pivot.index]

        fig_heat = go.Figure(go.Heatmap(
            z=pivot.values,
            x=[str(c) for c in pivot.columns],
            y=pivot.index.tolist(),
            colorscale="RdYlGn_r",
            colorbar=dict(title=dict(text="Deficit %", font=dict(size=11, color=_TEXT_SEC)), thickness=12, len=0.85,
                          tickfont=dict(size=11, color=_TEXT_SEC)),
            hoverongaps=False, xgap=1, ygap=1,
            hovertemplate="Year: %{x}<br>Month: %{y}<br>Deficit: %{z:.1f}%<extra></extra>",
            zmid=0,
        ))
        fig_heat.update_layout(
            **_chart_layout(380),
            xaxis_title="Year",
            yaxis_title="Month",
        )
        fig_heat.update_yaxes(autorange="reversed")   # Jan at the top, Dec at the bottom
        _plot(fig_heat, "Heatmap of mean inflow deficit by month and year")

    col1, col2 = st.columns(2)

    # ── Box plot: deficit by ENSO phase ──
    with col1:
        section_title("Inflow Deficit by ENSO Phase")
        if "deficit_pct" in df.columns and "ONI" in df.columns:
            df3 = df.copy()
            df3["phase"] = df3["ONI"].apply(oni_to_phase)
            phase_order = ["Strong El Niño", "Weak–Moderate El Niño", "Neutral", "Weak–Moderate La Niña", "Strong La Niña"]
            phase_colors_map = ENSO_PHASE_COLORS
            fig_box = go.Figure()
            for ph in phase_order:
                grp = df3[df3["phase"] == ph]["deficit_pct"]
                if len(grp) > 0:
                    fig_box.add_trace(go.Box(
                        y=grp, name=ph,
                        marker_color=phase_colors_map.get(ph, _NAVY),
                        line=dict(width=1.5),
                        boxmean="sd",
                    ))
            fig_box.add_hline(y=0, line_dash="dash", line_color=_TEXT_MUT, line_width=1)
            fig_box.update_layout(**_chart_layout(340), yaxis_title="Deficit %", showlegend=False)
            _plot(fig_box, "Box plot of inflow deficit for each ENSO phase")

    # ── Donut chart: risk distribution ──
    with col2:
        section_title("Risk Category Distribution")
        if "deficit_pct" in df.columns and sum(counts) > 0:
            risk_labels = ["Surplus/Low", "Moderate", "High", "Severe"]
            risk_colors = [_RISK_LOW, _RISK_MOD, _RISK_HIGH, _RISK_SEVERE]
            risk_vals   = [counts[0], counts[1], counts[2], counts[3]]
            fig_donut = go.Figure(go.Pie(
                labels=risk_labels, values=risk_vals,
                hole=0.52,
                marker=dict(colors=risk_colors, line=dict(color=_BG_CARD, width=2)),
                textinfo="percent",
                textfont=dict(size=12, family="Inter, Segoe UI, Arial, sans-serif", color="#0d1117" if is_dark else "#ffffff"),
                insidetextorientation="horizontal",
                sort=False,
            ))
            donut_layout = _chart_layout(340)
            donut_layout["showlegend"] = True
            donut_layout["legend"] = dict(orientation="h", x=0.5, xanchor="center", y=-0.04, yanchor="top",
                                          bgcolor="rgba(0,0,0,0)", font=dict(size=11, color=_TEXT_SEC))
            donut_layout["margin"] = dict(l=16, r=16, t=16, b=44)
            donut_layout.pop("xaxis", None)
            donut_layout.pop("yaxis", None)
            fig_donut.update_layout(**donut_layout)
            _plot(fig_donut, "Donut chart of months in each deficit risk category")

    # ── Year-by-year ENSO / deficit summary (computed from the data, not hand-written) ──
    section_title("Year-by-Year ENSO and Deficit Summary")
    if "deficit_pct" in df.columns and "ONI" in df.columns:
        _g = df.groupby(df["date"].dt.year)
        _peak = _g["ONI"].agg(lambda s: s.loc[s.abs().idxmax()] if s.notna().any() else np.nan)
        _mdef = _g["deficit_pct"].mean()
        ev_df = pd.DataFrame({
            "Year": _mdef.index,
            "Months": _g.size().values,
            "ONI Peak (max |ONI|)": _peak.round(1).values,
            "ENSO Phase at Peak": [oni_to_phase(v) for v in _peak],
            "Mean Deficit %": _mdef.round(1).values,
            "Min Storage % FRL": (_g["storage_pct_frl"].min().round(1).values if "storage_pct_frl" in df.columns else np.nan),
            "Risk (mean deficit)": [deficit_risk(v)[0] for v in _mdef],
        })
        st.dataframe(ev_df, width="stretch", hide_index=True,
                     column_config={"Year": st.column_config.NumberColumn("Year", format="%d")})

    # ── Year-wise and Month-wise Analysis ──
    section_title("HISTORICAL YEAR-WISE AND MONTH-WISE RISK ANALYSIS")

    if pred_df is not None and not pred_df.empty and "svr_pred" in pred_df.columns:
        st.caption("svr_pred forecasts the NEXT month's deficit (deficit_pct_next). Rows with split = train/val are in-sample "
                   "fits (final model is refit on train+val); only split = test is out-of-sample.")
        tab1, tab2 = st.tabs(["Year-Wise Analysis", "Month-Wise Analysis"])

        with tab1:
            # Year selector
            available_years = sorted(pred_df['date'].dt.year.unique())
            sel_year = st.selectbox("Select Year for Detailed Analysis", available_years, index=len(available_years)-1, key="risk_year_sel")
            year_df = pred_df[pred_df['date'].dt.year == sel_year].copy()
            
            # KPI row: months analyzed, avg predicted deficit, max deficit, risk distribution
            c1, c2, c3, c4 = st.columns(4)
            with c1: st.metric("Months Analyzed", len(year_df))
            with c2: st.metric("Avg Predicted Deficit", f"{year_df['svr_pred'].mean():.1f}%" if 'svr_pred' in year_df.columns else "N/A")
            with c3: st.metric("Max Predicted Deficit", f"{year_df['svr_pred'].max():.1f}%" if 'svr_pred' in year_df.columns else "N/A")
            with c4: 
                high_risk_months = int((year_df['svr_pred'] >= HIGH_RISK_PCT).sum()) if 'svr_pred' in year_df.columns else 0
                st.metric(f"High-Risk Months (≥{HIGH_RISK_PCT:.0f}%)", high_risk_months)
            
            # Monthly detail table for selected year
            display_cols = [c for c in ['date', 'ONI', 'ENSO_Phase', 'rainfall_mm', 'inflow_mcm', 'storage_pct_frl', 'deficit_pct', TARGET_COL, 'svr_pred', 'split'] if c in year_df.columns]
            year_display = year_df[display_cols].copy()
            if 'date' in year_display.columns:
                year_display['date'] = year_display['date'].dt.strftime('%b %Y')
            st.dataframe(year_display.round(2), width="stretch", hide_index=True)
            
            # Download button
            st.download_button("Download Year Data as CSV", year_df.to_csv(index=False), file_name=f"risk_{sel_year}.csv", mime="text/csv")

        with tab2:
            month_names = ["January","February","March","April","May","June","July","August","September","October","November","December"]
            sel_month = st.selectbox("Select Month", month_names, key="risk_month_sel")
            month_num = month_names.index(sel_month) + 1
            month_df = pred_df[pred_df['date'].dt.month == month_num].copy()
            
            # Year-over-year for selected month
            if not month_df.empty and 'svr_pred' in month_df.columns:
                fig_mom = go.Figure()
                # svr_pred forecasts next month's deficit, so compare it with TARGET_COL (not this month's deficit_pct)
                fig_mom.add_trace(go.Bar(x=month_df['date'].dt.year, y=month_df[TARGET_COL], name="Actual next-month deficit", marker_color=_NAVY))
                fig_mom.add_trace(go.Scatter(x=month_df['date'].dt.year, y=month_df['svr_pred'], name="SVR predicted", mode="lines+markers", line=dict(color=_SAFFRON, dash="dot")))
                section_title(f"{sel_month} — Year-over-Year Deficit")
                fig_mom.update_layout(**_chart_layout(320), xaxis_title="Year", yaxis_title="Deficit %", hovermode="x unified")
                fig_mom.update_xaxes(type="category")   # integer years, never 2,012.5
                _plot(fig_mom, "Bars of actual and line of predicted deficit for the selected month across years")
            
            # Month summary table
            display_cols2 = [c for c in ['date', 'ONI', 'ENSO_Phase', 'deficit_pct', TARGET_COL, 'svr_pred', 'split'] if c in month_df.columns]
            month_display = month_df[display_cols2].copy()
            if 'date' in month_display.columns:
                month_display['date'] = month_display['date'].dt.strftime('%b %Y')
            st.dataframe(month_display.round(2), width="stretch", hide_index=True)

        # Year-to-year comparison chart (avg deficit by year)
        section_title("YEAR-TO-YEAR COMPARISON")
        if 'svr_pred' in pred_df.columns:
            yearly_avg = pred_df.groupby(pred_df['date'].dt.year).agg(
                avg_deficit=('svr_pred', 'mean'),
                max_deficit=('svr_pred', 'max'),
                high_risk_months=('svr_pred', lambda x: (x >= HIGH_RISK_PCT).sum())
            ).reset_index()
            yearly_avg.columns = ['Year', 'Avg Predicted Deficit', 'Max Predicted Deficit', 'High-Risk Months']
            
            fig_yr = go.Figure()
            fig_yr.add_trace(go.Bar(x=yearly_avg['Year'], y=yearly_avg['Avg Predicted Deficit'], name="Avg Deficit", marker_color=_NAVY))
            fig_yr.add_trace(go.Scatter(x=yearly_avg['Year'], y=yearly_avg['High-Risk Months'], name="High-Risk Months", mode="lines+markers", yaxis="y2", line=dict(color=_CRIMSON)))
            layout_yr = _chart_layout(340)
            layout_yr["margin"] = dict(l=48, r=44, t=44, b=44)
            fig_yr.update_layout(**layout_yr,
                xaxis_title="Year", yaxis_title="Avg Deficit %",
                yaxis2=dict(title=dict(text="High-Risk Months", standoff=6), overlaying="y", side="right", showgrid=False,
                            rangemode="tozero", dtick=2, tickformat="d",
                            tickfont=dict(size=11, color=_TEXT_SEC), title_font=dict(size=12, color=_TEXT_SEC),
                            automargin=True),
                hovermode="x unified", barmode="group")
            fig_yr.update_xaxes(type="category")
            _plot(fig_yr, "Bars of average predicted deficit by year with a line for high-risk months")
            st.dataframe(yearly_avg.round(2), width="stretch", hide_index=True,
                         column_config={"Year": st.column_config.NumberColumn("Year", format="%d")})

    render_footer()


# ============================================================
# HYDRO PULSE ASSISTANT (CHATGPT-STYLE SLIDE-OUT SIDEBAR)
# ============================================================

def render_assistant():
    """ChatGPT-style slide-out assistant sidebar connected to live KRS hydrological data."""
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    # If the sidebar is closed, do not render any bottom UI or launcher
    if not st.session_state.get("chat_open", False):
        return

    # Domain Knowledge Repository for Core Hydrological Principles
    domain_qa = {
        "What does the ONI index mean?": (
            "**Oceanic Niño Index (ONI):**\n"
            "- Running 3-month mean sea-surface temperature (SST) anomalies in the Niño 3.4 region (5°N–5°S, 120°–170°W).\n"
            "- **Thresholds:**\n"
            "  - **El Niño:** ONI ≥ +0.5°C (Warm phase; historically suppresses Southwest Monsoon precipitation in the Western Ghats catchment).\n"
            "  - **La Niña:** ONI ≤ -0.5°C (Cool phase; often promotes normal to surplus monsoon precipitation).\n"
            "  - **Neutral:** -0.5°C < ONI < +0.5°C."
        ),
        "How is the deficit calculated?": (
            "**Reservoir Inflow Deficit Formula:**\n"
            "$$\\text{Deficit (\\%)} = \\frac{\\text{Inflow}_{\\text{norm}} - \\text{Inflow}_{\\text{observed}}}{\\text{Inflow}_{\\text{norm}}} \\times 100\\%$$\n"
            "- A **positive value** indicates an inflow shortfall below the historical monthly baseline.\n"
            "- A **negative value** indicates surplus inflow into KRS Dam.\n"
            "- The SVR model forecasts the **next-month** deficit using 11 lagged and seasonal indicators."
        ),
        "What are key risk factors for KRS basin?": (
            "**Key KRS Basin Risk Factors:**\n"
            "1. **El Niño Persistence:** Sustained ONI ≥ +0.5°C during June–September monsoon months.\n"
            "2. **Negative SOI:** Persistent negative Southern Oscillation Index signaling weakened tropical convection.\n"
            f"3. **Depleted Storage:** Reservoir storage low relative to Full Reservoir Level (FRL = {KRS_FRL_FT} ft, ~49.45 TMC); below ~40% is used here as an illustrative warning level.\n"
            "4. **Autoregressive Inflow Deficit:** Prior-month deficits exceeding 30% propagating into subsequent months."
        ),
        "What action is advised during High Risk?": (
            "**Illustrative operational guidance for High/Severe deficit risk (deficit ≥ 40%) — general practice, not an official KRS/Karnataka policy:**\n"
            "1. Implement water rationing protocols prioritizing drinking water supply for Bengaluru and Mysuru urban centers.\n"
            "2. Reschedule non-critical irrigation canal releases to preserve dead storage.\n"
            "3. Shift regional power grid load from KRS hydro-peaking generation to base thermal/solar capacity.\n"
            "4. Issue basin-wide drought advisories to agricultural water user associations."
        )
    }

    def answer_query(user_q: str) -> str:
        q_lower = user_q.lower().strip()

        # ── Load live data from session state or cache ──
        live_df      = st.session_state.get("df")
        if live_df is None:
            live_df = load_data()
        live_pred_df = st.session_state.get("pred_df")
        if live_pred_df is None:
            live_pred_df = load_predictions()
        live_met_df  = st.session_state.get("met_df")
        if live_met_df is None:
            live_met_df = load_metrics()

        # ── 1. Current Water Deficit ──
        if any(w in q_lower for w in ["current water deficit", "current deficit", "observed deficit", "water deficit"]):
            if "predict" not in q_lower and "next" not in q_lower and "forecast" not in q_lower:
                if live_df is not None and not live_df.empty and "deficit_pct" in live_df.columns:
                    last_row = live_df.iloc[-1]
                    date_str = last_row["date"].strftime("%B %Y") if hasattr(last_row["date"], "strftime") else str(last_row["date"])
                    cur_def = float(last_row["deficit_pct"])
                    cur_inflow = float(last_row.get("inflow_mcm", 0.0))
                    cur_storage = float(last_row.get("storage_pct_frl", 0.0))
                    norm_inflow = float(last_row.get("normal_inflow_mcm", cur_inflow / (1 - cur_def / 100) if cur_def != 100 else 0))
                    sign_str = "shortfall below monthly baseline" if cur_def > 0 else "surplus above monthly baseline"
                    return (
                        f"**Current Water Deficit Status ({date_str}):**\n\n"
                        f"- **Recorded Inflow Deficit:** **{cur_def:+.1f}%** ({sign_str})\n"
                        f"- **Observed Inflow:** **{cur_inflow:.1f} MCM**\n"
                        f"- **Historical Normal Baseline:** **{norm_inflow:.1f} MCM**\n"
                        f"- **Current Reservoir Storage:** **{cur_storage:.1f}% of FRL**\n\n"
                        f"Deficit represents the deviation of actual reservoir inflow from climatological monthly normals. "
                        f"Positive percentages indicate water supply deficit for KRS Dam."
                    )

        # ── 2. Predicted Deficit for Next Three Days / Resolution Notice ──
        if any(w in q_lower for w in ["three days", "3 days", "next 3 days", "next two days", "2 days", "daily"]):
            if live_pred_df is not None and not live_pred_df.empty and "svr_pred" in live_pred_df.columns:
                last = live_pred_df.iloc[-1]
                pred_val = float(last["svr_pred"])
                risk_label, _, risk_lvl, risk_desc = deficit_risk(pred_val)
                date_str = last["date"].strftime("%B %Y") if hasattr(last["date"], "strftime") else str(last["date"])
                return (
                    f"**Forecasting Resolution Notice:**\n\n"
                    f"HydroPulse-SVR operates on a **monthly hydrological time-step** driven by large-scale ocean-atmospheric ENSO indices rather than a 3-day daily meteorological scale.\n\n"
                    f"**Next Monthly SVR Forecast Cycle:**\n"
                    f"- **Forecast Horizon:** Next consecutive month following {date_str}\n"
                    f"- **Predicted Next-Month Inflow Deficit:** **{pred_val:+.1f}%**\n"
                    f"- **Forecasted Risk Level:** **{risk_label}** (Tier {risk_lvl}/4)\n"
                    f"- **Advisory:** {risk_desc}\n\n"
                    f"*(This model has no daily or 72-hour forecast; use the monthly figure above.)*"
                )

        # ── 3. Risk Level for This Month / Current Risk ──
        if any(w in q_lower for w in ["risk level for this month", "risk level", "current risk", "risk this month", "monthly risk", "what is the risk"]):
            if live_pred_df is not None and not live_pred_df.empty and "svr_pred" in live_pred_df.columns:
                last = live_pred_df.iloc[-1]
                pred_val = float(last["svr_pred"])
                risk_label, _, risk_lvl, risk_desc = deficit_risk(pred_val)
                date_str = last["date"].strftime("%B %Y") if hasattr(last["date"], "strftime") else str(last["date"])
                oni_v = float(last.get("ONI", float("nan")))
                phase = str(last.get("ENSO_Phase", "Neutral"))
                return (
                    f"**KRS Basin Risk Evaluation (inputs from {date_str}; forecast is for the following month):**\n\n"
                    f"- **Forecasted Deficit:** **{pred_val:+.1f}%**\n"
                    f"- **Risk Classification:** **{risk_label}** (Tier {risk_lvl} of 4)\n"
                    f"- **Institutional Guidance:** {risk_desc}\n"
                    f"- **ENSO State:** ONI = {oni_v:+.2f}°C ({phase})\n\n"
                    f"**Deficit Risk Scale:**\n"
                    f"- **Surplus / Low Risk:** Deficit < 20%\n"
                    f"- **Moderate Risk:** 20% ≤ Deficit < 40%\n"
                    f"- **High Risk:** 40% ≤ Deficit < 60%\n"
                    f"- **Severe Risk:** Deficit ≥ 60%"
                )

        # ── 4. Year-Wise Risk Analysis ──
        if any(w in q_lower for w in ["year-wise", "year wise", "yearly risk", "risk by year", "historical year", "annual risk"]):
            if live_pred_df is not None and not live_pred_df.empty and "svr_pred" in live_pred_df.columns:
                yearly_summary = live_pred_df.groupby(live_pred_df["date"].dt.year.rename("Year")).agg(
                    avg_pred=("svr_pred", "mean"),
                    max_pred=("svr_pred", "max"),
                    high_risk_cnt=("svr_pred", lambda x: int((x >= HIGH_RISK_PCT).sum())),
                    severe_cnt=("svr_pred", lambda x: int((x >= 60).sum())),
                ).reset_index()

                table_lines = [
                    f"| Year | Avg Predicted Deficit | Max Deficit | High-Risk Months (≥{HIGH_RISK_PCT:.0f}%) | Severe (≥60%) |",
                    "| :---: | :---: | :---: | :---: | :---: |"
                ]
                for _, row in yearly_summary.iterrows():
                    y = int(row["Year"])
                    table_lines.append(f"| {y} | {row['avg_pred']:+.1f}% | {row['max_pred']:+.1f}% | {int(row['high_risk_cnt'])} | {int(row['severe_cnt'])} |")

                table_str = "\n".join(table_lines)
                worst_idx = yearly_summary["avg_pred"].idxmax()
                worst_yr = yearly_summary.loc[worst_idx]
                best_idx = yearly_summary["avg_pred"].idxmin()
                best_yr = yearly_summary.loc[best_idx]
                return (
                    f"**Historical Year-Wise Risk & Deficit Analysis:**\n\n"
                    f"{table_str}\n\n"
                    f"**Basin Insights:**\n"
                    f"- **Highest Deficit Year:** **{int(worst_yr['Year'])}** with average predicted deficit of **{worst_yr['avg_pred']:+.1f}%** ({int(worst_yr['severe_cnt'])} severe months).\n"
                    f"- **Lowest Deficit Year:** **{int(best_yr['Year'])}** with average predicted deficit of **{best_yr['avg_pred']:+.1f}%**.\n\n"
                    f"*Each month's value is the forecast for the following month. Train/val years are in-sample fits; only the test split is out-of-sample.*"
                )

        # ── 5. What Does the ONI Value Mean ──
        if any(w in q_lower for w in ["oni value", "oni mean", "what is oni", "what does the oni", "oceanic nino"]):
            if live_df is not None and not live_df.empty and "ONI" in live_df.columns:
                latest_oni = float(live_df.iloc[-1]["ONI"])
                now_line = f"- **Latest Dataset Value ({live_df.iloc[-1]['date']:%B %Y}):** **{latest_oni:+.2f}°C** ({oni_to_phase(latest_oni)})\n\n"
            else:
                now_line = "- **Latest Dataset Value:** not available (master data missing)\n\n"
            return (
                f"**Oceanic Niño Index (ONI) Explanation:**\n\n"
                f"{now_line}"
                f"**Definition & Scientific Basis:**\n"
                f"The ONI is NOAA's benchmark indicator for monitoring El Niño–Southern Oscillation (ENSO). "
                f"It measures the 3-month running mean of Sea Surface Temperature (SST) anomalies in the **Niño 3.4 region** (5°N–5°S, 120°W–170°W).\n\n"
                f"**Thresholds:**\n"
                f"- **El Niño (Warm Phase):** ONI ≥ **+0.5°C** (Suppresses Southwest Monsoon convection over the Western Ghats catchment, decreasing KRS inflow).\n"
                f"- **La Niña (Cool Phase):** ONI ≤ **-0.5°C** (Promotes normal to excess monsoon rainfall).\n"
                f"- **Neutral:** **-0.5°C < ONI < +0.5°C** (Normal circulation)."
            )

        # ── 6. Explain the Standardized Score ──
        if any(w in q_lower for w in ["standardized score", "standardized", "z-score", "z score", "standard deviation", "standardscaler"]):
            return (
                f"**Standardized Score (Z-Score) Explanation:**\n\n"
                f"In HydroPulse-SVR, all {len(FEATURE_COLS)} model inputs are transformed before SVR ingestion using Z-score standardization (saved StandardScaler):\n\n"
                f"$$Z = \\frac{{X - \\mu}}{{\\sigma}}$$\n\n"
                f"Where:\n"
                f"- $X$ = raw physical value (e.g. Inflow in MCM, Rainfall in mm, ONI in °C)\n"
                f"- $\\mu$ = mean of the scaler's fitting data (the pre-test period, not the test set)\n"
                f"- $\\sigma$ = standard deviation of that same data\n\n"
                f"**Why SVR Requires Standardization:**\n"
                f"The Support Vector Regressor uses a Radial Basis Function (RBF) kernel $K(x, x') = \\exp(-\\gamma ||x - x'||^2)$. "
                f"Without standardization, features with large numbers (such as Inflow in the hundreds or thousands of MCM) "
                f"would completely dominate low-magnitude features (such as ONI or seasonal sine/cosine).\n\n"
                f"**Score Interpretation:**\n"
                f"- **Z = 0.0:** Equal to the overall mean of that feature in the scaler's fitting data.\n"
                f"- **Z > +1.0:** Significantly above normal (+1 standard deviation).\n"
                f"- **Z < -1.0:** Significantly below normal (-1 standard deviation)."
            )

        # ── 7. Current SVR Model Accuracy ──
        if any(w in q_lower for w in ["svr model accuracy", "model accuracy", "current accuracy", "svr accuracy", "model performance", "accuracy", "rmse"]) \
                or re.search(r"\b(r2|r²|mae)\b", q_lower):
            r = _svr_metrics(live_met_df)
            if r is not None:
                t_rng, t_n = _test_info(live_pred_df)
                on = f"{t_rng}, N={t_n}" if t_rng else "test split"
                r2, rmse, mae, mbe = (float(r[c]) for c in ("R2", "RMSE", "MAE", "MBE"))
                w10, w20 = float(r["within_10pct"]) * 100, float(r["within_20pct"]) * 100
                best = float(live_met_df["RMSE"].min())
                rank = "lowest RMSE of all models listed" if rmse <= best else f"not the lowest RMSE; best listed is {best:.2f}%"
                bench = "\n".join(
                    f"- **{m['model']}:** RMSE = **{float(m['RMSE']):.2f}%** | $R^2$ = **{float(m['R2']):.3f}**"
                    for _, m in live_met_df.iterrows()
                )
                return (
                    f"**Operational SVR-RBF Model Performance (out-of-sample test set, {on}):**\n\n"
                    f"- **$R^2$ Score (Variance Explained):** **{r2:.3f}** ({r2*100:.1f}%)\n"
                    f"- **RMSE (Root Mean Squared Error):** **{rmse:.2f}%** ({rank})\n"
                    f"- **MAE (Mean Absolute Error):** **{mae:.2f}%**\n"
                    f"- **Mean Bias Error (MBE, predicted − actual):** **{mbe:+.2f}%**\n"
                    f"- **Absolute error within ±10 percentage points:** **{w10:.1f}%**\n"
                    f"- **Absolute error within ±20 percentage points:** **{w20:.1f}%**\n\n"
                    f"**Benchmark Comparison (same test split, from metrics.csv):**\n{bench}\n\n"
                    f"Metrics use the test split only; train/val rows are in-sample because the final model is refit on them. "
                    f"With this few test months the estimates are uncertain."
                )
            return "Model metrics are not available. Run `train_model.py` to generate `models/metrics.csv`."

        # ── 8. Explain the Latest Diagnostic Results ──
        if any(w in q_lower for w in ["diagnostic results", "latest diagnostic", "explain diagnostics", "diagnostics", "diagnostic table"]):
            diag_lines = [
                "| Feature | Scientific Role in Model |",
                "| :--- | :--- |",
                "| **ONI** | Macro ocean thermal anomaly (°C); triggers monsoon suppression when > +0.5°C |",
                "| **SOI** | Southern Oscillation atmospheric pressure delta; negative values signal El Niño |",
                "| **ONI Lag-2 / Lag-3** | Captures oceanic wave propagation delay into Western Ghats |",
                "| **Rainfall (mm)** | Catchment precipitation fueling reservoir runoff |",
                "| **Inflow & Lag-1 (MCM)** | Autoregressive hydrological momentum; river baseflow memory |",
                "| **Storage % FRL** | Initial reservoir storage condition determining buffer capacity against deficit |",
                "| **Month Sin / Cos** | Harmonic encoding of the annual Southwest Monsoon seasonality cycle |",
                "| **Current Deficit %** | Prior month's shortfall propagating forward into consecutive months |"
            ]
            diag_str = "\n".join(diag_lines)
            return (
                f"**Model Input Diagnostics Explanation:**\n\n"
                f"The SVR-RBF model evaluates {len(FEATURE_COLS)} hydrological and ocean-atmospheric features. "
                f"In the Diagnostics table on the Deficit Prediction page, each feature is displayed with both its raw physical value and its standardized Z-score:\n\n"
                f"{diag_str}\n\n"
                f"**Diagnostic Interpretation:**\n"
                f"- Features with $|Z| > 1.5$ are far from the scaler's mean, i.e. unusual inputs relative to the training data; "
                f"predictions for such inputs rely on extrapolation and are less reliable.\n"
                f"- Use the What-If tool to see how the predicted deficit responds to each input."
            )

        # ── SVR Model Input Features Listing ──
        if any(w in q_lower for w in ["feature", "input parameter", "parameters", "variables"]):
            return (
                "**SVR Model Input Features (11 total):**\n"
                "1. **ONI** — Oceanic Niño Index (°C)\n"
                "2. **SOI** — Southern Oscillation Index\n"
                "3. **ONI Lag-2** — ONI value 2 months prior\n"
                "4. **ONI Lag-3** — ONI value 3 months prior\n"
                "5. **Rainfall (mm)** — Current month catchment rainfall\n"
                "6. **Inflow (MCM)** — Current month reservoir inflow\n"
                "7. **Inflow Lag-1 (MCM)** — Previous month inflow\n"
                "8. **Storage % FRL** — Reservoir storage as % of Full Reservoir Level\n"
                "9. **Month Sin** — Seasonal harmonic (sine component)\n"
                "10. **Month Cos** — Seasonal harmonic (cosine component)\n"
                "11. **Current Deficit %** — Autoregressive lag of current deficit"
            )

        # ── General Deficit Prediction Query ──
        if any(w in q_lower for w in ["predict", "prediction", "forecast"]):
            if live_pred_df is not None and not live_pred_df.empty and "svr_pred" in live_pred_df.columns:
                last = live_pred_df.iloc[-1]
                pred_val = float(last["svr_pred"])
                risk_label, _, risk_lvl, risk_desc = deficit_risk(pred_val)
                date_str = last["date"].strftime("%B %Y") if hasattr(last["date"], "strftime") else str(last["date"])
                return (
                    f"**Next-Month SVR Deficit Forecast (month after {date_str}):**\n\n"
                    f"- **Predicted Inflow Deficit:** **{pred_val:+.1f}%**\n"
                    f"- **Risk Classification:** **{risk_label}** (Level {risk_lvl}/4)\n"
                    f"- **Guidance:** {risk_desc}\n\n"
                    f"You can also use the **Deficit Prediction** page to adjust input parameters and test what-if scenarios in real-time."
                )

        # ── Reservoir Storage & Specs ──
        if any(w in q_lower for w in ["storage", "capacity", "reservoir level", "frl", "tmc"]):
            if live_df is not None and not live_df.empty and "storage_pct_frl" in live_df.columns:
                last_row  = live_df.iloc[-1]
                storage_v = float(last_row["storage_pct_frl"])
                date_str  = last_row["date"].strftime("%B %Y") if hasattr(last_row["date"], "strftime") else ""
                status    = "Adequate (>60%)" if storage_v >= 60 else ("Low (30–60%)" if storage_v >= 30 else "Critical (<30%)")
                return (
                    f"**KRS Reservoir Storage ({date_str}):**\n\n"
                    f"- **Storage % FRL:** **{storage_v:.1f}%** — Status: **{status}**\n"
                    f"- **Full Reservoir Level (FRL):** {KRS_FRL_FT} ft (~49.45 TMC ≈ 1,400 MCM at FRL; 1 TMC = 28.317 MCM)\n"
                    f"- Storage % FRL is storage as a percentage of that full-reservoir volume."
                )

        # ── Rainfall Dynamics ──
        if any(w in q_lower for w in ["rainfall", "monsoon", "precipitation"]) or re.search(r"\brain\b", q_lower):
            if live_df is not None and not live_df.empty and "rainfall_mm" in live_df.columns:
                last_row = live_df.iloc[-1]
                rain_v   = float(last_row["rainfall_mm"])
                date_str = last_row["date"].strftime("%B %Y") if hasattr(last_row["date"], "strftime") else ""
                avg_rain = float(live_df["rainfall_mm"].mean())
                return (
                    f"**Catchment Rainfall Status ({date_str}):**\n\n"
                    f"- **Observed Rainfall:** **{rain_v:.0f} mm**\n"
                    f"- **Historical Average:** **{avg_rain:.0f} mm/month**\n"
                    f"- The KRS catchment depends heavily on Southwest Monsoon precipitation (June–September) "
                    f"in the Western Ghats (Kodagu district). Rainfall deficits correlate strongly with positive ONI (El Niño) events."
                )

        # ── Inflow ──
        if re.search(r"\b(inflow|flow|mcm)\b", q_lower):   # whole words: not "workflow" / "overflow"
            if live_df is not None and not live_df.empty and "inflow_mcm" in live_df.columns:
                last_row = live_df.iloc[-1]
                inflow_v = float(last_row["inflow_mcm"])
                date_str = last_row["date"].strftime("%B %Y") if hasattr(last_row["date"], "strftime") else ""
                avg_inf  = float(live_df["inflow_mcm"].mean())
                return (
                    f"**KRS Reservoir Inflow Status ({date_str}):**\n\n"
                    f"- **Latest Inflow:** **{inflow_v:.1f} MCM**\n"
                    f"- **Historical Monthly Mean:** **{avg_inf:.1f} MCM**\n"
                    f"- Inflow is the primary driver of reservoir storage replenishment and hydropower peak-generation capacity."
                )

        # ── SOI (Southern Oscillation Index) ──
        if "southern oscillation" in q_lower or re.search(r"\bsoi\b", q_lower):
            if live_df is not None and not live_df.empty and "SOI" in live_df.columns:
                last_row = live_df.iloc[-1]
                soi_v    = float(last_row["SOI"])
                date_str = last_row["date"].strftime("%B %Y") if hasattr(last_row["date"], "strftime") else ""
                interp   = "El Niño-like conditions" if soi_v < -0.5 else ("La Niña-like conditions" if soi_v > 0.5 else "Neutral conditions")
                return (
                    f"**Southern Oscillation Index ({date_str}):**\n\n"
                    f"- **SOI Value:** **{soi_v:+.2f}** ({interp})\n"
                    f"- Negative SOI values (< -0.5) denote reduced surface pressure in Tahiti relative to Darwin, confirming El Niño circulation."
                )

        # ── Domain QA: keyword routes, then match against the question text ──
        if re.search(r"\b(action|advis\w*|what to do|mitigat\w*)\b", q_lower):
            return domain_qa["What action is advised during High Risk?"]
        if "risk factor" in q_lower:
            return domain_qa["What are key risk factors for KRS basin?"]
        for k, v in domain_qa.items():
            # reverse containment only for real fragments: a 1-3 letter query matched every key
            if k.lower() in q_lower or (len(q_lower) >= 4 and q_lower in k.lower()):
                return v

        # ── Contextual General Fallback ──
        return (
            f"**HydroPulse AI Assistant:** Regarding *'{user_q}'*, the console monitors KRS reservoir "
            f"inflow deficit using {len(FEATURE_COLS)} ocean-atmospheric and basin hydrological indicators. "
            "Try asking:\n"
            "- *'What is the current water deficit?'*\n"
            "- *'What is the risk level for this month?'*\n"
            "- *'Show me the year-wise risk analysis.'*\n"
            "- *'What does the ONI value mean?'*\n"
            "- *'What is the current SVR model accuracy?'*\n"
            "- *'Explain the latest diagnostic results.'*"
        )

    # ── Slide-Out Sidebar Modal Container ──
    st.markdown('<div class="hp-chat-sidebar-backdrop"></div>', unsafe_allow_html=True)
    with st.container(key="chat_sidebar_panel"):
        # Sidebar Header with Title & Close Button
        col_hdr_txt, col_hdr_btn = st.columns([8.2, 1.8], vertical_alignment="center")
        with col_hdr_txt:
            st.markdown(f"""
            <div style="line-height:1.2;">
                <span style="font-weight:700;font-size:0.98rem;color:{_NAVY};">HydroPulse AI Assistant</span><br>
                <span style="font-size:0.78rem;color:{_TEXT_MUT};">KRS Basin Hydrological & SVR Console</span>
            </div>
            """, unsafe_allow_html=True)
        with col_hdr_btn:
            if st.button("\u2715", key="chat_sidebar_close_btn", help="Close AI Assistant (Esc)"):
                st.session_state["chat_open"] = False
                st.rerun()

        st.markdown(f'<hr style="margin:8px 0 10px 0; border:none; border-top:1px solid {_BORDER};">', unsafe_allow_html=True)

        # Suggested Prompts (Pills)
        suggested_prompts = [
            "What is the current water deficit?",
            "What is the risk level for this month?",
            "Show me the year-wise risk analysis.",
            "What is the predicted deficit for the next three days?",
            "What does the ONI value mean?",
            "Explain the standardized score.",
            "What is the current SVR model accuracy?",
            "Explain the latest diagnostic results.",
        ]

        with st.expander("Suggested Inquiries", expanded=(len(st.session_state["chat_history"]) == 0)):
            for idx, p_text in enumerate(suggested_prompts):
                if st.button(p_text, key=f"chat_pill_{idx}", width="stretch"):
                    st.session_state["chat_history"].append({"role": "user", "content": p_text})
                    with st.spinner("Analyzing KRS basin data..."):
                        reply = answer_query(p_text)
                    st.session_state["chat_history"].append({"role": "assistant", "content": reply})
                    st.rerun()

        # Chat Messages Scroll Area
        chat_box = st.container(height=360)
        with chat_box:
            if not st.session_state["chat_history"]:
                st.markdown(
                    f'<div style="text-align:center;color:{_TEXT_MUT};font-size:0.84rem;padding:30px 10px;">'
                    'Ask any question regarding KRS water deficit, ENSO indices, model accuracy, or basin risk.'
                    '</div>',
                    unsafe_allow_html=True,
                )
            else:
                for m in st.session_state["chat_history"]:
                    with st.chat_message(m["role"]):
                        st.markdown(m["content"])

        # Bottom Message Input Form
        with st.form("chat_sidebar_form", clear_on_submit=True):
            col_inp, col_snd = st.columns([7.8, 2.2], vertical_alignment="center")
            with col_inp:
                msg_input = st.text_input(
                    "Message",
                    placeholder="Ask a question... (Press Enter)",
                    label_visibility="collapsed",
                    key="chat_sidebar_text_input",
                )
            with col_snd:
                send_clicked = st.form_submit_button("Send", width="stretch")

        if send_clicked and msg_input.strip():
            q_text = msg_input.strip()
            st.session_state["chat_history"].append({"role": "user", "content": q_text})
            with st.spinner("Analyzing KRS basin data..."):
                ans_text = answer_query(q_text)
            st.session_state["chat_history"].append({"role": "assistant", "content": ans_text})
            st.rerun()

        if st.session_state["chat_history"]:
            if st.button("Clear Conversation", key="chat_sidebar_clear_btn"):
                st.session_state["chat_history"] = []
                st.rerun()


# ============================================================
# ACCESSIBILITY / UX ENHANCER (tiny script; the app works without it)
# ============================================================

_A11Y_JS = """<script>
(function () {
  var win = window, doc = document;
  try { if (window.frameElement && window.parent && window.parent.document) { win = window.parent; doc = win.document; } } catch (e) {}
  win.__hpActiveNav = "__ACTIVE__";
  function apply() {
    try {
      doc.querySelectorAll('[class*="st-key-nav_"] button').forEach(function (b) { b.removeAttribute('aria-current'); });
      var cur = doc.querySelector('.st-key-' + win.__hpActiveNav + ' button');
      if (cur) cur.setAttribute('aria-current', 'page');
      var nav = doc.querySelector('.st-key-hp_navbar');
      if (nav) nav.setAttribute('role', 'navigation'), nav.setAttribute('aria-label', 'Main navigation');
      var close = doc.querySelector('.st-key-chat_sidebar_close_btn button');
      if (close) close.setAttribute('aria-label', 'Close AI assistant');
      var panel = doc.querySelector('[class*="st-key-chat_sidebar_panel"]');
      if (panel) {
        panel.setAttribute('role', 'dialog');
        panel.setAttribute('aria-label', 'HydroPulse AI assistant');
        var box = panel.querySelector(':scope > [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"]');
        if (box) {
          var msgs = box.querySelectorAll('[data-testid="stChatMessage"]');
          if (String(msgs.length) !== box.getAttribute('data-hp-count')) {
            box.setAttribute('data-hp-count', String(msgs.length));
            if (msgs.length) {   // show the question and the start of the newest answer, not its tail
              var target = msgs.length > 1 ? msgs[msgs.length - 2] : msgs[0];
              var go = function () { box.scrollTop = Math.max(0, target.offsetTop - box.offsetTop - 4); };
              go(); var iv = win.setInterval(go, 100); win.setTimeout(function () { win.clearInterval(iv); }, 1800);   // Streamlit scrolls to the bottom after render
            }
          }
        }
      }
    } catch (e) {}
  }
  win.__hpApply = apply;
  if (!win.__hpObs) {
    var t = null;
    win.__hpObs = new win.MutationObserver(function () { win.clearTimeout(t); t = win.setTimeout(function () { win.__hpApply(); }, 120); });
    win.__hpObs.observe(doc.body, { childList: true, subtree: true });
    doc.addEventListener('keydown', function (ev) {
      if (ev.key !== 'Escape') return;
      var c = doc.querySelector('.st-key-chat_sidebar_close_btn button');
      if (c && doc.querySelector('[class*="st-key-chat_sidebar_panel"]')) c.click();
    });
  }
  apply();
})();
</script>"""


def render_a11y_script():
    try:
        st.html(_A11Y_JS.replace("__ACTIVE__", NAV_KEYS.get(st.session_state.get("current_page", "Overview"), "nav_Overview")),
                unsafe_allow_javascript=True)
    except TypeError:   # older Streamlit without unsafe_allow_javascript: skip the enhancement silently
        pass


# ============================================================
# FOOTER
# ============================================================

def _footer_metrics() -> str:
    """Footer metric text, read live from metrics.csv / predictions.csv."""
    r = _svr_metrics(load_metrics())
    if r is None:
        return "SVR-RBF · metrics not available"
    rng, _ = _test_info(load_predictions())
    return f"SVR-RBF · RMSE {float(r['RMSE']):.2f}% · R² {float(r['R2']):.3f} · Test period {rng or 'n/a'}"


def render_footer():
    st.markdown(f"""<div class="hp-footer">
    <span><strong>HydroPulse-SVR</strong> — KRS Basin Inflow Deficit Prediction</span>
    <span>{_footer_metrics()}</span>
    <span>Data: ONI rebuilt from Niño 3.4 SST anomaly, SOI, WRI KRS reservoir and rainfall · Built with Streamlit + Plotly</span>
</div>""", unsafe_allow_html=True)


# ============================================================
# MAIN
# ============================================================

def main():
    # ── Load data ──
    df      = load_data()
    pred_df = load_predictions()
    met_df  = load_metrics()
    model, scaler = load_model()

    # Cache into session state for components and chatbot
    st.session_state["df"] = df
    st.session_state["pred_df"] = pred_df
    st.session_state["met_df"] = met_df

    page = st.session_state.get("current_page", "Overview")

    # ── Institutional presentation header at top of first page (Overview) ──
    if page == "Overview":
        render_project_presentation_header()

    # ── Top nav bar ──
    render_navbar()

    # ── Route to page (an unexpected data/model problem shows a friendly message, never a traceback) ──
    try:
        if page == "Overview":
            page_overview(df, pred_df, met_df)
        elif page == "ENSO Analysis":
            page_enso(df)
        elif page == "Reservoir & Rainfall":
            page_hydrology(df)
        elif page == "Model Performance":
            page_model_performance(pred_df, met_df)
        elif page == "Deficit Prediction":
            page_deficit_prediction(model, scaler)
        elif page == "Risk Analysis":
            page_risk_analysis(df, pred_df)
        else:
            page_overview(df, pred_df, met_df)
    except Exception as exc:   # script-control exceptions (st.rerun / st.stop) are BaseException and pass through
        st.error("This page could not be displayed because of an unexpected data or model problem. "
                 "Refresh the page, or regenerate the files with `data_pipeline.py` and `train_model.py`.")
        st.caption(f"Technical detail: {type(exc).__name__}: {exc}")
        render_footer()

    # ── Floating HydroPulse Assistant ──
    render_assistant()
    render_a11y_script()


# Streamlit executes this script top to bottom (module name is not "__main__"), so call main() unconditionally.
main()
