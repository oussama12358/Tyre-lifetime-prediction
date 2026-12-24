"""Shared Streamlit helpers: page setup, styling, cached loaders and friendly empty states."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.models.registry import list_trained_models, load_model, models_dir  # noqa: E402
from src.utils.config import artifacts_dir, get_path, load_config, load_physics_parameters, reports_dir  # noqa: E402
from src.utils.io import load_json, read_table  # noqa: E402

DISCLAIMER = "Independent prototype. Not Michelin software/data. All data are simulated."
FULL_DISCLAIMER = ("Independent engineering prototype - NOT Michelin software, NOT trained on Michelin data, "
                   "NOT an official Michelin product. All data are SIMULATED.")

CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1280px;}
h1, h2, h3 {letter-spacing: .2px;}
.kpi {background:#1a2029; border:1px solid #2a3340; border-left:4px solid #f2a900; border-radius:6px; padding:.8rem 1rem;}
.kpi .v {font-size:1.7rem; font-weight:700; color:#f2f4f8;}
.kpi .l {font-size:.78rem; text-transform:uppercase; letter-spacing:.08em; color:#9aa6b6;}
.banner {background:#2a2112; border:1px solid #6b4e0b; color:#f2cf7a; border-radius:6px; padding:.5rem .8rem; font-size:.85rem;}
.small {font-size:.8rem; color:#9aa6b6;}
</style>
"""


def setup_page(title: str, icon: str = "🛞") -> None:
    st.set_page_config(page_title=f"{title} · Tyre Lifetime Lab", page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown("### Tyre Lifetime Lab")
        st.markdown(f"<div class='banner'>{DISCLAIMER}</div>", unsafe_allow_html=True)
        with st.expander("About this project"):
            st.caption(FULL_DISCLAIMER)
    st.title(title)


def kpi(col, label: str, value: str) -> None:
    col.markdown(f"<div class='kpi'><div class='l'>{label}</div><div class='v'>{value}</div></div>", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_config():
    return load_config(), load_physics_parameters()


@st.cache_data(show_spinner="Loading dataset…")
def get_dataset() -> pd.DataFrame | None:
    cfg, _ = get_config()
    p = get_path(cfg, "synthetic_file")
    return read_table(p) if p.exists() else None


@st.cache_resource(show_spinner="Loading model…")
def get_model(name: str):
    cfg, _ = get_config()
    return load_model(models_dir(cfg) / f"{name}.joblib")


def available_models() -> list[str]:
    cfg, _ = get_config()
    return [m for m in list_trained_models(cfg) if m not in ("domain", "interval_calibrator", "bootstrap_ensemble")]


def get_metadata() -> dict | None:
    cfg, _ = get_config()
    p = artifacts_dir(cfg) / "training_metadata.json"
    return load_json(p) if p.exists() else None


def read_metric_csv(name: str) -> pd.DataFrame | None:
    cfg, _ = get_config()
    p = reports_dir(cfg) / "metrics" / name
    return pd.read_csv(p) if p.exists() else None


def require_models() -> bool:
    """Show a clear instruction (instead of fake numbers) when no trained model exists."""
    if available_models():
        return True
    st.warning("No trained models found. Nothing is displayed here until you train them:")
    st.code("python scripts/generate_data.py\npython scripts/train.py\npython scripts/evaluate.py", language="bash")
    return False


def require_dataset() -> bool:
    if get_dataset() is not None:
        return True
    st.warning("The synthetic dataset has not been generated yet:")
    st.code("python scripts/generate_data.py", language="bash")
    return False


def figure_if_exists(name: str, caption: str | None = None) -> bool:
    cfg, _ = get_config()
    p = reports_dir(cfg) / "figures" / name
    if p.exists():
        st.image(str(p), caption=caption, width="stretch")
        return True
    return False
