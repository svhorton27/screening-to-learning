"""Owner configuration. Secrets stay out of the dashboard and source code."""
import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / '.env', override=False)
load_dotenv(ROOT.parent / '.env', override=False)


def get_setting(name, default=''):
    value = os.environ.get(name)
    if value:
        return value
    import streamlit as st
    try:
        return st.secrets.get(name, default)
    except FileNotFoundError:
        return default


def model_directory():
    return str(get_setting('MODEL_DIR', ROOT.parent / 'milestone3_item_recommendations/ad9d20f05e89/trained_model'))
