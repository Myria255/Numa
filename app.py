"""NUMA — Application multipage Streamlit de reconnaissance des billets FCFA."""

from __future__ import annotations

import os

# Défini avant tout import indirect de TensorFlow (via ui.pages.recognition -> predire)
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from pathlib import Path
from typing import Any

import streamlit as st
from PIL import Image

from ui.components import render_brand_lockup, render_footer, render_scope_badge
from ui.pages import history, recognition

BASE_DIR = Path(__file__).resolve().parent
STYLES_PATH = BASE_DIR / "ui" / "styles.css"


def _build_page_icon() -> Image.Image:
    """Crée une icône d'onglet minimaliste aux couleurs Deep Forest Green de NUMA."""
    icon = Image.new("RGB", (32, 32), "#123C32")
    for x in range(32):
        icon.putpixel((x, 0), (234, 227, 213))
        icon.putpixel((x, 31), (234, 227, 213))
    for y in range(32):
        icon.putpixel((0, y), (234, 227, 213))
        icon.putpixel((31, y), (234, 227, 213))
    return icon


st.set_page_config(
    page_title="NUMA — Reconnaître chaque billet.",
    page_icon=_build_page_icon(),
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _init_session_state() -> None:
    """Initialise les clés de session partagées entre les pages."""
    defaults: dict[str, Any] = {
        "file_signature": None,
        "is_analyzing": False,
        "result": None,
        "error": None,
        "history": [],
        "confirm_clear_history": False,
        "uploader_version": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _load_css(path: Path) -> str:
    """Charge la feuille de style CSS depuis le disque."""
    return path.read_text(encoding="utf-8")


def _render_unified_navbar(
    page_recognition: Any,
    page_history: Any,
    current_page: Any,
) -> None:
    """Affiche un en-tête unifié intégrant logo NUMA, navigation active et badge UEMOA."""
    with st.container(key="navbar_shell"):
        col_brand, col_rec, col_hist, col_scope = st.columns(
            [2.3, 1.05, 0.95, 1.3],
            vertical_alignment="center",
        )
        with col_brand:
            st.html(render_brand_lockup())
        with col_rec:
            key = "nav_active" if current_page.url_path == "reconnaissance" else "nav_rec"
            with st.container(key=key):
                st.page_link(
                    page_recognition,
                    label="Reconnaissance",
                    use_container_width=True,
                )
        with col_hist:
            key = "nav_active" if current_page.url_path == "historique" else "nav_hist"
            with st.container(key=key):
                st.page_link(
                    page_history,
                    label="Historique",
                    use_container_width=True,
                )
        with col_scope:
            st.html(render_scope_badge())


def main() -> None:
    """Point d'entrée principal de l'application multipage NUMA."""
    _init_session_state()

    st.html(f"<style>{_load_css(STYLES_PATH)}</style>")

    page_recognition = st.Page(
        recognition.render_page,
        title="Reconnaissance",
        url_path="reconnaissance",
        default=True,
    )
    page_history = st.Page(
        history.render_page,
        title="Historique",
        url_path="historique",
    )

    current_page = st.navigation([page_recognition, page_history], position="hidden")

    _render_unified_navbar(page_recognition, page_history, current_page)
    current_page.run()
    st.html(render_footer())


if __name__ == "__main__":
    main()
