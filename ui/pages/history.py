"""Page 02 — Historique des reconnaissances de la session."""

from __future__ import annotations

import streamlit as st

from ui.components import render_history_item, render_page_hero
from ui.icons import render_icon

FILTER_OPTIONS: list[str] = [
    "Toutes les coupures",
    "500 FCFA",
    "1 000 FCFA",
    "2 000 FCFA",
    "5 000 FCFA",
    "10 000 FCFA",
    "Confiance insuffisante",
]


def render_page() -> None:
    """Affiche l'historique des analyses effectuées durant la session courante."""
    st.html(
        render_page_hero(
            title="Historique",
            subtitle="Analyses de la session en cours.",
        )
    )

    history: list[dict] = st.session_state.get("history", [])

    if not history:
        icon = render_icon("history", size=26, stroke_width=1.75)
        st.html(
            '<section class="nm-card">'
            '  <div class="nm-empty-center">'
            f'    <div style="color: var(--c-forest);">{icon}</div>'
            '    <h2 class="nm-empty-title">Aucune analyse</h2>'
            '  </div>'
            '</section>'
        )
        return

    col_filter, col_action = st.columns([2, 1], gap="medium")
    with col_filter:
        selected = st.selectbox(
            "Filtrer par coupure",
            options=FILTER_OPTIONS,
            label_visibility="collapsed",
            key="history_filter",
        )
    with col_action:
        if st.button("Vider l'historique", use_container_width=True, key="clear_history"):
            st.session_state.history = []
            st.rerun()

    filtered = []
    for entry in history:
        if selected == "Toutes les coupures":
            filtered.append(entry)
        elif selected == "Confiance insuffisante":
            if entry["status"] != "detected":
                filtered.append(entry)
        else:
            target = selected.replace(" FCFA", "")
            if entry["status"] == "detected" and entry.get("denomination") == target:
                filtered.append(entry)

    if not filtered:
        st.html(
            '<section class="nm-card">'
            '  <div class="nm-empty-center">'
            '    <p class="nm-empty-sub">Aucune entrée ne correspond à ce filtre.</p>'
            '  </div>'
            '</section>'
        )
        return

    for entry in filtered:
        st.html(render_history_item(entry))
