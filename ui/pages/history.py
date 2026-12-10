"""Page 02 — Historique des reconnaissances de la session."""

from __future__ import annotations

import streamlit as st

from ui.components import (
    render_history_item,
    render_history_kpis,
    render_page_hero,
)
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
        st.session_state.confirm_clear_history = False
        icon = render_icon("history", size=24, stroke_width=1.8)
        st.html(
            '<section class="nm-result" style="min-height: 220px;">'
            '  <div class="nm-center">'
            f'    <div style="color: var(--c-forest);">{icon}</div>'
            '    <h2 class="nm-center-title">Aucune reconnaissance effectuée</h2>'
            '    <p class="nm-center-desc">'
            "      Analysez un billet depuis l'onglet Reconnaissance pour le retrouver ici."
            '    </p>'
            '  </div>'
            '</section>'
        )
        return

    st.html(render_history_kpis(history))

    col_filter, col_action = st.columns([2.2, 1.0], gap="medium", vertical_alignment="center")
    with col_filter:
        selected = st.selectbox(
            "Filtrer par dénomination",
            options=FILTER_OPTIONS,
            label_visibility="collapsed",
            key="history_filter",
        )
    with col_action:
        if not st.session_state.get("confirm_clear_history", False):
            if st.button(
                "Vider l'historique",
                type="secondary",
                use_container_width=True,
                key="request_clear_history",
            ):
                st.session_state.confirm_clear_history = True
                st.rerun()

    if st.session_state.get("confirm_clear_history", False):
        st.html(
            '<div class="nm-confirm">'
            "  Voulez-vous vraiment vider l'historique de la session en cours ?"
            '</div>'
        )
        c_confirm, c_cancel, _ = st.columns([1.2, 1.0, 2.0], gap="small")
        with c_confirm:
            if st.button(
                "Confirmer",
                type="primary",
                use_container_width=True,
                key="clear_history",
            ):
                st.session_state.history = []
                st.session_state.confirm_clear_history = False
                st.rerun()
        with c_cancel:
            if st.button(
                "Annuler",
                type="secondary",
                use_container_width=True,
                key="cancel_clear_history",
            ):
                st.session_state.confirm_clear_history = False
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
            '<section class="nm-result" style="min-height: 150px;">'
            '  <div class="nm-center">'
            '    <p class="nm-center-desc">Aucune entrée pour ce filtre.</p>'
            '  </div>'
            '</section>'
        )
        return

    for entry in filtered:
        st.html(render_history_item(entry))
