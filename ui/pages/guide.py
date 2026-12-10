"""Page 03 — Guide des billets FCFA (gamme actuelle UEMOA / BCEAO)."""

from __future__ import annotations

import streamlit as st

from ui.components import render_page_hero

BANKNOTES: tuple[dict[str, str], ...] = (
    {
        "value": "500",
        "label": "Billet de cinq cents francs CFA",
        "scope": "Gamme actuelle BCEAO / UEMOA · Classe de reconnaissance « 500 ».",
        "visual": "Reconnu sur photographie du billet entier, recto ou verso.",
    },
    {
        "value": "1 000",
        "label": "Billet de mille francs CFA",
        "scope": "Gamme actuelle BCEAO / UEMOA · Classe de reconnaissance « 1000 ».",
        "visual": "Reconnu sur photographie du billet entier, recto ou verso.",
    },
    {
        "value": "2 000",
        "label": "Billet de deux mille francs CFA",
        "scope": "Gamme actuelle BCEAO / UEMOA · Classe de reconnaissance « 2000 ».",
        "visual": "Reconnu sur photographie du billet entier, recto ou verso.",
    },
    {
        "value": "5 000",
        "label": "Billet de cinq mille francs CFA",
        "scope": "Gamme actuelle BCEAO / UEMOA · Classe de reconnaissance « 5000 ».",
        "visual": "Reconnu sur photographie du billet entier, recto ou verso.",
    },
    {
        "value": "10 000",
        "label": "Billet de dix mille francs CFA",
        "scope": "Gamme actuelle BCEAO / UEMOA · Classe de reconnaissance « 10000 ».",
        "visual": "Reconnu sur photographie du billet entier, recto ou verso.",
    },
)


def render_page() -> None:
    """Affiche la galerie des cinq coupures FCFA prises en charge par Numa."""
    st.html(
        render_page_hero(
            title="Guide des billets FCFA",
            subtitle=(
                "Les cinq coupures de la gamme actuelle BCEAO (espace UEMOA) prises en charge "
                "par le modèle de reconnaissance Numa."
            ),
            meta="Note : les visuels officiels BCEAO ne sont pas embarqués dans ce dépôt.",
        )
    )

    cards_html = []
    for note in BANKNOTES:
        cards_html.append(
            '<article class="nm-note-card">'
            '  <div class="nm-note-top">'
            f'    <div><span class="nm-note-value">{note["value"]}</span> '
            '         <span class="nm-note-unit">FCFA</span></div>'
            '    <div class="nm-note-faces">'
            '      <span class="nm-face-tag">Recto</span>'
            '      <span class="nm-face-tag">Verso</span>'
            '    </div>'
            '  </div>'
            f'  <p class="nm-note-desc"><strong>{note["label"]}</strong></p>'
            f'  <p class="nm-note-meta">{note["scope"]}</p>'
            f'  <p class="nm-note-meta">{note["visual"]}</p>'
            '</article>'
        )

    st.html(f'<div class="nm-grid-notes">{"".join(cards_html)}</div>')
