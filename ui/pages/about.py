"""Page 04 — À propos de Numa."""

from __future__ import annotations

import streamlit as st

from ui.components import render_page_hero


def render_page() -> None:
    """Affiche la présentation éditoriale et technique de Numa."""
    st.html(
        render_page_hero(
            title="À propos de Numa",
            subtitle=(
                "Numa est une application de vision par ordinateur dédiée à l'identification "
                "automatique de la valeur faciale des billets FCFA de l'espace UEMOA."
            ),
        )
    )

    st.html(
        '<div class="nm-about-grid">'
        '  <article class="nm-card">'
        '    <h2 class="nm-empty-title" style="margin-bottom: 0.5rem;">Mission & périmètre</h2>'
        '    <p class="nm-note-desc">'
        "      Identifier rapidement la valeur faciale d'un billet FCFA (500, 1 000, 2 000, "
        "      5 000 ou 10 000 FCFA, gamme actuelle BCEAO) à partir d'une simple photographie "
        '      du billet entier, recto ou verso.'
        '    </p>'
        '    <p class="nm-note-meta" style="margin-top: 0.65rem;">'
        "      Numa effectue uniquement une classification visuelle de la coupure et ne "
        "      certifie pas l'authenticité du billet."
        '    </p>'
        '  </article>'
        '  <article class="nm-card">'
        '    <h2 class="nm-empty-title" style="margin-bottom: 0.5rem;">Fonctionnement</h2>'
        '    <p class="nm-note-desc">'
        "      L'image importée est redimensionnée en 224 × 224 pixels (RGB avec conservation "
        '      des proportions), puis transmise au réseau ResNet50 fine-tuné. Le modèle '
        '      retourne la classe la plus probable et son score de confiance. En dessous du '
        '      seuil défini, Numa invite à reprendre la photographie.'
        '    </p>'
        '  </article>'
        '</div>'
        '<section class="nm-card">'
        '  <h2 class="nm-empty-title" style="margin-bottom: 0.9rem;">Socle technologique</h2>'
        '  <div class="nm-tech-grid">'
        '    <div class="nm-tech-card">'
        '      <p class="nm-tech-name">Python</p>'
        '      <p class="nm-tech-role">Orchestration, prétraitement des images et exécution du modèle.</p>'
        '    </div>'
        '    <div class="nm-tech-card">'
        '      <p class="nm-tech-name">Streamlit</p>'
        '      <p class="nm-tech-role">Interface web interactive multipage et gestion de session.</p>'
        '    </div>'
        '    <div class="nm-tech-card">'
        '      <p class="nm-tech-name">TensorFlow / Keras</p>'
        '      <p class="nm-tech-role">Chargement et inférence du modèle entraîné (.keras).</p>'
        '    </div>'
        '    <div class="nm-tech-card">'
        '      <p class="nm-tech-name">ResNet50</p>'
        '      <p class="nm-tech-role">Architecture de vision par ordinateur fine-tunée sur 5 classes.</p>'
        '    </div>'
        '  </div>'
        '</section>'
    )
