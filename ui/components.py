"""Composants HTML réutilisables pour l'application multipage Numa."""

from __future__ import annotations

import html
from typing import Any

from ui.icons import render_icon

DENOMINATION_NAMES: dict[str, str] = {
    "500": "Billet de cinq cents francs CFA",
    "1 000": "Billet de mille francs CFA",
    "2 000": "Billet de deux mille francs CFA",
    "5 000": "Billet de cinq mille francs CFA",
    "10 000": "Billet de dix mille francs CFA",
}


def _numa_logo_svg() -> str:
    """Logo géométrique Numa évoquant la reconnaissance visuelle."""
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" '
        'fill="none" aria-hidden="true">'
        '  <path d="M4 9V6.5A2.5 2.5 0 0 1 6.5 4H9" stroke="#FAF9F5" stroke-width="2" stroke-linecap="round"/>'
        '  <path d="M15 4h2.5A2.5 2.5 0 0 1 20 6.5V9" stroke="#FAF9F5" stroke-width="2" stroke-linecap="round"/>'
        '  <path d="M20 15v2.5a2.5 2.5 0 0 1-2.5 2.5H15" stroke="#FAF9F5" stroke-width="2" stroke-linecap="round"/>'
        '  <path d="M9 20H6.5A2.5 2.5 0 0 1 4 17.5V15" stroke="#FAF9F5" stroke-width="2" stroke-linecap="round"/>'
        '  <rect x="8.5" y="9.5" width="7" height="5" rx="1.2" stroke="#EAE3D5" stroke-width="1.6"/>'
        '  <circle cx="12" cy="12" r="1.2" fill="#FFFFFF"/>'
        '</svg>'
    )


def render_app_header() -> str:
    """En-tête commun Numa présent sur toutes les pages."""
    globe_icon = render_icon("globe", size=13, stroke_width=2.0)
    return (
        '<header class="nm-header">'
        '  <div class="nm-brand">'
        f'    <div class="nm-logo">{_numa_logo_svg()}</div>'
        '    <div class="nm-brand-text">'
        '      <span class="nm-brand-name">Numa</span>'
        '      <span class="nm-brand-tagline">Reconnaître chaque billet.</span>'
        '    </div>'
        '  </div>'
        f'  <div class="nm-scope-badge">{globe_icon}<span>Zone UEMOA · BCEAO</span></div>'
        '</header>'
    )


def render_page_hero(title: str, subtitle: str, meta: str = "") -> str:
    """Section d'introduction uniforme pour chaque page."""
    safe_title = html.escape(title)
    safe_sub = html.escape(subtitle)
    meta_html = f'<div class="nm-hero-meta">{html.escape(meta)}</div>' if meta else ""
    return (
        '<section class="nm-hero">'
        f'  <h1 class="nm-hero-title">{safe_title}</h1>'
        f'  <p class="nm-hero-sub">{safe_sub}</p>'
        f'  {meta_html}'
        '</section>'
    )


def render_section_label(icon_name: str, text: str, hint: str = "") -> str:
    """Libellé de colonne avec icône Lucide."""
    icon = render_icon(icon_name, size=15, stroke_width=1.9)
    hint_html = f'<span class="nm-col-hint">{html.escape(hint)}</span>' if hint else ""
    return (
        '<div class="nm-col-head">'
        f'  <span class="nm-col-title">{icon}<span>{html.escape(text)}</span></span>'
        f'  {hint_html}'
        '</div>'
    )


def render_image_preview(
    image_b64: str,
    mime_type: str,
    filename: str,
    filesize: str = "",
    is_analyzing: bool = False,
) -> str:
    """Aperçu fidèle de la photographie importée."""
    safe_name = html.escape(filename)
    size_html = f'<span>{html.escape(filesize)}</span>' if filesize else ""
    scan_layer = (
        '<div class="nm-scan-layer" aria-hidden="true">'
        '  <div class="nm-scan-beam"></div>'
        '</div>'
        if is_analyzing
        else ""
    )
    return (
        '<div class="nm-preview">'
        '  <div class="nm-preview-frame">'
        f'    <img class="nm-preview-img" src="data:{mime_type};base64,{image_b64}" '
        f'         alt="Aperçu du billet : {safe_name}" />'
        f'    {scan_layer}'
        '  </div>'
        '  <div class="nm-file-bar">'
        f'    <span class="nm-file-name" title="{safe_name}">{safe_name}</span>'
        f'    {size_html}'
        '  </div>'
        '</div>'
    )


def render_empty_result(has_image: bool = False) -> str:
    """État initial ou en attente de lancement sur la page Reconnaissance."""
    icon = render_icon("banknote", size=24, stroke_width=1.75)
    title = "Prêt pour l'analyse" if has_image else "En attente d'une photo"
    return (
        '<section class="nm-card nm-result" aria-live="polite">'
        '  <div class="nm-empty-center">'
        f'    <div style="color: var(--c-forest);">{icon}</div>'
        f'    <h2 class="nm-empty-title">{title}</h2>'
        '    <p class="nm-empty-sub">Photo nette, billet entier et bien éclairé.</p>'
        '  </div>'
        '</section>'
    )


def render_analyzing_result() -> str:
    """État de chargement pendant l'exécution de MobileNetV2."""
    return (
        '<section class="nm-card nm-result" aria-live="polite" aria-busy="true">'
        '  <div class="nm-empty-center">'
        '    <div class="nm-scan-bar" aria-hidden="true"><div class="nm-scan-bar-fill"></div></div>'
        '    <h2 class="nm-empty-title">Analyse en cours</h2>'
        '  </div>'
        '</section>'
    )


def render_detected_result(denomination: str, confidence: float) -> str:
    """Carte de résultat lorsqu'une coupure FCFA est identifiée."""
    safe_denom = html.escape(denomination)
    pct = max(0.0, min(100.0, confidence * 100.0))
    pct_text = f"{pct:.2f} %"

    check_icon = render_icon("badge-check", size=15, stroke_width=2.0)
    gauge_icon = render_icon("gauge", size=15, stroke_width=1.9)

    return (
        '<section class="nm-card nm-result nm-result--detected" aria-live="polite">'
        '  <div>'
        f'    <div class="nm-kicker">{check_icon}<span>Coupure identifiée</span></div>'
        '    <div class="nm-amount-row">'
        f'      <span class="nm-amount">{safe_denom}</span>'
        '      <span class="nm-currency">FCFA</span>'
        '    </div>'
        '  </div>'
        '  <div class="nm-meter">'
        '    <div class="nm-meter-row">'
        f'      <span class="nm-meter-label">{gauge_icon}<span>Confiance</span></span>'
        f'      <span class="nm-meter-value">{pct_text}</span>'
        '    </div>'
        '    <div class="nm-meter-track" role="progressbar" '
        f'         aria-valuenow="{pct:.1f}" aria-valuemin="0" aria-valuemax="100">'
        f'      <div class="nm-meter-fill" style="width: {pct:.2f}%;"></div>'
        '    </div>'
        '  </div>'
        '</section>'
    )


def render_low_confidence_result(confidence: float) -> str:
    """Carte lorsque la confiance est inférieure au seuil du modèle."""
    camera_icon = render_icon("camera", size=15, stroke_width=2.0)
    pct_text = f"{max(0.0, min(100.0, confidence * 100.0)):.2f} %"
    return (
        '<section class="nm-card nm-result nm-result--retry" aria-live="polite">'
        '  <div>'
        f'    <div class="nm-kicker nm-kicker--warn">{camera_icon}<span>Confiance insuffisante</span></div>'
        '    <h2 class="nm-empty-title" style="font-size: 1.55rem; margin-top: 0.7rem;">Reprenez la photo</h2>'
        '    <p class="nm-empty-sub" style="margin-top: 0.4rem;">Photo nette, billet entier et bien éclairé.</p>'
        '  </div>'
        f'  <p class="nm-disclaimer">Confiance : {pct_text}</p>'
        '</section>'
    )


def render_error_result(title: str, message: str) -> str:
    """Carte d'erreur technique sobre."""
    alert_icon = render_icon("alert-circle", size=15, stroke_width=2.0)
    return (
        '<section class="nm-card nm-result nm-result--error" role="alert">'
        '  <div>'
        f'    <div class="nm-kicker nm-kicker--warn">{alert_icon}<span>Erreur de traitement</span></div>'
        f'    <h2 class="nm-empty-title" style="margin-top: 0.7rem;">{html.escape(title)}</h2>'
        f'    <p class="nm-empty-sub" style="margin-top: 0.4rem;">{html.escape(message)}</p>'
        '  </div>'
        '</section>'
    )


def render_history_item(entry: dict[str, Any]) -> str:
    """Construit une ligne/carte d'historique de session."""
    thumb_html = (
        f'<img class="nm-history-thumb" src="data:{entry["mime"]};base64,{entry["thumb_b64"]}" '
        f'alt="Miniature {html.escape(entry["filename"])}" />'
        if entry.get("thumb_b64")
        else ""
    )
    is_ok = entry["status"] == "detected"
    title = f'{entry["denomination"]} FCFA' if is_ok else "Confiance insuffisante"
    pill_cls = "nm-status-pill--ok" if is_ok else "nm-status-pill--warn"
    pill_text = "Identifié" if is_ok else "À reprendre"
    conf_text = f'{entry["confidence"] * 100:.2f} %'

    return (
        '<div class="nm-history-item">'
        f'  {thumb_html}'
        '  <div class="nm-history-info">'
        f'    <p class="nm-history-title">{html.escape(title)}</p>'
        f'    <p class="nm-history-meta">{html.escape(entry["timestamp"])} · '
        f'      {html.escape(entry["filename"])} · Confiance : {conf_text}</p>'
        '  </div>'
        f'  <span class="nm-status-pill {pill_cls}">{pill_text}</span>'
        '</div>'
    )


def render_footer() -> str:
    """Pied de page commun Numa."""
    return (
        '<footer class="nm-footer">'
        '  <span><strong>Numa</strong> · Reconnaître chaque billet.</span>'
        '  <span>UEMOA · BCEAO</span>'
        '</footer>'
    )
