"""Composants HTML/SVG SaaS premium pour l'interface NUMA."""

from __future__ import annotations

import html
from typing import Any

from ui.icons import render_icon

DENOMINATIONS: tuple[str, ...] = ("500", "1 000", "2 000", "5 000", "10 000")
DENOMINATION_NAMES: dict[str, str] = {
    "500": "Billet de cinq cents francs CFA",
    "1 000": "Billet de mille francs CFA",
    "2 000": "Billet de deux mille francs CFA",
    "5 000": "Billet de cinq mille francs CFA",
    "10 000": "Billet de dix mille francs CFA",
}


def numa_logo_svg(size: int = 30) -> str:
    """Symbole SVG NUMA : cadre de billet inséré dans un viseur de reconnaissance optique."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        'viewBox="0 0 36 36" fill="none" aria-hidden="true">'
        '  <rect width="36" height="36" rx="9" fill="#123C32"/>'
        '  <path d="M7.5 13V9.5A2 2 0 0 1 9.5 7.5H13" stroke="#EAE3D5" stroke-width="1.75" stroke-linecap="round"/>'
        '  <path d="M23 7.5H26.5A2 2 0 0 1 28.5 9.5V13" stroke="#EAE3D5" stroke-width="1.75" stroke-linecap="round"/>'
        '  <path d="M28.5 23V26.5A2 2 0 0 1 26.5 28.5H23" stroke="#EAE3D5" stroke-width="1.75" stroke-linecap="round"/>'
        '  <path d="M13 28.5H9.5A2 2 0 0 1 7.5 26.5V23" stroke="#EAE3D5" stroke-width="1.75" stroke-linecap="round"/>'
        '  <rect x="10.5" y="13" width="15" height="10" rx="2" stroke="#FAF9F5" stroke-width="1.6"/>'
        '  <circle cx="18" cy="18" r="2.3" fill="#EAE3D5"/>'
        '  <line x1="6.5" y1="18" x2="29.5" y2="18" stroke="#FAF9F5" stroke-opacity="0.45" stroke-width="1.1"/>'
        '</svg>'
    )


def _scan_idle_svg() -> str:
    """Icône de reconnaissance visuelle pour l'état d'attente."""
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="68" height="46" viewBox="0 0 84 58" '
        'fill="none" aria-hidden="true">'
        '  <rect x="11" y="10" width="62" height="38" rx="7" fill="#FAF9F5" '
        '        stroke="#123C32" stroke-opacity="0.22" stroke-width="1.25"/>'
        '  <circle cx="42" cy="29" r="6.5" stroke="#123C32" stroke-opacity="0.55" stroke-width="1.25"/>'
        '  <circle cx="42" cy="29" r="2" fill="#603326"/>'
        '  <path d="M4 17V7A3 3 0 0 1 7 4H17" stroke="#123C32" stroke-width="1.6" stroke-linecap="round"/>'
        '  <path d="M67 4H77A3 3 0 0 1 80 7V17" stroke="#123C32" stroke-width="1.6" stroke-linecap="round"/>'
        '  <path d="M80 41V51A3 3 0 0 1 77 54H67" stroke="#123C32" stroke-width="1.6" stroke-linecap="round"/>'
        '  <path d="M17 54H7A3 3 0 0 1 4 51V41" stroke="#123C32" stroke-width="1.6" stroke-linecap="round"/>'
        '</svg>'
    )


def render_brand_lockup() -> str:
    """Logo compact et nom NUMA pour le header SaaS."""
    return (
        '<div class="nm-brand">'
        f'  <span class="nm-logo-svg">{numa_logo_svg(30)}</span>'
        '  <span class="nm-brand-wordmark">NUMA</span>'
        '</div>'
    )


def render_scope_badge() -> str:
    """Indication discrète UEMOA / BCEAO."""
    globe = render_icon("globe", size=12, stroke_width=2.0)
    return (
        '<div class="nm-scope-wrap">'
        f'  <span class="nm-scope-badge">{globe}<span>UEMOA · BCEAO</span></span>'
        '</div>'
    )


def render_page_hero(
    title: str,
    subtitle: str,
    show_denominations: bool = False,
) -> str:
    """Hero compact avec étiquettes discrètes des 5 dénominations."""
    denoms_html = ""
    if show_denominations:
        tags = "".join(f'<span class="nm-denom-tag">{d}</span>' for d in DENOMINATIONS)
        denoms_html = (
            '<div class="nm-denoms-row" aria-label="Dénominations prises en charge">'
            f'  {tags}<span class="nm-denom-unit">FCFA</span>'
            '</div>'
        )
    return (
        '<section class="nm-hero">'
        '  <div>'
        f'    <h1 class="nm-hero-title">{html.escape(title)}</h1>'
        f'    <p class="nm-hero-sub">{html.escape(subtitle)}</p>'
        '  </div>'
        f'  {denoms_html}'
        '</section>'
    )


def render_col_label(icon_name: str, text: str, right_text: str = "") -> str:
    """En-tête minimaliste de colonne."""
    icon = render_icon(icon_name, size=14, stroke_width=2.0)
    right_html = f'<span class="nm-col-formats">{html.escape(right_text)}</span>' if right_text else ""
    return (
        '<div class="nm-col-label">'
        f'  <span class="nm-col-title">{icon}<span>{html.escape(text)}</span></span>'
        f'  {right_html}'
        '</div>'
    )


def render_drop_hint() -> str:
    """Indication courte d'importation au-dessus du sélecteur natif Streamlit."""
    icon = render_icon("image-up", size=16, stroke_width=1.9)
    return (
        '<div class="nm-drop-hint">'
        f'  <div class="nm-drop-hint-icon">{icon}</div>'
        '  <div>'
        '    <p class="nm-drop-hint-title">Déposez votre photo ici</p>'
        '    <p class="nm-drop-hint-sub">Parcourir les fichiers · JPG, JPEG, PNG</p>'
        '  </div>'
        '</div>'
    )


def render_image_preview(
    image_b64: str,
    mime_type: str,
    filename: str,
    filesize: str = "",
    is_analyzing: bool = False,
) -> str:
    """Prévisualisation fidèle de l'image importée avec effet scan pendant l'analyse."""
    safe_name = html.escape(filename)
    file_icon = render_icon("file-image", size=13, stroke_width=1.9)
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
        '  <div class="nm-file-meta">'
        f'    <span class="nm-file-meta-name" title="{safe_name}">{file_icon}<span>{safe_name}</span></span>'
        f'    {size_html}'
        '  </div>'
        '</div>'
    )


def render_empty_result(has_image: bool = False) -> str:
    """État avant analyse."""
    title = "Prêt pour l'analyse" if has_image else "En attente d'analyse"
    desc = (
        "Cliquez sur « Analyser le billet » pour lancer la reconnaissance."
        if has_image
        else "Importez une photographie d'un billet FCFA (recto ou verso)."
    )
    return (
        '<section class="nm-result" aria-live="polite">'
        '  <div class="nm-center">'
        f'    {_scan_idle_svg()}'
        f'    <h2 class="nm-center-title">{title}</h2>'
        f'    <p class="nm-center-desc">{desc}</p>'
        '  </div>'
        '</section>'
    )


def render_analyzing_result() -> str:
    """État pendant l'analyse."""
    return (
        '<section class="nm-result" aria-live="polite" aria-busy="true">'
        '  <div class="nm-center">'
        '    <div class="nm-loader-track" aria-hidden="true"><div class="nm-loader-bar"></div></div>'
        '    <h2 class="nm-center-title">Analyse du billet en cours</h2>'
        '  </div>'
        '</section>'
    )


def render_detected_result(
    denomination: str,
    confidence: float,
    image_b64: str = "",
    mime_type: str = "image/jpeg",
) -> str:
    """Carte de résultat confirmé avec valeur dominante et miniature nette."""
    safe_denom = html.escape(denomination)
    pct = max(0.0, min(100.0, confidence * 100.0))
    pct_text = f"{pct:.2f} %"

    check_icon = render_icon("badge-check", size=14, stroke_width=2.1)
    gauge_icon = render_icon("gauge", size=14, stroke_width=1.9)
    thumb_html = (
        '<div class="nm-result-thumb-box">'
        f'  <img class="nm-result-thumb" src="data:{mime_type};base64,{image_b64}" '
        '       alt="Miniature du billet analysé" />'
        '</div>'
        if image_b64
        else ""
    )

    return (
        '<section class="nm-result nm-result--ok" aria-live="polite">'
        '  <div class="nm-result-top-bar" aria-hidden="true"></div>'
        '  <div class="nm-result-header">'
        '    <div class="nm-result-primary">'
        f'      <span class="nm-pill nm-pill--ok">{check_icon}<span>Billet reconnu</span></span>'
        '      <div class="nm-value-block">'
        '        <div class="nm-value-row">'
        f'          <span class="nm-value-num">{safe_denom}</span>'
        '          <span class="nm-value-unit">FCFA</span>'
        '        </div>'
        '      </div>'
        '    </div>'
        f'    {thumb_html}'
        '  </div>'
        '  <div class="nm-meter">'
        '    <div class="nm-meter-row">'
        f'      <span class="nm-meter-label">{gauge_icon}<span>Confiance</span></span>'
        f'      <span class="nm-meter-pct">{pct_text}</span>'
        '    </div>'
        '    <div class="nm-meter-track" role="progressbar" '
        f'         aria-valuenow="{pct:.1f}" aria-valuemin="0" aria-valuemax="100">'
        f'      <div class="nm-meter-fill" style="width: {pct:.2f}%;"></div>'
        '    </div>'
        '    <p class="nm-note">'
        "      Identification visuelle de la dénomination uniquement (ne certifie pas l'authenticité)."
        '    </p>'
        '  </div>'
        '</section>'
    )


def render_low_confidence_result(confidence: float) -> str:
    """État d'avertissement lorsque la confiance est insuffisante."""
    camera_icon = render_icon("camera", size=14, stroke_width=2.0)
    pct_text = f"{max(0.0, min(100.0, confidence * 100.0)):.2f} %"
    return (
        '<section class="nm-result nm-result--warn" aria-live="polite">'
        '  <div class="nm-result-top-bar nm-result-top-bar--brown" aria-hidden="true"></div>'
        '  <div>'
        f'    <span class="nm-pill nm-pill--warn">{camera_icon}<span>Confiance insuffisante</span></span>'
        '    <h2 class="nm-warn-title">Reprenez la photo</h2>'
        '    <p class="nm-warn-desc">'
        '      La photographie ne permet pas une validation fiable. Utilisez une photo nette '
        '      du billet entier, bien éclairé et sans reflets.'
        '    </p>'
        '  </div>'
        f'  <p class="nm-note">Confiance obtenue : {pct_text}</p>'
        '</section>'
    )


def render_error_result(title: str, message: str) -> str:
    """État d'erreur sobre."""
    alert_icon = render_icon("alert-circle", size=14, stroke_width=2.0)
    return (
        '<section class="nm-result nm-result--warn" role="alert">'
        '  <div class="nm-result-top-bar nm-result-top-bar--brown" aria-hidden="true"></div>'
        '  <div>'
        f'    <span class="nm-pill nm-pill--warn">{alert_icon}<span>Erreur</span></span>'
        f'    <h2 class="nm-warn-title" style="font-size: 1.35rem;">{html.escape(title)}</h2>'
        f'    <p class="nm-warn-desc">{html.escape(message)}</p>'
        '  </div>'
        '</section>'
    )


def render_history_kpis(history: list[dict[str, Any]]) -> str:
    """Indicateurs factuels calculés strictement à partir de l'historique en session."""
    total = len(history)
    detected = sum(1 for item in history if item.get("status") == "detected")
    avg_conf = (
        sum(float(item.get("confidence", 0.0)) for item in history) / total * 100.0
        if total
        else 0.0
    )
    return (
        '<div class="nm-kpi-grid">'
        '  <div class="nm-kpi">'
        '    <p class="nm-kpi-label">Analyses</p>'
        f'    <p class="nm-kpi-val">{total}</p>'
        '  </div>'
        '  <div class="nm-kpi">'
        '    <p class="nm-kpi-label">Billets reconnus</p>'
        f'    <p class="nm-kpi-val">{detected}</p>'
        '  </div>'
        '  <div class="nm-kpi">'
        '    <p class="nm-kpi-label">Confiance moyenne</p>'
        f'    <p class="nm-kpi-val">{avg_conf:.1f} %</p>'
        '  </div>'
        '</div>'
    )


def render_history_item(entry: dict[str, Any]) -> str:
    """Ligne moderne d'historique."""
    thumb_html = (
        f'<img class="nm-row-thumb" src="data:{entry["mime"]};base64,{entry["thumb_b64"]}" '
        f'alt="Miniature {html.escape(entry["filename"])}" />'
        if entry.get("thumb_b64")
        else ""
    )
    is_ok = entry["status"] == "detected"
    title = f'{entry["denomination"]} FCFA' if is_ok else "Confiance insuffisante"
    title_cls = "nm-row-denom" if is_ok else "nm-row-denom nm-row-denom--warn"
    pill_cls = "nm-pill--ok" if is_ok else "nm-pill--warn"
    pill_text = "Reconnu" if is_ok else "À reprendre"
    conf_text = f'{entry["confidence"] * 100:.2f} %'
    clock_icon = render_icon("clock", size=12, stroke_width=2.0)

    return (
        '<article class="nm-row">'
        f'  {thumb_html}'
        '  <div class="nm-row-main">'
        f'    <p class="{title_cls}">{html.escape(title)}</p>'
        '    <p class="nm-row-meta">'
        f'      <span style="display:inline-flex;align-items:center;gap:0.3rem;">{clock_icon}{html.escape(entry["timestamp"])}</span>'
        '      <span>·</span>'
        f'      <span>{html.escape(entry["filename"])}</span>'
        '    </p>'
        '  </div>'
        '  <div class="nm-row-right">'
        f'    <span class="nm-pill {pill_cls}">{pill_text}</span>'
        f'    <span class="nm-row-conf">{conf_text}</span>'
        '  </div>'
        '</article>'
    )


def render_footer() -> str:
    """Pied de page SaaS minimaliste intégrant le logo NUMA."""
    return (
        '<footer class="nm-footer">'
        '  <span class="nm-footer-brand">'
        f'    {numa_logo_svg(20)}'
        '    <strong>NUMA</strong> · Reconnaissance de billets FCFA'
        '  </span>'
        '  <span>Gamme BCEAO · UEMOA</span>'
        '</footer>'
    )
