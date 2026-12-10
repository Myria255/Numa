"""Page 01 — Reconnaissance de billets FCFA."""

from __future__ import annotations

import base64
import hashlib
import io
import logging
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st
from PIL import Image, UnidentifiedImageError

from predire import predict_banknote
from ui.components import (
    render_analyzing_result,
    render_col_label,
    render_detected_result,
    render_empty_result,
    render_error_result,
    render_image_preview,
    render_low_confidence_result,
    render_page_hero,
)

ALLOWED_EXTENSIONS: list[str] = ["jpg", "jpeg", "png"]
MIME_BY_SUFFIX: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
}

logger = logging.getLogger("numa")


def _format_file_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} o"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.0f} Ko"
    return f"{num_bytes / (1024 * 1024):.1f} Mo"


def _compute_signature(filename: str, raw_bytes: bytes) -> str:
    digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
    return f"{filename}:{len(raw_bytes)}:{digest}"


def _validate_image(raw_bytes: bytes) -> bool:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def _make_thumbnail_b64(raw_bytes: bytes) -> str:
    """Crée une miniature légère JPEG en base64 pour l'historique de session."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            thumb = img.convert("RGB")
            thumb.thumbnail((160, 120))
            buf = io.BytesIO()
            thumb.save(buf, format="JPEG", quality=75)
            return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return ""


def _run_prediction(raw_bytes: bytes, suffix: str) -> dict[str, Any]:
    """Appelle predict_banknote sur un fichier temporaire supprimé systématiquement."""
    safe_suffix = suffix if suffix in MIME_BY_SUFFIX else ".jpg"
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=safe_suffix) as tmp:
            tmp.write(raw_bytes)
            temp_path = Path(tmp.name)
        return predict_banknote(str(temp_path))
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _reset_analysis_state() -> None:
    st.session_state.is_analyzing = False
    st.session_state.result = None
    st.session_state.error = None


def _start_analysis() -> None:
    if not st.session_state.is_analyzing:
        st.session_state.is_analyzing = True
        st.session_state.result = None
        st.session_state.error = None


def _clear_uploaded_file() -> None:
    """Réinitialise proprement le sélecteur de fichier et l'état d'analyse."""
    st.session_state.uploader_version = st.session_state.get("uploader_version", 0) + 1
    st.session_state.file_signature = None
    _reset_analysis_state()


def _record_history(filename: str, raw_bytes: bytes, result: dict[str, Any]) -> None:
    entry = {
        "id": f"{datetime.now().timestamp():.6f}",
        "timestamp": datetime.now().strftime("%d/%m/%Y · %H:%M:%S"),
        "filename": filename,
        "status": result.get("status", "low_confidence"),
        "denomination": result.get("denomination"),
        "confidence": float(result.get("confidence", 0.0)),
        "thumb_b64": _make_thumbnail_b64(raw_bytes),
        "mime": "image/jpeg",
    }
    st.session_state.history.insert(0, entry)


def _render_result_panel(
    has_valid_image: bool,
    thumb_b64: str = "",
    mime_type: str = "image/jpeg",
) -> None:
    if st.session_state.is_analyzing:
        st.html(render_analyzing_result())
        return
    if st.session_state.error is not None:
        title, message = st.session_state.error
        st.html(render_error_result(title, message))
        return
    result = st.session_state.result
    if result is None:
        st.html(render_empty_result(has_image=has_valid_image))
        return
    if result.get("status") == "detected" and result.get("denomination"):
        st.html(
            render_detected_result(
                denomination=str(result["denomination"]),
                confidence=float(result["confidence"]),
                image_b64=thumb_b64,
                mime_type=mime_type,
            )
        )
    else:
        st.html(
            render_low_confidence_result(confidence=float(result.get("confidence", 0.0)))
        )


def render_page() -> None:
    """Affiche la page principale de reconnaissance."""
    st.html(
        render_page_hero(
            title="Reconnaissance de billets",
            subtitle="Identifiez instantanément la dénomination d'un billet FCFA.",
            show_denominations=True,
        )
    )

    col_left, col_right = st.columns([1.05, 1.0], gap="large")

    raw_bytes: bytes | None = None
    file_suffix = ".jpg"
    filename = ""
    mime_type = "image/jpeg"
    image_b64 = ""
    is_valid_image = False

    with col_left:
        st.html(render_col_label("image-up", "Photographie", right_text="JPG · JPEG · PNG"))
        uploader_key = f"banknote_uploader_{st.session_state.get('uploader_version', 0)}"
        uploaded_file = st.file_uploader(
            "Déposez votre photo ici (JPG, JPEG, PNG)",
            type=ALLOWED_EXTENSIONS,
            accept_multiple_files=False,
            label_visibility="collapsed",
            key=uploader_key,
        )

        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            filename = uploaded_file.name
            file_suffix = Path(filename).suffix.lower()
            signature = _compute_signature(filename, raw_bytes)

            if st.session_state.file_signature != signature:
                st.session_state.file_signature = signature
                _reset_analysis_state()

            is_valid_image = _validate_image(raw_bytes)
            if is_valid_image:
                mime_type = MIME_BY_SUFFIX.get(file_suffix, "image/jpeg")
                image_b64 = base64.b64encode(raw_bytes).decode("ascii")
                st.html(
                    render_image_preview(
                        image_b64=image_b64,
                        mime_type=mime_type,
                        filename=filename,
                        filesize=_format_file_size(len(raw_bytes)),
                        is_analyzing=st.session_state.is_analyzing,
                    )
                )
            else:
                st.session_state.error = (
                    "Fichier image illisible",
                    "Le fichier importé est corrompu ou n'est pas une image valide.",
                )
        else:
            if st.session_state.file_signature is not None:
                st.session_state.file_signature = None
                _reset_analysis_state()

        btn_label = (
            "Analyse du billet en cours..."
            if st.session_state.is_analyzing
            else "Analyser le billet"
        )
        if uploaded_file is not None:
            c_run, c_reset = st.columns([2.4, 1.0], gap="small")
            with c_run:
                st.button(
                    btn_label,
                    type="primary",
                    use_container_width=True,
                    disabled=(not is_valid_image) or st.session_state.is_analyzing,
                    on_click=_start_analysis,
                    key="analyze_button",
                )
            with c_reset:
                st.button(
                    "Remplacer",
                    type="secondary",
                    use_container_width=True,
                    disabled=st.session_state.is_analyzing,
                    on_click=_clear_uploaded_file,
                    key="replace_file_button",
                )
        else:
            st.button(
                btn_label,
                type="primary",
                use_container_width=True,
                disabled=True,
                on_click=_start_analysis,
                key="analyze_button",
            )

    with col_right:
        st.html(render_col_label("sparkles", "Résultat"))
        _render_result_panel(
            has_valid_image=is_valid_image,
            thumb_b64=image_b64 if is_valid_image else "",
            mime_type=mime_type,
        )

    if st.session_state.is_analyzing and raw_bytes is not None and is_valid_image:
        try:
            result = _run_prediction(raw_bytes, file_suffix)
            st.session_state.result = result
            st.session_state.error = None
            _record_history(filename, raw_bytes, result)
        except FileNotFoundError as exc:
            logger.exception("Modèle introuvable : %s", exc)
            st.session_state.error = (
                "Modèle indisponible",
                "Les fichiers du modèle dans models/ sont introuvables.",
            )
        except (UnidentifiedImageError, OSError) as exc:
            logger.exception("Erreur image : %s", exc)
            st.session_state.error = (
                "Fichier image illisible",
                "Impossible de lire cette photographie. Essayez un autre fichier.",
            )
        except Exception as exc:
            logger.exception("Erreur prédiction : %s", exc)
            st.session_state.error = (
                "Erreur lors de l'analyse",
                "Une erreur technique est survenue pendant la reconnaissance.",
            )
        finally:
            st.session_state.is_analyzing = False

        st.rerun()
