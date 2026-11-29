"""Karmi "thinking": the waiting indicator (HTML only; the drawing and the motion are in style.css).

Shown only while something is really running; nothing here delays anything. The rotating lines
are decoration and do not report the actual stage, so screen readers get one fixed label.
"""

from __future__ import annotations

import html

CHAT_LINES = ("בודק בנתונים…", "מחפש יינות…", "מנסח תשובה…")   # 1.5 seconds each (style.css)
LOADING_LINE = "כרמי מכין את המרתף…"
PREDICT_LINE = "כרמי מחשב את הציון הצפוי…"
# Karmi swirling a glass (VP9 WebM, 192x192, no audio) over the still face, which is also its
# poster. As in the chat panel, the <source> matches only without reduced motion, so with reduced
# motion the browser loads no video and the still shows; style.css also hides it.
VIDEO = ('<video class="karmi-video" autoplay muted loop playsinline aria-hidden="true" '
         'poster="app/static/karmi-face.webp">'
         '<source src="app/static/karmi-think.webm" type="video/webm" '
         'media="(prefers-reduced-motion: no-preference)"></video>')


def _html(kind: str, lines: tuple[str, ...], label: str, video: bool) -> str:
    spans = "".join(f"<span>{html.escape(line)}</span>" for line in lines)
    rotating = " karmi-think-rotate" if len(lines) > 1 else ""
    return (f'<div class="karmi-think karmi-think-{kind}" role="status" aria-label="{html.escape(label)}">'
            f'<span class="karmi-think-face">{VIDEO if video else ""}</span>'
            '<span class="karmi-think-bubble" aria-hidden="true">'
            '<span class="karmi-think-dots"><i></i><i></i><i></i></span>'
            f'<span class="karmi-think-lines{rotating}">{spans}</span></span></div>')


def chat_html() -> str:
    """In the chat, until the answer arrives."""
    return _html("chat", CHAT_LINES, "כרמי חושב", video=True)


def loading_html() -> str:
    """Over the opening photo, until the data and the model are loaded (cold cache only)."""
    return _html("load", (LOADING_LINE,), LOADING_LINE, video=True)


def predict_html() -> str:
    """Under the prediction form. style.css shows it only after half a second, so a quick
    calculation removes it before it is ever seen (and no video is fetched for it)."""
    return _html("predict", (PREDICT_LINE,), PREDICT_LINE, video=False)
