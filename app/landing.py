"""The sections above the tools: the full-screen opening, the cellar's picks, three steps, the
invitation to Karmi and the numbers strip. HTML only (styles in style.css); every number is passed
in from app_data.landing_numbers, and a number that is missing from the artifacts is not shown.
"""

from __future__ import annotations

import html
from typing import Any

import pandas as pd

from wine_crew import app_data as ad

TITLE = "יין מצוין, במחיר שלא מצפים לו"
PROMISE = "מצאנו את היינות שקיבלו ציון גבוה ממה שהמחיר שלהם מבטיח."
CTA = "מצאו יין שווה"
ANCHOR = "tools"
PICKS = 10
DIVIDER = '<div class="wine-divider" role="presentation"></div>'
STEPS = [   # (icon class in style.css, title, sentence)
    ("budget", "בחרו תקציב", "כמה אתם רוצים להוציא על בקבוק"),
    ("score", "ראו את הציון הצפוי", "איזה ציון יין כזה מקבל בדרך כלל במחיר הזה"),
    ("find", "גלו את המציאות", "היינות שקיבלו יותר ממה שצפוי"),
]
KARMI_TITLE = "יש שאלה על יין?"
KARMI_TEXT = "כרמי, היינן שלנו, יעזור לכם לבחור"
KARMI_BUTTON = "לשוחח עם כרמי"


def hero_label(numbers: dict[str, Any]) -> str:
    """The small line above the title; empty without row_count."""
    if "row_count" not in numbers:
        return ""
    return f'<div class="hero-label">מבוסס על {numbers["row_count"]:,} ביקורות של מבקרי יין</div>'


def hero_sentence(numbers: dict[str, Any]) -> str:
    if "points_min" not in numbers or "points_max" not in numbers:
        return PROMISE
    return (f"מבקרי WineEnthusiast נותנים ליינות ציון בין {numbers['points_min']} ל-{numbers['points_max']}. "
            f"{PROMISE}")


def hero_cta() -> str:
    return f'<a class="hero-cta" href="#{ANCHOR}">{CTA}</a>'


def hero_arrow() -> str:
    return f'<a class="hero-arrow" href="#{ANCHOR}" aria-label="גלילה אל הכלים"><span></span></a>'


def anchor() -> str:
    """Where the button and the arrow scroll to, right above the tabs."""
    return f'<div id="{ANCHOR}" class="tools-anchor"></div>'


def section_head(label: str, title: str, subtitle: str = "") -> str:
    """One look for every section: a small label, a heading, an optional line, the ornament."""
    small = f'<div class="section-label">{html.escape(label)}</div>' if label else ""
    sub = f'<p class="section-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    return f'<div class="section-head">{small}<h2 class="section-h">{html.escape(title)}</h2>{sub}{DIVIDER}</div>'


def picks_html(wines: pd.DataFrame, numbers: dict[str, Any]) -> str:
    """The wines with the highest value score in all the data, in a row that scrolls sideways
    (scroll-snap, no script; focusable, so the arrow keys scroll it too)."""
    everyone = f"מכל {numbers['row_count']:,} היינות: " if "row_count" in numbers else ""
    head = section_head("נבחרי המרתף", f"{len(wines)} היינות ששווים הכי הרבה",
                        f"{everyone}קיבלו ציון גבוה בהרבה ממה שצפוי במחיר שלהם")
    cards = "".join(
        '<article class="pick">'
        f'<div class="wine-name">{html.escape(str(w.title))}</div>'
        f'<div class="wine-price">{ad.money(w.price)}</div>'
        f'<div class="pick-score">{html.escape(ad.score_text(w.points))}</div>'
        f'<div class="pick-value">ציון שווי {ad.signed_html(w.value_score)}</div></article>'
        for w in wines.itertuples())
    return f'{head}<div class="picks" role="region" aria-label="נבחרי המרתף" tabindex="0">{cards}</div>'


def steps_html() -> str:
    items = "".join(
        f'<li class="step"><span class="step-icon step-icon-{icon}" aria-hidden="true"></span>'
        f'<div class="step-title">{i}. {html.escape(title)}</div><p>{html.escape(text)}</p></li>'
        for i, (icon, title, text) in enumerate(STEPS, start=1))
    return f'{section_head("איך זה עובד", "שלושה צעדים ליין שווה")}<ol class="steps">{items}</ol>'


def karmi_html() -> str:
    """The picture and the text; the button under them is a Streamlit button."""
    return ('<div class="invite"><img class="invite-img" src="app/static/karmi-toast.webp" width="160" height="160" '
            'loading="lazy" alt="כרמי מרים כוס יין">'
            f'{section_head("", KARMI_TITLE, KARMI_TEXT)}</div>')


def numbers_html(numbers: dict[str, Any]) -> str:
    """The trust strip. Each item only when its number is in the artifacts; empty without any."""
    items = []
    if "row_count" in numbers:
        items.append(("", f"{numbers['row_count']:,}", "יינות נבדקו"))
    if "n_countries" in numbers:
        items.append(("", f"{numbers['n_countries']:,}", "מדינות"))
    if "mae" in numbers:
        items.append(("המודל טועה בממוצע ב-", f"{numbers['mae']:.1f}", "נקודות בלבד"))
    if not items:
        return ""
    cells = "".join(f'<div class="number">{before}<strong>{value}</strong> {after}</div>'
                    for before, value, after in items)
    return f'<div class="numbers">{cells}</div>'
