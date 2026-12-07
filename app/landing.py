"""The sections above the tools: the full-screen opening, three steps, the cellar's picks, the
numbers strip and the invitation to Karmi (first what it is, then the result). HTML only (styles in style.css); every number is passed
in from app_data.landing_numbers, and a number that is missing from the artifacts is not shown.
"""

from __future__ import annotations

import html
from typing import Any

import pandas as pd

from wine_crew import app_data as ad

TITLE = "יין מצוין, במחיר שלא מצפים לו"
PROMISE = "מצאנו את היינות שקיבלו ציון גבוה ממה שהמחיר שלהם מבטיח."
CTA = "בואו נתחיל"                  # the opening's button and arrow go to the first section
NEXT_SECTION = "how"
TOOLS_CTA = "חפשו יין בעצמכם"       # under the picks: to the tools, with the first tab open
ANCHOR = "tools"
PICKS = 10
PHONE_PICKS = 3   # shown before "show all" on a phone (also in style.css)
DIVIDER = '<div class="wine-divider" role="presentation"></div>'
STEPS = [   # (icon class in style.css, title, sentence)
    ("budget", "בחרו תקציב", "כמה אתם רוצים להוציא על בקבוק"),
    ("score", "ראו את הציון הצפוי", "איזה ציון יין כזה מקבל בדרך כלל במחיר הזה"),
    ("find", "גלו את המציאות", "היינות שקיבלו יותר ממה שצפוי"),
]
KARMI_TITLE = "רוצים עזרה בבחירה?"
KARMI_TEXT = "כרמי, היינן שלנו, יענה על כל שאלה על יין. או חפשו בעצמכם למטה."
KARMI_BUTTON = "לשוחח עם כרמי"


KARMI_ALT = "כרמי מרים כוס יין וקורץ"
# Karmi pours, tastes, raises his glass and winks: once, no loop, no sound, and it stays on its last
# frame. The order matters: Safari plays WebM without its transparency, so the HEVC file is first;
# Chrome and Firefox skip video/quicktime and take the WebM. No autoplay and preload="none": nothing
# is fetched until page_script plays it, once the opening is shown (so it does not compete with the
# photo); without the script the poster stays. On iPhone and iPad it is never played: the script
# shows the last frame instead (HEVC transparency is wrong there). With reduced motion no <source>
# matches: style.css hides the <video>, and the <picture> (whose <img> has no src, so it fetches
# nothing otherwise) shows the last frame.
KARMI_LAST = "app/static/karmi-intro-last.webp"
KARMI_VIDEO = (
    '<video class="hero-karmi-video" muted playsinline preload="none" aria-hidden="true" width="356" height="760" '
    'poster="app/static/karmi-intro-first.webp">'
    '<source src="app/static/karmi-intro.mov" type=\'video/quicktime; codecs="hvc1"\' '
    'media="(prefers-reduced-motion: no-preference)">'
    '<source src="app/static/karmi-intro.webm" type="video/webm" '
    'media="(prefers-reduced-motion: no-preference)"></video>'
    '<picture class="hero-karmi-still"><source media="(prefers-reduced-motion: reduce)" '
    'srcset="app/static/karmi-intro-last.webp"><img alt="" width="356" height="760"></picture>')
KARMI_STILL = '<img src="app/static/karmi-intro-last.webp" alt="" width="356" height="760">'


def hero_karmi(first_run: bool) -> str:
    """Karmi above the title: the film on the first run of a session, its last frame afterwards (a
    rerun would start the film again). The place is the same in both, so nothing moves."""
    return (f'<div class="hero-karmi" role="img" aria-label="{KARMI_ALT}">'
            f'{KARMI_VIDEO if first_run else KARMI_STILL}</div>')


def hero_label(numbers: dict[str, Any]) -> str:
    """The small line under the sentence; empty without row_count."""
    if "row_count" not in numbers:
        return ""
    return f'<div class="hero-label">מבוסס על {numbers["row_count"]:,} ביקורות של מבקרי יין</div>'


def hero_sentence(numbers: dict[str, Any]) -> str:
    if "points_min" not in numbers or "points_max" not in numbers:
        return PROMISE
    return (f"מבקרי WineEnthusiast נותנים ליינות ציון בין {numbers['points_min']} ל-{numbers['points_max']}. "
            f"{PROMISE}")


def hero_cta() -> str:
    return f'<a class="cta hero-cta" href="#{NEXT_SECTION}">{CTA}</a>'


def hero_arrow() -> str:
    return f'<a class="hero-arrow" href="#{NEXT_SECTION}" aria-label="גלילה אל איך זה עובד"><span></span></a>'


# The opening photo for this screen: the same choice as --hero-photo in style.css.
HERO_PHOTO_QUERY = "(max-width: 640px), (max-aspect-ratio: 3/4)"
HERO_PHOTOS = ("app/static/hero-cellar-tall.webp", "app/static/hero-cellar-wide.webp")   # (query matches, not)
HERO_WAIT_MS = 2000


def page_script() -> str:
    """The one script in the app; it runs once per page.

    1. The opening: style.css keeps it hidden (its dark base only) until <html> gets "hero-ready".
       The script adds it once this screen's photo has loaded, or after HERO_WAIT_MS at most, and the
       photo and the text fade in together. (Without the script, style.css fades it in after 2s.)
    2. iPhone and iPad (iPadOS says "MacIntel" but has touch): "karmi-still" on <html> shows the
       film's last frame instead, before anything of the film is fetched; the opening also waits for
       that frame. Elsewhere the film is played only once the opening is shown (Chrome sometimes
       needs this anyway), and not with reduced motion.
    3. A click on a link to the tools also opens the first tab ("מצא יין שווה"), then scrolls
       (smoothly or not, as style.css says). Streamlit has no way to do both from the server: a link
       does not reach it, and a button does not scroll. Without this script, or if Streamlit's
       markup changes, the link still scrolls to the tools.
    Registered once per page, whatever the number of reruns."""
    tall, wide = HERO_PHOTOS
    return f"""<script>if (!window.wineToolsLink) {{ window.wineToolsLink = true;
const root = document.documentElement;
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
const ios = /iP(hone|ad|od)/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
if (ios) root.classList.add('karmi-still');
const load = (src) => new Promise((done) => {{
  const img = new Image(); img.fetchPriority = 'high'; img.onload = img.onerror = done; img.src = src;
}});
const showStill = () => document.querySelectorAll('.hero-karmi-still img').forEach((img) => {{ if (!img.src) img.src = '{KARMI_LAST}'; }});
const startFilm = (film) => {{
  if (ios || reduce || !root.classList.contains('hero-ready')) return;
  if (film && film.matches && film.matches('.hero-karmi-video') && film.paused && !film.currentTime) {{
    film.preload = 'auto'; film.play().catch(() => {{}});
  }}
}};
const show = () => {{
  if (root.classList.contains('hero-ready')) return;
  if (ios) showStill();
  root.classList.add('hero-ready');
  startFilm(document.querySelector('.hero-karmi-video'));
}};
const waits = [load(matchMedia('{HERO_PHOTO_QUERY}').matches ? '{tall}' : '{wide}')];
if (ios) waits.push(load('{KARMI_LAST}'));
if (reduce) show();
Promise.race([Promise.all(waits), new Promise((done) => setTimeout(done, {HERO_WAIT_MS}))]).then(show);
document.addEventListener('canplay', (event) => startFilm(event.target), true);
new MutationObserver(() => {{ if (ios && root.classList.contains('hero-ready')) showStill(); }})
  .observe(document.body, {{ childList: true, subtree: true }});
document.addEventListener('click', (event) => {{
  const link = event.target.closest && event.target.closest('a[href="#{ANCHOR}"]');
  const tools = document.getElementById('{ANCHOR}');
  const tab = document.querySelector('[data-testid="stTabs"] [role="tab"]');
  if (!link || !tools || !tab) return;
  event.preventDefault();
  tab.click();
  requestAnimationFrame(() => requestAnimationFrame(() => tools.scrollIntoView()));
}}); }}</script>"""


def tools_head() -> str:
    """Right above the tabs; the button under the picks scrolls here."""
    return section_head(ANCHOR, "הכלים", "חפשו בעצמכם")


def section_head(anchor: str, label: str, title: str, subtitle: str = "") -> str:
    """How every section opens: a small label, a heading, an optional line, the ornament. Its id is
    the section's anchor, so a link lands with the heading in view."""
    sub = f'<p class="section-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    return (f'<div class="section-head" id="{anchor}"><div class="section-label">{html.escape(label)}</div>'
            f'<h2 class="section-h">{html.escape(title)}</h2>{sub}{DIVIDER}</div>')


def _pick(wine) -> str:
    return ('<article class="pick">'
            f'<div class="wine-name">{html.escape(str(wine.title))}</div>'
            f'<div class="wine-price">{ad.money(wine.price)}</div>'
            f'<div class="pick-score">{html.escape(ad.critics_score(wine.points))}</div>'
            f'<div class="pick-value">ציון שווי {ad.signed_html(wine.value_score)}</div></article>')


def picks_html(wines: pd.DataFrame, numbers: dict[str, Any]) -> str:
    """The wines with the highest value score in all the data, in a grid (nothing scrolls sideways).
    A phone shows the first three and a "show all" (<details>, no script) with the rest, which are
    therefore written twice; style.css shows each one once."""
    everyone = f"מכל {numbers['row_count']:,} היינות: " if "row_count" in numbers else ""
    head = section_head("picks", "נבחרי המרתף", f"{len(wines)} היינות ששווים הכי הרבה",
                        f"{everyone}קיבלו ציון גבוה בהרבה ממה שצפוי במחיר שלהם")
    cards = [_pick(w) for w in wines.itertuples()]
    more = (f'<details class="picks-more"><summary>הצג את כל {len(cards)}</summary>'
            f'<div class="picks-rest">{"".join(cards[PHONE_PICKS:])}</div></details>'
            if len(cards) > PHONE_PICKS else "")
    return (f'{head}<div class="picks">{"".join(cards)}</div>{more}'
            f'<a class="cta picks-cta" href="#{ANCHOR}">{TOOLS_CTA}</a>')


def steps_html() -> str:
    items = "".join(
        f'<li class="step"><span class="step-icon step-icon-{icon}" aria-hidden="true"></span>'
        f'<div class="step-title">{i}. {html.escape(title)}</div><p>{html.escape(text)}</p></li>'
        for i, (icon, title, text) in enumerate(STEPS, start=1))
    return (f'{section_head(NEXT_SECTION, "איך זה עובד", "שלושה צעדים ליין שווה")}<div class="steps-row">'
            '<img class="steps-img" src="app/static/steps-barrel.webp" width="1100" height="825" loading="lazy" '
            'alt="בקבוק יין אדום, כוס וענבים על חבית מול כרמים בשקיעה">'
            f'<ol class="steps">{items}</ol></div>')


def karmi_html() -> str:
    """The picture and the text; the button under them is a Streamlit button."""
    return (f'<div class="invite">{section_head("karmi", "שאלו את כרמי", KARMI_TITLE, KARMI_TEXT)}'
            '<img class="invite-img" src="app/static/karmi-toast.webp" width="160" height="160" '
            'loading="lazy" alt="כרמי מרים כוס יין"></div>')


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
    # A picture, not a CSS background: only an <img> can be lazy. Decorative, so no alt text. The
    # strip is wine red until it loads, and the shade over it is the opening's.
    photo = ('<picture><source media="(max-width: 640px)" srcset="app/static/numbers-tall.webp">'
             '<img class="numbers-img" src="app/static/numbers-wide.webp" width="1600" height="400" loading="lazy" alt="">'
             '</picture>')
    return (f'{section_head("numbers", "במספרים", "על מה זה מבוסס")}'
            f'<div class="numbers">{photo}<div class="numbers-items">{cells}</div></div>')
