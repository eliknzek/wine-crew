"""Streamlit app for wine-crew, in Hebrew (RTL).

It only reads artifacts/ and model.pkl: it never runs the Flow. The site needs no API key;
only Karmi, the chat assistant in the corner (app/karmi.py), uses one, and only when opened.
Run with:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

# Make wine_crew importable without installing the package (also needed to
# unpickle model.pkl, whose pipeline uses wine_crew.tools.model_tools).
APP_DIR = Path(__file__).resolve().parent
SRC = APP_DIR.parent / "src"
for folder in (SRC, APP_DIR):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import streamlit as st  # noqa: E402

from code_reload import reload_if_changed  # noqa: E402


def _clear_caches() -> None:
    st.cache_data.clear()
    st.cache_resource.clear()


# After an update, load the new src/wine_crew code (Streamlit does not reload it itself).
reload_if_changed(SRC / "wine_crew", clear_caches=_clear_caches)   # also app/charts.py

from wine_crew import app_data as ad  # noqa: E402
from wine_crew import wine_colors  # noqa: E402
import thinking  # noqa: E402  (app/thinking.py: the waiting indicator)
from wine_crew.config import load_config, resolve_path  # noqa: E402

# Favicon: a line wine glass drawn for the app (PNG: page_icon does not take SVG). No emoji.
st.set_page_config(page_title="wine-crew", page_icon=str(APP_DIR / "assets" / "favicon.png"), layout="wide")

config = load_config()
STYLE_FILE = APP_DIR / "style.css"
ASSETS = APP_DIR / "assets"


@st.cache_resource
def load_style(css_fingerprint: tuple) -> str:  # noqa: ARG001 - cache key only
    """app/style.css with each {{SVG:name}} replaced by app/assets/<name>.svg as a data URI.
    The SVGs are small line drawings; the hero photo is served as a static file (app/static/),
    not inlined, so the CSS stays small on every rerun."""
    import re
    from urllib.parse import quote

    def svg(match):
        text = (ASSETS / f"{match.group(1)}.svg").read_text(encoding="utf-8")
        return "data:image/svg+xml," + quote(text)

    css = re.sub(r"\{\{SVG:([a-z0-9-]+)\}\}", svg, STYLE_FILE.read_text(encoding="utf-8"))
    return f"<style>{css}</style>"


# The only CSS injection in the app. (Not st.markdown: with HTML it waits for its own lazily loaded
# code too, which on a slow network came even later than st.html's, measured on Slow 4G.)
st.html(load_style(ad.file_fingerprint([STYLE_FILE, *sorted(ASSETS.glob("*.svg"))])))

# Until the data and the model are loaded (a cold cache: after a deploy or a sleep), Karmi waits in
# the middle of the page. It is sent before the slow imports and loads, and removed below.
DATA_FILES = [*ad.data_files(config).values(), ad.model_file(config), resolve_path(config, "value_ranking")]
ALL_FP = ad.file_fingerprint(DATA_FILES)


@st.cache_resource(show_spinner=False)
def _loaded() -> set:
    """Fingerprints already loaded by this server (cleared together with the caches)."""
    return set()


loading = st.empty()
if ALL_FP not in _loaded():
    loading.html(thinking.loading_html())

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402

import charts  # noqa: E402  (app/charts.py: altair charts for the dashboard tabs)
import karmi  # noqa: E402  (app/karmi.py: the floating chat assistant)
import landing  # noqa: E402  (app/landing.py: the sections above the tools)

TABS = ["מצא יין שווה", "בדוק יין", "מה למדנו", "איך זה עובד"]
SOURCE_NOTE = "wine-crew · כל המספרים מגיעים מתוצרי הריצה האחרונה של ה-Flow, ולא ממודל שפה."
TAB_INTRO = {
    "value": "בחרו תקציב, ואם תרצו גם מדינה וזן, ותקבלו את היינות שקיבלו את הציון הגבוה ביותר "
             "ביחס למה שצפוי ליין כזה במחיר שלו.",
    "predict": "בחרו מקור, זן, מחיר ובציר, וקבלו את הציון שהמודל צופה ליין כזה.",
    "learned": "מה למדנו מביקורות היין עצמן: הממצאים המרכזיים והגרפים שמהם הם עולים.",
    "how": "איך הנתונים עוברים מהקובץ הגולמי למודל, מה נבדק בדרך, ועד כמה המודל מדויק.",
}
FOOTER = ('<footer class="wine-footer">אלי ומתנאל · פרויקט קורס · '
          '<a href="https://github.com/eliknzek/wine-crew" target="_blank" rel="noopener">'
          'github.com/eliknzek/wine-crew</a> · נבנה עם CrewAI ו-Streamlit</footer>')
COLOR_HELP = ("בנתונים אין צבע, ולכן הוא נקבע לפי הזן. מבעבעים, יינות מחוזקים וזנים בלי צבע ברור מופיעים רק ב\"הכל\".")
TITLE_HELP = "שמות ארוכים מקוצרים בטבלה. השם המלא בכרטיס היין (בחרו שורה) ובקובץ ה-CSV."
# Decorative photos in two tabs, beside the content so that the content comes first (style.css:
# the form's height in "בדוק יין", from 901px; 180px beside the intro in "מה למדנו", from 641px).
# Below those widths no <source> matches and the <img> has no src, so nothing is fetched there.
BANDS = {
    "predict": '<picture><source media="(min-width: 901px)" srcset="app/static/pour-glass-whole.webp">'
               '<img class="tab-band band-check" width="1600" height="686" loading="lazy" '
               'alt="יין אדום נמזג לכוס"></picture>',
    "learned": '<picture><source media="(min-width: 641px)" srcset="app/static/grape-cluster-whole.webp">'
               '<img class="tab-band band-learned" width="1600" height="938" loading="lazy" '
               'alt="אשכול ענבים על הגפן"></picture>',
}
NO_RESULTS = ('<div class="no-results"><div class="no-results-text">'
              '<div class="no-results-title">לא נמצאו יינות</div>'
              '<p>נסו להגדיל את התקציב, או להסיר מדינה או זן.</p></div>'
              '<div class="no-results-img" role="img" aria-label="כוס יין על חבית בכרם"></div></div>')
CHART_TITLE = "הציון הצפוי ליין כזה לפי מחיר"   # shown as text above the chart (RTL-safe)
CREW_TITLES = {"crew1": "Crew 1: Data Analyst", "crew2": "Crew 2: Data Scientist"}
CHECK_NAMES = {"preflight": "בדיקה מקדימה (קובץ גולמי)", "contract": "שער 1 (חוזה נתונים)",
               "features": "שער 2 (features)", "model": "שער 3 (מודל)"}


# Each loader takes the fingerprint (mtime, size) of the files it reads as its cache key,
# so a new artifact (for example after a git pull) is loaded on the next rerun. The
# argument must not start with "_": Streamlit leaves such arguments out of the key.
@st.cache_data(max_entries=2, show_spinner=False)
def _data(fingerprint: tuple):  # noqa: ARG001 - cache key only
    return ad.load_all(load_config())


@st.cache_resource(max_entries=2, show_spinner=False)
def _model(fingerprint: tuple):  # noqa: ARG001 - cache key only
    return ad.load_model(load_config())


@st.cache_data(max_entries=2, show_spinner=False)
def _ranking(fingerprint: tuple):  # noqa: ARG001 - cache key only
    return ad.load_ranking(load_config())


@st.cache_data(max_entries=2, show_spinner=False)
def _band(fingerprint: tuple):  # noqa: ARG001 - cache key only
    """10th-90th percentile of out-of-fold gaps (points - predicted), computed once per file."""
    ranking = ad.load_ranking(load_config())
    return None if ranking is None else ad.residual_band(ranking)


@st.cache_data(max_entries=64, show_spinner=False)
def _curve(model_fingerprint: tuple, row: tuple, prices: tuple, _model, _metrics):  # noqa: ARG001
    """Predicted points on the price grid, once per input (the key: model file + the form values)."""
    return ad.price_curve(_model, _metrics, dict(row), prices)


def price_chart(curve: pd.DataFrame, chosen: float, chosen_points: float):
    """Predicted points by price (log scale, $ on the axis), with a dot on the chosen price."""
    domain = [float(curve["price"].min()), float(curve["price"].max())]   # the band only, no rounding out
    x = alt.X("price:Q", title="מחיר", scale=alt.Scale(type="log", domain=domain, nice=False),
              axis=alt.Axis(format="$,.0f"))
    y = alt.Y("predicted:Q", title="ציון צפוי", scale=alt.Scale(zero=False))
    tooltip = [alt.Tooltip("price:Q", title="מחיר", format="$,.0f"),
               alt.Tooltip("predicted:Q", title="ציון צפוי", format=".1f")]
    line = alt.Chart(curve).mark_line().encode(x=x, y=y, tooltip=tooltip)
    dot = alt.Chart(pd.DataFrame({"price": [chosen], "predicted": [chosen_points]})).mark_point(
        size=120, filled=True).encode(x=x, y=y, tooltip=tooltip)
    return (line + dot).properties(height=260)


def show_table_rtl(df: pd.DataFrame, column_config: dict | None = None, **kwargs):
    """The one way to show a table: columns reversed (first column on the right), index hidden,
    text columns aligned right. Data, rounding, row order and column names are unchanged."""
    config = dict(column_config or {})
    for col in df.columns:
        if not ad.is_text_column(df[col]):
            continue
        current = config.get(col)
        if current is None or isinstance(current, str):
            config[col] = st.column_config.TextColumn(current, alignment="right")
        elif isinstance(current, dict):
            config[col] = {**current, "alignment": "right"}
    return st.dataframe(ad.rtl_columns(df), hide_index=True, width="stretch", column_config=config,
                        **kwargs)


def kpi_row(tiles: list[dict], key: str) -> None:
    """A row of KPI tiles (st.metric with a border); 2 per row on narrow screens (style.css)."""
    with st.container(key=key):
        for col, tile in zip(st.columns(len(tiles)), tiles):
            # a tile with a "key" (the run status) gets its own container, so CSS can add its icon
            with col, (st.container(key=f"kpi_{tile['key']}") if tile.get("key") else st.container()):
                st.metric(tile["label"], tile["value"], delta=tile.get("delta"),
                          delta_color=tile.get("delta_color", "normal"), help=tile.get("help"), border=True)


@st.cache_resource
def _status_uris() -> dict[str, str]:
    """The status icons (app/assets/status-*.svg) as data URIs, for image cells in tables."""
    import base64

    return {status: "data:image/svg+xml;base64," + base64.b64encode(
        (ASSETS / f"status-{status.replace('_', '-')}.svg").read_bytes()).decode()
        for status in ad.STATUS_HE}


def status_icon(status: str) -> str:
    return _status_uris()[status]


def wine_cards(wines: pd.DataFrame, key_prefix: str) -> None:
    """Small cards side by side (one per column; stacked on narrow screens): full name, price in
    wine red, score with its word and the signed value score. Data as given, no new computation."""
    for col, (i, wine) in zip(st.columns(len(wines)), enumerate(wines.itertuples())):
        with col, st.container(border=True, key=f"{key_prefix}_{i}"):
            st.markdown(f'<span class="wine-name">{html.escape(wine.title)}</span>', unsafe_allow_html=True)
            st.markdown(f'<span class="wine-price">{ad.money(wine.price)}</span>', unsafe_allow_html=True)
            st.markdown(ad.critics_score(wine.points))
            st.markdown(f"ציון שווי {ad.signed_html(wine.value_score)}", unsafe_allow_html=True)


@st.cache_data(max_entries=1024, show_spinner=False)
def _percentile(fingerprint: tuple, variety: str, score: float, _ranking: pd.DataFrame):  # noqa: ARG001
    return ad.variety_percentile(_ranking, variety, score)


def wine_props_html(wine) -> str:
    props = "".join(f"<div><dt>{html.escape(label)}</dt><dd>{html.escape(value)}</dd></div>"
                    for label, value in ad.wine_props(wine))
    return f'<dl class="wine-props">{props}</dl>'


def wine_card_html(wine) -> str:
    """The product-style header of the wine card: big name, two-column properties, highlight row."""
    return (f'<div class="wine-card-title">{html.escape(wine["title"])}</div>{wine_props_html(wine)}'
            f'<div class="wine-highlight"><span class="wine-price">{ad.money(wine["price"])}</span>'
            f'<span><strong>{html.escape(ad.critics_score(wine["points"]))}</strong></span>'
            f'<span>ציון צפוי: {wine["predicted"]:.1f}</span>'
            f'<span>ציון שווי <strong>{ad.signed_html(wine["value_score"])}</strong></span></div>')


def wine_sentences(wine) -> tuple[str, str]:
    """The two sentences under a wine's properties: its value score, and its rank in its variety."""
    pct, count = _percentile(ranking_fp, wine["variety"], float(wine["value_score"]), ranking)
    return (f"ציון שווי {ad.signed_html(wine['value_score'])}, כלומר {ad.value_sentence(wine['value_score'])}.",
            ad.variety_rank_sentence(pct, wine["variety"], count))


def mobile_cards_html(wines: pd.DataFrame) -> str:
    """The list that replaces the table up to 1180px: one card per wine (the look of the top-3 cards); a
    tap opens the wine's details inside the card (<details>: no rerun, works from the keyboard)."""
    cards = []
    for _, wine in wines.iterrows():
        value, rank = wine_sentences(wine)
        cards.append(
            '<details class="m-wine"><summary>'
            f'<span class="wine-name">{html.escape(wine["title"])}</span>'
            f'<span class="wine-price">{ad.money(wine["price"])}</span>'
            f'<span class="m-wine-score">{html.escape(ad.critics_score(wine["points"]))}</span>'
            f'<span>ציון שווי {ad.signed_html(wine["value_score"])}</span>'
            '<span class="m-wine-hint">פרטי היין</span></summary>'
            f'<div class="m-wine-body">{wine_props_html(wine)}<p>ציון צפוי: {wine["predicted"]:.1f}</p>'
            f"<p>{value}</p><p>{html.escape(rank.replace('**', ''))}</p></div></details>")
    return f'<div class="m-list">{"".join(cards)}</div>'


MOBILE_STEP = 10


def _show_more() -> None:
    st.session_state["value_mobile_count"] = st.session_state.get("value_mobile_count", MOBILE_STEP) + MOBILE_STEP


def mobile_list(result: pd.DataFrame) -> None:
    """The first 10 cards and a "show more" button; back to 10 when the filters change. Each ten is
    its own element, so cards that are open stay open when more are added."""
    signature = tuple(result["rank"])
    if st.session_state.get("value_mobile_for") != signature:
        st.session_state["value_mobile_for"] = signature
        st.session_state["value_mobile_count"] = MOBILE_STEP
    count = st.session_state["value_mobile_count"]
    st.subheader("היינות השווים ביותר")
    for start in range(0, min(count, len(result)), MOBILE_STEP):
        st.html(mobile_cards_html(result.iloc[start:min(start + MOBILE_STEP, count)]))
    if count < len(result):
        st.button("הצג עוד", key="value_mobile_more", width="stretch", on_click=_show_more)


def _missing(name: str) -> None:
    st.warning(f"הקובץ {name} לא נמצא. הריצו `python -m wine_crew.main` כדי לייצר את התוצרים.")


data = _data(ad.file_fingerprint(ad.data_files(config).values()))

ranking_fp = ad.file_fingerprint([resolve_path(config, "value_ranking")])
ranking = _ranking(ranking_fp)
band = _band(ranking_fp)
metrics = data["metrics"]
_model(ad.file_fingerprint([ad.model_file(config)]))   # loaded here, under the loading indicator
_loaded().add(ALL_FP)
loading.empty()

numbers = ad.landing_numbers(data["eda_summary"], metrics)


@st.cache_data(max_entries=6, show_spinner=False)
def _of_color(fingerprint: tuple, color: str, _ranking: pd.DataFrame):  # noqa: ARG001
    """Which wines are of a color, by variety (wine_colors), as a list of booleans."""
    return wine_colors.color_mask(_ranking, color).to_numpy()


@st.cache_data(max_entries=2, show_spinner=False)
def _picks(fingerprint: tuple, _ranking: pd.DataFrame) -> pd.DataFrame:  # noqa: ARG001
    return ad.filter_ranking(_ranking, top=landing.PICKS)


# The full-screen opening (the photo is in style.css), then the sections that lead to the tools.
with st.container(key="hero"):
    # The film only on the first run of a session; any rerun shows its last frame.
    st.html(landing.hero_karmi(first_run=not st.session_state.get("intro_shown")))
    st.session_state["intro_shown"] = True
    st.title(landing.TITLE)
    st.markdown(landing.hero_sentence(numbers))
    if landing.hero_label(numbers):
        st.html(landing.hero_label(numbers))
    st.html(landing.hero_cta())
    st.html(landing.hero_arrow())
with st.container(key="sec_how"):
    st.html(landing.steps_html())
if ranking is not None and len(ranking):
    with st.container(key="sec_picks"):
        st.html(landing.picks_html(_picks(ranking_fp, ranking), numbers))
if landing.numbers_html(numbers):
    with st.container(key="sec_numbers"):
        st.html(landing.numbers_html(numbers))
with st.container(key="sec_karmi"):
    st.html(landing.karmi_html())
    st.button(landing.KARMI_BUTTON, key="open_karmi", on_click=karmi.open_chat)
st.html(landing.page_script(), unsafe_allow_javascript=True)
with st.container(key="sec_tools"):
    st.html(landing.tools_head())

value_tab, predict_tab, learned_tab, how_tab = st.tabs(TABS)

# --------------------------------------------------------------------------- find a value wine
with value_tab:
    st.markdown(TAB_INTRO["value"])
    if ranking is None:
        _missing("artifacts/scientist/value_ranking.csv")
    else:
        lo, hi = ad.price_range(data["contract"])
        countries = ad.sort_countries(ranking["country"].dropna().unique().tolist())
        # One filter bar in a card: budget (narrow), country, color, variety, and "סינון נוסף" as a popover
        # (it opens over the page instead of pushing it down). Same keys, defaults and filtering.
        with st.container(border=True, key="card_filters"):
            c_budget, c_country, c_color, c_variety, c_more = st.columns([1.1, 1.8, 0.9, 1.8, 1],
                                                                         vertical_alignment="bottom")
            # Empty = no maximum price (the same wines as the former default, the highest price).
            price_max = c_budget.number_input("תקציב ($)", lo, hi, None, step=1.0, key="value_price_max",
                                              placeholder="ללא הגבלה",
                                              help="המחיר המקסימלי לבקבוק. שדה ריק: בלי הגבלה.")
            chosen_countries = c_country.multiselect("מדינה", countries, key="value_countries",
                                                     format_func=ad.country_label, placeholder="כל המדינות",
                                                     help="אפשר לבחור כמה מדינות.")
            color = c_color.selectbox("צבע", ["all", *wine_colors.COLORS], key="value_color",
                                      format_func=lambda c: wine_colors.COLOR_HE.get(c, "הכל"), help=COLOR_HELP)
            pool = ranking if color == "all" else ranking[_of_color(ranking_fp, color, ranking)]
            varieties = sorted(pool["variety"].dropna().unique().tolist())   # only those of the color
            if "value_varieties" in st.session_state:    # a variety chosen before of another color
                st.session_state["value_varieties"] = [v for v in st.session_state["value_varieties"]
                                                       if v in set(varieties)]
            chosen_varieties = c_variety.multiselect("זן", varieties, key="value_varieties",
                                                     placeholder="כל הזנים", help="אפשר לבחור כמה זנים.")
            with c_more.popover("סינון נוסף", width="stretch", key="value_more"):
                price_min = st.number_input("מחיר מינימלי ($)", lo, hi, lo, step=1.0, key="value_price_min")
                # A number field, not a slider: Streamlit's slider cannot fill right to left
                # without breaking dragging. Same key, range, default and step as before.
                top = int(st.number_input("מספר יינות", 10, 200, 50, step=10, key="value_top"))
        result = ad.filter_ranking(pool, chosen_countries, chosen_varieties, price_min, price_max, top)
        st.markdown("ציון שווי = ציון המבקרים פחות הציון שהמודל צפה ליין כזה (מחיר, מקור, זן ובציר).",
                    help=ad.GLOSSARY["out-of-fold"])
        if metrics is not None:
            st.caption(f"{len(result)} יינות מוצגים · {ad.accuracy_sentence(metrics)}.")
        else:
            st.caption(f"{len(result)} יינות מוצגים")
        top3 = result.head(3)   # the same rows as the top of the table below, no new computation
        if len(top3):
            with st.container(key="top3"):
                st.subheader("3 היינות השווים ביותר")
                wine_cards(top3, "top_wine")
        if not len(result):
            # Display only: the filter and the result are unchanged; no empty table.
            st.html(NO_RESULTS)
        else:
            country_names = result["country"].map(ad.country_label)
            country_width, variety_width = ad.text_width(country_names), ad.text_width(result["variety"])
            title_width, title_chars = ad.title_layout(country_width, variety_width)
            shown = result.assign(country=country_names, score=result["points"].map(ad.table_score),
                                  title=result["title"].map(lambda t: ad.short_title(t, title_chars)))
            # Both views are built (the server does not know the screen width); style.css shows the
            # table on wide screens and the cards at 1180px and below.
            with st.container(key="value_desktop"):
                event = show_table_rtl(
                    shown[["title", "country", "variety", "price", "score", "value_score"]],
                    key="value_table", on_select="rerun", selection_mode="single-row",
                    column_config={
                        "title": st.column_config.TextColumn("יין", help=TITLE_HELP, width=title_width),
                        "country": st.column_config.TextColumn("מדינה", width=country_width),
                        "variety": st.column_config.TextColumn("זן", width=variety_width),
                        "price": st.column_config.NumberColumn("מחיר", format="$%.0f", width=65),
                        "score": st.column_config.TextColumn("ציון המבקרים", width=115),
                        "value_score": st.column_config.NumberColumn("ציון שווי", format="%+.1f", width=90,
                                                                     help=ad.GLOSSARY["ציון שווי"]),
                    })
            with st.container(key="value_mobile"):
                mobile_list(result)
            first = result.iloc[0]
            st.caption(f"לדוגמה, ליין הראשון ציון שווי {ad.signed_html(first['value_score'])}, כלומר "
                       f"{ad.value_sentence(first['value_score'])}.", unsafe_allow_html=True)
            st.download_button("הורדת הרשימה (CSV)", ad.ranking_csv(result), file_name="value_wines.csv",
                               mime="text/csv", key="value_csv")
            rows = event.selection.rows if event is not None else []
            with st.container(key="value_details"):   # the table's details: wide screens only
                if not rows:
                    st.caption("בחרו שורה בטבלה כדי לראות את פרטי היין.")
                else:
                    wine = result.iloc[rows[0]]
                    with st.container(border=True, key="wine_card"):
                        st.html(wine_card_html(wine))
                        value_text, rank_text = wine_sentences(wine)
                        st.markdown(value_text, unsafe_allow_html=True)
                        st.markdown(rank_text)

# --------------------------------------------------------------------------- check a wine
with predict_tab:
    st.markdown(TAB_INTRO["predict"])
    model = _model(ad.file_fingerprint([ad.model_file(config)]))
    if model is None or metrics is None:
        _missing("artifacts/scientist/model.pkl")
    else:
        st.caption("אזורים וזנים נדירים מקובצים יחד.")
        opts = ad.model_options(model)
        provinces = ad.options_by_parent(ranking, opts, "country", "province")
        regions = ad.options_by_parent(ranking, opts, "province", "region_1")
        lo, hi = ad.price_range(data["contract"])
        vmin, vmax = ad.vintage_range(config)
        with st.container(key="check_row"):
            with st.container(border=True):
                def _index(options, column, where=None):
                    # Default to the most common option in the data, not the first alphabetically.
                    top = ad.most_common(ranking, column, options, where)
                    return options.index(top) if top in options else 0

                c1, c2 = st.columns(2)
                country_opts = ad.sort_countries(opts["country"])
                country = c1.selectbox("מדינה", country_opts, index=_index(country_opts, "country"),
                                       format_func=ad.country_label, key="form_country")
                province_opts = provinces.get(country) or sorted(opts["province"])
                province = c2.selectbox("מחוז", province_opts,
                                        index=_index(province_opts, "province", {"country": country}),
                                        key="form_province")
                region_opts = [ad.UNKNOWN] + sorted(regions.get(province, []))  # "לא ידוע" stays first
                region = c1.selectbox("אזור", region_opts, key="form_region")
                variety_opts = sorted(opts["variety"])
                variety = c2.selectbox("זן", variety_opts, index=_index(variety_opts, "variety"),
                                       key="form_variety")
                price = c1.number_input("מחיר ($)", lo, hi, 25.0, step=1.0, key="form_price")
                vintage = c2.selectbox("בציר", [ad.UNKNOWN] + list(range(vmax, vmin - 1, -1)), index=4,
                                       key="form_vintage")
                submitted = st.button("חזו ציון", type="primary", key="predict")
            st.html(BANDS["predict"])
        if submitted:
            row = {"price": price, "vintage": None if vintage == ad.UNKNOWN else vintage,
                   "country": country, "province": province, "variety": variety, "region_1": region}
            # Everything slow is computed first. The indicator appears only if that takes more than
            # half a second (a CSS delay), and is removed before the results are shown.
            waiting = st.empty()
            waiting.html(thinking.predict_html())
            points = ad.predict_points(model, metrics, row)
            if ranking is not None:
                low, high, _level = ad.price_band(ranking, country, variety)
                curve = _curve(ad.file_fingerprint([ad.model_file(config)]),
                               tuple(sorted((k, v) for k, v in row.items() if k != "price")),
                               tuple(ad.price_grid(price, low, high)), model, metrics)
                similar, levels = ad.similar_wines(ranking, country, variety, price)
            waiting.empty()
            st.metric("ציון צפוי", ad.score_text(points), help=ad.GLOSSARY["ציון צפוי"])
            if band is not None:
                st.markdown(ad.prediction_sentence(points, band))
            st.caption(f"התחזית המדויקת: {points:.1f} · {ad.accuracy_sentence(metrics)}.")

            if ranking is not None:
                st.subheader("האם שווה לשלם יותר?")
                st.markdown(f"**{CHART_TITLE}**")
                st.altair_chart(price_chart(curve, price, points), width="stretch", key="price_chart")
                sentence = ad.curve_sentence(curve, price, high)
                if sentence:
                    st.markdown(sentence)
                if ad.is_rare_price(price, (low, high)):
                    st.caption(ad.RARE_PRICE_NOTE)

                st.subheader("אולי תאהבו גם")
                st.caption(f"עד 5 יינות במחיר בין {ad.money(price / 1.5)} ל-{ad.money(price * 1.5)}, "
                           "עם ציון השווי הגבוה ביותר.")
                if len(similar):
                    with st.container(key="similar_cards"):
                        wine_cards(similar, "similar_wine")
                note = ad.similar_note(levels, country, variety)
                if note:
                    st.caption(note)

# --------------------------------------------------------------------------- what we learned
with learned_tab:
    with st.container(key="learned_intro"):
        st.markdown(TAB_INTRO["learned"])
        st.html(BANDS["learned"])
    eda = data["eda_summary"]
    if eda is not None:
        kpi_row(ad.learned_kpis(eda), "kpis_learned")
    else:
        st.info("הקובץ artifacts/analyst/eda_summary.json לא נמצא, ולכן אין אריחי מדדים, "
                "והגרפים מוצגים כתמונות.")

    sections = ad.insight_sections(data["insights"])   # found by the file's own headings...
    if sections:
        sections = [ad.display_terms(s) for s in sections]   # ...and shown in the site's words
    if data["insights"] is None:
        _missing("artifacts/analyst/insights.md")
    elif sections is None:   # headings changed: show the whole text as before
        st.markdown(ad.localize_countries(ad.display_terms(data["insights"])))
    pngs = ad.chart_paths(config)

    def chart_card(key: str, title: str, chart, png: str, text: str | None = None,
                   beside: bool = False) -> None:
        """A card with an interactive chart (or the PNG when the artifacts have no data for it,
        or a message when neither exists) and, if given, the finding it supports."""
        with st.container(border=True, key=f"chart_{key}"):
            st.markdown(f'<div class="card-title">{html.escape(title)}</div>', unsafe_allow_html=True)
            # Text first (on the right, where a Hebrew reader starts), then the chart, with a wide
            # gap: the chart's Y-axis title then sits on the far side, away from the bullets.
            text_col, graph_col = st.columns([2, 3], gap="large") if (beside and text) else (None, st.container())
            with graph_col:
                if chart is not None:
                    st.altair_chart(chart, width="stretch", key=f"altair_{key}")
                elif png in pngs:
                    st.image(str(pngs[png]), width="stretch")   # the card title already names it
                else:
                    st.info("אין נתונים לגרף הזה בתוצרים.")
            if text:
                with (text_col or st.container()):
                    st.markdown(ad.localize_countries(text))

    s1, s2, s3, s4 = sections or ("", "", "", "")
    st.subheader("הממצאים והגרפים", help=f"חציון: {ad.GLOSSARY['חציון']}")
    # 1. price and the plateau
    chart_card("price_curve", s1.split("\n", 1)[0].removeprefix("## ") or "ציון המבקרים לפי מחיר",
               charts.price_curve(ad.price_band_data(eda), eda["price_bands"]["plateau_from_price"])
               if eda else None, "points_vs_log_price", ad.section_body(s1) or None, beside=True)
    # 2. value countries and varieties
    if s2:
        st.markdown(f'<div class="section-title">{html.escape(s2.split(chr(10), 1)[0].removeprefix("## "))}</div>',
                    unsafe_allow_html=True)
        st.markdown(ad.section_body(s2).split("\n###", 1)[0])
    with st.container(key="dash_row_value"):
        c1, c2 = st.columns(2)
        with c1:
            chart_card("countries", "מדינות: מחיר חציוני מול ציון מבקרים חציוני",
                       charts.value_scatter(ad.group_chart_data(eda["by_country"], eda["value_countries"], True),
                                            eda["overall_median_price"], eda["overall_median_points"], "country")
                       if eda else None, "by_country", ad.subsection(s2, "### מדינות") or None)
        with c2:
            chart_card("varieties", "זנים: מחיר חציוני מול ציון מבקרים חציוני",
                       charts.value_scatter(ad.group_chart_data(eda["by_variety"], eda["value_varieties"]),
                                            eda["overall_median_price"], eda["overall_median_points"], "variety")
                       if eda else None, "by_variety", ad.subsection(s2, "### זנים") or None)
    # 3. bias and missing values
    bias_lines = [line for line in ad.section_body(s3).splitlines() if line.strip()]
    missing_text = "\n".join(line for line in bias_lines if "ערכים חסרים" in line)
    bias_text = "\n".join(line for line in bias_lines if "ערכים חסרים" not in line)
    if s3:
        st.markdown(f'<div class="section-title">{html.escape(s3.split(chr(10), 1)[0].removeprefix("## "))}</div>',
                    unsafe_allow_html=True)
    with st.container(key="dash_row_bias"):
        c1, c2 = st.columns(2)
        with c1:
            chart_card("share", "חלק היינות לפי מדינה",
                       charts.share_bars(ad.group_chart_data(eda["by_country"], [], True)) if eda else None,
                       "", bias_text or None)   # by_country.png is already in the countries card
        with c2:
            chart_card("missing", "ערכים חסרים לפי עמודה", None, "missing_values", missing_text or None)
    # 4. distributions
    with st.container(key="dash_row_dist"):
        c1, c2, c3 = st.columns(3)
        with c1:
            chart_card("points_hist", "התפלגות ציון המבקרים",
                       charts.points_hist(ad.points_histogram(ranking)) if ranking is not None else None,
                       "points_distribution")
        with c2:
            chart_card("price_bars", "התפלגות המחיר",
                       charts.price_bars(ad.price_band_data(eda)) if eda else None, "price_distribution_log")
        with c3:
            chart_card("vintage", "ציון מבקרים ממוצע לפי בציר",
                       charts.vintage_line(ad.vintage_data(eda)) if eda else None, "points_by_vintage")
    # 5. recommendations
    if s4:
        with st.container(border=True, key="card_recommendations"):
            st.markdown(ad.localize_countries(s4))
    report = resolve_path(config, "eda_report")
    if report.exists():
        st.download_button("הורדת הדוח המלא (HTML)", report.read_bytes(),
                           file_name="eda_report.html", mime="text/html")

# --------------------------------------------------------------------------- how it works
with how_tab:
    st.markdown(TAB_INTRO["how"])
    st.caption(SOURCE_NOTE)
    summary = data["summary"]
    if summary is None:
        _missing("artifacts/run_summary.json")
    else:
        kpi_row(ad.how_kpis(summary, metrics), "kpis_how")
        with st.container(border=True, key="card_flow"):
            st.subheader("איך ה-Flow רץ")
            st.html(ad.flow_html(ad.flow_steps(summary)))
            st.caption("שער 2 נבדק גם בתוך Crew 2, לפני האימון (guardrail של משימת ה-features), "
                       "ושוב כשער של ה-Flow אחרי ש-Crew 2 מסיים.")
            crew_cols = st.columns(2)
            for col, (crew, title) in zip(crew_cols, CREW_TITLES.items()):
                with col:
                    st.markdown(f"**{title}**")
                    requests = summary.get("crews", {}).get(crew, {}).get("requests")
                    st.markdown("\n".join(f"- **{role}**: {ad.AGENT_HE.get(key, '')}"
                                          for key, role in ad.agent_roles(crew)))
                    if requests is not None:
                        st.caption(f"{requests} בקשות למודל השפה בריצה האחרונה")

        # The checks table needs the full width for its sentences.
        with st.container(border=True, key="card_checks"):
            st.subheader("בדיקות")
            checks = pd.DataFrame([
                {"בדיקה": CHECK_NAMES.get(name, name), "עבר": status_icon("passed" if c["passed"] else "failed"),
                 "פרטים": ad.check_sentence(name, c, summary, data["contract"])}
                for name, c in summary["checks"].items()
            ])
            show_table_rtl(checks, column_config={"עבר": st.column_config.ImageColumn("עבר", width="small")})
            with st.expander("פרטים טכניים"):
                for name, c in summary["checks"].items():
                    st.markdown(f"**{CHECK_NAMES.get(name, name)}**")
                    details = ad.check_details(c["message"])
                    if details is not None:
                        st.json(details, expanded=True)
                    else:
                        st.code(c["message"], language=None)

    def run_card() -> None:
        with st.container(border=True, key="card_run"):
            st.subheader("הריצה האחרונה")
            passed = summary["status"] == "passed"
            (st.success if passed else st.error)(
                f"סטטוס הריצה האחרונה: **{summary['status']}**"
                + ("" if passed else f" (נעצרה בבדיקה {summary.get('failed_check')}: {summary.get('error')})"))
            st.markdown(f"**מזהה ריצה:** `{summary['run_id']}`")
            st.metric("תאריך (UTC)", summary["started_at"][:16].replace("T", " "))
            tokens = summary.get("tokens")
            if tokens:   # counted from OpenAI's per-call usage (runs before this field: not shown)
                st.caption(ad.tokens_text(tokens))
            st.markdown('<div class="card-title">שורות</div>', unsafe_allow_html=True)
            rows = summary.get("rows", {})
            labels = {"raw": "בקובץ הגולמי", "clean": "אחרי ניקוי", "features": "ב-features",
                      "train": "אימון", "test": "בדיקה"}
            items = list(labels.items())
            for chunk in (items[:3], items[3:]):
                for col, (key, label) in zip(st.columns(3), chunk):
                    col.metric(label, f"{rows[key]:,}" if key in rows else "—")
            st.caption(f"sha256 של הקובץ הגולמי: `{summary.get('raw_sha256')}`")

    def models_card() -> None:
        with st.container(border=True, key="card_models"):
            st.subheader("השוואת מודלים", help=f"MAE: {ad.GLOSSARY['MAE']}")
            st.markdown(f"{ad.accuracy_sentence(metrics)} (MAE של המודל שנבחר בקבוצת הבדיקה).")
            table = pd.DataFrame([
                {"מודל": name + (" (נבחר)" if name == metrics["selected"] else ""),
                 "CV MAE": ad.round_for_display(m["cv"]["mae"]),
                 "MAE (test)": ad.round_for_display(m["test"]["mae"]),
                 "RMSE (test)": ad.round_for_display(m["test"]["rmse"]),
                 "R² (test)": ad.round_for_display(m["test"]["r2"])}
                for name, m in metrics["models"].items()
            ])
            mae_help = ad.GLOSSARY["MAE"]
            show_table_rtl(table, column_config={
                col: st.column_config.NumberColumn(col, format="%.2f",
                                                   help=mae_help if "MAE" in col else None)
                for col in ("CV MAE", "MAE (test)", "RMSE (test)", "R² (test)")})
            st.caption("MAE הוא השגיאה הממוצעת בנקודות. המודל נבחר לפי MAE ממוצע ב-CV, "
                       "וקבוצת הבדיקה משמשת רק לדיווח.")

    # Run card and model comparison side by side (each alone when the other file is missing).
    if metrics is None:
        _missing("artifacts/scientist/metrics.json")
    if summary is not None and metrics is not None:
        with st.container(key="dash_row_run"):
            left, right = st.columns(2)
            with left:
                run_card()
            with right:
                models_card()
    elif summary is not None:
        run_card()
    elif metrics is not None:
        models_card()
    if data["model_card"] or data["evaluation_report"]:
        with st.container(border=True, key="card_model_card"):
            if data["model_card"]:
                st.markdown(ad.display_terms(data["model_card"]))
            if data["evaluation_report"]:
                with st.expander("דוח ההערכה המלא (evaluation_report.md)"):
                    st.markdown(ad.display_terms(data["evaluation_report"]))

st.html(FOOTER)


def _karmi_data():
    """What Karmi's tools read: the same artifacts as the tabs (cached loaders)."""
    from wine_crew import sommelier

    return sommelier.Data(model=_model(ad.file_fingerprint([ad.model_file(config)])), metrics=metrics,
                          ranking=ranking, band=band, eda=data["eda_summary"], insights=data["insights"],
                          contract=data["contract"], vintage_range=ad.vintage_range(config),
                          price_edges=tuple(config["eda"]["price_bands"]))


# Outside the tabs, so the button floats over every tab (style.css places it bottom-left).
karmi.render(_karmi_data, ALL_FP, config["llm"], APP_DIR.parent / ".env")
