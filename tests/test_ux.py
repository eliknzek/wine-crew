"""UX round: the six-column table, the phone cards, the empty budget, plain words for users, and
Karmi's waiting indicator."""

import html
import re
import sys

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from wine_crew import app_data as ad
from wine_crew import sommelier as som
from wine_crew.config import REPO_ROOT, load_config, resolve_path

APP = str(REPO_ROOT / "app" / "streamlit_app.py")
CONFIG = load_config()
pytestmark = pytest.mark.skipif(not resolve_path(CONFIG, "value_ranking").exists(), reason="artifacts not present")
CSS = re.sub(r"/\*.*?\*/", "", (REPO_ROOT / "app" / "style.css").read_text(encoding="utf-8"), flags=re.S)
USER_TABS = ["מצא יין שווה", "בדוק יין", "מה למדנו"]


@pytest.fixture
def app(monkeypatch):
    for name in ("OPENAI_API_KEY", som.DEMO_ENV, "WINE_CREW_SOMMELIER_DEMO_DELAY"):
        monkeypatch.delenv(name, raising=False)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


@pytest.fixture
def ranking():
    return ad.load_ranking(CONFIG)


def _tab(app, label):
    return next(t for t in app.tabs if t.label == label)


def _mobile(app):
    """The phone list's html chunks, in order."""
    return [h.proto.body for h in _tab(app, "מצא יין שווה").get("html") if "m-wine" in h.proto.body]


def _more(app):
    return [b for b in app.button if b.key == "value_mobile_more"]


# --------------------------------------------------------------------------- the table

def test_table_score_sorts_as_text_like_the_numbers():
    texts = [ad.table_score(p) for p in range(80, 101)]
    assert texts == sorted(texts)
    for points, text in zip(range(80, 101), texts):
        assert text.strip("⁧⁩ ") == ad.score_text(points)      # only padding and direction added


def test_text_width_fits_the_longest_value():
    assert ad.text_width([]) == ad.text_width(["US"]) == 112
    assert ad.text_width(["US", "Cabernet Sauvignon-Carmenère"]) > ad.text_width(["Cabernet Sauvignon"]) > 112


def test_csv_still_has_every_column(ranking):
    header = ad.ranking_csv(ranking.head(1)).decode("utf-8-sig").splitlines()[0]
    assert all(name in header for name in ("מחוז", "בציר", "ציון המבקרים", "ציון צפוי", "ציון שווי"))


def test_karmi_does_not_cover_the_table():
    rule = re.search(r"\.st-key-value_desktop\s*\{([^}]*)\}", CSS)[1]
    assert re.search(r"padding-left:\s*max\(0px, calc\(104px - max\(0px, \(100vw - var\(--page-max\)\) / 2\)"
                     r" - var\(--page-pad\)\)\)", rule)          # 104 > 20 + 72, the button's right edge


# --------------------------------------------------------------------------- the phone list

def test_phone_list_is_the_first_ten_wines_with_their_details(app, ranking):
    wines = ad.filter_ranking(ranking, top=50).head(10)
    chunks = _mobile(app)
    assert len(chunks) == 1
    cards = chunks[0].split("<details")[1:]
    assert len(cards) == 10
    for card, (_, wine) in zip(cards, wines.iterrows()):
        assert html.escape(wine["title"]) in card and ad.money(wine["price"]) in card
        assert ad.critics_score(wine["points"]) in card and ad.signed_html(wine["value_score"]) in card
        body = card.split("</summary>")[1]
        for label, value in ad.wine_props(wine):
            assert f"<dt>{label}</dt><dd>{html.escape(value)}</dd>" in body
        assert f"ציון צפוי: {wine['predicted']:.1f}" in body and ad.value_sentence(wine["value_score"]) in body
        pct, count = ad.variety_percentile(ranking, wine["variety"], wine["value_score"])
        assert html.escape(ad.variety_rank_sentence(pct, wine["variety"], count).replace("**", "")) in body
    assert "Donkey &amp; Goat" in chunks[0] and "Donkey & Goat" not in chunks[0]     # escaped


def test_show_more_adds_ten_keeps_the_first_ten_and_ends(app):
    first = _mobile(app)[0]
    for expected in (20, 30, 40, 50):
        _more(app)[0].click().run()
        chunks = _mobile(app)
        assert "".join(chunks).count("<details") == expected and chunks[0] == first
    assert not _more(app)                                   # 50 wines shown: nothing more


def test_changing_the_filter_starts_again_from_ten(app):
    _more(app)[0].click().run()
    app.multiselect(key="value_countries").select("Italy").run()
    assert "".join(_mobile(app)).count("<details") == 10 and _more(app)


def test_each_width_shows_one_view():
    start = CSS.index("@media (max-width: 1180px)")
    cards = CSS[start:CSS.index("\n}\n", start)]
    assert ".st-key-value_desktop, .st-key-value_details, .st-key-top3 { display: none; }" in cards
    assert ".st-key-value_mobile { display: flex; }" in cards
    assert ".st-key-value_mobile { display: none; }" in CSS[:start]
    assert CSS.count(".st-key-value_mobile { display: flex; }") == 1        # one switch, at 1180px


def test_table_columns_fit_the_narrowest_window_that_shows_the_table():
    for country, variety in ((144, 214), (112, 112), (189, 214)):
        title, chars = ad.title_layout(country, variety)
        assert 300 <= title <= 370 and chars * 6.7 <= title
        assert title + country + variety + 270 <= 1010
    assert ad.title_layout(300, 300)[0] == 300                               # never narrower than this


# --------------------------------------------------------------------------- budget and words

def test_an_empty_budget_gives_the_former_default(app, ranking):
    lo, hi = ad.price_range(ad.load_all(CONFIG)["contract"])
    former = ad.filter_ranking(ranking, [], [], lo, min(hi, float(ranking["price"].max())), 50)
    assert former.equals(ad.filter_ranking(ranking, [], [], lo, None, 50))
    table = next(d for d in app.dataframe if "value_score" in d.value.columns).value
    assert list(table["value_score"]) == list(former["value_score"])
    app.number_input(key="value_price_max").set_value(20.0).run()
    cheap = next(d for d in app.dataframe if "value_score" in d.value.columns).value
    assert cheap["price"].max() <= 20
    app.number_input(key="value_price_max").set_value(None).run()
    again = next(d for d in app.dataframe if "value_score" in d.value.columns).value
    assert list(again["value_score"]) == list(former["value_score"])


def test_no_technical_terms_in_the_user_tabs(app):
    app.button(key="predict").click().run()
    assert not app.exception, app.exception
    for label in USER_TABS:
        tab = _tab(app, label)
        texts = [str(w.value) for kind in ("markdown", "caption", "subheader", "info", "metric") for w in tab.get(kind)]
        texts += [w.label for kind in ("selectbox", "number_input", "multiselect", "button", "metric")
                  for w in tab.get(kind)]
        texts += [b.proto.label for b in tab.get("download_button")]
        texts += [h.proto.body for h in tab.get("html")]
        for term in ("region_1", "Other", "out-of-fold", "EDA", "MAE", "features", "Flow", "v2"):
            found = [t for t in texts if re.search(rf"(?<![A-Za-z_]){term}(?![A-Za-z_])", t)]
            assert not found, (label, term, found)
    assert app.selectbox(key="form_region").label == "אזור"
    assert any(c.value == "אזורים וזנים נדירים מקובצים יחד." for c in app.caption)


# --------------------------------------------------------------------------- Karmi's indicator

def _thinking():
    return sys.modules["thinking"]


def test_chat_indicator_text():
    sys.path.insert(0, str(REPO_ROOT / "app"))
    try:
        import thinking
    finally:
        sys.path.pop(0)
    body = thinking.chat_html()
    assert 'role="status" aria-label="כרמי חושב"' in body and "karmi-think-rotate" in body
    for line in ("בודק בנתונים…", "מחפש יינות…", "מנסח תשובה…"):
        assert f"<span>{line}</span>" in body
    assert "כרמי מכין את המרתף…" in thinking.loading_html() and "karmi-think-rotate" not in thinking.loading_html()
    assert "<script" not in body


def test_three_lines_take_one_and_a_half_seconds_each():
    assert re.search(r"\.karmi-think-rotate span \{[^}]*karmi-line 4\.5s", CSS)
    assert "nth-child(2) { animation-delay: 1.5s; }" in CSS and "nth-child(3) { animation-delay: 3s; }" in CSS


def test_prediction_indicator_waits_half_a_second_and_takes_no_room():
    rule = re.search(r"\.karmi-think-predict\s*\{([^}]*)\}", CSS)[1]
    assert "max-height: 0" in rule and "opacity: 0" in rule
    assert re.search(r"animation: karmi-wait 0\.01s linear 0\.5s forwards", rule)


def test_loading_indicator_only_with_a_cold_cache_and_removed_at_the_end(app, monkeypatch):
    calls = []
    original = _thinking().loading_html
    monkeypatch.setattr(_thinking(), "loading_html", lambda: calls.append(1) or original())
    app.run()
    assert not calls                                        # warm cache: not sent at all
    st.cache_resource.clear()
    app.run()
    assert len(calls) == 1
    assert not any("karmi-think" in h.proto.body for h in app.get("html") if "<style" not in h.proto.body)


def test_prediction_indicator_is_sent_and_removed(app, monkeypatch):
    calls = []
    original = _thinking().predict_html
    monkeypatch.setattr(_thinking(), "predict_html", lambda: calls.append(1) or original())
    app.button(key="predict").click().run()
    assert len(calls) == 1 and any(m.label == "ציון צפוי" for m in app.metric)
    assert not any("karmi-think" in h.proto.body for h in app.get("html") if "<style" not in h.proto.body)


def test_chat_indicator_is_replaced_by_the_answer(app, monkeypatch):
    monkeypatch.setenv(som.DEMO_ENV, "1")
    calls = []
    original = _thinking().chat_html
    monkeypatch.setattr(_thinking(), "chat_html", lambda: calls.append(1) or original())
    app.session_state["karmi_chat"] = True
    app.session_state["karmi_pending"] = som.SAMPLE_QUESTIONS[0]
    app.run()
    assert not app.exception, app.exception
    assert len(calls) == 1 and len(app.session_state["karmi_state"]["shown"]) == 2
    assert not any("karmi-think" in h.proto.body for h in app.get("html") if "<style" not in h.proto.body)


@pytest.mark.parametrize("demo, value, expected", [
    (True, "3", 3.0), (True, "", 0.0), (True, "99", 10.0), (True, "-1", 0.0), (True, "x", 0.0),
    (False, "3", 0.0), (False, "", 0.0),
])
def test_the_delay_exists_only_in_demo_mode(app, demo, value, expected):
    assert sys.modules["karmi"].demo_delay(demo, {"WINE_CREW_SOMMELIER_DEMO_DELAY": value}) == expected


def test_no_other_delay_in_the_app():
    sources = {p.name: p.read_text(encoding="utf-8") for p in (REPO_ROOT / "app").glob("*.py")}
    assert {n for n, s in sources.items() if "sleep(" in s} == {"karmi.py"}
    assert sources["karmi.py"].count("sleep(") == 1


def test_loaders_do_not_show_function_names():
    source = (REPO_ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    assert source.count("show_spinner=False") >= 7
    assert '"thinking"' in (REPO_ROOT / "app" / "code_reload.py").read_text(encoding="utf-8")


def test_toolbar_is_minimal_and_github_is_not_hidden():
    import tomllib

    config = tomllib.loads((REPO_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert config["client"]["toolbarMode"] == "minimal"
    for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", CSS):
        if "stToolbarActions" in selector:                   # styled, never hidden
            assert "display" not in body and "visibility" not in body
