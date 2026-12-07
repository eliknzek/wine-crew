"""The full-screen opening and the sections above the tools, their numbers (all from the artifacts),
and the site's words for a score ("ציון המבקרים", "ציון צפוי"; never "ניקוד")."""

import html
import json
import re
import sys

import pytest
from google.protobuf import text_format
from streamlit.testing.v1 import AppTest

from tests.test_app import _artifacts_copy
from wine_crew import app_data as ad
from wine_crew import sommelier as som
from wine_crew.config import REPO_ROOT, load_config, resolve_path
from wine_crew.number_check import number_tokens

sys.path.insert(0, str(REPO_ROOT / "app"))
import landing  # noqa: E402  (app/landing.py: page_script and the film's markup)

APP = str(REPO_ROOT / "app" / "streamlit_app.py")
CONFIG = load_config()
pytestmark = pytest.mark.skipif(not resolve_path(CONFIG, "value_ranking").exists(), reason="artifacts not present")
CSS = re.sub(r"/\*.*?\*/", "", (REPO_ROOT / "app" / "style.css").read_text(encoding="utf-8"), flags=re.S)
OLD_WORD = "ניקוד"
ARTIFACT_TEXTS = ["analyst/insights.md", "scientist/model_card.md", "scientist/evaluation_report.md"]


@pytest.fixture
def app(monkeypatch):
    for name in ("OPENAI_API_KEY", som.DEMO_ENV, "WINE_CREW_SOMMELIER_DEMO_DELAY"):
        monkeypatch.delenv(name, raising=False)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def _bodies(app):
    return [h.proto.body for h in app.get("html") if "<style" not in h.proto.body]


def _body(app, marker):
    return next((b for b in _bodies(app) if marker in b), None)


def _artifact(name):
    return json.loads((REPO_ROOT / "artifacts" / name).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- the opening

def test_hero_texts_come_from_the_artifacts(app):
    eda = _artifact("analyst/eda_summary.json")
    assert _body(app, "hero-label") == (
        f'<div class="hero-label">מבוסס על {eda["row_count"]:,} ביקורות של מבקרי יין</div>')
    assert app.title[0].value == "יין מצוין, במחיר שלא מצפים לו"
    low, high = int(eda["points"]["min"]), int(eda["points"]["max"])
    assert app.markdown[0].value == (
        f"מבקרי WineEnthusiast נותנים ליינות ציון בין {low} ל-{high}. "
        "מצאנו את היינות שקיבלו ציון גבוה ממה שהמחיר שלהם מבטיח.")


def test_the_openings_button_and_arrow_lead_to_the_next_section(app):
    assert '<a class="cta hero-cta" href="#how">בואו נתחיל</a>' in _bodies(app)
    assert 'href="#how"' in _body(app, "hero-arrow") and "aria-label" in _body(app, "hero-arrow")
    assert sum('id="tools"' in b for b in _bodies(app)) == 1


def test_the_button_under_the_picks_leads_to_the_tools(app):
    body = _body(app, 'class="picks"')
    link = '<a class="cta picks-cta" href="#tools">חפשו יין בעצמכם</a>'
    assert body.endswith(link) and body.index("picks-more") < body.index("picks-cta")
    page = " ".join(b for b in _bodies(app) if "<script" not in b)
    assert page.count('href="#tools"') == 1 and "מצאו יין שווה" not in page


def test_sections_are_in_order_and_the_anchor_is_right_above_the_tabs(app):
    ids = ["how", "picks", "numbers", "karmi", "tools"]
    bodies = _bodies(app)
    positions = [next(i for i, b in enumerate(bodies) if m in b) for m in ["hero-karmi", "hero-label", "hero-cta", *(f'id="{x}"' for x in ids)]]
    assert positions == sorted(positions)
    heads = re.findall(r'<div class="section-head" id="(\w+)"><div class="section-label">([^<]+)</div>'
                       r'<h2 class="section-h">([^<]+)</h2>(?:<p class="section-sub">[^<]+</p>)?<div class="wine-divider"',
                       " ".join(bodies))
    assert [h[0] for h in heads] == ids                           # every section opens the same way, once
    assert dict((i, (label, title)) for i, label, title in heads) == {
        "how": ("איך זה עובד", "שלושה צעדים ליין שווה"), "picks": ("נבחרי המרתף", "10 היינות ששווים הכי הרבה"),
        "numbers": ("במספרים", "על מה זה מבוסס"), "karmi": ("שאלו את כרמי", "רוצים עזרה בבחירה?"),
        "tools": ("הכלים", "חפשו בעצמכם")}
    assert " ".join(bodies).count(' id="') == len(ids)
    children = [c for c in app.main.children.values()]
    tools = next(i for i, c in enumerate(children) if any('id="tools"' in h.proto.body for h in (c.get("html") if getattr(c, "children", None) else [])))
    assert len(children[tools + 1].get("tab")) == 4
    assert CSS.count("padding-top: var(--section-gap)") == 1 and "--section-gap: 3rem" in CSS


def test_hero_fills_the_screen_and_is_never_cut():
    hero = re.search(r"\.st-key-hero \{([^}]*)\}", CSS)[1]
    assert "min-height: 100vh; min-height: 100svh;" in hero and not re.search(r"(?<!-)height: 100", hero)
    assert "var(--hero-photo)" in re.search(r"\.st-key-hero::before \{([^}]*)\}", CSS)[1]
    assert re.search(r"@media \(max-width: 640px\), \(max-aspect-ratio: 3/4\) \{\s*:root \{ --hero-photo: "
                     r'url\("app/static/hero-cellar-tall\.webp"\)', CSS)
    assert re.search(r'\[data-testid="stHeader"\] \{ background: transparent; pointer-events: none; \}', CSS)


def test_hero_photos():
    from PIL import Image

    for name, size in (("hero-cellar-wide.webp", (1920, 1075)), ("hero-cellar-tall.webp", (828, 1442))):
        path = REPO_ROOT / "app" / "static" / name
        with Image.open(path) as image:
            assert image.format == "WEBP" and image.size == size
        assert path.stat().st_size <= 250 * 1024


def test_the_loading_screen_uses_the_same_photo():
    rule = re.search(r"\.karmi-think-load \{([^}]*)\}", CSS)[1]
    assert "position: fixed; inset: 0" in rule and "var(--hero-photo)" in rule and "var(--hero-shade)" in rule
    assert "background: var(--hero-shade), var(--hero-photo)" in re.search(r"\.st-key-hero::before \{([^}]*)\}", CSS)[1]


# --------------------------------------------------------------------------- Karmi in the opening

STATIC = REPO_ROOT / "app" / "static"


def test_intro_files_are_small_silent_and_transparent():
    from PIL import Image

    webm, mov = (STATIC / "karmi-intro.webm").read_bytes(), (STATIC / "karmi-intro.mov").read_bytes()
    # The HEVC file is heavier on purpose: at a lower alpha quality Safari shows flickering blocks
    # around the figure (the alpha layer alone is over 1 MB at this quality).
    assert len(webm) <= 400_000 and len(mov) <= 1_700_000
    assert b"V_VP9" in webm and b"A_OPUS" not in webm and b"A_VORBIS" not in webm
    assert b"\x53\xc0\x81\x01" in webm                                 # Matroska AlphaMode = 1
    assert mov[4:8] == b"ftyp" and b"hvc1" in mov and b"soun" not in mov and b"mp4a" not in mov
    assert b"\x4e\x01\xa5" in mov[mov.index(b"hvcC"):][:400]           # HEVC alpha channel info (SEI 165)
    sizes = set()
    for name in ("first", "last"):
        path = STATIC / f"karmi-intro-{name}.webp"
        with Image.open(path) as image:
            sizes.add(image.size)
            assert image.format == "WEBP" and image.mode == "RGBA"
            a = image.getchannel("A")
            assert a.getextrema() == (0, 255)
            assert all(a.getpixel(xy) == 0 for xy in ((0, 0), (355, 0), (0, 759), (355, 759)))
            assert a.getpixel((178, 400)) == 255
        assert path.stat().st_size <= 150 * 1024
    assert sizes == {(356, 760)}


def test_intro_plays_once_and_only_on_the_first_run_of_a_session(app):
    first = _body(app, "hero-karmi")
    assert first.count("<video") == 1 and " loop" not in first
    for attribute in ("muted", "playsinline", 'preload="none"', 'aria-hidden="true"'):
        assert attribute in first
    assert "autoplay" not in first                    # page_script plays it once the opening is shown
    assert 'poster="app/static/karmi-intro-first.webp"' in first
    count = len(_bodies(app))
    app.multiselect(key="value_countries").select("Italy").run()
    assert not app.exception, app.exception
    again = _body(app, "hero-karmi")
    assert "<video" not in again and '<img src="app/static/karmi-intro-last.webp"' in again
    assert len(_bodies(app)) == count                                   # the same elements, nothing moves
    fresh = AppTest.from_file(APP, default_timeout=60).run()            # a new session: the film again
    assert "<video" in _body(fresh, "hero-karmi")
    for body in (first, again):
        assert 'role="img" aria-label="כרמי מרים כוס יין וקורץ"' in body


def test_intro_sources_safari_first_and_none_under_reduced_motion(app):
    body = _body(app, "hero-karmi")
    video = body[body.index("<video"):body.index("</video>")]
    sources = re.findall(r"<source ([^>]*)>", video)
    assert len(sources) == 2 and " src=" not in re.search(r"<video([^>]*)>", video)[1]
    assert "karmi-intro.mov" in sources[0] and "type='video/quicktime; codecs=\"hvc1\"'" in sources[0]
    assert "karmi-intro.webm" in sources[1] and 'type="video/webm"' in sources[1]
    assert all('media="(prefers-reduced-motion: no-preference)"' in s for s in sources)
    still = body[body.index("<picture"):]
    assert '<source media="(prefers-reduced-motion: reduce)" srcset="app/static/karmi-intro-last.webp">' in still
    assert " src=" not in re.search(r"<img([^>]*)>", still)[1]          # fetches nothing otherwise
    reduce = CSS[CSS.index("@media (prefers-reduced-motion: reduce)"):]
    assert ".hero-karmi-video { display: none !important; }" in reduce
    assert ".hero-karmi-still { display: block;" in reduce and ".hero-karmi-still { display: none; }" in CSS


def test_opening_order_karmi_title_sentence_label_button_arrow(app):
    order = []
    hero = next(c for c in app.main.children.values()
                if getattr(c, "children", None) and any("hero-karmi" in h.proto.body for h in c.get("html")))
    for child in hero.children.values():
        text = getattr(child.proto, "body", "") or ""
        order.append(next((m for m in ("hero-karmi", "hero-label", "hero-cta", "hero-arrow") if m in text), child.type))
    assert order == ["hero-karmi", "title", "markdown", "hero-label", "hero-cta", "hero-arrow"]
    assert re.search(r"\.hero-label \{[^}]*font-size: 0\.85rem", CSS)


def test_intro_place_is_fixed_before_anything_loads():
    rule = re.search(r"\.hero-karmi \{([^}]*)\}", CSS)[1]
    assert "height: min(380px, 44svh)" in rule and "aspect-ratio: 356 / 760" in rule
    assert ".hero-karmi { height: min(230px, 34vh); height: min(230px, 34svh); }" in CSS


def test_the_film_is_started_if_autoplay_did_not(app):
    script = next(b for b in _bodies(app) if "<script" in b)
    assert "addEventListener('canplay'" in script and "film.play().catch" in script
    assert "prefers-reduced-motion: reduce" in script and "!film.currentTime" in script    # never replays it


def test_arrow_and_smooth_scrolling_only_without_reduced_motion():
    start = CSS.index("@media (prefers-reduced-motion: no-preference)")
    block = CSS[start:CSS.index("\n}\n", start)]
    assert "hero-nudge" in block and "scroll-behavior: smooth" in block
    assert CSS.count("scroll-behavior") == 1 and CSS.count("animation: hero-nudge") == 1


# --------------------------------------------------------------------------- the sections

def test_picks_are_the_ten_best_value_wines(app):
    wines = ad.filter_ranking(ad.load_ranking(CONFIG), top=10)
    body = _body(app, 'class="picks"')
    rows = _artifact("analyst/eda_summary.json")["row_count"]
    assert "נבחרי המרתף" in body and "10 היינות ששווים הכי הרבה" in body
    assert f"מכל {rows:,} היינות: קיבלו ציון גבוה בהרבה ממה שצפוי במחיר שלהם" in body
    assert body.count('<article class="pick">') == 17             # ten, and 4-10 again behind "show all"
    grid, rest = body.split('<details class="picks-more">')
    cards = grid.split('<article class="pick">')[1:]
    assert len(cards) == 10 and "<summary>הצג את כל 10</summary>" in rest
    assert [c.split("</article>")[0] for c in rest.split('<article class="pick">')[1:]] == \
        [c.split("</article>")[0] for c in cards[3:]]
    for card, (_, wine) in zip(cards, wines.iterrows()):
        assert html.escape(wine["title"]) in card and ad.money(wine["price"]) in card
        assert ad.critics_score(wine["points"]) in card and ad.signed_html(wine["value_score"]) in card
    assert "סל" not in body and "₪" not in body and "<script" not in body
    assert "Donkey &amp; Goat" in body and "Donkey & Goat" not in body                # escaped


def test_picks_do_not_follow_the_filters(app):
    before = _body(app, 'class="picks"')
    app.multiselect(key="value_countries").select("Italy").run()
    assert _body(app, 'class="picks"') == before


def test_picks_are_a_grid_and_nothing_scrolls_sideways():
    assert "overflow-x: auto" not in CSS and "scroll-snap" not in CSS
    assert re.search(r"\.picks, \.picks-rest \{[^}]*repeat\(5,", CSS)
    assert re.search(r"max-width: 1100px\) \{ \.picks \{ grid-template-columns: repeat\(3", CSS)
    assert re.search(r"max-width: 900px\) \{ \.picks \{ grid-template-columns: repeat\(2", CSS)
    phone = CSS[CSS.index("@media (max-width: 640px) {"):]
    phone = CSS[[m.start() for m in re.finditer(r"@media \(max-width: 640px\) \{", CSS)][-1]:]
    assert ".picks .pick:nth-child(n + 4) { display: none; }" in phone and ".picks-more { display: block" in phone
    assert ".picks-more { display: none; }" in CSS


def test_three_steps(app):
    body = _body(app, 'class="steps"')
    assert "שלושה צעדים ליין שווה" in body and '<div class="section-label">איך זה עובד</div>' in body
    for i, (title, text) in enumerate([("בחרו תקציב", "כמה אתם רוצים להוציא על בקבוק"),
                                       ("ראו את הציון הצפוי", "איזה ציון יין כזה מקבל בדרך כלל במחיר הזה"),
                                       ("גלו את המציאות", "היינות שקיבלו יותר ממה שצפוי")], start=1):
        assert f"{i}. {title}" in body and text in body
    assert body.count('class="step"') == 3


def test_headings_share_one_look(app):
    for marker in ('class="picks"', 'class="steps"', 'class="numbers"', 'class="invite"', 'id="tools"'):
        assert '<h2 class="section-h">' in _body(app, marker) and "wine-divider" in _body(app, marker)
    invite = _body(app, 'class="invite"')                        # no line between the text and the button
    assert invite.index("section-sub") < invite.index("wine-divider") < invite.index("invite-img")


def test_changing_tabs_does_not_shorten_the_page():
    assert re.search(r'\[data-testid="stTabs"\] \[role="tabpanel"\] \{ min-height: calc\(100vh - 60px\); '
                     r"min-height: calc\(100svh - 60px\); \}", CSS)
    # The photos never change a height when they arrive: one is out of the flow (it takes the
    # form's height), the other has a fixed height and its file's own ratio.
    check = re.search(r"\.band-check \{([^}]*)\}", CSS)[1]
    assert "position: absolute" in check and "inset: 0" in check and "height: 100%" in check
    learned = re.search(r"\.band-learned \{([^}]*)\}", CSS)[1]
    w, h = re.search(r"aspect-ratio: (\d+) / (\d+)", learned).groups()
    assert "height: 180px" in learned
    from PIL import Image

    with Image.open(REPO_ROOT / "app" / "static" / "grape-cluster-whole.webp") as image:
        assert image.size == (int(w), int(h))


def test_tab_photos_stand_beside_the_content_and_not_on_a_phone(app):
    page = " ".join(_bodies(app))
    for name, width, row, band in (("pour-glass-whole", 901, "check_row", "check"),
                                   ("grape-cluster-whole", 641, "learned_intro", "learned")):
        # No matching <source> and no src: below this width nothing is fetched...
        assert re.search(rf'<picture><source media="\(min-width: {width}px\)" srcset="app/static/{name}\.webp">'
                         rf'<img class="tab-band band-{band}"(?![^>]*\ssrc=)[^>]*></picture>', page), name
        # ...and the place is hidden too.
        assert f"@media (max-width: {width - 1}px) {{ .st-key-{row} > :has(.band-{band}) {{ display: none; }} }}" in CSS
    assert re.search(r"\.st-key-check_row \{ display: grid; grid-template-columns: minmax\(0, 2fr\) minmax\(0, 1fr\)", CSS)
    assert "object-fit: cover" in re.search(r"\.tab-band \{([^}]*)\}", CSS)[1]


def test_the_content_of_a_tab_comes_before_its_photo():
    source = (REPO_ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    assert source.index('key="predict")') < source.index('st.html(BANDS["predict"])')
    assert source.index('st.markdown(TAB_INTRO["learned"])') < source.index('st.html(BANDS["learned"])')


def test_karmi_button_looks_like_the_opening_button():
    assert re.search(r"\.cta, \.st-key-open_karmi button \{[^}]*background: var\(--wine-red\) !important", CSS)


def test_title_and_sentence_are_balanced():
    assert CSS.count("text-wrap: balance") == 2
    assert re.search(r"\.st-key-hero \[data-testid=\"stHeading\"\] h1 \{[^}]*text-wrap: balance", CSS)
    assert re.search(r"\.st-key-hero \.stMarkdown p \{[^}]*text-wrap: balance", CSS)


def test_step_icons_and_the_drawn_arrows():
    for step, icon in (("budget", "icon-budget"), ("score", "icon-check"), ("find", "icon-find")):
        assert f'.step-icon-{step} {{ background-image: url("{{{{SVG:{icon}}}}}"); }}' in CSS
    assert "▾" not in CSS and "▴" not in CSS                     # each would fetch a symbols font file


def test_photos_are_lazy_described_and_used_once(app):
    photos = {"steps-barrel.webp": "בקבוק יין אדום, כוס וענבים על חבית מול כרמים בשקיעה",
              "pour-glass-whole.webp": "יין אדום נמזג לכוס", "grape-cluster-whole.webp": "אשכול ענבים על הגפן",
              "numbers-wide.webp": ""}
    page = " ".join(_bodies(app))
    for name, alt in photos.items():
        # The tab photos are in a <picture>: the name is in its <source>, the rest in its <img>.
        tags = [t for t in re.findall(r"<picture>.*?</picture>|<img[^>]*>", page) if name in t]
        assert len(tags) == 1 and 'loading="lazy"' in tags[0] and f'alt="{alt}"' in tags[0], name
    assert page.count('srcset="app/static/numbers-tall.webp"') == 1
    names = [*photos, "numbers-tall.webp"]
    assert not any(f"app/static/{n}" in CSS for n in names)       # not a CSS background as well


def test_photo_sizes():
    from PIL import Image

    sizes = {"steps-barrel": (1100, 825), "numbers-wide": (1600, 400), "numbers-tall": (828, 624),
             "pour-glass-whole": (1600, 686), "grape-cluster-whole": (1600, 938)}
    for name, size in sizes.items():
        path = REPO_ROOT / "app" / "static" / f"{name}.webp"
        with Image.open(path) as image:
            assert image.format == "WEBP" and image.size == size, name
        assert path.stat().st_size <= 150 * 1024, name


def test_numbers_strip_contrast_on_both_photos():
    """White text under the shade, over the brightest pixel of each photo (as in the opening)."""
    from PIL import Image

    from tests.test_app_text import _css_value, _luminance, _overlay_on, contrast_ratio
    rgb = tuple(int(v) for v in _css_value("numbers-overlay-rgb").split(","))
    alpha = float(_css_value("numbers-overlay-min"))
    assert rgb == (74, 8, 16) and _css_value("hero-overlay-rgb") == "0, 0, 0"      # only the opening is black
    for name in ("numbers-wide", "numbers-tall"):
        image = Image.open(REPO_ROOT / "app" / "static" / f"{name}.webp").convert("RGB")
        brightest = max((c for _, c in image.getcolors(image.width * image.height)), key=_luminance)
        assert contrast_ratio("#FFFFFF", _overlay_on(brightest, rgb, alpha)) >= 4.5, name
    assert re.search(r"\.numbers-items \{[^}]*background: var\(--numbers-shade\)", CSS)
    assert re.search(r"\.numbers \{[^}]*background: var\(--wine-red\)", CSS)       # until the photo loads


def test_tools_link_script_is_there_once_and_the_link_works_without_it(app):
    scripts = [b for b in _bodies(app) if "<script" in b]
    assert len(scripts) == 1 and "wineToolsLink" in scripts[0] and 'a[href="#tools"]' in scripts[0]
    assert "tab.click()" in scripts[0] and "scrollIntoView()" in scripts[0]      # smooth or not: style.css
    assert '<a class="cta picks-cta" href="#tools">' in " ".join(_bodies(app))


def test_the_users_circle_has_an_icon():
    assert re.search(r'stChatMessageAvatarUser"\] \{\s*background: var\(--wine-cream\) url\("\{\{SVG:icon-user\}\}"\)', CSS)


def test_karmi_section_and_lazy_picture(app):
    body = _body(app, 'class="invite"')
    assert "רוצים עזרה בבחירה?" in body
    assert "כרמי, היינן שלנו, יענה על כל שאלה על יין. או חפשו בעצמכם למטה." in body
    assert 'loading="lazy"' in body and "karmi-loop.webm" not in body
    assert app.button(key="open_karmi").label == "לשוחח עם כרמי"


def test_karmi_button_opens_the_panel_without_a_model_call_or_a_question(app, monkeypatch):
    monkeypatch.setenv(som.DEMO_ENV, "1")
    calls = []
    monkeypatch.setattr(sys.modules["karmi"].som, "handle_question", lambda *a, **k: calls.append(1))
    monkeypatch.setattr(sys.modules["karmi"].som, "make_client", lambda *a, **k: calls.append(1))
    assert not _body(app, "karmi-open")
    app.button(key="open_karmi").click().run()
    assert not app.exception, app.exception
    assert _body(app, "karmi-open") and _body(app, "karmi-head")
    state = app.session_state["karmi_state"]
    assert not calls and state["count"] == 0 and state["shown"] == []
    assert som.remaining(state) == som.MAX_USER_MESSAGES


# --------------------------------------------------------------------------- the numbers

def test_numbers_strip_comes_from_the_artifacts(app):
    eda, metrics = _artifact("analyst/eda_summary.json"), _artifact("scientist/metrics.json")
    mae = metrics["models"][metrics["selected"]]["test"]["mae"]
    body = re.sub(r"<[^>]+>", "", _body(app, 'class="numbers"'))
    assert f"{eda['row_count']:,} יינות נבדקו" in body
    assert f"{eda['country_bias']['n_countries']} מדינות" in body
    assert f"המודל טועה בממוצע ב-{mae:.1f} נקודות בלבד" in body
    assert len(number_tokens(body)) == 3   # the heading adds none


def test_numbers_follow_changed_artifacts(tmp_path, monkeypatch):
    at = _artifacts_copy(tmp_path, monkeypatch)
    eda_file = tmp_path / "artifacts" / "analyst" / "eda_summary.json"
    eda = json.loads(eda_file.read_text(encoding="utf-8"))
    eda.update(row_count=4321, points={**eda["points"], "min": 71.0, "max": 93.0},
               country_bias={**eda["country_bias"], "n_countries": 7})
    eda_file.write_text(json.dumps(eda), encoding="utf-8")
    metrics_file = tmp_path / "artifacts" / "scientist" / "metrics.json"
    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    metrics["models"][metrics["selected"]]["test"]["mae"] = 3.456
    metrics_file.write_text(json.dumps(metrics), encoding="utf-8")
    at.run()
    assert not at.exception, at.exception
    assert "מבוסס על 4,321 ביקורות" in _body(at, "hero-label")
    assert "ציון בין 71 ל-93." in at.markdown[0].value
    assert "מכל 4,321 היינות" in _body(at, 'class="picks"')
    strip = re.sub(r"</?strong>", "", _body(at, 'class="numbers"'))
    assert "4,321 יינות נבדקו" in strip and "7 מדינות" in strip and "ב-3.5 נקודות בלבד" in strip
    tile = next(m for m in at.metric if m.label == "ציון מבקרים חציוני")
    assert "מ-71 עד 93" in tile.proto.help


def test_missing_eda_shows_no_numbers_instead_of_made_up_ones(tmp_path, monkeypatch):
    at = _artifacts_copy(tmp_path, monkeypatch, drop=["analyst/eda_summary.json"])
    assert _body(at, "hero-label") is None
    assert at.markdown[0].value == "מצאנו את היינות שקיבלו ציון גבוה ממה שהמחיר שלהם מבטיח."
    assert "מכל" not in _body(at, 'class="picks"')
    strip = re.sub(r"</?strong>", "", _body(at, 'class="numbers"'))
    assert "יינות נבדקו" not in strip and "מדינות" not in strip and "נקודות בלבד" in strip


def test_landing_numbers_with_nothing():
    assert ad.landing_numbers(None, None) == {} == ad.landing_numbers({}, {})


def test_no_number_is_written_in_the_landing_code():
    source = (REPO_ROOT / "app" / "landing.py").read_text(encoding="utf-8")
    assert not re.search(r"111,?537|129,?971|\b42\b|1\.6895|1\.7\b|\b80\b|\b100\b", source)


# --------------------------------------------------------------------------- the words

def _walk(node):
    yield node
    for child in getattr(node, "children", {}).values():
        yield from _walk(child)


def _visible(app):
    """Every text the browser gets: the protos (labels, html, help, options, chart specs, block
    labels) and the values of the tables. Without the stylesheet."""
    for root in (app.main, app.sidebar):
        for node in _walk(root):
            proto = getattr(node, "proto", None)
            if proto is not None:
                text = text_format.MessageToString(proto, as_utf8=True)
                if "<style" not in text:
                    yield text
            if getattr(node, "type", "") == "arrow_data_frame":
                yield " ".join([*map(str, node.value.columns), *node.value.astype(str).to_numpy().ravel()])


def _with_old_word(app):
    escaped = OLD_WORD.encode("unicode_escape").decode()
    return [t[max(0, t.find(OLD_WORD) - 60):t.find(OLD_WORD) + 60] for t in _visible(app)
            if OLD_WORD in t or escaped in t or escaped.replace("\\", "\\\\") in t]


def test_the_old_word_is_nowhere_on_the_page(app):
    app.session_state["value_table"] = {"selection": {"rows": [0], "columns": [], "cells": []}}
    app.button(key="predict").click().run()
    assert not app.exception, app.exception
    assert any("ציון המבקרים" in t for t in _visible(app))            # the walk does see the texts
    assert _with_old_word(app) == []


@pytest.mark.parametrize("sample", range(len(som.SAMPLE_QUESTIONS)))
def test_the_old_word_is_nowhere_in_karmis_panel(app, monkeypatch, sample):
    monkeypatch.setenv(som.DEMO_ENV, "1")
    app.session_state["karmi_chat"] = True
    app.run()
    app.button(key=f"karmi_sample_{sample}").click().run()
    assert not app.exception, app.exception
    assert _with_old_word(app) == []


def test_karmis_answer_is_shown_in_the_sites_words_but_the_users_message_is_not_changed(app, monkeypatch):
    monkeypatch.setenv(som.DEMO_ENV, "1")
    state = som.new_state()
    state["shown"] = [som.entry("user", "מה הניקוד?"), som.entry("assistant", "הניקוד הצפוי הוא גבוה.")]
    app.session_state["karmi_state"] = state
    app.session_state["karmi_chat"] = True
    app.run()
    texts = [m.value for m in app.markdown]
    assert any("הציון הצפוי הוא גבוה." in t for t in texts) and any("מה הניקוד?" in t for t in texts)
    assert state["shown"][1]["text"] == "הניקוד הצפוי הוא גבוה."       # only the display changes


def test_prompt_and_tools_use_the_new_words():
    assert OLD_WORD not in som.SYSTEM_PROMPT + json.dumps(som.Tools.SPECS, ensure_ascii=False)
    assert OLD_WORD not in " ".join(som.SAMPLE_QUESTIONS) + json.dumps(ad.GLOSSARY, ensure_ascii=False)
    assert "ציון המבקרים" in som.SYSTEM_PROMPT and "ציון צפוי" in som.SYSTEM_PROMPT
    assert any(OLD_WORD in a for aliases in som.TERM_ALIASES.values() for a in aliases)   # still understood


def test_findings_reach_karmi_in_the_sites_words():
    data = ad.load_all(CONFIG)
    tools = som.Tools(som.Data(model=None, metrics=data["metrics"], ranking=None, band=None,
                               eda=data["eda_summary"], insights=data["insights"], contract=data["contract"]))
    for topic in ("overview", "price", "value", "bias", "recommendations"):
        assert OLD_WORD not in json.dumps(tools.call("get_findings", {"topic": topic}), ensure_ascii=False), topic


@pytest.mark.parametrize("name", ARTIFACT_TEXTS)
def test_display_terms_replaces_every_use_and_changes_no_number(name):
    text = (REPO_ROOT / "artifacts" / name).read_text(encoding="utf-8")
    shown = ad.display_terms(text)
    assert OLD_WORD in text and OLD_WORD not in shown
    assert number_tokens(shown) == number_tokens(text)
    assert len(shown.splitlines()) == len(text.splitlines())


@pytest.mark.parametrize("before, after", [
    ("העלייה בניקוד מאטה", "העלייה בציון המבקרים מאטה"),
    ("רק 0.74 נקודות ניקוד.", "רק 0.74 נקודות."),
    ("נותנים ניקוד גבוה במחיר נמוך", "נותנים ציון גבוה במחיר נמוך"),
    ("שהניקוד החציוני שלהם הוא 88", "שציון המבקרים החציוני שלהם הוא 88"),
    ("ניקוד חציוני 90", "ציון מבקרים חציוני 90"),
    ("מנבא את ניקוד WineEnthusiast של יין על סמך", "מנבא את הציון שמבקרי WineEnthusiast נותנים ליין על סמך"),
    ("ניקוד בפועל פחות הניקוד שחזה v2", "ציון המבקרים פחות הציון שחזה v2"),
    ("יינות שהניקוד שלהם גבוה יותר", "יינות שהציון שלהם גבוה יותר"),
    ("הניקוד שלו גבוה", "הציון שלו גבוה"),
    ("הניקוד ניתן ע\"י טועמים", "ציון המבקרים ניתן ע\"י טועמים"),
])
def test_display_terms_wording(before, after):
    assert ad.display_terms(before) == after


def test_source_mentions_the_old_word_only_where_it_must():
    """Synonyms, the replacement list and the file's own headings (which find the sections)."""
    allowed = {"sommelier.py": r"TERM_ALIASES|synonym|\"ניקוד|\"דרגות|\"סולם|SCALE_TERM",
               "app_data.py": r"^\s+\(\"|^# The artifacts|^\s+\"## "}
    files = [*(REPO_ROOT / "app").glob("*.py"), REPO_ROOT / "app" / "style.css",
             *(REPO_ROOT / "src" / "wine_crew" / n for n in allowed)]
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if OLD_WORD in line:
                assert re.search(allowed.get(path.name, r"$^"), line), (path.name, line)


# --------------------------------------------------------------------------- loading the opening

def test_opening_and_loading_screen_have_an_almost_black_base():
    assert re.search(r"--hero-base: #0B0908;", CSS)
    hero = re.search(r"\.st-key-hero \{([^}]*)\}", CSS)[1]
    assert "background: var(--hero-base);" in hero and "isolation: isolate;" in hero and "position: relative;" in hero
    layer = re.search(r"\.st-key-hero::before \{([^}]*)\}", CSS)[1]
    assert "z-index: -1" in layer and "inset: 0" in layer
    load = re.search(r"\.karmi-think-load \{([^}]*)\}", CSS)[1]
    assert load.rstrip().endswith("no-repeat, var(--hero-base);")


def test_opening_appears_as_a_whole_with_a_fallback_and_at_once_under_reduced_motion():
    hidden = re.search(r"\.st-key-hero::before, \.st-key-hero > \* \{([^}]*)\}", CSS)[1]
    assert "opacity: 0" in hidden and "animation: hero-in 0.3s ease-out 2s forwards" in hidden   # fallback
    ready = re.search(r"html\.hero-ready \.st-key-hero::before, html\.hero-ready \.st-key-hero > \* \{([^}]*)\}", CSS)[1]
    assert "opacity: 1" in ready and "animation: none" in ready and "transition: opacity 0.3s" in ready
    reduced = CSS[CSS.index("@media (prefers-reduced-motion: reduce)"):]
    assert ".st-key-hero::before, .st-key-hero > * { opacity: 1; animation: none; transition: none; }" in reduced
    assert "html.karmi-still .hero-karmi-video { display: none !important; }" in CSS
    assert "html.karmi-still .hero-karmi-still { display: block;" in CSS


def test_page_script_waits_for_this_screens_photo_at_most_two_seconds():
    script = landing.page_script()
    assert landing.HERO_WAIT_MS == 2000 and "setTimeout(done, 2000)" in script
    # the same photo choice as style.css
    assert f"@media {landing.HERO_PHOTO_QUERY} {{" in CSS
    tall, wide = landing.HERO_PHOTOS
    assert f"matchMedia('{landing.HERO_PHOTO_QUERY}').matches ? '{tall}' : '{wide}'" in script
    assert re.search(rf'@media {re.escape(landing.HERO_PHOTO_QUERY)} \{{\s*:root \{{ --hero-photo: url\("{tall}"\)', CSS)
    assert f'--hero-photo: url("{wide}")' in CSS
    assert "prefers-reduced-motion: reduce" in script and "if (reduce) show();" in script
    assert "root.classList.add('hero-ready')" in script


def test_film_waits_for_the_opening_and_ios_gets_the_last_frame():
    script = landing.page_script()
    assert "/iP(hone|ad|od)/.test(navigator.userAgent)" in script
    assert "navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1" in script     # iPadOS
    assert "if (ios) root.classList.add('karmi-still');" in script
    assert "if (ios || reduce || !root.classList.contains('hero-ready')) return;" in script  # never before shown
    assert f"img.src = '{landing.KARMI_LAST}'" in script and (STATIC / "karmi-intro-last.webp").exists()
    assert 'preload="none"' in landing.KARMI_VIDEO and "autoplay" not in landing.KARMI_VIDEO
