"""The color table: every entry is real, nothing is in two colors, and the filter uses it."""

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from wine_crew import app_data as ad
from wine_crew import wine_colors as wc
from wine_crew.config import REPO_ROOT, load_config, resolve_path

CONFIG = load_config()
pytestmark = pytest.mark.skipif(not resolve_path(CONFIG, "value_ranking").exists(), reason="artifacts not present")


@pytest.fixture(scope="module")
def ranking():
    return ad.load_ranking(CONFIG)


def test_every_variety_in_the_table_is_in_the_data_and_in_one_color(ranking):
    assert not wc.RED & wc.WHITE
    data = set(ranking["variety"])
    parts = {p.strip() for v in data for p in v.split("-")}
    assert wc.RED | wc.WHITE <= data | parts              # a variety, or a part of a blend ("Semillon")
    assert not any(wc.ROSE.search(v) for v in wc.RED | wc.WHITE)


@pytest.mark.parametrize("variety, color", [
    ("Malbec", "red"), ("Chardonnay", "white"), ("Rosé", "rose"), ("Portuguese Rosé", "rose"),
    ("Provence red blend", "red"), ("Portuguese White", "white"), ("Malbec-Merlot", "red"),
    ("Sauvignon Blanc-Semillon", "white"), ("Pinot Blanc-Pinot Noir", None), ("Sparkling Blend", None),
    ("Champagne Blend", None), ("Port", None), ("White Port", None), ("Sherry", None), ("Moscato", None),
    ("Prosecco", None), ("Not A Grape", None), (None, None)])
def test_variety_color(variety, color):
    assert wc.variety_color(variety) == color


def test_titles_that_say_otherwise_are_left_out_but_names_with_white_or_blanc_stay():
    rows = [("Alma Rosa 2006 Vin Gris Pinot Noir", "Pinot Noir", False), ("X 2015 White Barbera Barbera", "Barbera", False),
            ("Y 2013 Blanc de Noirs Pinot Noir", "Pinot Noir", False), ("Z NV Brut Pinot Noir (Champagne)", "Pinot Noir", False),
            ("Ghost Hill 2011 Blanc Pinot Noir", "Pinot Noir", False), ("W 2014 Rosé of Syrah", "Syrah", False),
            ("Ojai 2013 White Hawk Vineyard Sangiovese", "Sangiovese", True),
            ("Château Cheval Blanc 2014  Saint-Émilion", "Bordeaux-style Red Blend", True)]
    frame = pd.DataFrame(rows, columns=["title", "variety", "red"])
    assert list(wc.color_mask(frame, "red")) == list(frame["red"])


def test_colors_do_not_overlap_and_cover_most_of_the_data(ranking):
    masks = {c: wc.color_mask(ranking, c) for c in wc.COLORS}
    assert sum(m.astype(int) for m in masks.values()).max() == 1
    assert sum(m.sum() for m in masks.values()) / len(ranking) >= 0.94
    with pytest.raises(ValueError):
        wc.color_mask(ranking, "orange")


@pytest.fixture
def app(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    at = AppTest.from_file(str(REPO_ROOT / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def _scores(app):
    return list(next(d for d in app.dataframe if "value_score" in d.value.columns).value["value_score"])


def test_the_color_menu(app, ranking):
    menu = app.selectbox(key="value_color")
    assert menu.label == "צבע" and menu.options == ["הכל", "אדום", "לבן", "רוזה"] and menu.value == "all"
    everything = _scores(app)
    for color in wc.COLORS:
        app.selectbox(key="value_color").select(color).run()
        assert not app.exception, app.exception
        pool = ranking[wc.color_mask(ranking, color)]
        assert _scores(app) == list(ad.filter_ranking(pool, top=50)["value_score"])
        assert app.multiselect(key="value_varieties").options == sorted(pool["variety"].unique())
    app.selectbox(key="value_color").select("all").run()
    assert _scores(app) == everything


def test_a_chosen_variety_of_another_color_is_dropped_and_the_rest_kept(app):
    app.multiselect(key="value_varieties").select("Malbec").select("Riesling").run()
    app.selectbox(key="value_color").select("red").run()
    assert not app.exception, app.exception
    assert app.multiselect(key="value_varieties").value == ["Malbec"]
