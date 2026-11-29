"""Wine color by grape variety. The data has no color column, so this is general knowledge about
varieties, written down once: it is not computed from the artifacts and the model never uses it.
Used only to search and filter (Karmi's find_value_wines and the "צבע" menu).

A variety in no list has no color and is left out of a search by color: sparkling wines, Port,
Sherry, Muscat/Moscato and other varieties made in more than one color, and rare varieties.
"""

from __future__ import annotations

import re

import pandas as pd

COLORS = ("red", "white", "rose")
COLOR_HE = {"red": "אדום", "white": "לבן", "rose": "רוזה"}

RED = frozenset("""
Pinot Noir|Cabernet Sauvignon|Red Blend|Bordeaux-style Red Blend|Syrah|Merlot|Zinfandel|Malbec|Sangiovese|Nebbiolo
Portuguese Red|Tempranillo|Rhône-style Red Blend|Cabernet Franc|Shiraz|Gamay|Petite Sirah|Grenache|Tempranillo Blend
Barbera|Sangiovese Grosso|Carmenère|Corvina, Rondinella, Molinara|Garnacha|Nero d'Avola|Aglianico|Petit Verdot
Meritage|Mourvèdre|Primitivo|Blaufränkisch|Montepulciano|G-S-M|Zweigelt|Tinta de Toro|Mencía|Dolcetto
Touriga Nacional|Tannat|Pinot Nero|Monastrell|Pinotage|Nerello Mascalese|Bonarda|Tinto Fino|Sagrantino|Cabernet Blend
Lagrein|Negroamaro|Carignan|St. Laurent|Spätburgunder|Agiorgitiko|Austrian Red Blend|Provence red blend
Alicante Bouschet|Graciano|Cinsault|Frappato|Lemberger|Claret|Prugnolo Gentile|Cabernet|Xinomavro|Baga|Norton
Teroldego|Refosco|Saperavi|Kekfrankos|Tinta Roriz|Tinta del Pais|Tinta del Toro|Tinta Fina|Tinto del Pais|Aragonês
Castelão|Alfrocheiro|Trincadeira|Touriga Franca|Garnacha Tintorera|Gamay Noir|Grenache Noir|Grenache Blend|Duras
Nero di Troia|Uva di Troia|Cannonau|Carignano|Cesanese|Cesanese d'Affile|Ruché|Grignolino|Freisa|Schiava|Corvina
Molinara|Perricone|Piedirosso|Susumaniello|Gaglioppo|Magliocco|Pallagrello Nero|Casavecchia|Nerello Cappuccio
Mavrud|Plavac Mali|Feteasca Neagra|Fer Servadou|Mondeuse|Counoise|Poulsard|Trousseau|Tinta Francisca
Tinta Barroca|Tinta Cao|Tinta Amarela|Tinta Miúda|Sousão|Vinhão|Jaen|Prieto Picudo|Bobal
Mazuelo|Marselan|Chambourcin|Baco Noir|Kalecik Karasi|Boğazkere|Mavroudi
Mandilaria|Kotsifali|Carcajolu|Sciaccerellu|Nielluciu|Blauer Portugieser|Dornfelder|Blauburgunder|Blauburger
Malbec Blend|Petite Verdot|Charbono|Touriga|Pignolo|Bombino Nero
Vespolina|Rebo|Raboso|Marzemino|Cabernet Merlot|Cabernet Pfeffer|Carignane|Negrette|Okuzgozu
Touriga Nacional Blend|Mataro|Shiraz-Viognier|Syrah-Viognier
""".strip().replace("\n", "|").split("|"))

WHITE = frozenset("""
Chardonnay|Riesling|Sauvignon Blanc|White Blend|Pinot Gris|Grüner Veltliner|Pinot Grigio|Viognier|Portuguese White
Gewürztraminer|Bordeaux-style White Blend|Chenin Blanc|Albariño|Rhône-style White Blend|Pinot Blanc|Sauvignon|Verdejo
Torrontés|Melon|Garganega|Vermentino|Roussanne|Verdicchio|Pinot Bianco|Sémillon|Turbiana|Fiano|Grenache Blanc
Vernaccia|Alvarinho|Friulano|Viura|Greco|Grillo|Godello|Arneis|Ribolla Gialla|Falanghina|Fumé Blanc|Marsanne|Arinto
Cortese|Austrian white blend|Vidal Blanc|Verdelho|Alsace white blend|Petit Manseng|Furmint|Trebbiano|Müller-Thurgau
Sylvaner|Silvaner|Pecorino|Assyrtico|Assyrtiko|Gros and Petit Manseng|Weissburgunder|Carricante|Savagnin|Encruzado
Loureiro|Kerner|Garnacha Blanca|Moschofilero|Gros Manseng|Traminer|Roter Veltliner|Rotgipfler|Zierfandler|Scheurebe
Grauburgunder|Welschriesling|Altesse|Jacquère|Aligoté|Picpoul|Piquepoul Blanc|Vidal|Seyval Blanc|Symphony
Inzolia|Insolia|Catarratto|Cococciola|Passerina|Nosiola|Timorasso|Erbaluce|Favorita|Nascetta|Pigato
Biancolella|Coda di Volpe|Pallagrello Bianco|Asprinio|Tocai Friulano|Malagouzia|Malagousia|Roditis|Robola|Savatiano
Treixadura|Viosinho|Rabigato|Gouveio|Antão Vaz|Fernão Pires|Maria Gomes|Bical|Códega do Larinho|Xarel-lo|Pansa Blanca
Macabeo|Airen|Hondarrabi Zuri|Tempranillo Blanco|Doña Blanca|Colombard|Ugni Blanc|Folle Blanche|Clairette|Rolle
Auxerrois|Chasselas|Edelzwicker|Trebbiano di Lugana|Trebbiano Spoletino|Grechetto
Grecanico|Ansonica|Bombino Bianco|Albana|Rkatsiteli|Rieslaner|Hárslevelü|Irsai Oliver
Feteascǎ Regalǎ|Madeleine Angevine|Siegerrebe|Traminette|Blanc du Bois|Chardonel|Cayuga|Johannisberg Riesling
White Riesling|Prié Blanc|Verduzzo|Vitovska|Malvasia Istriana|Chardonnay Weissburgunder|Muscadelle|Semillon|Sauvignon Gris
Pinot Auxerrois|Siria|Tocai|Vignoles|Picolit|Malvasia Bianca
""".strip().replace("\n", "|").split("|"))

# Varieties whose own name is a color, in any blend ("Provence red blend", "Portuguese White").
_RED_NAME = re.compile(r"\bred\b", re.IGNORECASE)
_WHITE_NAME = re.compile(r"\bwhite\b", re.IGNORECASE)
# Rosé in any of its names, as a whole word (so "Carneros", "Barossa", "Rosso" and "Prosecco" stay).
ROSE = re.compile(r"\bros(?:é|e|ato|ado)\b", re.IGNORECASE)
# Titles that say the wine is sparkling, or not the color of its variety ("Blanc de Noirs").
_SPARKLING = re.compile(r"\b(?:sparkling|brut|spumante)\b", re.IGNORECASE)
_NOT_RED = re.compile(r"\b(?:vin gris|blush|blanc[os]? de (?:noirs?|pinot noir))\b", re.IGNORECASE)
# "White Barbera", "Blanc Pinot Noir": a color word right before the variety. Not any "White" or
# "Blanc" in a title: "White Hawk Vineyard" and "Château Cheval Blanc" are reds.
_WHITE_WORD = r"(?:white|blanc|blanco|bianco)"
_HAS_WHITE_WORD = re.compile(rf"\b{_WHITE_WORD}\b", re.IGNORECASE)
_NO_COLOR_NAME = re.compile(r"\bport\b|sparkling|champagne|sherry|madeira", re.IGNORECASE)


def variety_color(variety) -> str | None:
    """"red", "white", "rose", or None when the variety does not say."""
    name = str(variety or "")
    if ROSE.search(name):
        return "rose"
    if _NO_COLOR_NAME.search(name):
        return None
    if name in RED:
        return "red"
    if name in WHITE:
        return "white"
    if _RED_NAME.search(name):
        return "red"
    if _WHITE_NAME.search(name):
        return "white"
    parts = [p.strip() for p in name.split("-")]
    colors = {variety_color(p) for p in parts} if len(parts) > 1 else set()
    return colors.pop() if len(colors) == 1 else None


def rose_mask(ranking: pd.DataFrame) -> pd.Series:
    """Wines whose title or variety names a rosé (Rosé, Rose, Rosato, Rosado)."""
    return ranking["title"].astype(str).str.contains(ROSE) | ranking["variety"].astype(str).str.contains(ROSE)


def color_mask(ranking: pd.DataFrame, color: str) -> pd.Series:
    """Wines of a color: the variety's color, without rosés and without titles that say otherwise."""
    if color not in COLORS:
        raise ValueError(f"color must be one of {', '.join(COLORS)}, not {color!r}")
    rose = rose_mask(ranking)
    if color == "rose":
        return rose
    titles = ranking["title"].astype(str)
    by_variety = ranking["variety"].map({v: variety_color(v) for v in ranking["variety"].unique()}).eq(color)
    other = titles.str.contains(_SPARKLING)
    if color == "red":
        other |= titles.str.contains(_NOT_RED)
        for i in ranking.index[by_variety & titles.str.contains(_HAS_WHITE_WORD)]:
            before_variety = rf"\b{_WHITE_WORD}\s+{re.escape(str(ranking.at[i, 'variety']))}\b"
            if re.search(before_variety, titles.at[i], re.IGNORECASE):
                other.at[i] = True
    return by_variety & ~rose & ~other


def color_varieties(varieties, color: str) -> list[str]:
    """The varieties of a color, in the given order."""
    return [v for v in varieties if variety_color(v) == color]
