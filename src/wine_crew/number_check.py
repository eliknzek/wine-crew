"""The number check shared by the crews' guardrails (eda_tools) and by Karmi (sommelier).

A text may only quote numbers that are a rounding of a number it was given. This module imports
only the standard library, so the app can use it without matplotlib.
"""

from __future__ import annotations

import math
import re
from typing import Any, Iterable

# A comma counts only as a thousands separator (89,229): the comma in "$35, ..." or "35,40" is
# not part of the number. (?!\d) keeps "12,3456" from being read as 12,345 with the 6 dropped.
_NUMBER = re.compile(r"(?<![\d.])(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?")
_LIST_MARKER = re.compile(r"^\s*(?:#{1,6}\s*)?\d+[.)]\s", re.MULTILINE)


def number_tokens(text: str) -> list[str]:
    """Every number in text as it is written ("89,229", "88.6")."""
    return _NUMBER.findall(text)


def to_number(token: str) -> float:
    return float(token.replace(",", ""))


def numbers_in(obj: Any, count_lists: bool = False) -> list[float]:
    """Every number in obj, including numbers inside strings ("$4-$10", "2010 Syrah").

    With count_lists, the length of each list is a number too ("I found 5 wines").
    """
    out: list[float] = []
    if isinstance(obj, bool) or obj is None:
        return out
    if isinstance(obj, (int, float)):
        if not (isinstance(obj, float) and math.isnan(obj)):
            out.append(float(obj))
    elif isinstance(obj, str):
        out.extend(to_number(token) for token in number_tokens(obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.extend(numbers_in(k, count_lists))
            out.extend(numbers_in(v, count_lists))
    elif isinstance(obj, (list, tuple)):
        if count_lists:
            out.append(float(len(obj)))
        for v in obj:
            out.extend(numbers_in(v, count_lists))
    return out


def number_violations(text: str, allowed: Iterable[float]) -> list[str]:
    """Numbers in text that are not a rounding of an allowed value.

    A number written with d decimals matches a value v when it is within half a unit of the
    d-th decimal (so 45% matches 45.04 and 88.6 matches 88.56). Numbered-list markers ("1. ")
    are not counted as numbers.
    """
    values = set(allowed)
    violations: list[str] = []
    for token in number_tokens(_LIST_MARKER.sub("", text)):
        number = to_number(token)
        decimals = len(token.split(".")[1]) if "." in token else 0
        tolerance = 0.5 * 10 ** (-decimals) + 1e-9
        if not any(abs(v - number) <= tolerance for v in values):
            violations.append(token)
    return list(dict.fromkeys(violations))
