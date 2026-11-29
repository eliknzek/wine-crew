import subprocess
import sys

import pytest

from wine_crew import sommelier as som
from wine_crew.config import REPO_ROOT
from wine_crew.number_check import number_tokens, numbers_in
from wine_crew.tools.eda_tools import insight_number_violations

VALUES = {"rows": 89229, "median_price": 35.0, "max_price": 40.0}


def crews_check(text):
    return insight_number_violations(text, VALUES)


def karmi_check(text):
    return som.answer_number_violations(text, som.numbers_in(VALUES))


CHECKS = pytest.mark.parametrize("check", [crews_check, karmi_check])


@CHECKS
@pytest.mark.parametrize("text", [
    "$35, ויותר", "עד $35,", "$35,\nשורה", "35,40", "35, 40",
    "89,229", "89,229,", "89,229, ויותר", "89,229,\n", "89229,", "89,229.0",
])
def test_a_comma_after_a_number_is_not_part_of_it(check, text):
    assert check(text) == []


@CHECKS
@pytest.mark.parametrize("text, expected", [
    ("$36, ויותר", ["36"]),
    ("89,230,", ["89,230"]),
    ("35,41", ["41"]),
    ("89,2291", ["89", "2291"]),     # not 89,229 with the last digit dropped
    ("35,36,40", ["36"]),
])
def test_invented_numbers_next_to_commas_are_still_caught(check, text, expected):
    assert check(text) == expected


def test_tokens():
    assert number_tokens("1,234,567.5, 12,3456 ו-$3,300,") == ["1,234,567.5", "12", "3456", "3,300"]


def test_list_lengths_count_only_for_karmi():
    data = {"wines": ["a", "b", "c"]}
    assert numbers_in(data) == [] and som.numbers_in(data) == [3.0]
    assert insight_number_violations("3", data) == ["3"]


def test_module_and_sommelier_import_without_matplotlib_or_crewai():
    code = ("import sys; import wine_crew.number_check, wine_crew.sommelier; "
            "bad = [m for m in sys.modules if m.split('.')[0] in ('crewai', 'matplotlib')]; assert not bad, bad")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=REPO_ROOT / "src")
