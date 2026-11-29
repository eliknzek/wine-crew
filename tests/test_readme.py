"""README.md matches the artifacts and the code it describes."""

import importlib.util
import re
import tomllib
from urllib.parse import unquote

import pytest

from wine_crew.config import REPO_ROOT, load_config, resolve_path
from wine_crew.flow import DEMO_FAILURES
from wine_crew.sommelier import MAX_USER_MESSAGES, Tools

spec = importlib.util.spec_from_file_location("update_readme", REPO_ROOT / "scripts" / "update_readme.py")
ur = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ur)

TEXT = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
has_artifacts = pytest.mark.skipif(not resolve_path(load_config(), "value_ranking").exists(),
                                   reason="artifacts not present")


@has_artifacts
def test_generated_blocks_match_the_artifacts():
    assert ur.render(TEXT, ur.load_artifacts()) == TEXT, "run python scripts/update_readme.py"


@has_artifacts
def test_render_replaces_a_changed_number_and_is_stable():
    artifacts = ur.load_artifacts()
    broken = TEXT.replace(f"{artifacts['summary']['rows']['clean']:,} יינות:", "1 יינות:", 1)
    assert broken != TEXT and ur.render(broken, artifacts) == TEXT


@has_artifacts
def test_a_missing_block_is_an_error():
    with pytest.raises(SystemExit):
        ur.render(TEXT.replace("<!-- auto:cost -->", ""), ur.load_artifacts())


@has_artifacts
def test_the_counting_bug_table_is_the_old_log_divided_by_four():
    """The second row equals what OpenAI's Usage showed for that run (PR #12)."""
    block = ur.cost_bug_block(ur.load_artifacts())
    assert "| 77,884 | 17,408 | 10,344 | $0.0166 |" in block
    assert "| 19,471 | 4,352 | 2,586 | $0.0041 |" in block


def test_relative_links_exist():
    targets = re.findall(r"\]\(([^)\s]+)\)", TEXT)
    files = [t for t in targets if not t.startswith(("http", "#"))]
    assert len(files) > 20
    missing = [t for t in files if not (REPO_ROOT / unquote(t)).exists()]
    assert not missing


def test_table_of_contents_links_to_real_headings():
    def slug(heading):
        return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")

    headings = {slug(h) for h in re.findall(r"^#+ (.+)$", re.sub(r"```.*?```", "", TEXT, flags=re.S), re.M)}
    anchors = re.findall(r"\]\(#([^)]+)\)", TEXT)
    assert anchors and set(anchors) <= headings


def test_commands_and_markers_exist_in_the_code():
    assert set(re.findall(r"--demo-fail (\w+)", TEXT)) == set(DEMO_FAILURES)
    pytest_config = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    markers = {m.split(":")[0] for m in pytest_config["tool"]["pytest"]["ini_options"]["markers"]}
    assert set(re.findall(r"pytest -m (\w+)", TEXT)) == markers


def test_values_from_the_code():
    assert f"עד {MAX_USER_MESSAGES} שאלות" in TEXT and f"({load_config()['seed']})" in TEXT
    assert all(f"`{s['function']['name']}`" in TEXT for s in Tools.SPECS) and len(Tools.SPECS) == 6
    app = (REPO_ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    tabs = re.findall(r'"([^"]+)"', re.search(r"^TABS = \[(.+)\]$", app, re.M)[1])
    assert len(tabs) == 4 and all(f"| {tab} |" in TEXT for tab in tabs)


def test_every_agent_tool_is_documented():
    source = (REPO_ROOT / "src" / "wine_crew" / "tools" / "crewai_tools.py").read_text(encoding="utf-8")
    names = re.findall(r'^    name: str = "(\w+)"', source, re.M)
    assert len(names) == 11 and all(f"`{n}`" in TEXT for n in names)
