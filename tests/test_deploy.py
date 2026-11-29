"""What Streamlit Community Cloud needs: a slim app/requirements.txt pinned like the main lock,
and an app that imports no crewai and reads no .env or clean_data.csv. openai is in the app's
requirements for Karmi, but it is imported (and .env read) only when Karmi's panel is opened,
so the start-up probe below still finds neither."""

import os
import re
import subprocess
import sys

import pytest

from wine_crew.config import REPO_ROOT, load_config, resolve_path

APP_REQUIREMENTS = REPO_ROOT / "app" / "requirements.txt"


def _pins(path):
    pins = {}
    for line in path.read_text().splitlines():
        match = re.match(r"^([A-Za-z0-9_.-]+)==([^\s#]+)", line.strip())
        if match:
            pins[match.group(1).lower()] = match.group(2)
    return pins


def test_app_requirements_match_the_main_lock_and_skip_crewai():
    app, main = _pins(APP_REQUIREMENTS), _pins(REPO_ROOT / "requirements.txt")
    assert {"streamlit", "pandas", "numpy", "scikit-learn", "joblib", "pyyaml"} <= set(app)
    assert {name: app[name] for name in app} == {name: main[name] for name in app}
    assert "openai" in app                    # Karmi; same version as the main lock (checked above)
    assert not any(name.startswith("crewai") or name == "python-dotenv" for name in app)
    assert all("==" in line or not line.strip() or line.lstrip().startswith("#")
               for line in APP_REQUIREMENTS.read_text().splitlines())   # no "-e ." or unpinned lines


PROBE = r"""
import os, sys
opened = []
sys.addaudithook(lambda e, a: opened.append(str(a[0])) if e == "open" and a else None)
from streamlit.testing.v1 import AppTest
at = AppTest.from_file(sys.argv[1], default_timeout=60)
at.run()
at.button(key="predict").click().run()
assert not at.exception, at.exception
assert any(m.label == "ציון צפוי" for m in at.metric)
bad = [m for m in sys.modules if m.split(".")[0] in ("crewai", "dotenv", "matplotlib", "openai")]
assert not bad, bad
assert not any(p.endswith("clean_data.csv") for p in opened)
assert not any(os.path.basename(p) == ".env" for p in opened)
print("probe ok")
"""


@pytest.mark.skipif(not resolve_path(load_config(), "value_ranking").exists(), reason="artifacts not present")
def test_app_runs_without_crewai_env_or_clean_data():
    env = {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}
    env.pop("PYTHONPATH", None)          # the app must find wine_crew through its own sys.path line
    result = subprocess.run([sys.executable, "-c", PROBE, str(REPO_ROOT / "app" / "streamlit_app.py")],
                            capture_output=True, text=True, env=env, cwd=REPO_ROOT, timeout=180)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "probe ok" in result.stdout


def test_static_images_are_small_webp_files_all_used_by_the_css():
    """Every file in app/static/ is a real WebP (or one of Karmi's videos), small for its place, and
    referenced by a relative url (works under Cloud's path prefix) in style.css or Karmi's <video>;
    every such url points at a file."""
    import re
    import tomllib

    static = REPO_ROOT / "app" / "static"
    files = {p.name: p for p in static.iterdir() if not p.name.startswith(".")}
    assert {"hero-cellar-wide.webp", "hero-cellar-tall.webp"} <= set(files)
    assert "hero-cellar-barrels.webp" not in files
    for name, path in files.items():
        head = path.read_bytes()[:12]
        if name.endswith(".webm"):              # Karmi's videos: checked in tests/test_sommelier.py
            assert head[:4] == b"\x1a\x45\xdf\xa3", name
            continue
        if name == "karmi-intro.mov":           # the opening's film for Safari: tests/test_landing.py
            assert head[4:8] == b"ftyp", name
            continue
        assert head[:4] == b"RIFF" and head[8:12] == b"WEBP", name
        assert path.stat().st_size <= (250 if name.startswith("hero-") else 150) * 1024, name
    config = tomllib.loads((REPO_ROOT / ".streamlit" / "config.toml").read_text())
    assert config["server"]["enableStaticServing"] is True
    css = (REPO_ROOT / "app" / "style.css").read_text()
    used = set(re.findall(r'url\("app/static/([^"]+)"\)', css))
    # Karmi's videos and their posters are named in the <video> tags, his picture in an <img>.
    for module in ("karmi.py", "thinking.py", "landing.py", "streamlit_app.py"):
        source = (REPO_ROOT / "app" / module).read_text(encoding="utf-8")
        used |= set(re.findall(r'(?:src|srcset|poster)="app/static/([^"]+)"', source))
    assert used == set(files)                  # no orphan files, no broken links
    assert "base64" not in css


def test_every_asset_is_used():
    """Every file in app/assets/ is used: an SVG through its {{SVG:name}} placeholder in style.css,
    other files by name in streamlit_app.py (e.g. the favicon); and every placeholder has its file."""
    import re

    assets = REPO_ROOT / "app" / "assets"
    css = (REPO_ROOT / "app" / "style.css").read_text(encoding="utf-8")
    app_source = (REPO_ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    placeholders = set(re.findall(r"\{\{SVG:([a-z0-9-]+)\}\}", css))
    for path in assets.iterdir():
        if path.name.startswith("."):
            continue
        if path.suffix == ".svg":
            assert path.stem in placeholders, f"{path.name} is not used in style.css"
        else:
            assert path.name in app_source, f"{path.name} is not used in streamlit_app.py"
    assert {p for p in placeholders if not (assets / f"{p}.svg").exists()} == set()
