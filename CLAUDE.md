# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A CrewAI Flow (`WineFlow`) runs two crews in sequence, Data Analyst and then Data Scientist. It predicts the WineEnthusiast score `points` (80–100) from price, origin, variety and vintage, and ranks "value" wines that scored above what their price predicts. `docs/spec.md` (Hebrew) is the full spec and the source of truth for architecture, agents, gates and the work order ("סדר עבודה"). `docs/dataset_contract.json` is the interface between the two crews.

Current state: steps 1–5 and 7 are done (tools, both crews, `WineFlow` with its gates, logs and `run_summary.json`, and the Streamlit app in `app/streamlit_app.py` with its helpers in `src/wine_crew/app_data.py`). Do only the step you are asked for.

## Commands

```bash
uv venv --python 3.13 .venv && source .venv/bin/activate   # Python 3.13 (not 3.14)
uv pip install -r requirements.txt && uv pip install -e .
python scripts/download_data.py [--force]   # raw CSV -> data/raw/, prints sha256
pytest                                      # all tests
pytest tests/test_file.py::test_name        # single test
python -m wine_crew.main                    # run the whole Flow; exit 1 if a gate stops it
python -m wine_crew.main --demo-fail contract   # demo a controlled stop (contract|features|model); --raw PATH for another raw file
streamlit run app/streamlit_app.py          # the app (reads artifacts/ only; only Karmi's chat needs a key)
```

To change dependencies, edit `requirements.in` and re-lock with `uv pip compile requirements.in --python-version 3.13 -o requirements.txt`. Never hand-edit the lock.

## Working principles

1. **All computation happens in deterministic Python tools** (`src/wine_crew/tools/`, pandas and scikit-learn) that use `seed` from `config.yaml` (42) for every split, CV and model. Agents decide, call tools and document. The LLM never computes numbers or invents ranges or thresholds, and writes text only from what the tools returned. LLM temperature is 0 (`config.yaml` → `llm`). Two runs on the same raw file must give identical rows, metrics and rankings.
2. **Every change goes on its own branch** (names from the spec: `crew1/cleaning`, `crew2/models`, `flow/checks`, …) and reaches `main` only through a PR opened with `gh`. The PR description follows `.github/pull_request_template.md`. Never commit or push directly to `main`. Artifacts in `artifacts/` (and that run's `logs/run_<timestamp>.log`, added with `git add -f`) are committed only from deliberate full runs, not after every run.
3. **Commit authorship:** commits are made as `eliknzek` (the configured git user), and every commit message ends with:
   `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`
   No other co-author lines.

## Architecture notes

- Thresholds, paths and hyperparameters live in `config.yaml`. Read them from there rather than hard-coding them.
- Gates in `checks.py` are pure Python and independent of the LLM. A failure raises `FlowCheckError`, and the Flow stops cleanly: it logs the check, writes the failed summary to `logs/run_<ts>_summary.json`, leaves `artifacts/` exactly as it was, and exits with code 1. Crews write into `build/runs/<run_id>/` (`paths.staging_root`); only when every gate passed does `promote` move `analyst/` and `scientist/` into `artifacts/` (rolling back both on any failure) and write `artifacts/run_summary.json`.
- The Streamlit app only reads `artifacts/` and `model.pkl`. It never runs the Flow and needs no API key, except for Karmi (below). It must not import crewai or matplotlib (keep `app_data.py` light), and it adds `src/` to `sys.path` itself so it runs without installing the package. Form options come from the model's learned categories (`group_rare.keep_`), and the value screen reads `artifacts/scientist/value_ranking.csv`. Streamlit reloads only modules under `app/`, so `app/code_reload.py` evicts `wine_crew.*` when `src/wine_crew` changes; cached loaders take a file fingerprint (mtime, size) as their key, never an argument starting with `_` (Streamlit does not hash those). New modules in `app/` go into `APP_MODULES` there.
- Page order (`app/landing.py`, called from `streamlit_app.py`): opening (`.st-key-hero`, full screen), `#how`, `#picks`, `#numbers`, `#karmi`, `#tools` (the four tabs). Every section opens with `section_head`, whose id is the anchor; spacing is `--section-gap`. The opening's button and arrow go to `#how`; only the button under the picks goes to `#tools`, where `page_script` (the one script in the app) also opens the first tab. Numbers come from `app_data.landing_numbers` (`eda_summary.json`, `metrics.json`), and a missing number is not shown, never replaced.
- The server does not know the screen width, so both views of the value list are built and `style.css` shows one: the six-column table from 1181px, cards (`<details>`) below. Tab panels have a `min-height`, so changing tabs does not move the page. Photos below the opening are `<img loading="lazy">` (max 150 KB; opening photos 250 KB), each used once; give a replaced photo a new file name (browsers cache the old one). White text over a photo needs a shade (tested for 4.5:1 over the brightest pixel): `--hero-shade` (black) in the opening and the loading screen, `--numbers-shade` (wine red) in the numbers strip. The photos in two tabs are `<picture>`s beside the content, with no `src` below their width, so a phone fetches nothing.
- Karmi's film in the opening (`landing.hero_karmi`): only on the first run of a session, then its last frame. HEVC-alpha `.mov` first (Safari plays WebM without transparency), then VP9-alpha `.webm` (Chrome skips `video/quicktime`); the poster and last frame are decoded from the WebM, so the swap does not change the color. The `.mov` (up to 1.7 MB, the WebM up to 400 KB) needs alpha quality 0.9, alpha cleaned after the resize (below 12 to 0, above 245 to 255) and a plain dark color under the transparent part; with less, Safari shows flickering blocks. The film has no `autoplay` and `preload="none"`: `page_script` plays it only once the opening is shown, and never on iPhone/iPad (the `karmi-still` class on `<html>` shows the last frame; HEVC transparency is wrong there). The opening stays on its dark base (`--hero-base`) until `page_script` adds `hero-ready` (its photo loaded, at most 2 s), then the photo layer (`.st-key-hero::before`) and the content fade in together; without the script, CSS fades it in after 2 s; with reduced motion, at once. The stylesheet stays in `st.html`: `st.markdown` with HTML waits for its own lazily loaded code and arrived later (measured on Slow 4G); the dark title on cream for about 1.5 s before the CSS on a slow network is Streamlit's lazy loading and is not fixed. Never write "<" in `style.css`, not even in a comment: the whole stylesheet is dropped.
- Words: the site says "ציון המבקרים" and "ציון צפוי" ("ציון" before an adjective), never "ניקוד" (`tests/test_landing.py` scans every visible text). Text from the artifacts goes through `app_data.display_terms`, display only; `INSIGHT_HEADINGS` keeps the files' wording because it finds the sections. Cards use `critics_score`. No technical terms in the three user tabs. Data column names do not change.
- Wine color is not in the data: `src/wine_crew/wine_colors.py` maps varieties to red / white / rose (general knowledge, approved by the owner; change it only with their approval). Rosé is by name, sparkling and fortified wines and unknown varieties have no color. Used by the "צבע" menu and by Karmi.
- `app/thinking.py` is the waiting indicator (chat, cold first load, predictions over half a second by a CSS delay). Nothing delays on purpose, except `WINE_CREW_SOMMELIER_DEMO_DELAY` in demo mode.
- Karmi, the chat assistant (`app/karmi.py`, a `st.popover` floating bottom-left; agent in `src/wine_crew/sommelier.py`), uses openai function calling only, never crewai. Its tools only call `app_data` functions, and `answer_number_violations` blocks any answer with a number that is not in a tool result, a tool argument or the user's message (one retry, then a fixed message). openai is imported and the key read (`st.secrets`, env, `.env`) only when the panel is open. Limits: 20 questions per session, `max_tokens`, session-only history; first-question answers are cached in memory (`st.cache_data`, keyed by the normalized question and the artifacts' fingerprint). `WINE_CREW_SOMMELIER_DEMO=1` (env only) swaps in a scripted client for screenshots. Wines and predictions are shown as cards built from the tool result, not from the model's text; `predict_score` returns the rounded score of the card. Color: `find_value_wines(color=...)`; `guard_color` enforces it in code (adds the color of the question, drops varieties the user did not name, refuses a variety question), and `COLOR_NOTE` appears only after a search by color really ran. The prompt must never ask for something the code overrides. "ניקוד" stays a synonym in `TERM_ALIASES`, and answers are shown through `display_terms` (the number check runs on the original text). A button can open the panel (`karmi.open_chat`) without a model call or using a question. `pytest -m llm` costs money: run it only when asked. The panel header plays `app/static/karmi-loop.webm` (poster `karmi-toast.webp`), only while open and not under reduced motion.

## Dataset contract (docs/dataset_contract.json)

- **Feature roles:** columns tagged `leakage` (`description`, `taster_name`, which exist only after tasting), `identifier` (`winery`, `title`), `excluded` (`designation`) and `target` (`points`) must never be model features. Crew 2 fails deliberately if one slips in.
- **Derived columns:** `log_price` = ln(`price`). `vintage` is the first year between 1980 and 2017 found in `title` (nullable `Int64`, ≤5% null).
- **Dropped columns:** `region_2` and `taster_twitter_handle`. The cleaned data has exactly the listed columns and dtypes.
- **Constraints:** no full duplicates; no nulls in `points`, `price`, `country` or `variety`; 100k–130k rows; per-column min/max, `max_unique` and `max_null_pct` as listed.
- `source.sha256` is filled at run time by `load_raw`.

## Raw data quirks

- The first CSV column is an unnamed row index, so read with `index_col=0`.
- The raw file has 129,971 rows × 13 columns, with 9,983 full duplicates and ~9k missing `price`. After basic cleaning about 111.5k rows remain.
- `data/raw/` is git-ignored. Get the file with `scripts/download_data.py`.
