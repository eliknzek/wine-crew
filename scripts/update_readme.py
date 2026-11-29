"""Fill the generated blocks of README.md from artifacts/ (no LLM, no training).

A block is everything between `<!-- auto:NAME -->` and `<!-- /auto:NAME -->`. Every number in a
block comes from a file written by a Flow run, so run this after each deliberate full run and
commit README.md together with the artifacts.

Usage:
    python scripts/update_readme.py           # rewrite the blocks
    python scripts/update_readme.py --check   # exit 1 if README.md is not up to date
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from wine_crew import app_data as ad  # noqa: E402
from wine_crew.config import load_config, resolve_path  # noqa: E402
from wine_crew.tools.eda_tools import _section  # noqa: E402
from wine_crew.tools.model_report import metrics_table_md  # noqa: E402

README = REPO_ROOT / "README.md"
TOP_WINES = 5
RLM = "\u200f"   # GitHub sets each list's direction by its first letter; this keeps "- **Austria**" right-to-left
# The last committed run whose log still has CrewAI's 4x count (see the cost section).
INFLATED_LOG = REPO_ROOT / "logs" / "run_20261119-103451.log"
AGENTS_PER_CREW = 4
BLOCK = re.compile(r"(<!-- auto:(\w+) -->\n).*?(<!-- /auto:\2 -->)", re.DOTALL)
_OLD_USAGE = re.compile(r"crew\d tokens: total=\d+ prompt=(\d+) cached=(\d+) completion=(\d+)")


def _required(value: Any, what: str) -> Any:
    if not value:
        raise SystemExit(f"{what} is missing or empty; run the Flow first")
    return value


def _rtl(table: str) -> str:
    """A right-to-left table: GitHub detects the direction of paragraphs and lists, but not of tables."""
    return f'<div dir="rtl">\n\n{table}\n\n</div>'


def data_block(a: dict[str, Any]) -> str:
    rows = a["summary"]["rows"]
    return (f"בקובץ הגולמי {rows['raw']:,} ביקורות. אחרי הניקוי נשארו {rows['clean']:,} יינות: "
            f"{rows['train']:,} לאימון ו-{rows['test']:,} לבדיקה.")


def metrics_block(a: dict[str, Any]) -> str:
    m = a["metrics"]
    return (f"{_rtl(metrics_table_md(m))}\n\n"
            f"המודל שנבחר הוא **{m['selected']}**, לפי ה-MAE הממוצע ב-CV. ה-MAE שלו על קבוצת הבדיקה נמוך "
            f"ב-{m['selected_test_mae_reduction_vs_baseline_pct']:.0f}% מזה של ה-baseline.")


def insights_block(a: dict[str, Any]) -> str:
    """The sections of insights.md except the recommendations, with bold text as headings."""
    body = a["insights"].split("\n## המלצות לקנייה")[0].strip()
    body = re.sub(r"^## (.+)$", r"**\1**", body, flags=re.MULTILINE)
    body = re.sub(r"^### (.+)$", r"*\1:*", body, flags=re.MULTILINE)
    body = re.sub(r"^(\*.+\*)$", r"\n\1\n", body, flags=re.MULTILINE)    # blank lines around each heading
    body = re.sub(r"^- (?=\*\*[A-Za-z])", f"- {RLM}", body, flags=re.MULTILINE)
    return re.sub(r"\n{3,}", "\n\n", body).strip()


def ranking_block(a: dict[str, Any]) -> str:
    lines = ["| דירוג | יין | מדינה | מחיר | ניקוד | ניקוד צפוי | ציון שווי |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in a["ranking"].head(TOP_WINES).itertuples(index=False):
        title = str(r.title).replace("|", "\\|")
        lines.append(f"| {r.rank} | {title} | {r.country} | ${r.price:g} | {r.points} | "
                     f"{r.predicted:.2f} | {r.value_score:.2f} |")
    return _rtl("\n".join(lines))


def cost_block(a: dict[str, Any]) -> str:
    s = a["summary"]
    intro = f"בריצה האחרונה (`{s['run_id']}`, {s['seconds']:.0f} שניות), עם `{a['config']['llm']['model']}`:"
    lines = ["| שלב | בקשות | טוקני קלט | מהם מהמטמון | טוקני פלט | עלות |", "| --- | --- | --- | --- | --- | --- |"]
    rows = [(name.replace("crew", "Crew "), c, c["cost_usd"]) for name, c in s["crews"].items()]
    rows.append(('**סה"כ**', s["tokens"], s["total_cost_usd"]))
    for name, c, cost in rows:
        lines.append(f"| {name} | {c['requests']} | {c['input_tokens']:,} | {c['cached_input_tokens']:,} | "
                     f"{c['output_tokens']:,} | ${cost:.4f} |")
    return intro + "\n\n" + _rtl("\n".join(lines))


def cost_bug_block(a: dict[str, Any]) -> str:
    """What the old log reported, and the same numbers divided by the number of agents."""
    log = INFLATED_LOG.read_text(encoding="utf-8")
    usage = [tuple(map(int, u)) for u in _OLD_USAGE.findall(log)]
    reported = re.search(r"total cost \$([\d.]+)", log)
    if len(usage) != 2 or reported is None:
        raise SystemExit(f"{INFLATED_LOG.name}: token counts not found")
    prompt, cached, completion = (sum(column) for column in zip(*usage))
    real = [n // AGENTS_PER_CREW for n in (prompt, cached, completion)]
    price = a["config"]["llm"]["price_per_million"]
    cost = ((real[0] - real[1]) * price["input"] + real[1] * price["cached_input"]
            + real[2] * price["output"]) / 1e6
    rel = INFLATED_LOG.relative_to(REPO_ROOT)
    return _rtl("\n".join([
        f"| לוג [`{INFLATED_LOG.name}`]({rel}) | טוקני קלט | מהם מהמטמון | טוקני פלט | עלות |",
        "| --- | --- | --- | --- | --- |",
        f"| כפי שדווח בלוג | {prompt:,} | {cached:,} | {completion:,} | ${reported[1]} |",
        f"| חלקי {AGENTS_PER_CREW} | {real[0]:,} | {real[1]:,} | {real[2]:,} | ${cost:.4f} |"]))


def limitations_block(a: dict[str, Any]) -> str:
    return _section(a["model_card"], "## מגבלות").strip()


BLOCKS: dict[str, Callable[[dict[str, Any]], str]] = {
    "data": data_block, "metrics": metrics_block, "insights": insights_block, "ranking": ranking_block,
    "cost": cost_block, "cost_bug": cost_bug_block, "limitations": limitations_block,
}


def load_artifacts() -> dict[str, Any]:
    config = load_config()
    paths = {key: resolve_path(config, key) for key in
             ("run_summary", "metrics_json", "insights", "model_card", "value_ranking")}
    for path in paths.values():
        if not path.exists():
            raise SystemExit(f"{path} not found; run the Flow first")
    return {"config": config,
            "summary": _required(ad.read_json(paths["run_summary"]), "run_summary.json"),
            "metrics": _required(ad.read_json(paths["metrics_json"]), "metrics.json"),
            "insights": _required(ad.read_text(paths["insights"]), "insights.md"),
            "model_card": _required(ad.read_text(paths["model_card"]), "model_card.md"),
            "ranking": ad.load_ranking(config)}


def render(text: str, artifacts: dict[str, Any]) -> str:
    """README text with every block filled. Raises if a block is missing, repeated or unknown."""
    names = [m.group(2) for m in BLOCK.finditer(text)]
    if sorted(names) != sorted(BLOCKS):
        raise SystemExit(f"README.md blocks {sorted(names)} do not match {sorted(BLOCKS)}")
    return BLOCK.sub(lambda m: f"{m.group(1)}\n{BLOCKS[m.group(2)](artifacts)}\n\n{m.group(3)}", text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fill README.md from artifacts/.")
    parser.add_argument("--check", action="store_true", help="only check; exit 1 if README.md is not up to date")
    args = parser.parse_args(argv)
    text = README.read_text(encoding="utf-8")
    new = render(text, load_artifacts())
    if args.check:
        print("README.md is up to date" if new == text else "README.md is not up to date: run scripts/update_readme.py")
        return 0 if new == text else 1
    README.write_text(new, encoding="utf-8")
    print("README.md updated" if new != text else "README.md unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
