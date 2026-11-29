"""README.md is the only document, and what it shows matches the repository."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
RUN = ROOT / "evaluation" / "runs" / "2026-11-26-market-baseline"
RULES = ".claude/rules/agent-rules.md"
NOT_OURS = {
    ".git",
    ".venv",
    ".pytest_cache",
    ".ruff_cache",
    ".hypothesis",
    "data",
    "runs",
    "dist",
    "build",
}


def _commands() -> set[str]:
    import typer

    from pmfa.cli.app import app

    names: set[str] = set()

    def walk(command, path: list[str]) -> None:
        for name, sub in (getattr(command, "commands", None) or {}).items():
            names.add(" ".join([*path, name]))
            walk(sub, [*path, name])

    walk(typer.main.get_command(app), [])
    return names


def test_every_pmfa_command_in_the_readme_exists() -> None:
    shown = re.findall(r"uv run pmfa ([a-z][a-z-]*)(?: ([a-z][a-z-]*))?", README)
    known = _commands()
    assert shown
    for first, second in shown:
        assert first in known, first
        if second and any(name.startswith(first + " ") for name in known):
            assert f"{first} {second}" in known, f"{first} {second}"


def test_the_sample_episode_the_readme_replays_is_committed() -> None:
    name = re.search(r"uv run pmfa replay ([a-z][a-z-]+)", README).group(1)
    assert (ROOT / "examples" / "episodes" / name / "world.json").is_file()
    assert len(list((ROOT / "examples" / "episodes").iterdir())) == 5


def test_local_links_and_named_files_exist() -> None:
    links = re.findall(r"\]\((?!https?://)([^)#]+)", README)
    assert "LICENSE" in links
    for target in [
        *links,
        ".env.example",
        RULES,
        "examples/episodes",
        "evaluation/runs",
        "scripts",
    ]:
        assert (ROOT / target).exists(), target


def test_the_market_score_is_the_published_one() -> None:
    metrics = json.loads((RUN / "metrics.json").read_text(encoding="utf-8"))
    block = metrics["systems"]["market"]["by_horizon"]["all"]["answered"]
    row = re.search(r"\| Market price \| ([0-9.]+) \|", README).group(1)
    assert row == f"{block['brier']['estimate']:.4f}"
    events, markets, forecasts = re.search(
        r"on (\w+) settled events \((\d+) markets, (\d+) forecasts\)", README
    ).groups()
    assert events == "seven" and block["sample"]["n_events"] == 7
    assert int(markets) == block["sample"]["n_markets"]
    assert int(forecasts) == block["sample"]["n_rows"]


def test_readme_is_the_only_document() -> None:
    found = set()
    for pattern in ("*.md", "*.rst", "*.ipynb"):
        for path in ROOT.rglob(pattern):
            rel = path.relative_to(ROOT)
            if not NOT_OURS.intersection(rel.parts):
                found.add(rel.as_posix())
    reports = {p for p in found if re.fullmatch(r"evaluation/runs/[^/]+/report\.md", p)}
    assert found - reports == {"README.md", RULES}
