"""Run the test suite with line and branch coverage and write docs/TEST_RESULTS.md.

    .venv/bin/python scripts/test_report.py        # or: make report

The report is built from pytest's JUnit XML and coverage's JSON report. Both are written to a
temporary directory, so no junit, .coverage or coverage.json file is left in the repository. The
exit status is pytest's, so a failing suite still fails the command.
"""

from __future__ import annotations

import ast
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import tempfile
from collections import Counter
from importlib import metadata
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "docs" / "TEST_RESULTS.md"
OUTCOMES = ("passed", "failed", "error", "skipped")
NOT_PASSED = {"failure": "failed", "error": "error", "skipped": "skipped"}  # JUnit child tag -> outcome
TOOLS = ("pytest", "pytest-cov", "coverage", "hypothesis")

Case = tuple[str, str, str]  # (test file, test id within the file, outcome)


def run_suite(workdir: Path) -> int:
    """Run pytest with coverage, leaving junit.xml and coverage.json in `workdir`; return its exit status."""
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={workdir / 'junit.xml'}"]
    cmd += ["--cov", "--cov-branch", "--cov-report=", f"--cov-report=json:{workdir / 'coverage.json'}"]
    env = {**os.environ, "COVERAGE_FILE": str(workdir / ".coverage")}
    # This interpreter running this repository's own tests; no outside input reaches the command.
    return subprocess.run(cmd, cwd=ROOT, env=env, check=False).returncode  # noqa: S603


def read_cases(junit: Path) -> tuple[list[Case], float]:
    """Every test case in a JUnit file as (file, id, outcome), plus the suite's wall time in seconds."""
    suite = ET.parse(junit).getroot().find("testsuite")  # noqa: S314 - XML written by this script's own pytest run
    if suite is None:
        return [], 0.0
    cases = []
    for case in suite.iter("testcase"):
        outcome = next((NOT_PASSED[child.tag] for child in case if child.tag in NOT_PASSED), "passed")
        cases.append((case.get("classname", "").replace(".", "/") + ".py", case.get("name", ""), outcome))
    return cases, float(suite.get("time", 0.0))


def purpose(test_file: str) -> str:
    """The first sentence of a test module's docstring: what the file covers."""
    try:
        doc = ast.get_docstring(ast.parse((ROOT / test_file).read_text())) or ""
    except (OSError, SyntaxError):
        return ""
    first = " ".join(doc.split("\n\n")[0].split())
    return first.split(". ")[0].rstrip(".")


def verdict(counts: Counter[str]) -> str:
    """One word (or a short list) for a group of outcomes, e.g. "passed" or "2 failed, 1 skipped"."""
    others = [f"{counts[o]} {o}" for o in OUTCOMES[1:] if counts[o]]
    return ", ".join(others) if others else "passed"


def file_table(cases: list[Case]) -> list[str]:
    """Markdown table: one row per test file with its purpose, test count and result."""
    rows = ["| Test file | What it covers | Tests | Result |", "|---|---|---:|---|"]
    for name in sorted({c[0] for c in cases}):
        counts = Counter(c[2] for c in cases if c[0] == name)
        rows.append(f"| `{name}` | {purpose(name)} | {sum(counts.values())} | {verdict(counts)} |")
    return rows


def percent(covered: int, total: int) -> str:
    """Coverage as a percentage with one decimal; "-" when there is nothing to cover."""
    return f"{100 * covered / total:.1f}%" if total else "-"


def coverage_table(report: dict[str, Any]) -> list[str]:
    """Markdown table of line and branch coverage per module, with the totals in the last row."""
    rows = ["| Module | Statements | Missed | Line | Branches | Branch |", "|---|---:|---:|---:|---:|---:|"]
    entries = [(f"`{name}`", f["summary"]) for name, f in sorted(report["files"].items())]
    for label, s in [*entries, ("**Total**", report["totals"])]:
        if not s["num_statements"]:
            continue
        line = percent(s["covered_lines"], s["num_statements"])
        branch = percent(s["covered_branches"], s["num_branches"])
        rows.append(
            f"| {label} | {s['num_statements']} | {s['missing_lines']} | {line} | {s['num_branches']} | {branch} |"
        )
    return rows


def test_list(cases: list[Case]) -> list[str]:
    """Every test by file. Parametrised cases share a line; only results other than "passed" are spelled out."""
    lines = []
    for name in sorted({c[0] for c in cases}):
        lines.append(f"\n`{name}`\n")
        grouped: dict[str, Counter[str]] = {}
        for _, test_id, outcome in (c for c in cases if c[0] == name):
            grouped.setdefault(test_id.split("[")[0], Counter())[outcome] += 1
        for test, counts in grouped.items():
            n = sum(counts.values())
            result = "" if verdict(counts) == "passed" else f": {verdict(counts)}"
            lines.append(f"- {test}{f' ({n} cases)' if n > 1 else ''}{result}")
        lines += [f"  - {tid}: {outcome}" for _, tid, outcome in cases if _ == name and outcome in OUTCOMES[1:3]]
    return lines


def render(cases: list[Case], seconds: float, report: dict[str, Any]) -> str:
    """The whole Markdown report."""
    counts = Counter(c[2] for c in cases)
    totals = report["totals"]
    versions = ", ".join(f"{tool} {metadata.version(tool)}" for tool in TOOLS)
    summary = ", ".join(f"{counts[o]} {o}" for o in OUTCOMES if counts[o] or o == "passed")
    lines = [
        "# Test results",
        "",
        "Generated by `scripts/test_report.py` (`make report`); do not edit by hand.",
        "",
        f"- Date: {dt.datetime.now(dt.UTC).date().isoformat()}",
        f"- Python {platform.python_version()} on {platform.system()} {platform.machine()}; {versions}",
        f"- Tests: {len(cases)} collected: {summary}, in {seconds:.1f} s",
        f"- Line coverage: {percent(totals['covered_lines'], totals['num_statements'])} "
        f"({totals['covered_lines']} of {totals['num_statements']} statements)",
        f"- Branch coverage: {percent(totals['covered_branches'], totals['num_branches'])} "
        f"({totals['covered_branches']} of {totals['num_branches']} branches)",
        "",
        "## Test files",
        "",
        *file_table(cases),
        "",
        "## Coverage by module",
        "",
        "Measured over `agent/`, `sim/`, `live/` and `dashboard/`; the interactive phone-only tools listed",
        "under `[tool.coverage.run] omit` in `pyproject.toml` are excluded.",
        "",
        *coverage_table(report),
        "",
        "## Every test",
        "",
        "<details>",
        f"<summary>All {len(cases)} tests (each passed unless a result is written after it)</summary>",
        *test_list(cases),
        "",
        "</details>",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    """Run the suite, write docs/TEST_RESULTS.md and return pytest's exit status."""
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        status = run_suite(workdir)
        try:
            cases, seconds = read_cases(workdir / "junit.xml")
            report = json.loads((workdir / "coverage.json").read_text())
        except (OSError, ET.ParseError, json.JSONDecodeError) as e:
            sys.stderr.write(f"test run produced no usable report ({e}); {REPORT.name} was not rewritten\n")
            return status or 1
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(render(cases, seconds, report))
    sys.stdout.write(f"wrote {REPORT.relative_to(ROOT)} ({REPORT.stat().st_size:,} bytes)\n")
    return status


if __name__ == "__main__":
    sys.exit(main())
