"""Repository-level security checks: banned calls, pinned dependencies and actions, no committed secrets."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIRS = ("agent", "sim", "live", "dashboard", "scripts", "training_evidence")
SOURCES = sorted(p for d in SOURCE_DIRS for p in (ROOT / d).rglob("*.py"))
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
REQUIREMENTS = ("requirements.txt", "requirements-dev.txt", "dashboard/requirements.txt")
BANNED_CALLS = {"eval", "exec", "pickle.load", "pickle.loads", "yaml.load", "os.system", "os.popen"}
SECRET_RE = re.compile(
    rb"gh[pousr]_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{40}|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{10}"
    rb"|-----BEGIN [A-Z ]*PRIVATE KEY-----|AIza[0-9A-Za-z_-]{35}|/Users/[A-Za-z]|/home/[a-z]+/"
)


def _calls(path: Path) -> list[tuple[str, ast.Call]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [(ast.unparse(n.func), n) for n in ast.walk(tree) if isinstance(n, ast.Call)]


def _keyword(call: ast.Call, name: str) -> object:
    for kw in call.keywords:
        if kw.arg == name and isinstance(kw.value, ast.Constant):
            return kw.value.value
    return None


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_unsafe_calls(path):
    for name, call in _calls(path):
        where = f"{path.name}:{call.lineno}"
        assert name not in BANNED_CALLS, f"{where}: {name}()"
        assert _keyword(call, "shell") is not True, f"{where}: shell=True"
        assert _keyword(call, "allow_pickle") is not True, f"{where}: allow_pickle=True"
        if name == "torch.load":
            assert _keyword(call, "weights_only") is True, f"{where}: torch.load without weights_only=True"


def test_exactly_one_torch_load_in_the_code_base():
    assert sum(name == "torch.load" for p in SOURCES for name, _ in _calls(p)) == 1


def test_every_requirement_is_pinned_exactly():
    for name in REQUIREMENTS:
        for raw in (ROOT / name).read_text(encoding="utf-8").splitlines():
            line = raw.split("#")[0].strip()
            assert not line or re.fullmatch(r"[A-Za-z0-9._-]+==[0-9][A-Za-z0-9.+!]*", line), f"{name}: {raw}"


def test_workflows_pin_actions_and_limit_the_token():
    assert WORKFLOWS
    for path in WORKFLOWS:
        text = path.read_text(encoding="utf-8")
        uses = re.findall(r"^\s*(?:- )?uses:\s*(\S+)", text, flags=re.MULTILINE)
        assert uses, path.name
        assert all(re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", u) for u in uses), f"{path.name}: {uses}"
        assert re.search(r"^permissions:\n  contents: read\n(?!  )", text, flags=re.MULTILINE), path.name
        assert text.count("persist-credentials: false") == sum("actions/checkout@" in u for u in uses), path.name
        assert "pull_request_target" not in text
        # Expressions may only fill these keys, so none can be spliced into a shell `run:` script.
        templated = [ln.split(":")[0].strip("- ") for ln in text.splitlines() if "${{" in ln]
        assert set(templated) <= {"group", "name", "languages", "category"}, f"{path.name}: {templated}"


def test_installs_never_run_package_scripts():
    for name in ("scripts/setup.sh", "scripts/setup_sim.sh", ".github/workflows/ci.yml"):
        for line in (ROOT / name).read_text(encoding="utf-8").splitlines():
            if re.search(r"\bnpm (ci|install)\b", line) and not line.lstrip().startswith("#"):
                assert "--ignore-scripts" in line, f"{name}: {line.strip()}"


def test_tracked_files_hold_no_secrets_or_home_paths():
    listing = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, check=False)
    if listing.returncode != 0:
        pytest.skip("not a git checkout")
    hits = []
    for name in filter(None, listing.stdout.split("\0")):
        path = ROOT / name
        if name == "tests/test_security_audit.py" or not path.is_file() or path.suffix in {".pt", ".png", ".jpg"}:
            continue
        hits += [f"{name}: {m.group()[:12]!r}" for m in SECRET_RE.finditer(path.read_bytes())]
    assert not hits, hits
    assert not [n for n in listing.stdout.split("\0") if Path(n).name.startswith(".env")]


def test_streamlit_server_is_locked_down_for_visitors():
    cfg = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert cfg["server"]["enableXsrfProtection"] is True
    assert cfg["server"]["enableCORS"] is True
    assert cfg["server"]["enableStaticServing"] is False
    assert cfg["server"]["maxUploadSize"] <= 1
    assert cfg["client"]["showErrorDetails"] == "none"
    assert cfg["client"]["toolbarMode"] == "viewer"


def test_node_dependencies_are_exact_and_integrity_checked():
    manifest = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))
    lock = json.loads((ROOT / "package-lock.json").read_text(encoding="utf-8"))
    for name, spec in manifest.get("devDependencies", {}).items():
        assert re.fullmatch(r"\d+\.\d+\.\d+", spec), f"{name}: {spec}"
        assert lock["packages"][f"node_modules/{name}"]["version"] == spec
    assert "dependencies" not in manifest
    for name, entry in lock["packages"].items():
        if name:
            assert entry["resolved"].startswith("https://registry.npmjs.org/"), name
            assert entry["integrity"].startswith("sha512-"), name


def test_bridge_has_no_dynamic_code_or_network_access():
    source = (ROOT / "sim" / "server.ts").read_text(encoding="utf-8")
    code = "\n".join(ln for ln in source.splitlines() if not ln.lstrip().startswith(("//", "*", "/*")))
    for banned in ("eval(", "new Function", "import(", "require(", "child_process", "node:fs", "node:net", "fetch("):
        assert banned not in code, banned
    imports = re.findall(r'from "([^"]+)"', code)
    assert imports, "no imports found"
    assert all(i.startswith("../vendor/sim/src/game/") for i in imports), imports


def _raw(worker, text):
    worker.p.stdin.write(text)
    worker.p.stdin.flush()
    return json.loads(worker.p.stdout.readline())


@pytest.fixture
def worker():
    from sim.env import _Worker

    w = _Worker()
    yield w
    w.close()


@pytest.mark.sim
def test_bridge_refuses_inherited_property_names_as_card_ids(worker):
    inherited = ["constructor", "toString", "valueOf", "hasOwnProperty", "__proto__", "isPrototypeOf"]
    for name in inherited:
        out = _raw(worker, json.dumps({"cmd": "init", "n": 1, "enemy_deck": [name] * 8}) + "\n")
        assert out == {"ok": False, "error": 'enemy_deck must be "default", "random" or 8 known card ids'}
    assert _raw(worker, '{"__proto__": {"cmd": "init"}}\n')["ok"] is False


@pytest.mark.sim
def test_bridge_drops_an_overlong_line_and_keeps_serving(worker):
    for text in ("x" * (3 << 20), json.dumps({"cmd": "init", "pad": "y" * (1 << 20)})):
        out = _raw(worker, text + "\n")
        assert out["ok"] is False
        assert "line longer than" in out["error"]
    assert _raw(worker, '{"cmd": "init", "n": 1}\r\n')["ok"] is True
    assert _raw(worker, '{"cmd": "reset", "seeds": [7]}\n')["ok"] is True
