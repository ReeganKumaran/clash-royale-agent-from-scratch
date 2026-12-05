"""Command-line validation: argparse types, impossible training settings and the simulator setup script."""

from __future__ import annotations

import argparse
import json
import subprocess

import pytest
import torch

from agent import bench_latency, common, eval_baselines, train_bc, train_ppo
from agent.common import CheckpointError
from live import play
from tests.support import REPO


@pytest.mark.parametrize("bad", ["../escape", "a/b", ".hidden", "", "x" * 65, "run name"])
def test_run_names_cannot_leave_the_checkpoint_folder(bad):
    with pytest.raises(argparse.ArgumentTypeError):
        common.run_name(bad)


def test_run_dir_stays_inside_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "CKPT", tmp_path / "checkpoints")
    assert common.run_dir("ppo-2") == tmp_path / "checkpoints" / "ppo-2"
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "link").symlink_to(tmp_path)  # a run folder that points elsewhere
    with pytest.raises(CheckpointError, match="escapes"):
        common.run_dir("link")


VALIDATORS = {
    "positive_int": (common.positive_int, ["1", "7", "1000000"], ["0", "-1", "1.5", "x", "", "nan", "inf"]),
    "non_negative_int": (common.non_negative_int, ["0", "1"], ["-1", "0.5", "x", "", "inf"]),
    "positive_float": (common.positive_float, ["1e-9", "0.5", "3"], ["0", "-0.1", "nan", "inf", "-inf", "x", ""]),
    "non_negative_float": (common.non_negative_float, ["0", "0.0", "2.5"], ["-1e-9", "nan", "inf", "x", ""]),
    "fraction": (common.fraction, ["0", "0.5", "1", "1.0"], ["-0.01", "1.01", "1.5", "nan", "inf", "x", ""]),
    "json_out_name": (common.json_out_name, ["x.json"], ["../x.json", "a/x.json", "x.txt", ".json", "/tmp/x.json"]),
    "run_name": (common.run_name, ["ppo", "ppo-2", "A_b", "x" * 64], ["-ppo", "_x", "a.b"]),
    "keep_wait": (train_bc._keep_wait, ["0.1", "1"], ["0", "1.01", "-1", "nan"]),
    "elixir": (play._elixir, ["0", "10"], ["10.01", "-1", "inf", "x"]),
    "opponents": (eval_baselines._opponent_list, ["bot", "random,idle,bot"], ["", ",", "human", "bot,human"]),
}
CASES = [
    (name, value, ok)
    for name, (_, good, bad) in VALIDATORS.items()
    for ok in (True, False)
    for value in (good, bad)[not ok]
]


@pytest.mark.parametrize(
    ("name", "value", "accepted"), CASES, ids=[f"{n}:{v!r}:{'ok' if ok else 'bad'}" for n, v, ok in CASES]
)
def test_argument_types_accept_their_range_and_reject_everything_else(name, value, accepted):
    kind = VALIDATORS[name][0]
    if accepted:
        result = kind(value)
        expected = value.split(",") if name == "opponents" else value
        assert result == expected or float(result) == float(value)
    else:
        with pytest.raises(argparse.ArgumentTypeError, match=r"must|expected|unknown"):
            kind(value)


def test_bad_values_are_named_in_the_error():
    with pytest.raises(argparse.ArgumentTypeError, match=r"^expected an integer, got 'x'$"):
        common.positive_int("x")
    with pytest.raises(argparse.ArgumentTypeError, match=r"^must be >= 0, got -1$"):
        common.non_negative_int("-1")
    with pytest.raises(argparse.ArgumentTypeError, match=r"^must be in \[0, 1\], got 1.5$"):
        common.fraction("1.5")
    with pytest.raises(argparse.ArgumentTypeError, match=r"unknown opponents \['human'\]"):
        eval_baselines._opponent_list("bot,human")


def test_latency_cli_reports_bad_arguments_as_usage_errors(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["bench_latency", "--ckpt", "notes.txt", "--n", "1"])
    with pytest.raises(SystemExit) as exit_info:
        bench_latency.cli()
    assert exit_info.value.code == 2
    assert "checkpoint must be a .pt file" in capsys.readouterr().err
    with pytest.raises(ValueError, match="n must be >= 1, got 0"):
        bench_latency.main(n=0)


def test_latency_cli_times_the_requested_number_of_decisions(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bench_latency, "RUNS", tmp_path)
    monkeypatch.setattr(bench_latency, "WARMUP_DECISIONS", 1)
    monkeypatch.setattr("sys.argv", ["bench_latency", "--n", "2", "--out", "cli.json"])
    bench_latency.cli()
    assert json.loads((tmp_path / "cli.json").read_text())["decisions"] == 2


def test_scripted_enemy_kind_and_untrained_policy_selection(policy):
    with pytest.raises(ValueError, match="unknown scripted enemy 'bot'"):
        eval_baselines.vs_scripted_enemy(policy, "bot", 1, 1, 0)
    untrained, meta = eval_baselines.build_policy("init")
    assert meta == {"phase": "random init", "seed": 0}
    assert all(torch.equal(a.cpu(), b) for a, b in zip(untrained.parameters(), policy.parameters(), strict=True))
    trained, meta = eval_baselines.build_policy("checkpoints/bc/final.pt")
    assert meta["phase"] == "bc"
    assert not trained.training


def test_ppo_cli_rejects_impossible_settings():
    with pytest.raises(SystemExit):
        train_ppo.parse_args(["--envs", "1", "--selfplay-epochs", "1"])  # self-play needs two env groups
    with pytest.raises(SystemExit):
        train_ppo.parse_args(["--bot-epochs", "0", "--selfplay-epochs", "0"])
    with pytest.raises(SystemExit):
        train_ppo.parse_args(["--run", "../../tmp"])
    assert train_ppo.parse_args(["--bot-epochs", "1", "--selfplay-epochs", "0"]).run == "ppo"


def test_play_cli_bounds_the_elixir_reserve():
    ap = play._build_arg_parser()
    assert ap.parse_args(["--ckpt", "x.pt", "--reserve", "3"]).reserve == 3.0
    with pytest.raises(SystemExit):
        ap.parse_args(["--ckpt", "x.pt", "--reserve", "11"])


@pytest.mark.parametrize(("args", "message"), [(["http://evil"], "https"), ([None, "main"], "40-character")])
def test_simulator_setup_refuses_unpinned_sources(args, message):
    url = args[0] or "https://github.com/Tamoura/clash-royale-clone.git"
    cmd = ["bash", str(REPO / "scripts" / "setup_sim.sh"), url, *args[1:]]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    assert out.returncode == 1
    assert message in out.stderr
