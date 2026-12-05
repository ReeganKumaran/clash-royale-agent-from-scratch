"""Stage 2b: PPO with action masking, KL-anchored to the BC policy.

Phase 1 (--bot-epochs): all envs vs the built-in bot.
Phase 2 (--selfplay-epochs): half the envs vs the bot, half vs a frozen past checkpoint
(sampled each iteration from the pool of earlier PPO epochs + the BC model).

Loss = PPO-clip + vf_coef * value - ent_coef * entropy + kl_coef * KL(pi || pi_bc)
Every epoch: checkpoint, 200-game eval vs bot, metrics row in runs/metrics.jsonl.

    python -m agent.train_ppo --bc checkpoints/bc/final.pt --bot-epochs 15 --selfplay-epochs 15
"""

from __future__ import annotations

import argparse
import copy
import logging
import random
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from agent.common import (
    ROOT,
    evaluate,
    fraction,
    load_checkpoint,
    load_policy,
    log_metrics,
    log_to_stdout,
    non_negative_float,
    non_negative_int,
    positive_float,
    positive_int,
    run_dir,
    run_name,
    save_ckpt,
)
from agent.model import device
from sim.env import CREnv

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from agent.model import DecodeTemps, Policy
    from sim.env import GameResult

    type EnvState = tuple[NDArray[np.float32], NDArray[np.bool_]]  # (obs, mask) an env group is waiting on

logger = logging.getLogger(__name__)

SEED_BASE = 20_000_000  # training seeds; evaluation seeds start at EVAL_SEED0 and never overlap
GRAD_CLIP_NORM = 0.5
ADV_EPS = 1e-8
LOGP_FLOOR = -30.0  # clamp for log-probs of masked tiles inside the KL term
OPPONENT_POOL_RECENT = 5  # self-play samples from the last N checkpoints plus the BC model
MIN_SELFPLAY_SPLIT = 2  # self-play halves --envs and --workers, so each must be at least this
ROLLOUT_KEYS = ("obs", "mask", "act", "logp", "val", "rew", "done")
PER_STEP_KEYS = ("rew", "val", "done")  # kept as [T, N] for GAE; the other keys are flattened to [T*N, ...]
STAT_KEYS = ("pg", "vf", "ent", "kl_bc", "clipfrac", "loss")


def compute_gae(
    rew: np.ndarray, val: np.ndarray, done: np.ndarray, last_val: np.ndarray, gamma: float, lam: float
) -> tuple[np.ndarray, np.ndarray]:
    """Generalized advantage estimation over a [T, N] rollout; returns (advantages, returns)."""
    horizon = len(rew)
    adv = np.zeros_like(rew)
    gae = np.zeros_like(last_val)
    for t in reversed(range(horizon)):
        next_val = last_val if t == horizon - 1 else val[t + 1]
        nonterminal = 1.0 - done[t]
        delta = rew[t] + gamma * next_val * nonterminal - val[t]
        gae = delta + gamma * lam * nonterminal * gae
        adv[t] = gae
    return adv, adv + val


def clipped_policy_loss(
    logp: torch.Tensor, old_logp: torch.Tensor, adv: torch.Tensor, clip: float
) -> tuple[torch.Tensor, float]:
    """PPO-clip surrogate on normalized advantages; returns (loss, fraction of clipped ratios)."""
    spread = adv.std() if adv.numel() > 1 else adv.new_zeros(())  # std of one sample is NaN
    adv = (adv - adv.mean()) / (spread + ADV_EPS)
    ratio = (logp - old_logp).exp()
    loss = -torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
    clipfrac = ((ratio - 1).abs() > clip).float().mean().item()
    return loss, clipfrac


def kl_to_reference(
    lq: torch.Tensor, lq_ref: torch.Tensor, lt: torch.Tensor | None, lt_ref: torch.Tensor | None
) -> torch.Tensor:
    """KL anchor to the imitation policy, as used for the shipped run.

    The decision term is the exact KL(pi || pi_bc) over [wait, slot0..3]. The tile term adds the
    tile-head KL only on rows that played a card, for the slot the rollout chose, averaged over the
    whole batch: a sample-based estimate weighted by the rollout's slot choices, not the exact KL of
    the joint card-and-tile distribution.
    """
    kl_gate = (lq.exp() * (lq - lq_ref)).sum(1)
    kl = kl_gate.mean()
    if lt is not None and lt_ref is not None:
        kl = kl + (lt.exp() * (lt - lt_ref.clamp(min=LOGP_FLOOR))).sum() / len(kl_gate)
    return kl


def win_rate(results: Sequence[GameResult]) -> float | None:
    """Share of finished games the player won; None when there are none."""
    return sum(r["winner"] == "player" for r in results) / len(results) if results else None


def _pct(v: float | None) -> str:
    """A rate as a percentage, or "n/a" when no game finished."""
    return "n/a" if v is None else f"{v:.1%}"


def _build_arg_parser() -> argparse.ArgumentParser:
    """CLI options; numeric options are validated by their argparse types."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bc", default="checkpoints/bc/final.pt")
    ap.add_argument("--run", type=run_name, default="ppo")
    ap.add_argument("--bot-epochs", type=non_negative_int, default=15)
    ap.add_argument("--selfplay-epochs", type=non_negative_int, default=15)
    ap.add_argument("--iters-per-epoch", type=positive_int, default=8)
    ap.add_argument("--envs", type=positive_int, default=128)
    ap.add_argument("--workers", type=positive_int, default=8)
    ap.add_argument("--horizon", type=positive_int, default=128)
    ap.add_argument("--lr", type=positive_float, default=2e-5)
    ap.add_argument("--gamma", type=fraction, default=0.995)
    ap.add_argument("--lam", type=fraction, default=0.95)
    ap.add_argument("--clip", type=positive_float, default=0.1)
    ap.add_argument("--ppo-epochs", type=positive_int, default=3)
    ap.add_argument("--minibatch", type=positive_int, default=1024)
    ap.add_argument("--vf-coef", type=non_negative_float, default=0.5)
    ap.add_argument("--ent-coef", type=non_negative_float, default=0.002)
    ap.add_argument("--kl-coef", type=non_negative_float, default=0.05)
    ap.add_argument("--wait-temp", type=positive_float, default=0.3, help="play/wait temperature while training")
    ap.add_argument("--card-temp", type=positive_float, default=1.0)
    ap.add_argument("--tile-temp", type=positive_float, default=1.0)
    ap.add_argument("--enemy-deck", default="default")
    ap.add_argument("--eval-games", type=positive_int, default=200)
    ap.add_argument("--value-warmup-iters", type=non_negative_int, default=4)
    ap.add_argument("--device", choices=("mps", "cuda", "cpu"), default=None, help="default: best available")
    return ap


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and cross-check the hyper-parameters (defaults are the ones used for the shipped run)."""
    ap = _build_arg_parser()
    a = ap.parse_args(argv)
    if a.bot_epochs + a.selfplay_epochs < 1:
        ap.error("--bot-epochs plus --selfplay-epochs must be at least 1")
    if a.selfplay_epochs and (a.envs < MIN_SELFPLAY_SPLIT or a.workers < MIN_SELFPLAY_SPLIT):
        ap.error("self-play splits --envs and --workers in two: both must be at least 2")
    return a


def _reset_env(env: CREnv, count: int, base_seed: int) -> EnvState:
    """Reset ``count`` environments with deterministic sequential seeds."""
    return env.reset(seeds=[base_seed + i for i in range(count)])


@dataclass(frozen=True)
class _Run:
    """The networks, optimizer and decoding settings every step of one training run shares."""

    policy: Policy  # the network being trained
    ref: Policy  # frozen imitation policy: the KL anchor
    opponent: Policy  # frozen self-play opponent; its weights are swapped in each iteration
    opt: torch.optim.Optimizer
    temps: DecodeTemps
    dev: torch.device


def _step_group(
    run: _Run, name: str, env: CREnv, obs_mask: EnvState
) -> tuple[dict[str, np.ndarray], EnvState, list[GameResult]]:
    """Act in one env group and step it; returns (this step's samples, next obs/mask, finished games)."""
    o, m = obs_mask
    ot, mt = torch.from_numpy(o).to(run.dev), torch.from_numpy(m).to(run.dev)
    ea = None
    with torch.no_grad():
        act, _, _ = run.policy.act(ot, mt, **run.temps)
        logp, _, val, _, _, _ = run.policy.evaluate(ot, mt, act, **run.temps)
        if name == "selfplay":
            ea_t, _, _ = run.opponent.act(
                torch.from_numpy(env.enemy_obs).to(run.dev), torch.from_numpy(env.enemy_mask).to(run.dev), **run.temps
            )
            ea = ea_t.cpu().numpy()
    act_np = act.cpu().numpy()
    o2, m2, r, d, infos = env.step(act_np, ea)
    samples = {
        "obs": o,
        "mask": m,
        "act": act_np,
        "logp": logp.cpu().numpy(),
        "val": val.cpu().numpy(),
        "rew": r,
        "done": d,
    }
    return samples, (o2, m2), [x for x in infos if x]


def _bootstrap_values(run: _Run, groups: list[tuple[str, CREnv]], state: dict[str, EnvState]) -> np.ndarray:
    """Value estimates of the observations each group is waiting on (the GAE bootstrap), concatenated."""
    last_vals = []
    for name, _ in groups:
        o, m = state[name]
        with torch.no_grad():
            _, v, _ = run.policy(torch.from_numpy(o).to(run.dev), torch.from_numpy(m).to(run.dev))
        last_vals.append(v.cpu().numpy())
    return np.concatenate(last_vals)


def _collect_rollout(
    run: _Run, groups: list[tuple[str, CREnv]], state: dict[str, EnvState], horizon: int
) -> tuple[dict[str, np.ndarray], dict[str, list[GameResult]], np.ndarray]:
    """Collect a ``horizon``-step rollout across bot and optional self-play groups.

    `state` (each group's current obs and mask) is advanced in place. Returns the samples, the
    games that finished per group, and the bootstrap values for GAE.
    """
    buf: dict[str, list[np.ndarray]] = {k: [] for k in ROLLOUT_KEYS}
    train_results: dict[str, list[GameResult]] = {"bot": [], "selfplay": []}
    for _ in range(horizon):
        step = []
        for name, env in groups:
            samples, state[name], finished = _step_group(run, name, env, state[name])
            step.append(samples)
            train_results[name] += finished
        for k, chunks in buf.items():
            chunks.append(np.concatenate([samples[k] for samples in step]))
    stacked = {k: np.stack(v) if k in PER_STEP_KEYS else np.concatenate(v) for k, v in buf.items()}
    return stacked, train_results, _bootstrap_values(run, groups, state)


def _ppo_update(
    run: _Run,
    batch: dict[str, torch.Tensor],
    a: argparse.Namespace,
    ep_stats: dict[str, list[float]],
    *,
    value_only: bool,
) -> None:
    """Run ``a.ppo_epochs`` of clipped PPO + KL-to-BC minibatch updates.

    With `value_only` (the warm-up iterations) only the value loss is optimized, so the fresh value
    head settles before its advantages move the policy.
    """
    n = len(batch["act"])
    for _ in range(a.ppo_epochs):
        perm = torch.randperm(n, device=run.dev)
        for s in range(0, n, a.minibatch):
            idx = perm[s : s + a.minibatch]
            obs, mask, act = batch["obs"][idx], batch["mask"][idx], batch["act"][idx]
            logp, ent, v, lq, lt, _play = run.policy.evaluate(obs, mask, act, **run.temps)
            vf = 0.5 * ((v - batch["ret"][idx]) ** 2).mean()
            if value_only:
                loss = a.vf_coef * vf
                pg = kl = torch.zeros((), device=run.dev)
                clipfrac = 0.0
            else:
                pg, clipfrac = clipped_policy_loss(logp, batch["logp"][idx], batch["adv"][idx], a.clip)
                with torch.no_grad():
                    _, _, _, lq_ref, lt_ref, _ = run.ref.evaluate(obs, mask, act, **run.temps)
                kl = kl_to_reference(lq, lq_ref, lt, lt_ref)
                loss = pg + a.vf_coef * vf - a.ent_coef * ent.mean() + a.kl_coef * kl
            run.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(run.policy.parameters(), GRAD_CLIP_NORM)
            run.opt.step()
            ep_stats["pg"].append(float(pg.detach()))
            ep_stats["vf"].append(vf.item())
            ep_stats["ent"].append(ent.mean().item())
            ep_stats["kl_bc"].append(float(kl.detach()))
            ep_stats["clipfrac"].append(clipfrac)
            ep_stats["loss"].append(loss.item())


class _EnvPools:
    """The simulator worker pools of one run: all vs the bot, then split bot / self-play.

    `state` holds each active group's current (obs, mask). `close()` shuts every pool down; main()
    calls it in a `finally`, so a crash mid-run does not leave Node workers behind.
    """

    def __init__(self, a: argparse.Namespace) -> None:
        self.a = a
        self.selfplay: CREnv | None = None
        self.bot = CREnv(a.envs, a.workers, enemy_deck=a.enemy_deck, enemy="bot")
        try:
            self.state: dict[str, EnvState] = {"bot": _reset_env(self.bot, a.envs, SEED_BASE)}
        except BaseException:
            self.bot.close()  # a failed first reset must not leave the workers running
            raise

    def start_selfplay(self, epoch: int) -> None:
        """Re-split the envs half vs the bot, half vs past checkpoints (once, at the first self-play epoch)."""
        a, n_sp = self.a, self.a.envs // 2
        self.bot.close()
        self.bot = CREnv(a.envs - n_sp, a.workers // 2, enemy_deck=a.enemy_deck, enemy="bot")
        self.selfplay = CREnv(n_sp, a.workers // 2, enemy_deck="default", enemy="policy")  # close() owns both
        self.state["bot"] = _reset_env(self.bot, a.envs - n_sp, SEED_BASE + 1_000_000 * epoch)
        self.state["selfplay"] = _reset_env(self.selfplay, n_sp, SEED_BASE + 1_000_000 * epoch + 500_000)

    def groups(self) -> list[tuple[str, CREnv]]:
        """(name, env) pairs that take part in this iteration's rollout."""
        return [("bot", self.bot)] + ([("selfplay", self.selfplay)] if self.selfplay is not None else [])

    def close(self) -> None:
        """Shut down every simulator worker of the run."""
        self.bot.close()
        if self.selfplay is not None:
            self.selfplay.close()


def _to_batch(
    raw: dict[str, np.ndarray], last_val: np.ndarray, a: argparse.Namespace, dev: torch.device
) -> dict[str, torch.Tensor]:
    """GAE advantages and returns for one rollout, as flat tensors on `dev`."""
    adv, ret = compute_gae(raw["rew"], raw["val"], raw["done"].astype(np.float32), last_val, a.gamma, a.lam)
    batch = {k: torch.from_numpy(raw[k]).to(dev) for k in ("obs", "mask", "act", "logp")}
    batch["adv"] = torch.from_numpy(adv.reshape(-1)).to(dev)
    batch["ret"] = torch.from_numpy(ret.reshape(-1)).to(dev)
    return batch


def _log_epoch(row: dict[str, Any], *, selfplay: bool) -> None:
    """One progress line per epoch: losses, training win rates and the evaluation result."""
    sp = f" vs-self {_pct(row['train_win_vs_self'])}" if selfplay else ""
    logger.info(
        f"epoch {row['epoch']} [{row['phase']}] loss {row['loss']:.3f} pg {row['pg']:.4f} vf {row['vf']:.4f} "
        f"ent {row['ent']:.3f} kl_bc {row['kl_bc']:.4f} clip {row['clipfrac']:.3f} | "
        f"train vs-bot {_pct(row['train_win_vs_bot'])}{sp} | EVAL win {row['win_rate']:.1%} "
        f"draw {row['draw_rate']:.1%} crowns {row['crowns_for']:.2f}-{row['crowns_against']:.2f} "
        f"cards {row['cards_per_game']:.1f} | {row['train_sec']:.0f}s"
    )


def _build_run(a: argparse.Namespace) -> _Run:
    """Load the imitation checkpoint three times: the trainee, the frozen KL anchor and the opponent."""
    dev = torch.device(a.device) if a.device else device()
    policy, _ = load_policy(ROOT / a.bc, dev)
    policy.train()
    ref, _ = load_policy(ROOT / a.bc, dev)
    ref.requires_grad_(requires_grad=False)
    opponent = copy.deepcopy(ref).eval()
    temps: DecodeTemps = {"wait_temp": a.wait_temp, "card_temp": a.card_temp, "tile_temp": a.tile_temp}
    opt = torch.optim.Adam(policy.parameters(), lr=a.lr, eps=1e-5)
    return _Run(policy, ref, opponent, opt, temps, dev)


def _train_epoch(
    run: _Run, envs: _EnvPools, a: argparse.Namespace, opponent_pool: list[str] | None, first_iter: int
) -> tuple[dict[str, list[float]], dict[str, list[GameResult]]]:
    """Run one epoch of rollout + update iterations; returns (per-minibatch stats, finished games).

    `opponent_pool` (checkpoint paths, the BC model first) is given in self-play epochs: each
    iteration then plays a random one of the most recent checkpoints or the BC model. `first_iter`
    is this epoch's first iteration number counted from 1 over the whole run, which decides
    whether an iteration is still value-only warm-up.
    """
    ep_stats: dict[str, list[float]] = {k: [] for k in STAT_KEYS}
    train_results: dict[str, list[GameResult]] = {"bot": [], "selfplay": []}
    for it_global in range(first_iter, first_iter + a.iters_per_epoch):
        if opponent_pool is not None:
            opp_path = random.choice([*opponent_pool[-OPPONENT_POOL_RECENT:], opponent_pool[0]])
            run.opponent.load_state_dict(load_checkpoint(opp_path)["model"])
        raw, it_res, last_val = _collect_rollout(run, envs.groups(), envs.state, a.horizon)
        for k, games in it_res.items():
            train_results[k].extend(games)
        batch = _to_batch(raw, last_val, a, run.dev)
        _ppo_update(run, batch, a, ep_stats, value_only=it_global <= a.value_warmup_iters)
    return ep_stats, train_results


def main() -> None:
    """BC-initialized PPO: bot epochs, then 50/50 bot and self-play epochs."""
    a = parse_args()
    log_to_stdout()
    out_dir = run_dir(a.run)
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    run = _build_run(a)
    pool = [str(ROOT / a.bc)]
    envs = _EnvPools(a)
    try:
        ev = evaluate(run.policy, a.eval_games, workers=a.workers)
        logger.info(f"start (BC init): eval win {ev['win_rate']:.1%}")
        total_epochs = a.bot_epochs + a.selfplay_epochs
        for epoch in range(1, total_epochs + 1):
            selfplay = epoch > a.bot_epochs
            phase = "ppo-selfplay" if selfplay else "ppo-bot"
            if selfplay and envs.selfplay is None:
                envs.start_selfplay(epoch)
            t0 = time.time()
            first_iter = (epoch - 1) * a.iters_per_epoch + 1
            ep_stats, train_results = _train_epoch(run, envs, a, pool if selfplay else None, first_iter)
            train_sec = time.time() - t0
            ckpt = out_dir / f"epoch{epoch:02d}.pt"
            save_ckpt(run.policy, ckpt, {"phase": phase, "epoch": epoch})
            pool.append(str(ckpt))
            ev = evaluate(run.policy, a.eval_games, workers=a.workers)
            row = {
                "run": a.run,
                "phase": phase,
                "epoch": epoch,
                **{k: float(np.mean(v)) if v else None for k, v in ep_stats.items()},
                "train_win_vs_bot": win_rate(train_results["bot"]),
                "train_win_vs_self": win_rate(train_results["selfplay"]),
                "train_games": len(train_results["bot"]) + len(train_results["selfplay"]),
                "train_sec": train_sec,
                "ckpt": str(ckpt.relative_to(ROOT)),
                **ev,
            }
            log_metrics(row)
            _log_epoch(row, selfplay=selfplay)
        save_ckpt(run.policy, out_dir / "final.pt", {"phase": "ppo", "epoch": total_epochs})
    finally:
        envs.close()


if __name__ == "__main__":
    main()
