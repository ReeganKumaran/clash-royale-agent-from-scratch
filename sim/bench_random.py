"""Baseline check: a uniformly random legal-move policy against the built-in bot.

python -m sim.bench_random --games 200
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from agent.common import summarize_results
from sim.env import CREnv, GameResult, random_masked_actions


def main() -> None:
    """Play --games games with random legal moves and print win rate and simulator throughput."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--envs", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--enemy-deck", default="default")
    a = ap.parse_args()

    rng = np.random.default_rng(0)
    with CREnv(a.envs, a.workers, enemy_deck=a.enemy_deck) as env:
        _obs, mask = env.reset(seeds=range(a.envs))
        results: list[GameResult] = []
        steps, t0 = 0, time.time()
        while len(results) < a.games:
            _obs, mask, _rew, _done, infos = env.step(random_masked_actions(mask, rng))
            steps += a.envs
            results += [i for i in infos if i]
        dt = time.time() - t0
    res = results[: a.games]
    s = summarize_results(res)
    print(f"games={len(res)} wall={dt:.1f}s games/sec={len(res) / dt:.1f} env-steps/sec={steps / dt:.0f}")
    print(
        f"random policy vs bot: win {s['win_rate']:.1%} loss {s['loss_rate']:.1%} draw {s['draw_rate']:.1%}, "
        f"avg game length {np.mean([r['time'] for r in res]):.0f}s, "
        f"avg cards played {np.mean([r['cards_played'] for r in res]):.1f}"
    )


if __name__ == "__main__":
    main()
