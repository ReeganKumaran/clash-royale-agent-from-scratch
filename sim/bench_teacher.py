"""Teacher check: the built-in bot mirrored onto the player side, against the built-in bot.

This is the imitation target, so it bounds what behaviour cloning alone can reach.

    python -m sim.bench_teacher
"""

from __future__ import annotations

import time

from agent.common import summarize_results
from sim.env import CREnv, GameResult

GAMES = 200
ENVS = 50
WORKERS = 8


def main() -> None:
    """Print the mirrored teacher's win/loss/draw rate for the default and a random enemy deck."""
    for deck in ("default", "random"):
        with CREnv(ENVS, WORKERS, teacher=True, enemy_deck=deck) as env:
            env.reset(seeds=range(ENVS))
            res: list[GameResult] = []
            t0 = time.time()
            while len(res) < GAMES:
                _obs, _mask, _r, _d, infos = env.step(env.teacher)
                res += [i for i in infos if i]
        s = summarize_results(res[:GAMES])
        print(
            f"mirrored-bot teacher vs bot (enemy deck={deck}): win {s['win_rate']:.1%} loss {s['loss_rate']:.1%} "
            f"draw {s['draw_rate']:.1%}  ({GAMES / (time.time() - t0):.0f} games/s)"
        )


if __name__ == "__main__":
    main()
