"""Try other settings for the trained event spotter on the silver games (DESIGN 6.7, #283).

Each training camera is left out in turn. A setting is scored by the mean of hit F1 and bounce F1 on
the cameras left out, and its gain over `SpotterConfig`'s defaults comes with a 95% interval from
drawing the rallies of each game again. Change a default only when the interval is above 0, and
check that change again with new seeds. Pick settings here, on silver, and never on dev.

#283 searched with all five groups of inputs, before it dropped two, so its gains differ a little
from the ones here.

It reads the files that `dink events train` reads and writes nothing. Two seeds of every setting are
about 400 fits, so name a few with --only for a quick look.

    OMP_NUM_THREADS=1 nice uv run python scripts/spotter_settings.py --run <silver_run>
"""

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from dinkdata.events.compare import score_game
from dinkdata.events.train import SilverGame, SpotterConfig, fit, read_games

DEFAULT = "default"
SETTINGS: dict[str, dict[str, float]] = {
    DEFAULT: {},
    "before #283": {"rounds": 150, "learning_rate": 0.1},
    **{f"rounds {v}": {"rounds": v} for v in (100, 200, 600)},
    **{f"learning rate {v}": {"learning_rate": v} for v in (0.03, 0.1)},
    **{f"leaves {v}": {"leaves": v} for v in (7, 31)},
    **{f"leaf frames {v}": {"leaf_frames": v} for v in (5, 20, 40)},
    **{f"L2 {v}": {"l2": v} for v in (0.1, 5.0, 20.0)},
    **{f"input share {v}": {"input_share": v} for v in (0.25, 1.0)},
}
KINDS = ("hit", "bounce")
DRAWS = 4000

_games: list[SilverGame] = []
"""The games, read once in each worker."""


def read(folder: Path, run: str) -> None:
    _games[:] = read_games(folder, run, players=True, log=lambda _: None)


def score(job: tuple[str, SpotterConfig, int]) -> tuple[str, int, int, np.ndarray]:
    """The setting, seed and game of `job`, with that game's counts from a spotter that never saw
    its camera: (rallies, kinds, 3), the labelled, found and paired events."""
    name, config, n = job
    game = _games[n]
    spotter = fit([g for g in _games if g.camera_id != game.camera_id], config)
    found = spotter.judge(game.ball, game.inputs, game.spans)
    counts = []
    for rally in game.rallies:
        s = score_game(replace(game, rallies=[rally]), found)
        counts.append([(s.labelled[k], s.found[k], s.paired[k]) for k in KINDS])
    return name, config.seed, n, np.array(counts)


def f1(counts: np.ndarray) -> np.ndarray:
    """(..., kinds) from counts of (..., kinds, 3)."""
    return 2 * counts[..., 2] / np.maximum(counts[..., 0] + counts[..., 1], 1)


def table(
    counts: Mapping[tuple[str, int, int], np.ndarray], names: Sequence[str], seeds: Sequence[int]
) -> str:
    """A row for each setting, the best gain first. Every setting is drawn on the same rallies."""
    rng = np.random.default_rng(0)
    games = sorted({n for _, _, n in counts})
    drawn = {}
    for n in games:
        size = len(counts[DEFAULT, seeds[0], n])
        drawn[n] = rng.multinomial(size, np.full(size, 1 / size), size=DRAWS)

    def scores(name: str) -> tuple[np.ndarray, np.ndarray]:
        real, draws = [], []
        for seed in seeds:
            of = {n: counts[name, seed, n] for n in games}
            real.append(f1(np.sum([c.sum(axis=0) for c in of.values()], axis=0)))
            draws.append(
                f1(np.sum([np.einsum("dr,rkc->dkc", drawn[n], c) for n, c in of.items()], axis=0))
            )
        return np.mean(real, axis=0), np.mean(draws, axis=0).mean(axis=1)

    base, base_draws = scores(DEFAULT)
    rows = []
    for name in names:
        real, draws = scores(name)
        low, high = np.percentile(draws - base_draws, [2.5, 97.5])
        gain = float(real.mean() - base.mean())
        cells = f"{real[0]:.3f} | {real[1]:.3f} | {gain:+.3f} ({low:+.3f} to {high:+.3f})"
        rows.append((gain, f"| {name} | {cells} |"))
    head = ["| Setting | Hit F1 | Bounce F1 | Gain over the default |", "|---|---|---|---|"]
    return "\n".join(head + [row for _, row in sorted(rows, reverse=True)])


def main() -> None:
    parser = argparse.ArgumentParser(description="Try other settings for the event spotter.")
    parser.add_argument("--run", required=True, help="the run with each game's ball and players")
    parser.add_argument("--folder", type=Path, default=Path("data/r2"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--only", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    names = list(dict.fromkeys([DEFAULT, *args.only]))
    read(args.folder, args.run)
    configs = [
        SpotterConfig.model_validate({"run": args.run, "seed": seed, **SETTINGS[name]})
        for name in names
        for seed in args.seeds
    ]
    labels = [name for name in names for _ in args.seeds]
    jobs = [
        (name, config, n)
        for name, config in zip(labels, configs, strict=True)
        for n in range(len(_games))
    ]
    with Pool(args.workers, read, (args.folder, args.run)) as pool:
        counts = {(name, seed, n): c for name, seed, n, c in pool.imap_unordered(score, jobs)}
    print(table(counts, names, args.seeds))


if __name__ == "__main__":
    main()
