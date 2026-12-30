"""The hit probability of every frame of the silver games, for training the rally model of #340:
`dink events hits`.

A spotter is surer of a game it learned from than of a new one, and the rally model will run on new
ones. So each game is judged by a spotter trained on the silver games of all other cameras, with
the settings `dink events train` uses. It judges the whole recording, also far from any labelled
rally, where the spotter was never tested.

The output is for training only. It stays on this computer, and `dink run` never reads it. Each game
gets a folder `{video_id}/`:

- `hits.parquet`: the `frame` and `t` of each row of ball.parquet and its `p_hit`.
- `candidates.parquet`: the spotter's candidates over the whole recording, as in a run.
- `training.json`: what `dink events train` writes about a spotter, for the one that judged this
  game. Its `games` are the ones it learned from, so this game isn't there. It is written last, so
  a folder without it isn't finished.
"""

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from dinkdata.contracts.candidates import CANDIDATES
from dinkdata.contracts.tables import column
from dinkdata.events.candidate import Candidate, candidates_table
from dinkdata.events.stage import CANDIDATES_FILE
from dinkdata.events.train import (
    SilverGame,
    SpotterConfig,
    SpotterTrainError,
    fit,
    read_games,
    training_record,
    without_each_camera,
)
from dinkdata.events.trained import RECORD_FILE, Span
from dinkdata.run.commit import git_commit

HITS_FILE = "hits.parquet"
LIKELY = 0.5
"""A candidate counts as a likely hit in the printed summary from this `p_hit` on."""


def write_left_out_hits(
    folder: Path, out: Path, config: SpotterConfig, *, log: Callable[[str], None] = print
) -> None:
    """Write a folder in `out` for each game with silver labels in `folder`."""
    if any(out.glob(f"*/{RECORD_FILE}")):
        raise SpotterTrainError(
            f"{out} has finished hits, and those are never replaced. Pass another --out"
        )
    commit = git_commit()
    games = read_games(folder, config.run, players="players" in config.inputs, log=log)
    for camera, left_out, others in without_each_camera(games):
        spotter = fit(others, config)
        record = training_record(others, spotter, config, commit)
        for game in left_out:
            video_id = game.record["video_id"]
            to = out / video_id
            to.mkdir(parents=True, exist_ok=True)
            hits = spotter.hit_probabilities_from(game.ball, game.inputs)
            candidates = spotter.judge(game.ball, game.inputs, [_whole(game)])
            pq.write_table(hits, to / HITS_FILE)
            CANDIDATES.write(candidates_table(candidates), to / CANDIDATES_FILE)
            sizes = [(to / name).stat().st_size / 1000 for name in (HITS_FILE, CANDIDATES_FILE)]
            # Last and in one step, because the folder counts as finished once it has a record.
            part = to / f"{RECORD_FILE}.part"
            part.write_text(json.dumps(record, indent=2) + "\n")
            part.replace(to / RECORD_FILE)
            log(
                f"{video_id}, by a spotter that never saw {camera}: "
                f"{summary(game, hits, candidates)}, {len(candidates)} candidates, "
                f"{sizes[0]:.0f} and {sizes[1]:.0f} kB"
            )
    log(f"wrote {out}")


def summary(game: SilverGame, hits: pa.Table, candidates: Sequence[Candidate]) -> str:
    """The numbers to check a game's hits by. Outside the reviewed rallies is unknown play, so a
    likely hit there isn't a mistake by itself."""
    p, times = column(hits, "p_hit"), column(game.ball, "t")
    rallies = [(rally.start_t, rally.end_t) for rally, _ in game.rallies]
    likely = [c.t for c in candidates if c.p_hit >= LIKELY]
    inside = sum(any(start <= t <= end for start, end in rallies) for t in likely)
    inside_s = sum(end - start for start, end in rallies)
    outside_s = float(times[-1] - times[0]) - inside_s

    def rate(count: int, seconds: float) -> str:
        minutes = seconds / 60
        total = f"{count} in {minutes:.1f} min"
        return f"{count / minutes:.1f} likely hits a minute ({total})" if minutes > 0 else total

    return (
        f"{len(hits)} rows for {len(game.ball)} frames, p_hit {p.min():.3f} to {p.max():.3f}, "
        f"{rate(inside, inside_s)} inside reviewed rallies, "
        f"{rate(len(likely) - inside, outside_s)} outside"
    )


def _whole(game: SilverGame) -> Span:
    frames = column(game.ball, "frame")
    return int(frames[0]), int(frames[-1])
