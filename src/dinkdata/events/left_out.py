"""The hit probability of every frame of the silver games, for training the rally model of #340:
`dink events hits`.

A spotter is surer of a game it learned from than of a new one, and the rally model will run on new
ones. So each game is judged by a spotter trained on the silver games of all other cameras, with
the settings `dink events train` uses. It judges the whole recording, also far from any labelled
rally, where the spotter was never tested.

The output is for training only. It stays on this computer, and `dink run` never reads it. It has
`{video_id}.parquet` for each game, with the `frame` and `t` of each row of ball.parquet and its
`p_hit`. `hits.json` says what made them: the settings, the commit, the scikit-learn version and,
for each game, its label file, the camera left out and the games that taught its spotter.
"""

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from dinkdata.contracts.tables import column
from dinkdata.events.candidate import Candidate
from dinkdata.events.train import (
    SilverGame,
    SpotterConfig,
    SpotterTrainError,
    fit,
    read_games,
    without_each_camera,
)
from dinkdata.events.trained import Span, sklearn_version
from dinkdata.run.commit import git_commit

RECORD_FILE = "hits.json"
LIKELY = 0.5
"""A candidate counts as a likely hit in the printed summary from this `p_hit` on."""


def write_left_out_hits(
    folder: Path, out: Path, config: SpotterConfig, *, log: Callable[[str], None] = print
) -> None:
    """Write the hits of each game with silver labels in `folder` to `out`."""
    if (out / RECORD_FILE).exists():
        raise SpotterTrainError(
            f"{out / RECORD_FILE} exists, and finished hits are never replaced. Pass another --out"
        )
    commit = git_commit()
    games = read_games(folder, config.run, players="players" in config.inputs, log=log)
    splits = without_each_camera(games)
    out.mkdir(parents=True, exist_ok=True)
    judged = []
    for camera, left_out, others in splits:
        spotter = fit(others, config)
        for game in left_out:
            video_id = game.record["video_id"]
            hits = spotter.hit_probabilities_from(game.ball, game.inputs)
            path = out / f"{video_id}.parquet"
            pq.write_table(hits, path)
            judged.append(
                game.record
                | {
                    "camera_left_out": camera,
                    "trained_on": [other.record["video_id"] for other in others],
                }
            )
            checks = summary(game, hits, spotter.judge(game.ball, game.inputs, [_whole(game)]))
            size = path.stat().st_size / 1000
            log(f"{video_id}, by a spotter that never saw {camera}: {checks}, {size:.0f} kB")
    record = {
        "config": config.model_dump(),
        "games": sorted(judged, key=lambda g: g["video_id"]),
        "commit": commit,
        "scikit_learn": sklearn_version(),
    }
    # Last and in one step, because the hits count as finished once they have a record.
    part = out / f"{RECORD_FILE}.part"
    part.write_text(json.dumps(record, indent=2) + "\n")
    part.replace(out / RECORD_FILE)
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
