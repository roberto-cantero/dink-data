"""The marker rows: whether a reel's marker sits on the right person (docs/EVAL.md, "Marker
rows").

Named foot clicks (`named_foot_labels`) mark the 4 players p1 to p4 on frames spread through the
rallies. Only frames with all 4 marked and inside a gold game count. The marker for a run id on
a frame is where the renderer draws it: the last foot pixel of that id at or before the frame
(`highlights.markers`). Both the marker and the clicks are floor points, so they become court
feet with the calibration the run's events.json names.

The marker is on a person when that person's visible click is the nearest one and within
`REACH_FT`. For each game, each run id pairs one to one with the gold person it is on most
often, so a naming swap that lasts the whole game counts only in the partner-identity rows. On
each frame, each id is judged against its paired person: a pass when the marker is on them, a
fail when it is on someone else, on no one, missing or off the floor. A paired person hidden or
out of frame is left out, and `marker_player_not_visible` counts how often. A click the
calibration can't place is left out and noted. The rows read neither highlights.json nor the
reel MP4, so they score every labelled frame as if its rally were a clip.
"""

import itertools
import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.common import PlayerId
from dinkdata.contracts.eval_rows import EvalRow
from dinkdata.contracts.feet import PLAYERS_PER_FRAME
from dinkdata.court.floor import image_to_court
from dinkdata.eval.load import NAMED_FEET_KIND, EvalSet, VideoInputs
from dinkdata.eval.match import TimeSpan
from dinkdata.eval.metrics import Metric
from dinkdata.eval.missed import MARKER_STAGE, stage_has_run
from dinkdata.eval.ratios import GameRatio, ratio_rows
from dinkdata.highlights.markers import PathPoint, foot_path, marker_at

STAGE = "highlights"
ON_RIGHT_PLAYER = "marker_on_right_player"
NOT_VISIBLE = "marker_player_not_visible"
METRICS = [
    Metric(STAGE, ON_RIGHT_PLAYER, better="higher", gold=(NAMED_FEET_KIND,)),
    Metric(STAGE, NOT_VISIBLE, better="information", gold=(NAMED_FEET_KIND,)),
]
REACH_FT = 3.0
"""How far from a person's click the marker may sit and still be on them: about a body width
plus the foot error pose estimation gives, and well under the gap between partners, even at the
kitchen line."""
IDS: tuple[PlayerId, ...] = ("p1", "p2", "p3", "p4")
NO_FRAME = "no finished named foot click frame is inside a gold game"

Point = tuple[float, float]
UNPLACED = "unplaced"
"""A visible click the calibration can't place on the court."""
Gold = Point | str
"""A person on one frame: their click in court feet, UNPLACED, "hidden" or "out_of_frame"."""


@dataclass(frozen=True)
class _Clicks:
    """One video's finished frames inside its gold games, with the game each is in."""

    frames: dict[int, dict[str, dict]]
    """frame, then player_id, then the row."""
    game: dict[int, int]
    outside: int
    """Finished frames outside every gold game."""

    @property
    def entries(self) -> int:
        return sum(len(rows) for rows in self.frames.values())

    @property
    def not_visible(self) -> int:
        return sum(r["status"] != "visible" for rows in self.frames.values() for r in rows.values())


def score_marker(eval_set: EvalSet) -> list[EvalRow]:
    """The share of judged player-frames with the marker on the right person, then the share
    of player-frames left out because the person is hidden or out of frame."""
    clicked = {
        v.video_id: _finished(v, v.gold_named_feet.data)
        for v in eval_set.videos
        if v.gold_named_feet is not None
    }
    if not clicked:
        return _not_measured(eval_set, "no video of the split has named foot clicks")
    if not any(c.entries for c in clicked.values()):
        return _not_measured(eval_set, NO_FRAME)
    videos = [v for v in eval_set.videos if v.video_id in clicked and clicked[v.video_id].entries]
    hidden = [
        GameRatio(v.setup, clicked[v.video_id].not_visible, clicked[v.video_id].entries, "")
        for v in videos
    ]
    hidden_rows = ratio_rows(eval_set, STAGE, NOT_VISIBLE, hidden)
    if not stage_has_run(eval_set, MARKER_STAGE):
        reason = "the run has no players.parquet"
        row = eval_set.row(STAGE, ON_RIGHT_PLAYER, "all", status="not_run", reason=reason)
        return [row, *hidden_rows]
    empty = "no paired person is visible on a finished frame"
    judged: list[GameRatio] = []
    for v in videos:
        c = clicked[v.video_id]
        if v.run.players is None:
            judged.append(GameRatio(v.setup, 0, _skipped(c, v.best_camera), empty))
        elif v.camera is not None:
            right, total = _judge(c, v.run.players, v.camera)
            judged.append(GameRatio(v.setup, right, total, empty))
    if not judged:
        reason = "no video with named foot clicks has a calibration in its events.json"
        row = eval_set.row(STAGE, ON_RIGHT_PLAYER, "all", status="not_measured", reason=reason)
        return [row, *hidden_rows]
    return [*ratio_rows(eval_set, STAGE, ON_RIGHT_PLAYER, judged), *hidden_rows]


def marker_notes(eval_set: EvalSet) -> list[str]:
    """One note for the report per clicked video the marker row leaves out, with clicks its
    calibration can't place, or with finished frames outside every gold game."""
    notes = []
    for v in eval_set.videos:
        if v.gold_named_feet is None:
            continue
        c = _finished(v, v.gold_named_feet.data)
        if c.outside:
            frames = "frame" if c.outside == 1 else "frames"
            it = "it" if c.outside == 1 else "them"
            notes.append(
                f"{v.video_id} has {c.outside} finished named foot click {frames} outside "
                f"every gold game. The marker rows leave {it} out."
            )
        if v.run.players is None or not stage_has_run(eval_set, MARKER_STAGE):
            continue
        if v.camera is None:
            notes.append(
                f"{v.video_id} has named foot clicks, but its events.json names no "
                "calibration. The marker row leaves it out."
            )
            continue
        people = [g for frame in _gold(c, v.camera).values() for g in frame.values()]
        unplaced = sum(g == UNPLACED for g in people)
        if unplaced:
            clicks = "named foot click" if unplaced == 1 else "named foot clicks"
            it = "it" if unplaced == 1 else "them"
            notes.append(
                f"{v.video_id} has {unplaced} {clicks} its calibration can't place on the "
                f"court. The marker row leaves {it} out."
            )
    return notes


def _judge(clicks: _Clicks, players: pa.Table, camera: CameraCalibration) -> tuple[int, int]:
    """How many judged player-frames have the marker on the paired person, and how many are
    judged."""
    gold = _gold(clicks, camera)
    height = camera.image_size.height
    paths = {pid: foot_path(players, pid, frame_height=height) for pid in IDS}
    on = {
        (frame, pid): _on(marker_at(paths[pid], frame), gold[frame], camera)
        for frame in gold
        for pid in IDS
    }
    by_game: dict[int, list[int]] = defaultdict(list)
    for frame in gold:
        by_game[clicks.game[frame]].append(frame)
    right = total = 0
    for frames in by_game.values():
        paired = _pairing([on[f, pid] for f in frames for pid in IDS])
        for frame in frames:
            for pid in IDS:
                person = paired[pid]
                if isinstance(gold[frame][person], tuple):
                    total += 1
                    right += on[frame, pid] == person
    return right, total


def _on(marker: PathPoint | None, gold: dict[str, Gold], camera: CameraCalibration) -> str | None:
    """The person the marker is on, or None when it is missing, off the floor or more than
    `REACH_FT` from the nearest visible click."""
    if marker is None:
        return None
    placed = _court([(marker.x, marker.y)], camera)[0]
    if placed is None:
        return None
    clicked = [(math.dist(placed, g), pid) for pid, g in gold.items() if isinstance(g, tuple)]
    if not clicked:
        return None
    distance, person = min(clicked)
    return person if distance <= REACH_FT else None


def _pairing(on: Sequence[str | None]) -> dict[PlayerId, str]:
    """Run id to gold person, one to one, with the most frames on which the id's marker is on
    its person. `on` lists the person for each frame, in IDS order within a frame. Ties keep
    the earlier assignment in permutation order, so the same names win a tie."""
    counts = Counter((IDS[i % len(IDS)], p) for i, p in enumerate(on) if p is not None)
    best = max(
        itertools.permutations(IDS),
        key=lambda people: sum(counts[pid, p] for pid, p in zip(IDS, people, strict=True)),
    )
    return dict(zip(IDS, best, strict=True))


def _gold(clicks: _Clicks, camera: CameraCalibration) -> dict[int, dict[str, Gold]]:
    """Each finished frame's people as court feet, UNPLACED, hidden or out of frame."""
    found: dict[int, dict[str, Gold]] = {}
    for frame, rows in clicks.frames.items():
        visible = [pid for pid, r in rows.items() if r["status"] == "visible"]
        court = _court([(rows[pid]["x"], rows[pid]["y"]) for pid in visible], camera)
        people: dict[str, Gold] = {pid: r["status"] for pid, r in rows.items()}
        for pid, point in zip(visible, court, strict=True):
            people[pid] = UNPLACED if point is None else point
        found[frame] = people
    return found


def _court(pixels: list[Point], camera: CameraCalibration) -> list[Point | None]:
    """Pixels as court feet, None where the floor mapping can't place one."""
    if not pixels:
        return []
    size = (camera.image_size.width, camera.image_size.height)
    court = image_to_court(camera, np.array(pixels), video_size=size)
    return [(float(x), float(y)) if np.isfinite(x) and np.isfinite(y) else None for x, y in court]


def _finished(video: VideoInputs, table: pa.Table) -> _Clicks:
    """The frames with all 4 players marked, kept when a gold game holds them."""
    by_frame: dict[int, dict[str, dict]] = defaultdict(dict)
    for row in table.to_pylist():
        by_frame[row["frame"]][row["player_id"]] = row
    spans = _games(video.rally_gold_spans)
    frames: dict[int, dict[str, dict]] = {}
    game: dict[int, int] = {}
    outside = 0
    for frame, rows in sorted(by_frame.items()):
        if len(rows) != PLAYERS_PER_FRAME:
            continue
        t = next(iter(rows.values()))["t"]
        inside = [i for i, s in enumerate(spans) if s.start_t <= t <= s.end_t]
        if inside:
            frames[frame] = rows
            game[frame] = inside[0]
        else:
            outside += 1
    return _Clicks(frames, game, outside)


def _skipped(clicks: _Clicks, camera: CameraCalibration | None) -> int:
    """The judged player-frames of a video the run skipped, which all fail: the visible clicks
    the camera places, or every visible click when the video has no calibration at all."""
    if camera is None:
        return clicks.entries - clicks.not_visible
    gold = _gold(clicks, camera).values()
    return sum(not isinstance(g, str) for frame in gold for g in frame.values())


def _games(spans: list[TimeSpan]) -> list[TimeSpan]:
    """The gold games in time order, with overlapping spans merged. Event gold and rally gold
    can mark one game with slightly different edges, and each game is paired on its own."""
    games: list[TimeSpan] = []
    for span in sorted(spans, key=lambda s: s.start_t):
        if games and span.start_t <= games[-1].end_t:
            games[-1] = TimeSpan(games[-1].start_t, max(games[-1].end_t, span.end_t))
        else:
            games.append(span)
    return games


def _not_measured(eval_set: EvalSet, reason: str) -> list[EvalRow]:
    """Both rows, not measured."""
    return [
        eval_set.row(STAGE, m, "all", status="not_measured", reason=reason)
        for m in (ON_RIGHT_PLAYER, NOT_VISIBLE)
    ]
