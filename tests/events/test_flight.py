"""Endings where the ball's last touch has no place on the floor (#352), on hand-written rallies.

Each row of the table in docs/DESIGN.md section 6.8 is tested from both ends of the court. p1 and
p2 play at the near end and p3 and p4 at the far end. A touch on a wall has no pixel here, as when
the tracker loses the ball there, so only the ball's flight before it can say where it was.
"""

from collections.abc import Sequence

import numpy as np
import pyarrow as pa
import pytest

from dinkdata.contracts.ball import BALL, BallRow
from dinkdata.contracts.events import Bounce
from dinkdata.court.floor import court_to_image
from dinkdata.court.zones import LENGTH, WIDTH
from dinkdata.events import flight
from dinkdata.events.candidate import Candidate
from dinkdata.events.decode import Scene
from dinkdata.events.flight import Box, Flights, Touch, WallRule
from dinkdata.events.view import CourtView
from dinkdata.events.viterbi import Reading, read_rally
from tests.events.rallies import G
from tests.events.test_viterbi import (
    CAM,
    HALVES,
    OPENING,
    SIZE,
    TIMES,
    bounce,
    hit,
    net,
    rally,
)

Place = tuple[float, float, float]
NEAR_HITS = OPENING
"""p1 hits last, at frame 115 from the near end."""
FAR_HITS = [*OPENING, bounce(135, (12, 10)), hit(145, 4, (12, 6))]
"""p4 hits last, at frame 145 from the far end."""


def touch(frame: int) -> Candidate:
    """A sure touch that nobody could place."""
    return Candidate(frame, float(TIMES[frame]), 0.0, 0.8, 0.0, None, None)


def ball(start: int, a: Place, end: int, b: Place, seen: int | None = None) -> pa.Table:
    """The track of a ball that flies from `a` at frame `start` to `b` at frame `end`. The tracker
    has it from 2 frames after the hit, for `seen` frames or up to the touch."""
    last = end if seen is None else start + 1 + seen
    p, q = np.array(a), np.array(b)
    whole = TIMES[end] - TIMES[start]
    speed = (q - p) / whole + np.array([0, 0, G * whole / 2])
    rows = []
    for k, t in enumerate(TIMES):
        x = y = None
        if start + 2 <= k <= last:
            s = t - TIMES[start]
            place = p + speed * s - np.array([0, 0, G * s * s / 2])
            x, y = map(float, court_to_image(CAM, place[None], video_size=SIZE)[0])
        rows.append(
            BallRow(
                frame=k,
                t=float(t),
                x=x,
                y=y,
                visible=x is not None,
                conf=0.9,
                interpolated=False,
                peaks=[],
            )
        )
    return BALL.table(rows)


def read(
    played: Sequence[Candidate], track: pa.Table, *, on: bool = True, camera: bool = True
) -> Reading:
    view = CourtView(CAM if camera else None, SIZE)
    flights = Flights(track, view, WallRule()) if on else None
    halves = HALVES if camera else None
    return read_rally(rally(), played, Scene(view, TIMES, halves, True, flights))  # type: ignore[arg-type]


WALL_AFTER_THE_NET = [
    pytest.param(NEAR_HITS, 115, (8, 42, 2.5), 145, (12, -14, 5), "B", id="near hits the far wall"),
    pytest.param(FAR_HITS, 145, (12, 6, 2.5), 172, (28, 40, 4), "A", id="far hits a side wall"),
]
WALL_BEFORE_THE_NET = [
    pytest.param(NEAR_HITS, 115, (8, 42, 2.5), 135, (30, 34, 6), "B", id="near"),
    pytest.param(FAR_HITS, 145, (12, 6, 2.5), 165, (-10, 9, 6), "A", id="far"),
]


@pytest.mark.parametrize(("played", "start", "a", "end", "b", "winner"), WALL_AFTER_THE_NET)
def test_a_ball_that_crossed_the_net_and_hit_a_wall_is_out(played, start, a, end, b, winner):
    reading = read([*played, touch(end)], ball(start, a, end, b))

    assert reading.rally.end_reason == "out"
    assert reading.rally.events[-1].frame == end
    assert reading.winner is not None and reading.winner.team == winner


@pytest.mark.parametrize(("played", "start", "a", "end", "b", "winner"), WALL_BEFORE_THE_NET)
def test_a_ball_that_hit_a_wall_on_the_hitters_side_is_unreturned(played, start, a, end, b, winner):
    reading = read([*played, touch(end)], ball(start, a, end, b))

    assert reading.rally.end_reason == "unreturned"
    assert reading.rally.events[-1].frame == end
    assert reading.winner is not None and reading.winner.team == winner


@pytest.mark.parametrize(
    ("played", "start", "a", "lands", "wall", "winner"),
    [
        (NEAR_HITS, 115, (8, 42, 2.5), bounce(143, (12, 5)), 160, "A"),
        (FAR_HITS, 145, (12, 6, 2.5), bounce(172, (6, 38)), 185, "B"),
    ],
    ids=["near", "far"],
)
@pytest.mark.parametrize("on", [False, True], ids=["off", "on"])
def test_a_ball_that_landed_in_and_then_hit_a_wall_is_a_double_bounce(
    played, start, a, lands, wall, winner, on
):
    """The bounce that was in settles it, so this needs no flight."""
    spot = (12.0, 5.0, 0.0) if start == 115 else (6.0, 38.0, 0.0)
    reading = read([*played, lands, touch(wall)], ball(start, a, lands.frame, spot), on=on)

    assert reading.rally.end_reason == "double_bounce"
    assert reading.rally.events[-1].frame == wall
    assert reading.winner is not None and reading.winner.team == winner


@pytest.mark.parametrize(
    ("played", "start", "a", "end", "b", "seen"),
    [
        (NEAR_HITS, 115, (8, 42, 2.5), 145, (12, -14, 5), 4),
        (FAR_HITS, 145, (12, 6, 2.5), 172, (28, 40, 4), 4),
        (NEAR_HITS, 115, (8, 42, 2.5), 145, (12, 8, 0), None),
        (FAR_HITS, 145, (12, 6, 2.5), 172, (8, 36, 0), None),
    ],
    ids=["near, lost at once", "far, lost at once", "near, lands in", "far, lands in"],
)
def test_a_touch_that_nothing_explains_leaves_the_end_empty(played, start, a, end, b, seen):
    reading = read([*played, touch(end)], ball(start, a, end, b, seen))

    assert reading.rally.end_reason is None and reading.winner is None
    assert reading.rally.events[-1].frame == end


@pytest.mark.parametrize(
    ("end", "b", "reason"),
    [
        (68, (4, -12, 5), "out"),
        (65, (16, 8, 0), "out"),
        (52, (32, 36, 5), "unreturned"),
        (65, (6, 8, 0), None),
    ],
    ids=[
        "far wall",
        "wrong box, out of view",
        "side wall before the net",
        "right box, out of view",
    ],
)
def test_a_serve_is_judged_by_its_own_box(end, b, reason):
    reading = read([OPENING[0], touch(end)], ball(35, (14, 44, 2.5), end, b))

    assert reading.rally.end_reason == reason


def test_a_wall_after_a_bounce_the_spotter_missed_is_not_called_out():
    """The ball landed in at frame 143 and then hit the far wall, so it was no `out`. One flight
    can't pass through both, so the end stays empty."""
    down = ball(115, (8, 42, 2.5), 143, (12, 5, 0)).to_pylist()
    up = ball(141, (12, 5, 0), 158, (13, -13, 3)).to_pylist()
    track = BALL.table([BallRow(**row) for row in [*down[:143], *up[143:]]])

    assert read([*NEAR_HITS, touch(158)], track).rally.end_reason is None


@pytest.mark.parametrize(
    ("played", "start", "a", "end", "b", "winner"), [*WALL_AFTER_THE_NET, *WALL_BEFORE_THE_NET]
)
def test_with_the_option_off_a_wall_leaves_the_end_empty(played, start, a, end, b, winner):
    reading = read([*played, touch(end)], ball(start, a, end, b), on=False)

    assert reading.rally.end_reason is None and reading.winner is None


@pytest.mark.parametrize("lands", [(12, 41, 0), (17, 32, 0), (6, 42, 0)])
@pytest.mark.parametrize("seen", [5, 10, 15])
def test_a_ball_that_landed_in_and_was_seen_only_briefly_is_not_called_out(lands, seen):
    """There is more room in the air outside the lines than near the floor inside them. That alone
    must not turn a flight hardly seen into an `out`."""
    reading = read([*FAR_HITS, touch(175)], ball(145, (12, 6, 2.5), 175, lands, seen))

    assert reading.rally.end_reason is None and reading.winner is None


def test_the_touch_on_a_wall_gets_no_place_on_the_floor():
    reading = read([*NEAR_HITS, touch(145)], ball(115, (8, 42, 2.5), 145, (12, -14, 5)))
    last = reading.rally.events[-1]

    assert isinstance(last, Bounce)
    assert last.court_xy is None and last.in_ is None


def test_detections_that_fit_no_flight_say_nothing():
    """Half of them follow the ball to the far wall and half stand still somewhere else."""
    track = ball(115, (8, 42, 2.5), 145, (12, -14, 5)).to_pylist()
    for row in track[117:146:2]:
        row["x"], row["y"] = 200.0, 900.0
    reading = read([*NEAR_HITS, touch(145)], BALL.table([BallRow(**row) for row in track]))

    assert reading.rally.end_reason is None


OUTER: Box = (0.0, WIDTH, 0.0, LENGTH)


@pytest.mark.parametrize(
    ("start", "a", "half", "b", "seen"),
    [(115, (8, 42, 2.5), "near", (30, 24, 4), 10), (145, (12, 6, 2.5), "far", (28, 40, 4), 8)],
    ids=["near, probably unreturned", "far, probably out"],
)
def test_a_flight_that_is_only_probably_clear_gives_no_answer(start, a, half, b, seen):
    """Between half and 70% of the places say how it ended, which is less than `clear` asks for."""
    track, view = ball(start, a, start + 30, b, seen), CourtView(CAM, SIZE)

    def touched(rule: WallRule) -> Touch | None:
        return Flights(track, view, rule).touch(start, start + 30, half, OUTER)

    said = touched(WallRule(clear=0.5))
    assert said is not None and 0.5 < max(said.own, said.outside) < 0.7
    assert touched(WallRule()) is None


def test_a_flight_that_fits_worse_than_the_limit_is_refused(monkeypatch):
    """The detections are 10 px off, left and right in turn. The limit is lowered here, because at
    its real value a worse track is always refused earlier, for coming too near the camera."""
    track = ball(145, (12, 6, 2.5), 172, (28, 40, 4)).to_pylist()
    for row in track[147:173]:
        row["x"] += 10.0 if row["frame"] % 2 else -10.0
    shaky = BALL.table([BallRow(**row) for row in track])
    played = [*FAR_HITS, touch(172)]
    assert read(played, shaky).rally.end_reason == "out"

    monkeypatch.setattr(flight, "WORST_FIT", 0.3)

    assert read(played, shaky).rally.end_reason is None
    assert read(played, ball(145, (12, 6, 2.5), 172, (28, 40, 4))).rally.end_reason == "out"


@pytest.mark.parametrize(
    ("played", "start", "a", "end", "b", "seen", "reason"),
    [
        (NEAR_HITS, 115, (8, 42, 2.5), 155, (12, 8, 0), 12, None),
        (FAR_HITS, 145, (12, 6, 2.5), 165, (28, 40, 4), 8, "out"),
    ],
    ids=["lands in", "hits a side wall"],
)
def test_a_ball_lost_halfway_keeps_falling(played, start, a, end, b, seen, reason):
    """Only gravity says where a ball goes once the tracker has lost it."""
    reading = read([*played, touch(end)], ball(start, a, end, b, seen))

    assert reading.rally.end_reason == reason


def test_a_wall_after_the_net_was_touched_still_reads_as_the_net():
    track = ball(115, (8, 42, 2.5), 145, (12, -14, 5))

    assert read([*NEAR_HITS, net(127), touch(145)], track).rally.end_reason == "net"


def test_without_a_camera_the_flight_says_nothing():
    track = ball(115, (8, 42, 2.5), 145, (12, -14, 5))

    assert read([*NEAR_HITS, touch(145)], track, camera=False).rally.end_reason is None
