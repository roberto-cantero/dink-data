"""The serve before a rally's start, on hand-made candidates and rallies."""

from dataclasses import replace

import pytest

from dinkdata.contracts.common import Team
from dinkdata.contracts.game_log import EventLog
from dinkdata.events.candidate import Candidate, merge
from dinkdata.events.early_serve import ServeSearch, start_at_serves
from tests.events.rallies import frame_times, rally_log

TIMES = frame_times(20.0)
"""Frame 17 is dropped, so every later frame is 1/30 s later than its number says."""
SEARCH = ServeSearch(look_back_s=0.5, min_p=0.5)


def log_of(*spans: tuple[int, int], games: int = 1, segments: list | None = None) -> EventLog:
    """Rallies at `spans`, split evenly over `games`, each served by p1. Each game starts at its
    first rally and ends with its last, as the rallies stage writes it."""
    base = rally_log(TIMES, 30, 60).model_dump(by_alias=True)
    rally = base["games"][0]["rallies"][0]
    size = len(spans) // games
    base["games"] = []
    for g in range(games):
        mine = spans[g * size : (g + 1) * size]
        base["games"].append(
            {"id": f"g{g + 1}"}
            | span(mine[0][0], mine[-1][1])
            | {
                "rallies": [
                    rally | {"id": f"g{g + 1}_r{n}"} | span(*s) for n, s in enumerate(mine, 1)
                ]
            }
        )
    base["segments"] = segments or [
        {"type": "game", "conf": 0.8} | span(g["start_frame"], g["end_frame"])
        for g in base["games"]
    ]
    return EventLog.model_validate(base)


def span(start: int, end: int) -> dict:
    return {
        "start_frame": start,
        "end_frame": end,
        "start_t": float(TIMES[start]),
        "end_t": float(TIMES[end]),
    }


def hit(frame: int, p: float = 0.9, team: Team | None = "A") -> Candidate:
    hitter = {"A": (0.6, 0.2, 0.1, 0.1), "B": (0.1, 0.1, 0.6, 0.2), None: None}[team]
    return Candidate(frame, float(TIMES[frame]), p, 0.0, 0.0, hitter, None)


def spotter(candidates: list[Candidate], asked: list | None = None):
    """A spotter that sees `candidates` in the frames it is given, and merges close ones."""

    def spot(spans):
        if asked is not None:
            asked.append(list(spans))
        return merge([c for c in candidates if any(a <= c.frame <= b for a, b in spans)])

    return spot


def move(log: EventLog, candidates: list[Candidate]) -> EventLog:
    return start_at_serves(log, spotter(candidates), TIMES, SEARCH)[0]


def judged(log: EventLog, times=TIMES) -> list:
    asked: list = []
    start_at_serves(log, spotter([], asked), times, SEARCH)
    return asked[-1]


def starts(log: EventLog) -> list[int]:
    return [r.start_frame for g in log.games for r in g.rallies]


def test_a_clear_serve_just_before_the_start_becomes_the_start():
    log = log_of((100, 200), (300, 400))

    moved = move(log, [hit(290), hit(330)])

    assert starts(moved) == [100, 290]
    rally = moved.games[0].rallies[1]
    assert rally.start_t == TIMES[290]
    before = log.games[0].rallies[1]
    assert rally == before.model_copy(update={"start_frame": 290, "start_t": rally.start_t})
    assert starts(log) == [100, 300], "the log that went in stays as it was"


def test_the_search_goes_back_by_time_and_not_by_frames():
    gap = TIMES.copy()
    gap[290:] += 0.4  # dropped frames just before frame 290
    log = log_of((100, 200), (300, 400)).model_dump(by_alias=True)
    log["games"][0]["rallies"][1] |= {"start_t": float(gap[300]), "end_t": float(gap[400])}
    log["games"][0]["end_t"] = float(gap[400])
    log["segments"][0]["end_t"] = float(gap[400])

    spans = judged(EventLog.model_validate(log), gap)

    assert gap[300] - gap[289] > 0.5 and spans[1] == (290, 400)


def test_the_search_never_enters_the_rally_before():
    log = log_of((100, 295), (300, 400))

    assert judged(log) == [(85, 295), (298, 400)]
    assert starts(move(log, [hit(297)])) == [100, 300]
    assert starts(move(log, [hit(298)])) == [100, 298]


def test_a_hit_right_after_a_rally_never_takes_the_place_of_its_last_event():
    """The spotter keeps one candidate of two within 2 frames."""
    log = log_of((100, 295), (300, 400))
    last, strong = hit(295, p=0.5), hit(296, p=0.9)
    assert start_at_serves(log, spotter([last, strong]), TIMES, SEARCH) == (log, [last])


def test_a_refused_hit_just_before_the_start_leaves_the_rallys_own_candidates():
    log = log_of((100, 200), (300, 400))
    refused, serve = hit(299, p=0.9, team="B"), hit(300, p=0.8)
    assert start_at_serves(log, spotter([refused, serve]), TIMES, SEARCH) == (log, [serve])


def test_a_moved_rally_has_the_candidates_from_before_its_old_start():
    log = log_of((100, 200), (300, 400))
    seen = [hit(290), replace(hit(296), p_hit=0.0, p_bounce=0.9), hit(330, team="B")]
    moved, candidates = start_at_serves(log, spotter(seen), TIMES, SEARCH)
    assert starts(moved) == [100, 290] and candidates == seen


def test_the_search_never_enters_the_last_rally_of_the_game_before():
    log = log_of((100, 295), (300, 400), games=2)

    assert judged(log)[1] == (298, 400)
    moved = move(log, [hit(295)])
    assert starts(moved) == [100, 300]


@pytest.mark.parametrize(
    "candidate",
    [
        hit(284),  # more than half a second before
        hit(290, p=0.49),
        hit(290, team="B"),  # the receivers hit it
        replace(hit(290), p_hit=0.0, p_bounce=0.9),
    ],
)
def test_no_clear_serve_leaves_the_start(candidate):
    log = log_of((100, 200), (300, 400))
    assert move(log, [candidate]) == log


def test_the_likeliest_of_two_clear_serves_wins():
    """A server who bounces the ball first has a wrist beside it (K21)."""
    log = log_of((100, 200), (300, 400))
    for weak, strong in ((288, 296), (296, 288)):
        found = sorted([hit(weak, p=0.6), hit(strong, p=0.8)], key=lambda c: c.frame)
        assert starts(move(log, found)) == [100, strong]


@pytest.mark.parametrize(
    ("after", "start"),
    [
        (hit(305, p=0.8), 300),
        (hit(305, p=0.6), 290),
        (hit(330, p=0.8), 290),  # more than half a second after the start
        (hit(305, p=0.8, team="B"), 290),
    ],
)
def test_a_likelier_serve_just_after_the_start_keeps_the_start(after, start):
    log = log_of((100, 200), (300, 400))
    assert starts(move(log, [hit(290, p=0.7), after])) == [100, start]


def test_a_hit_by_nobody_in_view_can_still_be_the_serve():
    """The camera often cuts off the server."""
    log = log_of((100, 200), (300, 400))
    assert starts(move(log, [hit(290, team=None)])) == [100, 290]


def test_the_first_video_frames_are_the_earliest_search():
    assert judged(log_of((5, 200))) == [(0, 200)]


def test_the_games_start_and_its_segment_move_with_its_first_rally():
    segments = [
        {"type": "warmup", "conf": 0.6} | span(0, 299),
        {"type": "game", "conf": 0.8} | span(300, 400),
    ]
    log = log_of((300, 400), segments=segments)

    moved = move(log, [hit(290)])

    (game,) = moved.games
    assert (game.start_frame, game.start_t) == (290, TIMES[290])
    warmup, played = moved.segments
    assert (warmup.start_frame, warmup.end_frame, warmup.end_t) == (0, 289, TIMES[289])
    assert (played.start_frame, played.start_t, played.end_frame) == (290, TIMES[290], 400)


def test_a_segment_that_the_moved_game_covers_is_dropped():
    segments = [
        {"type": "warmup", "conf": 0.6} | span(289, 299),
        {"type": "game", "conf": 0.8} | span(300, 400),
    ]
    moved = move(log_of((300, 400), segments=segments), [hit(290)])

    assert [(s.type, s.start_frame) for s in moved.segments] == [("game", 290)]


def test_a_game_segment_that_starts_before_its_game_stays():
    segments = [{"type": "game", "conf": 0.8} | span(280, 400)]
    log = log_of((300, 400), segments=segments)

    moved = move(log, [hit(290)])

    assert moved.games[0].start_frame == 290 and moved.segments == log.segments


def test_a_later_rallys_move_leaves_the_game_and_segments():
    log = log_of((100, 200), (300, 400))
    moved = move(log, [hit(290)])
    assert moved.games[0].start_frame == 100 and moved.segments == log.segments
