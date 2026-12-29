"""The greedy rule decoder on hand-made candidates: the rally grammar, insertions and ends."""

from dataclasses import replace

import numpy as np

from dinkdata.contracts.events import Bounce, Hit
from dinkdata.contracts.game_log import Rally
from dinkdata.court.floor import court_to_image
from dinkdata.events.candidate import Candidate
from dinkdata.events.decode import INSERTED_CONF, Scene, decode_greedy
from dinkdata.events.view import CourtView
from dinkdata.stats.compute import judge_serve
from tests.events.rallies import camera, frame_times, rally_log

CAM = camera()
SIZE = (CAM.image_size.width, CAM.image_size.height)
TIMES = frame_times(8.0)
START, END = 30, 200
HALVES = {"A": "near", "B": "far"}


def rally() -> Rally:
    return rally_log(TIMES, START, END).games[0].rallies[0]


def scene(*, players: bool = True) -> Scene:
    return Scene(CourtView(CAM, SIZE), TIMES, HALVES if players else None, players)  # type: ignore[arg-type]


def at(x: float, y: float, height: float = 0.0) -> tuple[float, float]:
    px = court_to_image(CAM, np.array([[x, y, height]]), video_size=SIZE)[0]
    return float(px[0]), float(px[1])


def hit(frame: int, player: int, where: tuple[float, float]) -> Candidate:
    hitter = [0.0, 0.0, 0.0, 0.0]
    hitter[player - 1] = 1.0
    return Candidate(frame, float(TIMES[frame]), 0.8, 0.0, 0.0, tuple(hitter), at(*where, 2.5))  # type: ignore[arg-type]


def bounce(frame: int, where: tuple[float, float]) -> Candidate:
    return Candidate(frame, float(TIMES[frame]), 0.0, 0.8, 0.0, None, at(*where))


def test_no_serve_candidate_inserts_a_weak_serve_at_the_start():
    decoded = decode_greedy(rally(), [], scene())

    serve = decoded.events[0]
    assert isinstance(serve, Hit) and serve.shot_index == 1
    assert (serve.frame, serve.player, serve.conf) == (START, "p1", INSERTED_CONF)
    assert decoded.conf == rally().conf
    assert decoded.end_reason is None and decoded.end_frame == END


def test_a_return_with_no_serve_bounce_inserts_one_between():
    decoded = decode_greedy(rally(), [hit(40, 1, (14, 44)), hit(80, 3, (5, 0))], scene())

    kinds = [e.type for e in decoded.events]
    assert kinds == ["hit", "bounce", "hit"]
    inserted = decoded.events[1]
    assert isinstance(inserted, Bounce)
    assert 40 < inserted.frame < 80 and inserted.conf == INSERTED_CONF
    assert inserted.image_xy is None and inserted.court_xy is None


def test_a_bounce_on_the_hitters_own_half_ends_the_rally_unreturned():
    candidates = [
        hit(40, 1, (14, 44)),
        bounce(70, (6, 10)),
        hit(85, 3, (5, 0)),
        bounce(100, (8, 12)),  # the return drops on the receivers' own half
        hit(120, 2, (6, 40)),  # anything after the end is left out
    ]
    decoded = decode_greedy(rally(), candidates, scene())

    assert decoded.end_reason == "unreturned"
    assert decoded.events[-1].frame == 100
    assert decoded.end_frame == END and decoded.end_t == TIMES[END]


def test_hits_alternate_teams_and_a_later_hit_before_a_bounce_is_a_volley():
    candidates = [
        hit(40, 1, (14, 44)),
        bounce(70, (6, 10)),
        hit(85, 3, (5, 0)),
        bounce(110, (8, 34)),
        hit(125, 1, (8, 42)),
        hit(150, 4, (12, 16)),
    ]
    decoded = decode_greedy(rally(), candidates, scene())
    hits = [e for e in decoded.events if isinstance(e, Hit)]

    assert [(h.player, h.shot_index, h.volley) for h in hits] == [
        ("p1", 1, False),
        ("p3", 2, False),
        ("p1", 3, False),
        ("p4", 4, True),
    ]


def test_candidates_outside_the_rally_are_ignored():
    candidates = [hit(10, 1, (14, 44)), hit(40, 1, (14, 44)), bounce(END + 5, (6, 10))]
    decoded = decode_greedy(rally(), candidates, scene())

    assert [e.frame for e in decoded.events] == [40]
    assert decoded.end_frame == END


def test_a_bounce_near_a_line_is_a_close_call():
    decoded = decode_greedy(rally(), [hit(40, 1, (14, 44)), bounce(70, (6, 15.05))], scene())
    landing = decoded.events[1]

    assert isinstance(landing, Bounce) and landing.close_call
    clear = decode_greedy(rally(), [hit(40, 1, (14, 44)), bounce(70, (6, 10))], scene())
    assert not clear.events[1].close_call  # type: ignore[union-attr]


def test_a_net_touch_then_a_bounce_nobody_could_place_is_no_end_reason():
    net = Candidate(60, float(TIMES[60]), 0.0, 0.0, 0.8, None, at(10, 22, 1.0))
    unplaced = Candidate(80, float(TIMES[80]), 0.0, 0.8, 0.0, None, None)
    decoded = decode_greedy(rally(), [hit(40, 1, (14, 44)), net, unplaced], scene())
    stopped = decode_greedy(rally(), [hit(40, 1, (14, 44)), net], scene())

    assert decoded.end_reason is None and decoded.events[-1].frame == 80
    assert stopped.end_reason == "net" and stopped.events[-1].frame == 60


def test_the_rally_keeps_a_lower_conf_from_the_rallies_stage():
    doubtful = rally().model_copy(update={"conf": 0.3})
    decoded = decode_greedy(doubtful, [hit(40, 1, (14, 44)), bounce(70, (6, 10))], scene())

    assert decoded.conf == 0.3


def test_a_weak_or_inserted_event_leaves_the_rally_conf_alone():
    """Rally `conf` is the boundary and winner confidence (#187, decision 5). Each event keeps
    its own `conf`, and the stats take the lowest of the rally's and the events an item used."""
    weak_third = replace(hit(130, 1, (12, 30)), p_hit=0.3)
    played = [hit(40, 1, (14, 44)), bounce(70, (6, 10)), hit(90, 3, (5, 0)), bounce(110, (8, 34))]
    decoded = decode_greedy(rally(), [*played, weak_third], scene())

    third = next(e for e in decoded.events if isinstance(e, Hit) and e.shot_index == 3)
    assert third.conf < 0.5
    assert decoded.conf == rally().conf
    item = judge_serve(decoded)
    assert item is not None and item.conf == rally().conf

    inserted = decode_greedy(rally(), [], scene())
    assert inserted.events[0].conf == INSERTED_CONF and inserted.conf == rally().conf
