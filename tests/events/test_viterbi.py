"""The Viterbi decoder on hand-written rallies.

p1 and p2 play at the near end and p3 and p4 at the far end, and p1 serves from the right.
"""

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pytest

from dinkdata.contracts.events import Bounce, Hit
from dinkdata.contracts.game_log import Rally
from dinkdata.court.floor import court_to_image
from dinkdata.events.candidate import Candidate
from dinkdata.events.decode import INSERTED_CONF, Scene
from dinkdata.events.view import CourtView
from dinkdata.events.viterbi import WEIGHTS, read_rally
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


def decode_viterbi(rally: Rally, candidates: Sequence[Candidate], scene: Scene) -> Rally:
    return read_rally(rally, candidates, scene).rally


def at(x: float, y: float, height: float = 0.0) -> tuple[float, float]:
    px = court_to_image(CAM, np.array([[x, y, height]]), video_size=SIZE)[0]
    return float(px[0]), float(px[1])


def hit(frame: int, player: int, where: tuple[float, float]) -> Candidate:
    hitter = [0.0, 0.0, 0.0, 0.0]
    hitter[player - 1] = 1.0
    return Candidate(frame, float(TIMES[frame]), 0.8, 0.0, 0.0, tuple(hitter), at(*where, 2.5))  # type: ignore[arg-type]


def bounce(frame: int, where: tuple[float, float]) -> Candidate:
    return Candidate(frame, float(TIMES[frame]), 0.0, 0.8, 0.0, None, at(*where))


SERVE = hit(35, 1, (14, 44))
SERVE_LANDS = bounce(65, (6, 8))
RETURN = hit(75, 3, (5, 0))
RETURN_LANDS = bounce(105, (8, 36))
THIRD = hit(115, 1, (8, 42))
OPENING = [SERVE, SERVE_LANDS, RETURN, RETURN_LANDS, THIRD]


def net(frame: int, p: float = 0.8) -> Candidate:
    return Candidate(frame, float(TIMES[frame]), 0.0, 0.0, p, None, at(10, 22, 1.0))


def shots(decoded: Rally) -> list[tuple[int, str | None, int]]:
    return [(e.frame, e.player, e.shot_index) for e in decoded.events if isinstance(e, Hit)]


def kinds(decoded: Rally) -> list[str]:
    return [e.type for e in decoded.events]


def late(start: int) -> Rally:
    """The rally as a run that starts at `start` found it."""
    return rally().model_copy(update={"start_frame": start, "start_t": float(TIMES[start])})


def inserted(decoded: Rally) -> list[str]:
    return [e.type for e in decoded.events if e.conf == INSERTED_CONF]


def test_a_whole_rally_is_followed_to_its_double_bounce():
    fourth = [
        bounce(135, (12, 10)),
        hit(145, 4, (12, 6)),
        bounce(165, (4, 33)),
        bounce(180, (3, 40)),
    ]
    decoded = decode_viterbi(rally(), [*OPENING, *fourth], scene())

    assert shots(decoded) == [(35, "p1", 1), (75, "p3", 2), (115, "p1", 3), (145, "p4", 4)]
    assert not inserted(decoded)
    assert decoded.end_reason == "double_bounce" and decoded.events[-1].frame == 180


def test_a_late_start_makes_the_first_hit_the_return():
    """The run starts after the serve, so the first hit is p3's. The serve is added, unsure."""
    decoded = decode_viterbi(late(50), OPENING, scene())

    assert shots(decoded) == [(50, "p1", 1), (75, "p3", 2), (115, "p1", 3)]
    assert inserted(decoded) == ["hit"]
    assert decoded.start_frame == 50, "the rally's times are #322's to move"


def test_a_start_after_the_serves_bounce_adds_the_serve_and_its_bounce():
    """The fourth shot settles it. Without one, the third shot reads as the serve (#325)."""
    fourth = [bounce(135, (12, 10)), hit(145, 4, (12, 6))]
    decoded = decode_viterbi(late(70), [*OPENING, *fourth], scene())

    assert shots(decoded) == [(70, "p1", 1), (75, "p3", 2), (115, "p1", 3), (145, "p4", 4)]
    assert inserted(decoded) == ["hit", "bounce"]


def test_a_serve_the_spotter_missed_is_added():
    decoded = decode_viterbi(rally(), OPENING[1:], scene())

    assert shots(decoded) == [(START, "p1", 1), (75, "p3", 2), (115, "p1", 3)]
    assert inserted(decoded) == ["hit"]


def test_a_missing_hit_is_added_so_the_teams_stay_right():
    """The third shot is missing between the return's bounce and one on the receivers' half."""
    after = [
        bounce(135, (12, 10)),
        hit(145, 4, (12, 6)),
        bounce(170, (4, 33)),
        hit(180, 2, (5, 42)),
    ]
    decoded = decode_viterbi(rally(), [*OPENING[:4], *after], scene())

    hits = [e for e in decoded.events if isinstance(e, Hit)]
    assert [h.shot_index for h in hits] == [1, 2, 3, 4, 5]
    assert [h.player for h in hits if h.shot_index != 3] == ["p1", "p3", "p4", "p2"]
    third = hits[2]
    assert third.player is None and third.conf == INSERTED_CONF
    assert 105 < third.frame < 135


def test_a_missing_serve_bounce_is_added():
    decoded = decode_viterbi(rally(), [SERVE, RETURN, RETURN_LANDS, THIRD], scene())

    assert kinds(decoded) == ["hit", "bounce", "hit", "bounce", "hit"]
    landing = decoded.events[1]
    assert isinstance(landing, Bounce) and landing.conf == INSERTED_CONF
    assert 35 < landing.frame < 75
    assert landing.image_xy is None and landing.court_xy is None


def test_a_volleyed_return_needs_no_bounce():
    """p2 hits 0.4 s after the return, too soon for a bounce in between."""
    volley = hit(87, 2, (6, 30))
    after = [bounce(110, (12, 10)), hit(120, 4, (12, 6))]
    decoded = decode_viterbi(rally(), [*OPENING[:3], volley, *after], scene())

    assert shots(decoded) == [(35, "p1", 1), (75, "p3", 2), (87, "p2", 3), (120, "p4", 4)]
    assert not inserted(decoded)
    third = next(e for e in decoded.events if e.frame == 87)
    assert isinstance(third, Hit) and third.volley


def test_a_later_hit_before_a_bounce_is_a_volley():
    decoded = decode_viterbi(rally(), [*OPENING, hit(140, 4, (12, 16))], scene())
    hits = [e for e in decoded.events if isinstance(e, Hit)]

    assert [(h.player, h.volley) for h in hits] == [
        ("p1", False),
        ("p3", False),
        ("p1", False),
        ("p4", True),
    ]


def test_a_net_cord_that_goes_over_plays_on():
    cord = [net(50), SERVE_LANDS, RETURN, RETURN_LANDS, THIRD]
    decoded = decode_viterbi(rally(), [SERVE, *cord], scene())

    assert kinds(decoded) == ["hit", "net", "bounce", "hit", "bounce", "hit"]
    assert decoded.end_reason is None


@pytest.mark.parametrize(
    ("end", "reason", "deciding", "winner"),
    [
        ([net(130)], "net", 130, "B"),
        ([net(130), bounce(140, (9, 25))], "net", 130, "B"),
        ([bounce(145, (12, -6))], "out", 145, "B"),
        ([bounce(130, (9, 33))], "unreturned", 130, "B"),
        ([bounce(140, (12, 10)), bounce(160, (13, 3))], "double_bounce", 160, "A"),
    ],
    ids=["net", "net then own floor", "out", "unreturned", "double bounce"],
)
def test_each_end_reason_and_the_balls_winner(end, reason, deciding, winner):
    """p1 hits the third shot, and what follows decides."""
    reading = read_rally(rally(), [*OPENING, *end], scene())

    assert reading.rally.end_reason == reason
    assert reading.rally.events[-1].frame == deciding
    assert reading.winner is not None
    assert reading.winner.team == winner and 0.5 < reading.winner.conf <= 1


def test_a_net_touch_then_a_bounce_nobody_could_place_reads_as_the_net():
    """A ball that goes over after the net is rare, so without play going on `net` is likelier."""
    unplaced = replace(bounce(145, (9, 25)), xy=None)
    reading = read_rally(rally(), [*OPENING, net(130), unplaced], scene())

    assert reading.rally.events[-1].frame == 130
    assert reading.rally.end_reason == "net"


@pytest.mark.parametrize(
    ("before", "where", "close"),
    [
        ([SERVE], (6, 15.05), True),
        ([SERVE], (6, 10), False),
        (OPENING, (12, 15.05), False),
        (OPENING, (19.95, 10), True),
    ],
    ids=["serve at the kitchen", "serve inside", "third at the kitchen", "third at the sideline"],
)
def test_a_bounce_near_a_line_that_decides_it_is_a_close_call(before, where, close):
    """The kitchen line decides a serve, and only the outer lines a later shot."""
    landing = decode_viterbi(rally(), [*before, bounce(145, where)], scene()).events[-1]

    assert isinstance(landing, Bounce) and landing.frame == 145
    assert landing.close_call is close


def test_nothing_after_the_end_is_kept():
    after = [bounce(145, (12, -6)), bounce(155, (12, -9)), hit(190, 3, (12, -10))]
    decoded = decode_viterbi(rally(), [*OPENING, *after], scene())

    assert decoded.end_reason == "out" and decoded.events[-1].frame == 145


def test_a_serve_in_the_wrong_box_is_out():
    decoded = decode_viterbi(rally(), [SERVE, bounce(65, (15, 8))], scene())

    assert decoded.end_reason == "out" and decoded.events[-1].frame == 65


@pytest.mark.parametrize(
    "played",
    [OPENING, [*OPENING, bounce(140, (12, 10))]],
    ids=["ball lost after a hit, as when it hits a player", "play stops on a ball that was in"],
)
def test_an_end_nobody_saw_has_no_reason_and_no_winner(played):
    reading = read_rally(rally(), played, scene())

    assert len(reading.rally.events) == len(played)
    assert reading.rally.end_reason is None and reading.winner is None


def test_an_end_on_the_line_has_no_reason_and_no_winner():
    """The last bounce is on the baseline, so in and out are as likely."""
    reading = read_rally(rally(), [*OPENING, bounce(145, (12, 0.0))], scene())

    assert reading.rally.events[-1].frame == 145
    assert reading.rally.end_reason is None and reading.winner is None


def test_an_end_reason_below_the_sure_setting_stays_null():
    """The last bounce is 3 inches past the baseline, so `out` is likeliest without being sure. The
    ball's winner is at least as likely as the end reason, so a limit just above it refuses both."""
    played = [*OPENING, bounce(145, (12, -0.25))]
    likeliest = read_rally(rally(), played, scene(), replace(WEIGHTS, sure=0.0))
    assert likeliest.rally.end_reason == "out" and likeliest.winner is not None

    above = replace(WEIGHTS, sure=likeliest.winner.conf + 0.01)
    unsure = read_rally(rally(), played, scene(), above)

    assert unsure.rally.end_reason is None and unsure.winner is None
    assert unsure.rally.events == likeliest.rally.events, "only the end is left open"


def test_a_sure_end_with_either_team_hitting_last_names_no_winner():
    """The ball surely ends in the net, but the shot before may be the added return or p1's, and
    nobody was seen at the ball."""
    unclear = replace(hit(140, 1, (10, 22)), hitter=None, p_hit=0.4)
    winners = []
    for p_hit in np.linspace(0.15, 0.9, 16):
        last = replace(unclear, p_hit=float(p_hit))
        winners.append(read_rally(rally(), [*OPENING, last, net(155, 0.95)], scene()).winner)

    assert None in winners, "somewhere between, neither team is likely enough"
    assert all(won.conf >= WEIGHTS.sure for won in winners if won is not None)


def test_no_hit_is_added_where_nobody_had_time_for_one():
    """The serve was before the rally's start. Its bounce and a false one are 4 frames apart, and
    the false one is on the servers' half, as a return's would be."""
    false = replace(bounce(69, (8, 36)), p_bounce=0.95)
    decoded = decode_viterbi(late(50), [bounce(65, (6, 8)), false], scene())

    assert [e.shot_index for e in decoded.events if isinstance(e, Hit)] == [1]


def test_a_later_event_shows_that_a_weak_one_was_wrong():
    """A second bounce by its probability alone would end the rally. The play goes on, so it
    wasn't one."""
    false = replace(bounce(110, (8, 38)), p_bounce=0.6)
    after = [THIRD, bounce(135, (12, 10)), hit(145, 4, (12, 6)), bounce(170, (4, 33))]
    decoded = decode_viterbi(rally(), [*OPENING[:4], false, *after], scene())

    assert shots(decoded) == [(35, "p1", 1), (75, "p3", 2), (115, "p1", 3), (145, "p4", 4)]
    assert 110 not in [e.frame for e in decoded.events]


@pytest.mark.parametrize(
    "candidates",
    [[], [replace(hit(k, 1 + k % 4, (9, 20)), p_hit=0.06) for k in range(40, 190, 15)]],
    ids=["nothing seen", "only noise"],
)
def test_a_rally_that_cant_be_read_has_an_unsure_serve_and_no_end(candidates):
    reading = read_rally(rally(), candidates, scene())

    (serve,) = reading.rally.events
    assert isinstance(serve, Hit)
    assert (serve.frame, serve.player, serve.conf) == (START, "p1", INSERTED_CONF)
    assert reading.rally.end_reason is None and reading.winner is None
    assert reading.rally.conf == rally().conf


def test_candidates_outside_the_rally_are_ignored():
    outside = [hit(10, 1, (14, 44)), *OPENING, bounce(END + 5, (12, 10))]
    assert decode_viterbi(rally(), outside, scene()) == decode_viterbi(rally(), OPENING, scene())


def test_without_players_the_bounces_show_who_plays_where():
    """No hitter and no halves: only one way round makes the serve and the return land over the
    net."""
    ending = [bounce(140, (12, 10)), bounce(160, (13, 3))]
    blind = [replace(c, hitter=None) for c in [*OPENING, *ending]]
    reading = read_rally(rally(), blind, scene(players=False))

    assert [p for _, p, _ in shots(reading.rally)] == [None, None, None]
    assert reading.rally.end_reason == "double_bounce"
    assert reading.winner is not None and reading.winner.team == "A"


def test_without_a_camera_only_the_net_ends_a_rally():
    blind = Scene(CourtView(None, SIZE), TIMES, None, True)
    ending = [bounce(140, (12, 10)), bounce(160, (13, 3))]

    twice = read_rally(rally(), [*OPENING, *ending], blind)
    assert twice.rally.end_reason is None and twice.winner is None
    assert all(e.court_xy is None for e in twice.rally.events if isinstance(e, Bounce))
    assert read_rally(rally(), [*OPENING, net(130)], blind).rally.end_reason == "net"


def test_only_events_and_end_reason_change_and_a_second_pass_agrees():
    before = rally()
    once = decode_viterbi(before, [*OPENING, net(130)], scene())
    unread = {"events", "end_reason"}

    assert once.model_dump(exclude=unread) == before.model_dump(exclude=unread)
    assert decode_viterbi(once, [*OPENING, net(130)], scene()) == once


def test_a_weak_event_leaves_the_rally_conf_alone():
    """Rally `conf` is the boundary and winner confidence (#187, decision 5). Each event keeps
    its own `conf`. A serve in the stats takes `serve.conf` and its events' (#272)."""
    doubtful = rally().model_copy(update={"conf": 0.7})
    decoded = decode_viterbi(doubtful, [*OPENING[:4], replace(THIRD, p_hit=0.3)], scene())

    assert decoded.events[-1].conf == pytest.approx(0.3)
    assert decoded.conf == 0.7
    item = judge_serve(decoded)
    assert item is not None and item.conf == decoded.serve.conf == 0.8


def _weak(rng: np.random.Generator) -> tuple[float, float, float]:
    a, b, c = rng.uniform(0, 0.1, 3).tolist()
    return a, b, c


def test_a_long_rally_with_noise_between_is_read_quickly_and_in_order():
    rng = np.random.default_rng(5)
    noise = [
        Candidate(k, float(TIMES[k]), *_weak(rng), None, at(10, 20))
        for k in range(32, 198, 5)
        if all(abs(k - c.frame) > 2 for c in OPENING)
    ]
    mixed = sorted([*OPENING, *noise], key=lambda c: c.frame)
    decoded = decode_viterbi(rally(), mixed, scene())

    assert [e.frame for e in decoded.events] == [c.frame for c in OPENING]
