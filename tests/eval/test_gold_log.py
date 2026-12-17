"""Gold bounces mapped from pixels to feet, and judged in or out."""

import pytest

from dinkdata.eval.gold_log import mapped_gold
from dinkdata.events.place import map_bounces
from dinkdata.stats.compute import compute_stats
from tests.eval.event_logs import camera, edited, events_of, studio_gold, video
from tests.stats.logs import bounce, game_log, hit, net, rally, unseen_bounce


def ins(*rallies: dict) -> list[bool | None]:
    cam = camera()
    mapped = map_bounces(studio_gold(game_log(list(rallies)), cam), cam)
    return [e.in_ for e in events_of(mapped) if e.type == "bounce"]


@pytest.mark.parametrize("setup", ["dtl_low", "dtl_high", "diagonal"])
def test_pixels_become_feet(setup):
    cam = camera(setup)
    truth = game_log([rally(hit("p1", 1), bounce(5, 8), hit("p3", 2), bounce(21, 30))])
    gold = studio_gold(truth, cam)
    mapped = map_bounces(gold, cam)
    points = [e.court_xy for e in events_of(mapped) if e.type == "bounce"]
    assert points[0] == pytest.approx((5, 8))
    assert points[1] == pytest.approx((21, 30))
    assert mapped.camera is not None
    assert (mapped.camera.id, mapped.camera.version) == (cam.camera_id, cam.version)
    assert [e.court_xy for e in events_of(gold) if e.type == "bounce"] == [None, None]


def test_a_bounce_the_camera_did_not_see_stays_null():
    assert ins(rally(hit("p1", 1), unseen_bounce())) == [None]


def test_a_pixel_above_the_horizon_stays_null():
    cam = camera()
    log = edited(
        studio_gold(game_log([rally(hit("p1", 1), bounce(5, 8))]), cam),
        {"e2": {"image_xy": [960.0, 1.0]}},
    )
    (landing,) = [e for e in events_of(map_bounces(log, cam)) if e.type == "bounce"]
    assert (landing.court_xy, landing.in_) == (None, None)


def test_a_serve_must_land_in_its_service_court():
    # p1 serves from the near right, so the box is far and left of x = 10.
    assert ins(
        rally(hit("p1", 1), bounce(5, 8)),
        rally(hit("p1", 1), bounce(15, 8)),
        rally(hit("p1", 1), bounce(5, 18)),
        rally(hit("p1", 1), bounce(15, 8), side="left"),
    ) == [True, False, False, True]


def test_a_return_must_land_on_the_servers_half():
    assert ins(
        rally(hit("p1", 1), bounce(5, 8), hit("p3", 2), bounce(5, 24)),
        rally(hit("p1", 1), bounce(5, 8), hit("p3", 2), bounce(5, 18)),
        rally(hit("p1", 1), unseen_bounce(), hit("p3", 2), bounce(5, 18)),
    ) == [True, True, True, False, None, True]


def test_a_return_hit_before_the_serve_bounced_is_not_in():
    assert ins(rally(hit("p1", 1), hit("p3", 2, volley=True), bounce(5, 36))) == [False]


def test_a_later_shot_must_land_on_the_opponents_half():
    start = (hit("p1", 1), bounce(5, 8), hit("p3", 2), bounce(5, 36))
    assert ins(rally(*start, hit("p1", 3), bounce(5, 18)))[-1] is True
    assert ins(rally(*start, hit("p1", 3), bounce(5, 25)))[-1] is False
    assert ins(rally(*start, hit("p1", 3), bounce(5, -1)))[-1] is False
    assert ins(rally(*start, hit(None, 3), bounce(5, 25)))[-1] is True


def test_a_shot_that_ended_in_the_net_is_not_in():
    start = (hit("p1", 1), unseen_bounce(), hit("p3", 2))
    assert ins(rally(*start, net(), bounce(5, 20), end="net"))[-1] is False
    assert ins(rally(*start, net(), bounce(5, 25)))[-1] is True


def test_a_second_bounce_is_judged_by_the_court_lines():
    start = (hit("p1", 1), bounce(5, 8))
    assert ins(rally(*start, bounce(15, 2), end="double_bounce")) == [True, True]
    assert ins(rally(*start, bounce(5, -3), end="double_bounce")) == [True, False]


def test_stats_run_on_the_mapped_log():
    cam = camera()
    truth = game_log(
        [
            rally(hit("p1", 1), bounce(5, 8), hit("p3", 2), bounce(5, 36), hit("p1", 3), net()),
            rally(hit("p1", 1), bounce(15, 8), winner="B", end="out"),
        ]
    )
    want = compute_stats(truth, "r_synthetic").stats
    got = compute_stats(map_bounces(studio_gold(truth, cam), cam), "r_synthetic").stats
    assert [s for s in got if s.stat != "landing_map"] == [
        s for s in want if s.stat != "landing_map"
    ]


def test_mapped_gold_uses_the_runs_calibration_then_the_latest():
    cam = camera()
    log = game_log([rally(hit("p1", 1), bounce(5, 8))])
    gold = studio_gold(log, cam)
    named = cam.model_copy(update={"version": 1})
    latest = cam.model_copy(update={"version": 3})

    def version(v):
        mapped = mapped_gold(v)
        return mapped.camera.version if mapped and mapped.camera else None

    assert version(video(1, gold, log, named)) == 1
    assert version(video(1, gold, None, latest=latest)) == 3
    assert mapped_gold(video(1, gold, None)) is None
    assert mapped_gold(video(1, None, log, named)) is None
