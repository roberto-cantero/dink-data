"""The marker rows (docs/EVAL.md, "Marker rows"), on synthetic named clicks and tracks."""

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from typing import cast

import numpy as np
import pyarrow as pa
import pytest

from dinkdata.contracts.camera import CameraCalibration
from dinkdata.contracts.common import PlayerId, team_of
from dinkdata.contracts.named_feet import NAMED_FOOT_LABELS, NamedFootLabelRow
from dinkdata.contracts.players import KEYPOINTS, PlayerRow, players_table
from dinkdata.contracts.rallies import RallyLabels
from dinkdata.court.floor import court_to_image
from dinkdata.eval.load import EvalSet, GoldFile, RunFiles, VideoInputs
from dinkdata.eval.marker import (
    METRICS,
    NOT_VISIBLE,
    ON_RIGHT_PLAYER,
    REACH_FT,
    STAGE,
    marker_notes,
    score_marker,
)
from dinkdata.eval.match import TimeSpan
from dinkdata.eval.missed import missed_notes
from dinkdata.highlights.markers import ANKLE_HEIGHT_FT
from dinkdata.players.foot import L_ANKLE, R_ANKLE
from dinkdata.studio import rally
from tests.eval.event_logs import camera

CAM = camera("dtl_high")
IDS: tuple[PlayerId, ...] = ("p1", "p2", "p3", "p4")
Point = tuple[float, float]
Entry = Point | str
"""A court point the labeller clicked, SKY, or "hidden" or "out_of_frame"."""
SKY = "sky"
"""A pixel at the top of the picture, above the horizon, which no floor point maps to."""
SPOTS: dict[str, Point] = {
    "p1": (5.0, 2.0),
    "p2": (15.0, 2.0),
    "p3": (5.0, 42.0),
    "p4": (15.0, 42.0),
}
GAMES = ((0.0, 5.0), (5.5, 10.0))
"""Gold game spans in seconds. Frame f is at f / 100 s, so game 1 holds frames 0 to 500."""


def pixel(point: Point | str, cam: CameraCalibration = CAM) -> Point:
    if point == SKY:
        return cam.image_size.width / 2, 0.0
    assert not isinstance(point, str)
    size = (cam.image_size.width, cam.image_size.height)
    x, y = court_to_image(cam, np.array([point]), video_size=size)[0].tolist()
    return x, y


def clicks(frames: Mapping[int, Mapping[str, Entry]], cam: CameraCalibration = CAM) -> pa.Table:
    rows = []
    for frame, entries in sorted(frames.items()):
        for pid, entry in sorted(entries.items()):
            if isinstance(entry, str) and entry != SKY:
                x = y = None
                status = entry
            else:
                x, y = pixel(entry, cam)
                status = "visible"
            rows.append(
                NamedFootLabelRow.model_validate(
                    {
                        "frame": frame,
                        "t": frame / 100,
                        "player_id": pid,
                        "x": x,
                        "y": y,
                        "status": status,
                        "split": "dev",
                    }
                )  # fmt: skip
            )
    return NAMED_FOOT_LABELS.table(rows)


def tracks(frames: Mapping[int, Mapping[str, Point | str]]) -> pa.Table:
    """A players table: on each frame, one track per player id, whose box's bottom centre (its
    foot point, as the keypoints are missing) is the pixel of the court point or SKY."""
    rows = []
    for frame, points in sorted(frames.items()):
        for track, (pid, point) in enumerate(sorted(points.items()), start=1):
            x, y = pixel(point)
            rows.append(
                PlayerRow(
                    frame=frame,
                    t=frame / 100,
                    player_id=cast(PlayerId, pid),
                    track_id=track,
                    team=team_of(cast(PlayerId, pid)),
                    box=(x - 5, y - 40, x + 5, y),
                    keypoints=[(0.0, 0.0, 0.0)] * KEYPOINTS,
                    foot_court=None,
                    estimated_foot=False,
                    conf=0.9,
                    foot_conf=None,
                )
            )
    return players_table(rows)


def gold_games(spans=GAMES) -> RallyLabels:
    marks = rally.Marks.model_validate(
        {
            "games": [
                {"start_t": a, "end_t": b, "finished": False, "target": 11} for a, b in spans
            ],
            "rallies": [
                {"t": a + 0.1, "end_t": b - 0.1, "server": "p1", "side": "right", "winner": "A"}
                for a, b in spans
            ],
        }
    )
    return rally.to_labels(marks, "v_5eed00000000e001", "marti")


def video(
    n: int,
    gold: pa.Table | None,
    players: pa.Table | None,
    cam: CameraCalibration | None = CAM,
    setup: str = "dtl_high",
    games: RallyLabels | None = None,
) -> VideoInputs:
    video_id = f"v_5eed00000000e{n:03d}"
    labels = games or gold_games()
    return VideoInputs(
        video_id=video_id,
        camera_id=CAM.camera_id,
        setup=setup,  # type: ignore[arg-type]
        run=RunFiles(players=players),
        gold_events=None,
        gold_rallies=GoldFile("gold-rallies", video_id, "marti", 1, labels),
        gold_ball=None,
        camera=cam,
        gold_named_feet=None
        if gold is None
        else GoldFile("named_feet", video_id, "marti", 1, gold),
    )


def eval_set(*videos: VideoInputs) -> EvalSet:
    return EvalSet(run_id="r_synthetic", split="dev", videos=list(videos))


def table(rows, setup="all"):
    """metric: (value, n), or the status and reason when the row isn't ok."""
    return {
        r.metric: (r.value, r.n) if r.status == "ok" else (r.status, r.reason)
        for r in rows
        if r.setup == setup
    }


def moved(point: Point, dx: float) -> Point:
    return point[0] + dx, point[1]


def everyone(frames=(10, 20, 30, 40)) -> dict[int, Mapping[str, Entry]]:
    return {f: dict(SPOTS) for f in frames}


def test_a_marker_on_every_player_is_always_right():
    rows = score_marker(eval_set(video(1, clicks(everyone()), tracks(everyone()))))
    assert table(rows)[ON_RIGHT_PLAYER] == (1.0, 16)
    assert table(rows)[NOT_VISIBLE] == (0.0, 16)
    assert {r.stage for r in rows} == {STAGE}


def test_a_marker_is_judged_on_the_floor_below_the_ankles():
    """Read as floor points, the far players' ankles on a low camera would miss the 3 ft reach."""
    low = camera("dtl_low")
    size = (low.image_size.width, low.image_size.height)
    rows = []
    for track, (pid, (x, y)) in enumerate(sorted(SPOTS.items()), start=1):
        ankle = court_to_image(low, np.array([(x, y, ANKLE_HEIGHT_FT)]), video_size=size)[0]
        u, v = ankle.tolist()
        keypoints = [(0.0, 0.0, 0.0)] * KEYPOINTS
        keypoints[L_ANKLE] = keypoints[R_ANKLE] = (u, v, 0.9)
        rows.append(
            PlayerRow(
                frame=10,
                t=0.1,
                player_id=cast(PlayerId, pid),
                track_id=track,
                team=team_of(cast(PlayerId, pid)),
                box=(u - 5, v - 40, u + 5, v + 2),
                keypoints=keypoints,
                foot_court=None,
                estimated_foot=False,
                conf=0.9,
                foot_conf=None,
            )
        )
    gold = clicks(everyone((10,)), low)
    v1 = video(1, gold, players_table(rows), cam=low, setup="dtl_low")
    assert table(score_marker(eval_set(v1)))[ON_RIGHT_PLAYER] == (1.0, 4)


def test_a_naming_swap_that_lasts_the_whole_game_is_still_right():
    swapped = {f: {"p1": SPOTS["p2"], "p2": SPOTS["p1"], "p3": SPOTS["p4"], "p4": SPOTS["p3"]}
               for f in (10, 20, 30, 40)}  # fmt: skip
    rows = score_marker(eval_set(video(1, clicks(everyone()), tracks(swapped))))
    assert table(rows)[ON_RIGHT_PLAYER] == (1.0, 16)


def test_an_id_switch_mid_game_fails_the_frames_after_it():
    run = everyone()
    run[40] = {**SPOTS, "p1": SPOTS["p2"], "p2": SPOTS["p1"]}
    rows = score_marker(eval_set(video(1, clicks(everyone()), tracks(run))))
    assert table(rows)[ON_RIGHT_PLAYER] == (14 / 16, 16)


def test_each_game_pairs_ids_on_its_own():
    frames = (10, 20, 600, 700)
    run = everyone(frames)
    for f in (600, 700):
        run[f] = {**SPOTS, "p1": SPOTS["p2"], "p2": SPOTS["p1"]}
    rows = score_marker(eval_set(video(1, clicks(everyone(frames)), tracks(run))))
    assert table(rows)[ON_RIGHT_PLAYER] == (1.0, 16)


@pytest.mark.parametrize(("dx", "right"), [(REACH_FT - 0.1, True), (REACH_FT + 0.1, False)])
def test_the_marker_is_on_a_player_within_the_reach(dx, right):
    run = everyone()
    run[40] = {**SPOTS, "p3": moved(SPOTS["p3"], dx)}
    rows = score_marker(eval_set(video(1, clicks(everyone()), tracks(run))))
    assert table(rows)[ON_RIGHT_PLAYER] == ((16 if right else 15) / 16, 16)


def test_a_marker_nearer_another_player_is_on_them():
    gold = everyone()
    gold[40] = {**SPOTS, "p2": moved(SPOTS["p1"], 2.5)}
    run = everyone()
    run[40] = {**SPOTS, "p1": moved(SPOTS["p1"], 2.0), "p2": moved(SPOTS["p1"], 2.5)}
    rows = score_marker(eval_set(video(1, clicks(gold), tracks(run))))
    assert table(rows)[ON_RIGHT_PLAYER] == (15 / 16, 16)


def test_a_hidden_or_out_of_frame_player_is_left_out_and_counted():
    gold = everyone()
    gold[40] = {**SPOTS, "p3": "hidden", "p4": "out_of_frame"}
    rows = score_marker(eval_set(video(1, clicks(gold), tracks(everyone()))))
    assert table(rows)[ON_RIGHT_PLAYER] == (1.0, 14)
    assert table(rows)[NOT_VISIBLE] == (2 / 16, 16)


def test_a_marker_held_from_an_old_row_fails_once_the_player_moves_away():
    run = everyone((10, 20, 30))
    run[40] = {k: v for k, v in SPOTS.items() if k != "p4"}
    gold = everyone()
    gold[40] = {**SPOTS, "p4": moved(SPOTS["p4"], -6.0)}
    rows = score_marker(eval_set(video(1, clicks(gold), tracks(run))))
    assert table(rows)[ON_RIGHT_PLAYER] == (15 / 16, 16)


def test_a_player_the_run_never_names_has_no_marker_and_fails():
    run = {f: {k: v for k, v in SPOTS.items() if k != "p4"} for f in (10, 20, 30, 40)}
    rows = score_marker(eval_set(video(1, clicks(everyone()), tracks(run))))
    assert table(rows)[ON_RIGHT_PLAYER] == (12 / 16, 16)


def test_a_marker_the_floor_mapping_cant_place_fails():
    run = everyone()
    run[40] = {**SPOTS, "p2": SKY}
    rows = score_marker(eval_set(video(1, clicks(everyone()), tracks(run))))
    assert table(rows)[ON_RIGHT_PLAYER] == (15 / 16, 16)


def test_a_click_the_calibration_cant_place_is_left_out_and_noted():
    gold = everyone()
    gold[40] = {**SPOTS, "p2": SKY}
    v = video(1, clicks(gold), tracks(everyone()))
    assert table(score_marker(eval_set(v)))[ON_RIGHT_PLAYER] == (1.0, 15)
    assert marker_notes(eval_set(v)) == [
        f"{v.video_id} has 1 named foot click its calibration can't place on the court. "
        "The marker row leaves it out."
    ]


def test_unfinished_frames_and_frames_outside_every_gold_game_are_left_out():
    gold = everyone((10, 20))
    gold[30] = {k: v for k, v in SPOTS.items() if k != "p4"}
    gold[520] = dict(SPOTS)  # between the two gold games
    v = video(1, clicks(gold), tracks(everyone((10, 20, 30, 520))))
    rows = score_marker(eval_set(v))
    assert table(rows)[ON_RIGHT_PLAYER] == (1.0, 8)
    assert table(rows)[NOT_VISIBLE] == (0.0, 8)
    assert marker_notes(eval_set(v)) == [
        f"{v.video_id} has 1 finished named foot click frame outside every gold game. The "
        "marker rows leave it out."
    ]


def test_intervals_resample_videos_and_setups_split():
    good = video(1, clicks(everyone()), tracks(everyone()), setup="dtl_high")
    run = {f: {k: v for k, v in SPOTS.items() if k != "p4"} for f in (10, 20, 30, 40)}
    bad = video(2, clicks(everyone()), tracks(run), setup="diagonal")
    rows = score_marker(eval_set(good, bad))
    assert table(rows)[ON_RIGHT_PLAYER] == (28 / 32, 32)
    assert table(rows, "dtl_high")[ON_RIGHT_PLAYER] == (1.0, 16)
    assert table(rows, "diagonal")[ON_RIGHT_PLAYER] == (0.75, 16)
    whole = next(r for r in rows if r.metric == ON_RIGHT_PLAYER and r.setup == "all")
    assert (whole.lo, whole.hi) == (0.75, 1.0)


def test_no_named_clicks_on_the_split_is_not_measured():
    rows = score_marker(eval_set(video(1, None, tracks(everyone()))))
    assert table(rows) == {
        ON_RIGHT_PLAYER: ("not_measured", "no video of the split has named foot clicks"),
        NOT_VISIBLE: ("not_measured", "no video of the split has named foot clicks"),
    }


def test_no_finished_frame_in_a_gold_game_is_not_measured():
    gold = {10: {k: v for k, v in SPOTS.items() if k != "p4"}}
    rows = score_marker(eval_set(video(1, clicks(gold), tracks(everyone()))))
    reason = "no finished named foot click frame is inside a gold game"
    assert table(rows) == {
        ON_RIGHT_PLAYER: ("not_measured", reason),
        NOT_VISIBLE: ("not_measured", reason),
    }


def test_no_players_parquet_anywhere_is_not_run_but_the_share_not_visible_has_a_value():
    rows = score_marker(eval_set(video(1, clicks(everyone()), None)))
    assert table(rows)[ON_RIGHT_PLAYER] == ("not_run", "the run has no players.parquet")
    assert table(rows)[NOT_VISIBLE] == (0.0, 16)


def test_a_clicked_video_the_run_skipped_counts_as_all_failed():
    es = eval_set(
        video(1, clicks(everyone()), tracks(everyone())), video(2, clicks(everyone()), None)
    )
    assert table(score_marker(es))[ON_RIGHT_PLAYER] == (0.5, 32)
    assert any(
        "has named foot clicks but no players.parquet in the run" in note
        for note in missed_notes(es)
    )


def test_a_skipped_video_counts_only_the_clicks_its_calibration_places():
    gold = everyone()
    gold[40] = {**SPOTS, "p2": SKY}
    es = eval_set(video(1, clicks(everyone()), tracks(everyone())), video(2, clicks(gold), None))
    assert table(score_marker(es))[ON_RIGHT_PLAYER] == (16 / 31, 31)


def test_a_skipped_video_with_no_calibration_counts_every_visible_click_as_failed():
    v2 = video(2, clicks(everyone()), None, cam=None)
    es = eval_set(video(1, clicks(everyone()), tracks(everyone())), v2)
    assert table(score_marker(es))[ON_RIGHT_PLAYER] == (0.5, 32)


def test_a_skipped_video_places_its_clicks_with_the_cameras_latest_calibration():
    gold = everyone()
    gold[40] = {**SPOTS, "p2": SKY}
    v2 = replace(video(2, clicks(gold), None, cam=None), fallback_camera=CAM)
    es = eval_set(video(1, clicks(everyone()), tracks(everyone())), v2)
    assert table(score_marker(es))[ON_RIGHT_PLAYER] == (16 / 31, 31)


@dataclass(frozen=True)
class TwoLabellers(VideoInputs):
    """Event gold and rally gold marked the first game with edges 0.05 s apart."""

    @property
    def rally_gold_spans(self) -> list[TimeSpan]:
        return [TimeSpan(0.0, 0.35), TimeSpan(0.05, 5.0)]


def test_overlapping_gold_spans_are_one_game():
    run = everyone()
    run[40] = {**SPOTS, "p1": SPOTS["p2"], "p2": SPOTS["p1"]}
    base = video(1, clicks(everyone()), tracks(run))
    v = TwoLabellers(**{f.name: getattr(base, f.name) for f in fields(VideoInputs)})
    assert table(score_marker(eval_set(v)))[ON_RIGHT_PLAYER] == (14 / 16, 16)


def test_a_clicked_video_whose_run_names_no_calibration_is_left_out_and_noted():
    v2 = video(2, clicks(everyone()), tracks(everyone()), cam=None)
    es = eval_set(video(1, clicks(everyone()), tracks(everyone())), v2)
    assert table(score_marker(es))[ON_RIGHT_PLAYER] == (1.0, 16)
    assert table(score_marker(es))[NOT_VISIBLE] == (0.0, 32)
    assert (
        f"{v2.video_id} has named foot clicks, but its events.json names no calibration. "
        "The marker row leaves it out." in marker_notes(es)
    )


def test_only_uncalibrated_clicked_videos_is_not_measured():
    rows = score_marker(eval_set(video(1, clicks(everyone()), tracks(everyone()), cam=None)))
    assert table(rows)[ON_RIGHT_PLAYER] == (
        "not_measured",
        "no video with named foot clicks has a calibration in its events.json",
    )


def test_the_metrics_say_which_way_is_better():
    better = {m.name: m.better for m in METRICS}
    assert better == {ON_RIGHT_PLAYER: "higher", NOT_VISIBLE: "information"}
    assert {m.gold for m in METRICS} == {("named_feet",)}
