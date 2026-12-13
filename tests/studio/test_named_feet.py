"""Named foot mode's logic: which rally frames to click, who serves there, and clicks to and from
named_foot_labels (synthetic)."""

import pytest
from pydantic import ValidationError

from dinkdata.contracts.named_feet import NAMED_FOOT_LABELS
from dinkdata.contracts.rallies import RallyLabels
from dinkdata.studio import named_feet, rally
from dinkdata.studio.feet import NothingToSave, nearest_frame

VIDEO_ID = "v_5eed00000000e119"

# Frame times with a gap at 1.0 to 1.2 s, like dropped frames: frame / fps never gives them.
TIMES = [round(i * 0.1, 3) for i in range(10)] + [round(1.3 + i * 0.1, 3) for i in range(90)]


def gold(
    rallies: list[tuple[float, float]], *, replays: frozenset[int] = frozenset()
) -> RallyLabels:
    servers = ["p1", "p3", "p2", "p4"]
    marks = rally.Marks.model_validate(
        {
            "games": [{"start_t": 0.0, "end_t": 10.0, "finished": False, "target": 11}],
            "rallies": [
                {
                    "t": start,
                    "end_t": end,
                    "server": servers[i % 4],
                    "side": "right",
                    "replay": i in replays,
                    "winner": None if i in replays else "A",
                }
                for i, (start, end) in enumerate(rallies)
            ],
        }
    )
    return rally.to_labels(marks, VIDEO_ID, "marti")


def two_games() -> RallyLabels:
    marks = rally.Marks.model_validate(
        {
            "games": [
                {"start_t": 0.0, "end_t": 4.0, "finished": False, "target": 11},
                {"start_t": 4.5, "end_t": 9.5, "finished": False, "target": 11},
            ],
            "rallies": [
                {"t": 1.5, "end_t": 3.0, "server": "p1", "side": "right", "winner": "A"},
                {"t": 5.0, "end_t": 7.0, "server": "p3", "side": "left", "winner": "B"},
            ],
        }
    )
    return rally.to_labels(marks, VIDEO_ID, "marti")


def named(player: str, x: float | None = None, y: float | None = None, status: str = "visible"):
    return named_feet.NamedFoot.model_validate(
        {"player_id": player, "status": status, "x": x, "y": y}
    )


def four(frame: int) -> named_feet.FrameMarks:
    return named_feet.FrameMarks(
        frame=frame,
        feet=[
            named("p3", 30, 40),
            named("p1", 10, 20),
            named("p2", status="hidden"),
            named("p4", status="out_of_frame"),
        ],
    )


def test_frames_are_evenly_spaced_in_rally_time_by_timestamp():
    # 4 s of rally time, 4 frames: 0.5, 1.5, 2.5 and 3.5 s into it, so 2.5, 5.5, 6.5 and 7.5 s.
    chosen = named_feet.plan(gold([(2.0, 3.0), (5.0, 8.0)]), TIMES, count=4)
    assert chosen == [nearest_frame(TIMES, t) for t in (2.5, 5.5, 6.5, 7.5)]


def test_a_longer_rally_gets_more_frames():
    chosen = named_feet.plan(gold([(2.0, 3.0), (5.0, 8.0)]), TIMES, count=4)
    assert sum(TIMES[f] > 4.0 for f in chosen) == 3


def test_replays_are_left_out():
    chosen = named_feet.plan(gold([(2.0, 3.0), (5.0, 8.0)], replays=frozenset({1})), TIMES, count=4)
    assert all(2.0 <= TIMES[f] <= 3.0 for f in chosen)


def test_frames_inside_the_dropped_gap_snap_by_timestamp():
    # The middle of 0.8 to 1.6 s is 1.2, inside the gap: the nearest frame time is 1.3, index 10,
    # not 12 as 1.2 * 10 would say.
    assert named_feet.plan(gold([(0.8, 1.6)]), TIMES, count=1) == [TIMES.index(1.3)]


def test_two_points_on_one_frame_give_it_once_in_time_order():
    chosen = named_feet.plan(gold([(2.0, 2.02)]), TIMES, count=5)
    assert chosen == [nearest_frame(TIMES, 2.01)]


def test_no_rally_time_plans_nothing():
    assert named_feet.plan(gold([(2.0, 3.0)], replays=frozenset({0})), TIMES, count=4) == []


def test_each_frame_knows_its_rallys_server_and_its_game():
    labels = two_games()
    assert named_feet.context(labels, 2.0) == named_feet.FrameContext(game=0, server="p1")
    assert named_feet.context(labels, 6.0) == named_feet.FrameContext(game=1, server="p3")


def test_a_frame_between_rallies_has_a_game_but_no_server():
    assert named_feet.context(two_games(), 3.5) == named_feet.FrameContext(game=0, server=None)
    assert named_feet.context(two_games(), 4.2) == named_feet.FrameContext(game=None, server=None)


def test_clicks_become_a_valid_table_with_frame_timestamps_sorted_by_player():
    marks = named_feet.Marks(
        frames=[four(12), named_feet.FrameMarks(frame=3, feet=[named("p4", 5, 6)])]
    )
    table = named_feet.to_table(marks, TIMES, "test")
    assert NAMED_FOOT_LABELS.errors(table) == []
    rows = table.to_pylist()
    assert [(r["frame"], r["player_id"]) for r in rows] == [
        (3, "p4"),
        (12, "p1"),
        (12, "p2"),
        (12, "p3"),
        (12, "p4"),
    ]
    assert {r["t"] for r in rows if r["frame"] == 12} == {TIMES[12]}
    assert {r["split"] for r in rows} == {"test"}


def test_a_table_comes_back_as_the_same_marks():
    marks = named_feet.Marks(frames=[four(12)])
    back = named_feet.from_table(named_feet.to_table(marks, TIMES, "test"))
    assert {f.player_id: f for f in back.frames[0].feet} == {f.player_id: f for f in four(12).feet}


def test_a_player_named_twice_on_a_frame_is_refused():
    with pytest.raises(ValidationError, match="once"):
        named_feet.FrameMarks(frame=1, feet=[named("p1", 1, 1), named("p1", 2, 2)])


def test_nothing_marked_is_nothing_to_save():
    with pytest.raises(NothingToSave):
        named_feet.to_table(
            named_feet.Marks(frames=[named_feet.FrameMarks(frame=1, feet=[])]), TIMES, "dev"
        )


def test_a_frame_outside_the_video_is_refused():
    with pytest.raises(ValueError, match="outside"):
        named_feet.to_table(named_feet.Marks(frames=[four(500)]), TIMES, "test")


def test_the_session_lists_the_plan_then_saved_frames_it_no_longer_has():
    saved = named_feet.Marks(frames=[four(12), four(40)])
    frames = named_feet.session_frames([5, 12], saved)
    assert [(f.frame, len(f.feet)) for f in frames] == [(5, 0), (12, 4), (40, 4)]
