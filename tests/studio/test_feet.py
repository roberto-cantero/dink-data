"""Foot mode's logic: which frames to click, and clicks to and from foot_labels (synthetic)."""

import pytest

from dinkdata.contracts.feet import FOOT_LABELS
from dinkdata.contracts.rallies import RallyLabels
from dinkdata.studio import feet, rally

VIDEO_ID = "v_5eed00000000e118"

# Frame times with a gap at 1.0 to 1.2 s, like dropped frames: frame / fps never gives them.
TIMES = [round(i * 0.1, 3) for i in range(10)] + [round(1.3 + i * 0.1, 3) for i in range(90)]


def gold(serves: list[float]) -> RallyLabels:
    rallies = [
        {"t": t, "end_t": t + 0.005, "server": "p1", "side": "right", "winner": "A"} for t in serves
    ]
    marks = rally.Marks.model_validate(
        {
            "games": [{"start_t": 0.0, "end_t": 10.0, "finished": False, "target": 11}],
            "rallies": rallies,
        }
    )
    return rally.to_labels(marks, VIDEO_ID, "marti")


def visible(x: float, y: float) -> feet.Foot:
    return feet.Foot(status="visible", x=x, y=y)


def test_the_lead_is_the_middle_of_the_formation_window():
    assert pytest.approx(0.575) == feet.LEAD_S


def test_each_serve_gives_the_frame_nearest_its_formation_by_timestamp():
    # 2.0 - 0.575 = 1.425: nearest frame time 1.4 is index 11, not 14 as 1.425 * 10 would say.
    assert feet.plan(gold([2.0]), TIMES, count=25) == [TIMES.index(1.4)]


def test_a_serve_near_the_start_snaps_to_frame_0():
    assert feet.plan(gold([0.3]), TIMES, count=25) == [0]


def test_serves_are_spread_evenly_when_there_are_more_than_count():
    serves = [1.0 + i * 0.5 for i in range(9)]  # 1.0, 1.5, ..., 5.0
    chosen = feet.plan(gold(serves), TIMES, count=3)
    expected = [feet.nearest_frame(TIMES, t - feet.LEAD_S) for t in (1.0, 3.0, 5.0)]
    assert chosen == expected


def test_every_serve_is_used_when_there_are_fewer_than_count():
    serves = [2.0, 3.0, 4.0]
    assert len(feet.plan(gold(serves), TIMES, count=25)) == 3


def test_two_serves_on_one_frame_give_it_once():
    assert len(feet.plan(gold([2.0, 2.01]), TIMES, count=25)) == 1


def test_frames_follow_the_serves_in_time_order():
    chosen = feet.plan(gold([4.0, 2.0, 3.0]), TIMES, count=25)
    assert chosen == sorted(chosen)


def test_clicks_become_a_valid_table_with_frame_timestamps():
    marks = feet.Marks(
        frames=[
            feet.FrameMarks(
                frame=12,
                feet=[
                    visible(10, 20),
                    visible(30, 40),
                    feet.Foot(status="hidden"),
                    feet.Foot(status="out_of_frame"),
                ],
            ),
            feet.FrameMarks(frame=3, feet=[visible(5, 6)]),
            feet.FrameMarks(frame=20, feet=[]),
        ]
    )
    table = feet.to_table(marks, TIMES, "test")
    assert FOOT_LABELS.errors(table) == []
    assert table.column("frame").to_pylist() == [3, 12, 12, 12, 12]
    assert table.column("t").to_pylist() == [TIMES[3]] + [TIMES[12]] * 4
    assert set(table.column("split").to_pylist()) == {"test"}
    assert table.column("status").to_pylist()[1:] == [
        "visible",
        "visible",
        "hidden",
        "out_of_frame",
    ]


def test_a_table_comes_back_as_the_same_clicks():
    marks = feet.Marks(
        frames=[
            feet.FrameMarks(frame=3, feet=[visible(5.5, 6.5), feet.Foot(status="hidden")]),
            feet.FrameMarks(frame=12, feet=[feet.Foot(status="out_of_frame")]),
        ]
    )
    assert feet.from_table(feet.to_table(marks, TIMES, "test")) == marks


def test_nothing_clicked_saves_nothing():
    with pytest.raises(feet.NothingToSave):
        feet.to_table(feet.Marks(frames=[feet.FrameMarks(frame=3, feet=[])]), TIMES, "test")


@pytest.mark.parametrize(
    "marks",
    [
        pytest.param({"frames": [{"frame": 3, "feet": [{"status": "visible"}]}]}, id="no click"),
        pytest.param(
            {"frames": [{"frame": 3, "feet": [{"status": "hidden", "x": 1, "y": 2}]}]},
            id="hidden with a click",
        ),
        pytest.param(
            {"frames": [{"frame": 3, "feet": [{"status": "hidden"}] * 5}]}, id="five players"
        ),
        pytest.param(
            {"frames": [{"frame": 3, "feet": [{"status": "guessed", "x": 1, "y": 2}]}]},
            id="guessed",
        ),
    ],
)
def test_bad_clicks_are_refused(marks):
    with pytest.raises(ValueError):
        feet.Marks.model_validate(marks)


def test_a_frame_outside_the_video_is_refused():
    marks = feet.Marks(frames=[feet.FrameMarks(frame=len(TIMES), feet=[visible(1, 2)])])
    with pytest.raises(ValueError, match="outside"):
        feet.to_table(marks, TIMES, "test")


def test_a_frame_given_twice_is_refused():
    marks = feet.Marks(
        frames=[
            feet.FrameMarks(frame=3, feet=[visible(1, 2)]),
            feet.FrameMarks(frame=3, feet=[visible(3, 4)]),
        ]
    )
    with pytest.raises(ValueError, match="twice"):
        feet.to_table(marks, TIMES, "test")


def test_the_session_lists_the_plan_then_saved_frames_outside_it():
    saved = feet.Marks(
        frames=[
            feet.FrameMarks(frame=12, feet=[visible(1, 2)]),
            feet.FrameMarks(frame=40, feet=[feet.Foot(status="hidden")]),
        ]
    )
    frames = feet.session_frames([5, 12], saved)
    assert [f.frame for f in frames] == [5, 12, 40]
    assert frames[0].feet == []
    assert frames[1].feet == [visible(1, 2)]


def catalog_row(split: str):
    from dinkdata.contracts.catalog import CatalogRow
    from tests.contracts.examples import example

    row = dict(example("catalog")[0], video_id=VIDEO_ID, split=split)
    return CatalogRow.model_validate(row)


def test_the_split_comes_from_the_catalog():
    assert feet.resolve_split({VIDEO_ID: catalog_row("test")}, VIDEO_ID, None) == "test"


def test_a_split_that_disagrees_with_the_catalog_is_refused():
    with pytest.raises(ValueError, match="catalog"):
        feet.resolve_split({VIDEO_ID: catalog_row("test")}, VIDEO_ID, "dev")


def test_a_video_missing_from_the_catalog_is_refused():
    with pytest.raises(ValueError, match="catalog"):
        feet.resolve_split({}, VIDEO_ID, "test")


def test_without_a_catalog_the_split_must_be_given():
    assert feet.resolve_split(None, VIDEO_ID, "test") == "test"
    with pytest.raises(ValueError, match="--split"):
        feet.resolve_split(None, VIDEO_ID, None)
