"""How many of a silver draft's marks the review changed, through `dink silver-changes`."""

import json

from typer.testing import CliRunner

from dinkdata.cli import app
from tests.studio.test_server_events import VIDEO_ID
from tests.studio.test_server_silver import (
    SILVER,
    TIMES,
    bounce,
    draft,
    hit,
    net,
    timed,
    write_draft,
)

runner = CliRunner()


def reviewed(first: list | None = None, second: list | None = None, **changes) -> dict:
    """The draft as a reviewed file, with other events in its rallies when given."""
    data = draft()
    for rally, events in zip(data["games"][0]["rallies"], (first, second), strict=True):
        rally["reviewed"] = True
        if events is not None:
            # A save numbers the events again, so ids never say which mark is which.
            rally["events"] = [e | {"id": f"{rally['id']}_e{k}"} for k, e in enumerate(events, 1)]
    data["games"][0]["rallies"][0] |= changes
    return timed(data, TIMES)


def compare(tmp_path, data: dict, version: int = 1):
    write_draft(tmp_path, draft())
    (tmp_path / SILVER).mkdir(parents=True, exist_ok=True)
    (tmp_path / SILVER / f"v{version}.json").write_text(json.dumps(data))
    args = ["silver-changes", VIDEO_ID, "--labeller", "robby", "--labels", str(tmp_path)]
    return runner.invoke(app, args)


def table(output: str) -> dict[str, list[int]]:
    """Each kind's draft marks, changed, added and removed."""
    rows = [
        [c.strip() for c in line.split("|")[1:-1]] for line in output.splitlines() if "|" in line
    ]
    return {row[0]: [int(c) for c in row[1:]] for row in rows[2:]}


def test_an_untouched_draft_has_no_changes(tmp_path):
    result = compare(tmp_path, reviewed())
    assert result.exit_code == 0, result.output
    assert f"{VIDEO_ID}: robby v1 against Claude's draft v1" in result.output
    assert table(result.output) == {
        "hit": [3, 0, 0, 0],
        "bounce": [3, 0, 0, 0],
        "net": [1, 0, 0, 0],
        "all": [7, 0, 0, 0],
    }
    assert "changed, added and removed: 0, 0.0% of the draft's 7" in result.output
    assert "Rallies reviewed: 2 of 2" in result.output


def test_marks_changed_added_and_removed_are_counted_by_kind(tmp_path):
    first = [
        hit("a", 6, "p1", 1),  # the serve, one frame later
        bounce("b", 8, (20.0, 30.0)),
        # the net touch is gone
    ]
    second = [
        hit("a", 22, "p3", 1),
        bounce("b", 25, (41.0, 12.5)),  # clicked somewhere else
        hit("c", 28, "p1", 2),  # another hitter
        net("d", 30),  # new
        bounce("e", 33, None),
    ]
    result = compare(tmp_path, reviewed(first, second))
    assert table(result.output) == {
        "hit": [3, 2, 0, 0],
        "bounce": [3, 1, 0, 0],
        "net": [1, 0, 1, 1],
        "all": [7, 3, 1, 1],
    }
    assert "changed, added and removed: 5, 71.4% of the draft's 7" in result.output


def test_a_mark_turned_into_another_kind_is_one_change_of_the_drafts_kind(tmp_path):
    """Each mark the reviewer corrects counts once (ADR 0022)."""
    first = [hit("a", 5, "p1", 1), net("b", 8), net("c", 12)]
    result = compare(tmp_path, reviewed(first))
    counts = table(result.output)
    assert (counts["bounce"], counts["net"]) == ([3, 1, 0, 0], [1, 0, 0, 0])
    assert counts["all"] == [7, 1, 0, 0]


def test_a_mark_pairs_with_its_own_kind_before_a_nearer_one_of_another_kind(tmp_path):
    """The draft's net at frame 12 moves to 11, and a bounce comes at 12."""
    first = [
        hit("a", 5, "p1", 1),
        bounce("b", 8, (20.0, 30.0)),
        net("c", 11),
        bounce("d", 12, None),
    ]
    counts = table(compare(tmp_path, reviewed(first)).output)
    assert (counts["bounce"], counts["net"]) == ([3, 0, 1, 0], [1, 1, 0, 0])


def test_a_mark_far_from_the_drafts_is_new_and_not_moved(tmp_path):
    """The hit at frame 28 goes and one at frame 34 comes, 0.2 s and more later."""
    second = [
        hit("a", 22, "p3", 1),
        bounce("b", 25, (40.0, 12.5)),
        bounce("c", 33, None),
        hit("d", 34, "p2", 2),
    ]
    result = compare(tmp_path, reviewed(None, second))
    assert table(result.output)["hit"] == [3, 0, 1, 1]


def test_an_untouched_mark_never_pairs_with_a_removed_one_close_by(tmp_path):
    """The draft's hit at frame 5 goes and the one at 7 stays as it was."""
    data = draft()
    events = [hit("e1", 5, "p1", 1), hit("e8", 7, "p3", 2)]
    data["games"][0]["rallies"][0]["events"] = events
    result_file = reviewed([hit("a", 7, "p3", 1)])
    write_draft(tmp_path, timed(data, TIMES), version=2)
    result = compare(tmp_path, result_file)
    assert "draft v2" in result.output
    assert table(result.output)["hit"] == [4, 0, 0, 1]


def test_moved_edges_and_end_reasons_are_counted_beside_the_marks(tmp_path):
    result = compare(tmp_path, reviewed(start_frame=4, end_reason="fault"))
    assert table(result.output)["all"] == [7, 0, 0, 0]
    assert "Rally starts moved: 1\n" in result.output
    assert "Rally ends moved: 0\n" in result.output
    assert "End reasons changed: 1\n" in result.output


def test_a_rally_nobody_reviewed_is_left_out_of_the_counts(tmp_path):
    """Its marks are still the draft's, so counting them would flatter the draft."""
    data = reviewed()
    data["games"][0]["rallies"][1]["reviewed"] = False
    result = compare(tmp_path, data)
    assert table(result.output)["all"] == [3, 0, 0, 0]
    assert "Rallies reviewed: 1 of 2" in result.output
    assert "not counted: g1_r2" in result.output


def test_a_file_from_a_draft_with_other_rallies_stops(tmp_path):
    data = reviewed()
    del data["games"][0]["rallies"][1]
    result = compare(tmp_path, data)
    assert result.exit_code == 1
    assert "other rallies" in result.output


def test_missing_files_say_what_is_missing(tmp_path):
    args = ["silver-changes", VIDEO_ID, "--labeller", "robby", "--labels", str(tmp_path)]
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert f"silver-drafts/{VIDEO_ID}/claude" in result.output
    write_draft(tmp_path, draft())
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert SILVER in result.output
