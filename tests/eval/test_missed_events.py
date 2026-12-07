"""A gold video without events.json counts as all missed (docs/EVAL.md)."""

from dinkdata.eval.missed import EVENTS_STAGE, missed_notes, missed_videos, stage_has_run
from tests.eval.event_logs import eval_set, video
from tests.stats.logs import game_log, hit, rally

LOG = game_log([rally(hit("p1", 1))])


def test_a_gold_video_without_events_json_is_missed_and_noted():
    es = eval_set(video(1, None, LOG), video(2, LOG, None), video(3, None, None))
    assert stage_has_run(es, EVENTS_STAGE)
    assert [v.video_id for v in missed_videos(es, EVENTS_STAGE)] == ["v_5eed00000000e002"]
    assert (
        "v_5eed00000000e002 has event gold but no events.json in the run. "
        "It counts as all missed." in missed_notes(es)
    )


def test_a_run_with_no_events_json_at_all_misses_nothing():
    es = eval_set(video(1, LOG, None), video(2, LOG, None))
    assert not stage_has_run(es, EVENTS_STAGE)
    assert missed_videos(es, EVENTS_STAGE) == []
    assert missed_notes(es) == []
