"""A gold video without the stage's run file counts as all missed (docs/EVAL.md)."""

from dinkdata.contracts.ball import BALL, BALL_LABELS
from dinkdata.eval.load import EvalSet, GoldFile, RunFiles, VideoInputs
from dinkdata.eval.missed import BALL_STAGE, missed_notes, missed_videos, stage_has_run
from tests.eval.bucket import C1


def video(n: int, *, gold: bool, run: bool) -> VideoInputs:
    video_id = f"v_5eed00000000e{n:03d}"
    labels = GoldFile("ball", video_id, "robby", 1, BALL_LABELS.table([]))
    return VideoInputs(
        video_id=video_id,
        camera_id=C1,
        setup="dtl_low",
        run=RunFiles(ball=BALL.table([]) if run else None),
        gold_events=None,
        gold_rallies=None,
        gold_ball=labels if gold else None,
        camera=None,
    )


def eval_set(*videos: VideoInputs) -> EvalSet:
    return EvalSet(run_id="r_synthetic", split="dev", videos=list(videos))


def test_a_gold_video_without_the_file_is_missed_and_noted():
    es = eval_set(
        video(1, gold=True, run=True),
        video(2, gold=True, run=False),
        video(3, gold=False, run=False),
    )
    assert stage_has_run(es, BALL_STAGE)
    assert [v.video_id for v in missed_videos(es, BALL_STAGE)] == ["v_5eed00000000e002"]
    assert missed_notes(es) == [
        "v_5eed00000000e002 has ball labels but no ball.parquet in the run. "
        "It counts as all missed."
    ]


def test_the_file_on_a_video_without_gold_still_means_the_stage_ran():
    es = eval_set(video(1, gold=False, run=True), video(2, gold=True, run=False))
    assert stage_has_run(es, BALL_STAGE)
    assert [v.video_id for v in missed_videos(es, BALL_STAGE)] == ["v_5eed00000000e002"]


def test_a_stage_with_no_file_on_any_video_is_not_run_and_misses_nothing():
    es = eval_set(video(1, gold=True, run=False), video(2, gold=True, run=False))
    assert not stage_has_run(es, BALL_STAGE)
    assert missed_videos(es, BALL_STAGE) == []
    assert missed_notes(es) == []
