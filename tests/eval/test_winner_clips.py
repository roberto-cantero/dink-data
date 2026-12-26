"""The winner and ace clip rows (docs/EVAL.md, "Winner and ace clip rows").

The logs come from `game_log`, whose rally k of the recording runs from 10k + 1 s to 10k + 9 s.
"""

import pytest

from dinkdata.contracts.highlights import ClipReason, Highlights
from dinkdata.eval.highlights import highlight_notes, score_highlights
from tests.eval.clips import highlights
from tests.eval.event_logs import camera, reviewed, studio_gold
from tests.eval.rally_logs import at, eval_set, event_log, rally_labels, video
from tests.stats.logs import bounce, game_log, hit, rally

V1 = "v_5eed00000000e001"
RIGHT, FOUND = "winner_clips_right", "winners_found"
WHOLE = "winner_clips_with_whole_rally"
NO_CLIPS = ("not_measured", "the run has no winner or ace clips")

SERVE, RETURN = (hit("p1", 1), bounce(5, 8)), (hit("p3", 2), bounce(5, 36))
WINNER = rally(*SERVE, *RETURN, hit("p1", 3), bounce(5, 8), bounce(5, 4), end="double_bounce")
ACE = rally(*SERVE, bounce(5, 4), end="double_bounce")
NET = rally(*SERVE, *RETURN, hit("p1", 3), winner="B", end="net")
UNKNOWN = rally(*SERVE, *RETURN, hit("p1", 3), winner=None, end="unexplained")
SEEN_IN = rally(*SERVE, *RETURN, hit("p1", 3), bounce(5, 8), end="unexplained")


def clip(
    rally_id: str, k: int, *reasons: ClipReason, player: str = "p1", start: float = 0.5
) -> Highlights:
    """A clip of the recording's rally k, from `10k + start` to 0.5 s after the rally."""
    return highlights(
        V1, (rally_id, 10 * k + start, 10 * k + 9.5), player=player, reasons=reasons or ["winner"]
    )


def joined(*clips: Highlights) -> Highlights:
    """One file with the clips of each, grouped into one reel per game and player."""
    reels = {}
    for reel in (r for c in clips for r in c.reels):
        reels.setdefault((reel.game_id, reel.player_id), []).extend(reel.clips)
    return Highlights.model_validate(
        {
            "schema": "dinkdata.highlights/v2",
            "video_id": V1,
            "reels": [
                {
                    "game_id": game,
                    "player_id": player,
                    "clips": [
                        c.model_dump() | {"id": f"{game}_{player}_c{n}"}
                        for n, c in enumerate(cut, start=1)
                    ],
                    "mp4": None,
                }
                for (game, player), cut in reels.items()
            ],
        }
    )


def table(rows, setup="all"):
    """The three rows as metric: (value, n), or the status and reason when the row isn't ok."""
    return {
        r.metric: (r.value, r.n) if r.status == "ok" else (r.status, r.reason)
        for r in rows
        if r.setup == setup and r.metric in (RIGHT, FOUND, WHOLE)
    }


def score(gold, run, *clips, **inputs):
    vid = video(1, run=run, events=reviewed(gold), highlights=joined(*clips), **inputs)
    return table(score_highlights(eval_set(vid)))


def test_a_clip_is_right_when_gold_has_a_winner_or_an_ace_by_that_player_in_that_rally():
    """p1's winner and ace clips are right. The clip of the rally p1 hit into the net is wrong, and
    so is p3's clip of p1's winner. The reel shows p1's last winner only as a long rally, so it
    isn't found."""
    log = game_log([WINNER, ACE, NET, WINNER])
    got = score(
        log,
        log,
        clip("g1_r1", 0, "winner"),
        clip("g1_r2", 1, "winner", "ace"),
        clip("g1_r3", 2, "winner"),
        clip("g1_r4", 3, "long_rally", "final_rally"),
        clip("g1_r1", 0, "winner", player="p3"),
    )
    assert got == {RIGHT: (0.5, 4), FOUND: (pytest.approx(2 / 3), 3), WHOLE: (1, 4)}


def test_the_rows_dont_check_which_of_the_two_reasons_a_clip_has():
    """The run calls gold's winner an ace, as when it misses the hits after the serve."""
    log = game_log([WINNER])
    got = score(log, log, clip("g1_r1", 0, "ace"))
    assert got == {RIGHT: (1, 1), FOUND: (1, 1), WHOLE: (1, 1)}


def test_run_ids_pair_with_gold_people_per_game():
    """The run swaps p1 and p2 for the whole first game, so p2's reel there is p1's. The second
    game has the names right, so p2's clip of p1's ace is wrong."""
    gold = game_log([WINNER, ACE], [ACE, ACE])
    swapped = [r | {"serve": r["serve"] | {"server": "p2"}} for r in (WINNER, ACE)]
    run = game_log(swapped, [ACE, ACE])
    got = score(
        gold, run, clip("g1_r1", 0, player="p2"), clip("g2_r1", 2, player="p2"), clip("g2_r2", 3)
    )
    assert got == {RIGHT: (pytest.approx(2 / 3), 3), FOUND: (0.5, 4), WHOLE: (1, 3)}


def test_a_clip_gold_cant_judge_is_left_out_of_right_and_found():
    """Gold doesn't know who won the second rally, so p1's last shot there may be a winner. p3
    didn't hit that shot, so p3's clip is wrong either way."""
    log = game_log([WINNER, UNKNOWN])
    clips = [clip("g1_r1", 0), clip("g1_r2", 1)]
    assert score(log, log, *clips) == {RIGHT: (1, 1), FOUND: (1, 1), WHOLE: (1, 2)}
    clips.append(clip("g1_r2", 1, player="p3"))
    assert score(log, log, *clips) == {RIGHT: (0.5, 2), FOUND: (1, 1), WHOLE: (1, 3)}
    vid = video(1, run=log, events=reviewed(log), highlights=joined(*clips))
    assert highlight_notes(eval_set(vid)) == [
        "Winner and ace clips in games with full-event gold: 3. Gold can't judge 1 of them, so "
        "winner_clips_right leaves those out."
    ]


def test_only_clips_gold_cant_judge_is_not_measured():
    log = game_log([UNKNOWN])
    assert score(log, log, clip("g1_r1", 0)) == {
        RIGHT: ("not_measured", "gold can't judge any winner or ace clip"),
        FOUND: ("not_measured", "gold has no winner or ace"),
        WHOLE: (1, 1),
    }


def test_a_replayed_rally_has_no_winner():
    """A replay counts toward no stat, so its clip is wrong and nothing is there to find."""
    replay = rally(*SERVE, bounce(5, 4), end="double_bounce", replay=True)
    got = score(game_log([ACE, replay]), game_log([ACE, ACE]), clip("g1_r1", 0), clip("g1_r2", 1))
    assert got == {RIGHT: (0.5, 2), FOUND: (1, 1), WHOLE: (1, 2)}


def test_gold_bounces_are_placed_with_the_calibration():
    """The studio saves pixels only. The end is unexplained, so the shot is a winner only because
    it bounced in on the opponents' half. Without a calibration gold can't tell."""
    log, cam = game_log([SEEN_IN]), camera()
    gold = studio_gold(log, cam)
    got = score(gold, log, clip("g1_r1", 0), camera=cam)
    assert got == {RIGHT: (1, 1), FOUND: (1, 1), WHOLE: (1, 1)}
    assert score(gold, log, clip("g1_r1", 0))[RIGHT][0] == "not_measured"


def test_whole_rally_reads_only_winner_and_ace_clips():
    """The first clip starts after its serve. The long-rally clip does too and doesn't count."""
    log = game_log([WINNER, ACE, NET])
    got = score(
        log,
        log,
        clip("g1_r1", 0, start=1.4),
        clip("g1_r2", 1, "ace"),
        clip("g1_r3", 2, "long_rally", start=1.4),
    )
    assert got == {RIGHT: (1, 2), FOUND: (1, 2), WHOLE: (0.5, 2)}


def test_a_clip_whose_run_rally_joins_two_gold_rallies_fails():
    """It shows no single gold rally, so it is neither right nor whole and finds no winner."""
    gold = game_log([WINNER, ACE])
    run = event_log(V1, [at(1, 19)])
    clips = highlights(V1, ("g1_r1", 0.5, 19.5), reasons=["winner"])
    assert score(gold, run, clips) == {RIGHT: (0, 1), FOUND: (0, 2), WHOLE: (0, 1)}


def test_a_winner_with_two_clips_is_found_once():
    """The run splits gold's rally in two and calls both halves a winner."""
    run = event_log(V1, [at(1, 4), at(5, 9)])
    clips = highlights(V1, ("g1_r1", 0.5, 4.5), ("g1_r2", 4.6, 9.5), reasons=["winner"])
    assert score(game_log([WINNER]), run, clips) == {RIGHT: (1, 2), FOUND: (1, 1), WHOLE: (0, 2)}


def test_only_finished_full_event_gold_counts():
    """The second game's event gold isn't finished, so rally gold scores its clip in the old row
    only. The third game has no gold."""
    log = game_log([ACE], [ACE], [ACE])
    events = log.model_copy(update={"games": log.games[:2]})
    vid = video(
        1,
        run=log,
        events=reviewed(events, but=["g2_r1"]),
        rallies=rally_labels(V1, [at(11, 19)]),
        highlights=joined(*(clip(f"g{k + 1}_r1", k) for k in range(3))),
    )
    rows = score_highlights(eval_set(vid))
    assert table(rows) == {RIGHT: (1, 1), FOUND: (1, 1), WHOLE: (1, 1)}
    assert next(r.n for r in rows if r.metric == "clips_with_whole_rally") == 2


def test_no_full_event_gold_is_not_measured():
    log = game_log([ACE])
    vid = video(
        1, run=log, rallies=rally_labels(V1, [at(1, 9)]), highlights=joined(clip("g1_r1", 0))
    )
    reason = ("not_measured", "no video has a finished full-event gold game")
    assert table(score_highlights(eval_set(vid))) == dict.fromkeys([RIGHT, FOUND, WHOLE], reason)


def test_a_run_with_no_winner_or_ace_clip_is_not_measured():
    """Gold has a winner, but the run doesn't pick winners yet, so found isn't 0."""
    log = game_log([WINNER])
    cut = clip("g1_r1", 0, "long_rally", "serve_won")
    assert score(log, log, cut) == dict.fromkeys([RIGHT, FOUND, WHOLE], NO_CLIPS)
    assert highlight_notes(eval_set(video(1, run=log, events=reviewed(log), highlights=cut))) == []


def test_no_highlights_json_anywhere_is_not_run():
    log = game_log([WINNER])
    rows = score_highlights(eval_set(video(1, run=log, events=reviewed(log))))
    reason = ("not_run", "the run has no highlights.json")
    assert table(rows) == dict.fromkeys([RIGHT, FOUND, WHOLE], reason)


def test_rows_split_by_camera_setup_and_count_a_skipped_videos_winners_as_missed():
    """The diagonal video has two winners in gold and no highlights.json in the run."""
    log = game_log([WINNER, NET])
    low = video(1, run=log, events=reviewed(log), highlights=joined(clip("g1_r1", 0)))
    two = game_log([WINNER, ACE])
    skipped = video(2, run=two, events=reviewed(two), setup="diagonal")
    es = eval_set(low, skipped)
    rows = score_highlights(es)
    assert highlight_notes(es)[0].endswith("no clips to score. Its gold winners count as missed.")
    assert table(rows) == {RIGHT: (1, 1), FOUND: (pytest.approx(1 / 3), 3), WHOLE: (1, 1)}
    assert table(rows, "dtl_low") == {RIGHT: (1, 1), FOUND: (1, 1), WHOLE: (1, 1)}
    no_clip = ("not_measured", "diagonal: no winner or ace clip is in a game with full-event gold")
    assert table(rows, "diagonal") == {RIGHT: no_clip, FOUND: (0, 2), WHOLE: no_clip}


def test_winners_count_as_missed_when_only_a_video_without_gold_has_highlights_json():
    log = game_log([WINNER])
    skipped = video(1, run=log, events=reviewed(log))
    no_gold = video(2, run=log, highlights=joined(clip("g1_r1", 0)))
    no_clip = ("not_measured", "no winner or ace clip is in a game with full-event gold")
    rows = score_highlights(eval_set(skipped, no_gold))
    assert table(rows) == {RIGHT: no_clip, FOUND: (0, 1), WHOLE: no_clip}
    old = [r for r in rows if r.metric in ("clips_with_whole_rally", "outside_gold_games")]
    assert {r.reason for r in old} == {"no video with gold games has a highlights.json"}
