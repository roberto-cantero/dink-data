"""Game mode: game, warmup, drill and idle segments from serve formations (DESIGN 6.6 step 8)."""

from dataclasses import replace

import numpy as np

from dinkdata.players.game_mode import (
    IDLE_S,
    MIN_GAME_SERVES,
    RUN_GAP_S,
    RUN_TAIL_S,
    Run,
    game_calls,
    label_runs,
    mode_segments,
)
from dinkdata.players.rallies import ServeCall, build_games
from dinkdata.serves.sequence import GAME_BREAK_S

TIMES = np.round(np.arange(0, 3600, 0.1), 3)
"""Every frame's t: ten frames a second, so frame i is at i / 10 s here only."""

PARTNER = {"p1": "p2", "p2": "p1", "p3": "p4", "p4": "p3"}
RECEIVER = {"p1": "p3", "p2": "p4", "p3": "p1", "p4": "p2"}
OTHER_SIDE = {"right": "left", "left": "right"}


def call(t: float, server: str, side: str = "right") -> ServeCall:
    return ServeCall(
        t=t,
        server=server,  # type: ignore[arg-type]
        side=side,  # type: ignore[arg-type]
        half="near" if server in ("p1", "p2") else "far",
        frame=int(np.searchsorted(TIMES, t - 1e-9)),
        receiver=RECEIVER[server],  # type: ignore[arg-type]
        conf=0.8,
        team_conf=0.9,
        formation_start_t=t - 4.0,
    )


def game(start: float, serves: int = 20, every: float = 25.0) -> list[ServeCall]:
    """A side-out game's serves: the server wins every other rally, then the team sides out."""
    calls, server, side = [], "p1", "right"
    for i in range(serves):
        calls.append(call(start + i * every, server, side))
        if i % 3 == 0:
            side = OTHER_SIDE[side]
        elif i % 3 == 1:
            server = PARTNER[server]
        else:
            server, side = RECEIVER[server], "right"
    return calls


def drill(start: float, serves: int = 12, every: float = 5.0) -> list[ServeCall]:
    """Serve practice: one player serves again and again from the same side."""
    return [call(start + i * every, "p3", "left") for i in range(serves)]


def warmup(start: float) -> list[ServeCall]:
    """A few formations while the players dink and practise, far apart."""
    return [call(start, "p1"), call(start + 40.0, "p4", "left"), call(start + 75.0, "p2")]


def types(calls: list[ServeCall]) -> list[str]:
    return [run.type for run in label_runs(calls)]


def test_a_steady_serve_rhythm_is_a_game():
    assert types(game(0.0)) == ["game"]


def test_a_few_scattered_formations_before_a_game_are_a_warmup():
    calls = warmup(0.0) + game(75.0 + RUN_GAP_S + 1.0)
    assert types(calls) == ["warmup", "game"]


def test_one_player_serving_again_and_again_is_a_drill():
    calls = game(0.0) + drill(20 * 25.0 + RUN_GAP_S + 1.0)
    assert types(calls) == ["game", "drill"]


def test_serves_too_quick_for_a_rally_are_a_drill_even_when_the_servers_change():
    calls = game(0.0, serves=12, every=4.0)
    assert types(calls) == ["drill"]


def test_quick_practice_stays_a_drill_when_the_detector_dropped_every_other_serve():
    """The detector keeps no two serves under 7 s apart, so practice at 5 s a serve shows a
    serve every 10 s. The dropped formations still give its pace."""
    kept = [replace(c, dropped_t=(c.t - 5.0,)) for c in game(0.0, serves=20, every=10.0)]
    assert types(kept) == ["drill"]


def test_one_serve_kept_from_quick_practice_is_a_drill():
    quick = replace(call(100.0, "p1"), dropped_t=tuple(80.0 + 4.0 * i for i in range(5)))
    assert types([quick, *game(400.0)]) == ["drill", "game"]


def test_a_false_formation_before_some_serves_doesnt_make_a_game_a_drill():
    calls = [
        replace(c, dropped_t=(c.t - 5.0,)) if i % 4 == 0 else c for i, c in enumerate(game(0.0))
    ]
    assert types(calls) == ["game"]


def test_a_walk_through_before_most_serves_doesnt_make_a_game_a_drill():
    """The short gap from a walk-through to its serve says nothing about the pace. The time from
    a serve to the next formation does, and a rally fits in it."""
    match = game(0.0)
    every_other = [replace(c, dropped_t=(c.t - 5.0,)) if i % 2 else c for i, c in enumerate(match)]
    every_one = [replace(c, dropped_t=(c.t - 5.0,)) for c in match]
    assert types(every_other) == ["game"]
    assert types(every_one) == ["game"]


def test_too_few_serves_for_a_game_are_a_warmup():
    calls = game(0.0) + game(20 * 25.0 + RUN_GAP_S + 1.0, serves=MIN_GAME_SERVES - 1)
    assert types(calls) == ["game", "warmup"]


def test_a_recording_with_no_game_rhythm_keeps_its_largest_run_as_the_game():
    """Every recording holds at least one game, so a game too short for the rules still counts."""
    assert types([call(10.0, "p1")]) == ["game"]
    calls = warmup(0.0) + game(400.0, serves=5)
    assert types(calls) == ["warmup", "game"]


def test_an_unknown_server_doesnt_count_as_a_repeat():
    """An unknown server's id is only the team's best guess (#187 decision 3), so it can't make
    a run look like serve practice."""
    calls = game(0.0, serves=12)
    for i in range(1, 12):
        calls[i] = replace(calls[i], server=calls[0].server, side=calls[0].side, conf=0.25)
    assert types(calls) == ["game"]
    named = [replace(c, conf=0.8) for c in calls]
    assert types(named) == ["drill"]


def test_one_known_repeat_among_unknown_servers_doesnt_make_a_drill():
    """Repeats count against every pair, so unknown servers never push a game towards drill."""
    calls = game(0.0)
    calls[11] = replace(calls[11], server=calls[10].server, side=calls[10].side)
    calls = [c if i in (10, 11) else replace(c, conf=0.25) for i, c in enumerate(calls)]
    assert types(calls) == ["game"]


def test_a_missed_serve_or_two_doesnt_break_a_game():
    calls = game(0.0)
    del calls[5:7]
    assert types(calls) == ["game"]


def test_only_game_serves_become_rallies():
    before = warmup(0.0)
    match = game(75.0 + RUN_GAP_S + 1.0)
    after = drill(match[-1].t + RUN_GAP_S + 1.0)
    kept = game_calls(label_runs(before + match + after))
    assert kept == match


def test_segments_cover_each_run_and_long_gaps_are_idle():
    before = warmup(10.0)
    match = game(before[-1].t + IDLE_S + 30.0)
    after = drill(match[-1].t + RUN_GAP_S + 1.0)
    runs = label_runs(before + match + after)
    games = build_games(game_calls(runs), TIMES, None, last_t=float(TIMES[-1]))
    segments = mode_segments(runs, games, TIMES)
    assert [s.type for s in segments] == ["warmup", "idle", "game", "drill", "idle"]
    warm, idle, play, practice, end = segments
    assert warm.start_t == before[0].formation_start_t
    assert (play.start_frame, play.end_frame) == (games[0].start_frame, games[-1].end_frame)
    assert idle.start_frame > warm.end_frame and idle.end_frame < play.start_frame
    assert practice.start_frame > play.end_frame
    assert practice.end_t == after[-1].t + RUN_TAIL_S
    assert end.end_t == float(TIMES[-1])
    for before_s, after_s in zip(segments, segments[1:], strict=False):
        assert after_s.start_frame > before_s.end_frame
        assert after_s.start_t >= before_s.end_t


def test_a_short_gap_between_runs_is_not_idle():
    match = game(0.0)
    after = drill(match[-1].t + RUN_GAP_S + 1.0)
    runs = label_runs(match + after)
    games = build_games(game_calls(runs), TIMES, None, last_t=after[-1].t + 30.0)
    times = TIMES[after[-1].t + 30.0 >= TIMES]
    assert [s.type for s in mode_segments(runs, games, times)] == ["game", "drill"]


def test_each_game_gets_its_own_segment():
    first = game(0.0)
    second = game(first[-1].t + GAME_BREAK_S)
    runs = label_runs(first + second)
    games = build_games(game_calls(runs), TIMES, None, last_t=second[-1].t + 30.0)
    times = TIMES[second[-1].t + 30.0 >= TIMES]
    segments = mode_segments(runs, games, times)
    assert [s.type for s in segments] == ["game", "game"]
    assert [(s.start_frame, s.end_frame) for s in segments] == [
        (g.start_frame, g.end_frame) for g in games
    ]


def test_a_game_segment_takes_the_team_confidence_not_the_server_identity():
    """An unknown server keeps the team's confidence (#187 gap A), and so does its segment."""
    match = game(0.0, serves=10)
    match[4] = replace(match[4], conf=0.25)
    runs = label_runs(match)
    games = build_games(game_calls(runs), TIMES, None, last_t=match[-1].t + 30.0)
    times = TIMES[match[-1].t + 30.0 >= TIMES]
    (segment,) = mode_segments(runs, games, times)
    assert segment.type == "game"
    assert segment.conf == 0.9


def test_no_serves_means_the_whole_recording_is_idle():
    (segment,) = mode_segments([], [], TIMES)
    assert segment.type == "idle"
    assert (segment.start_frame, segment.end_frame) == (0, len(TIMES) - 1)


def _apart(segments) -> None:
    for before_s, after_s in zip(segments, segments[1:], strict=False):
        assert after_s.start_frame > before_s.end_frame
        assert after_s.start_t >= before_s.end_t


def test_a_drill_that_starts_inside_a_game_starts_after_it():
    match = game(0.0)
    games = build_games(match, TIMES, None, last_t=float(TIMES[-1]))
    late = replace(drill(match[-1].t + 30.0)[0], formation_start_t=match[-1].t + 1.0)
    practice = [late, *drill(match[-1].t + 35.0)[1:]]
    runs = [Run("game", match), Run("drill", practice)]
    segments = mode_segments(runs, games, TIMES)
    assert [s.type for s in segments][:2] == ["game", "drill"]
    play, drilled = segments[:2]
    assert (play.start_frame, play.end_frame) == (games[0].start_frame, games[0].end_frame)
    assert drilled.start_frame == play.end_frame + 1
    _apart(segments)


def test_a_warmup_that_runs_into_a_game_ends_where_the_game_starts():
    match = game(100.0)
    games = build_games(match, TIMES, None, last_t=float(TIMES[-1]))
    warm = [call(60.0, "p1"), call(95.0, "p4", "left")]
    runs = [Run("warmup", warm), Run("game", match)]
    segments = mode_segments(runs, games, TIMES)
    assert [s.type for s in segments][:2] == ["warmup", "game"]
    warmed, play = segments[:2]
    assert warmed.end_frame == games[0].start_frame - 1
    assert (play.start_frame, play.end_frame) == (games[0].start_frame, games[0].end_frame)
    _apart(segments)


def test_a_warmup_that_ends_inside_a_game_it_starts_with_is_dropped():
    match = game(100.0)
    games = build_games(match, TIMES, None, last_t=float(TIMES[-1]))
    inside = replace(call(99.0, "p1"), formation_start_t=games[0].start_t)
    runs = [Run("warmup", [inside]), Run("game", match)]
    segments = mode_segments(runs, games, TIMES)
    assert [s.type for s in segments] == ["game", "idle"]
    _apart(segments)
