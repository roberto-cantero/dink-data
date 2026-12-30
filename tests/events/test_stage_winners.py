"""The events stage picks each rally's winner when it gets a rule (#272).

The candidates are written by hand, so each test chooses what the ball shows. Every rally is a
serve, a return and a third shot by the server, and only its ending differs. Team A (p1, p2) plays
at the near end. The spotter's probabilities are high, so the ball is at least 0.6 sure.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pytest

from dinkdata.contracts.common import Team, load
from dinkdata.contracts.game_log import EventLog, Rally
from dinkdata.contracts.tables import column
from dinkdata.court.floor import court_to_image
from dinkdata.events.candidate import Candidate
from dinkdata.events.stage import run_events
from dinkdata.events.trained import Span, TrainedSpotter
from dinkdata.serves.pick import WinnerRule
from tests.events.rallies import Played, Shot, play, write_run

BALL_FIRST = WinnerRule(first="ball", ball_min_conf=0.6, clear_gap_s=15.0)
SERVES_FIRST = WinnerRule(first="serves", ball_min_conf=0.6, clear_gap_s=15.0)
NEVER_SURE = WinnerRule(first="ball", ball_min_conf=1.1, clear_gap_s=15.0)

SPACING = 240
"""Frames from one rally's start to the next one's."""
LENGTH = 180
FILES = ("events.json", "candidates.parquet")

Ending = Literal["server wins", "server loses", "nobody knows"]


@dataclass(frozen=True)
class Seen:
    """One rally: what the rallies stage wrote about it, and what the ball shows."""

    server: str
    ending: Ending
    serves: Team | None
    conf: float
    serve_conf: float = 0.8
    replay: bool = False
    starts_late: int = 0
    """Frames from the serve to the start the rallies stage found."""


def quiet(line: str) -> None:
    """Drop a log line."""


@pytest.fixture(scope="module")
def recording() -> Played:
    """The frames, ball and players of a recording long enough for four rallies."""
    return play([Shot("p1", 0.0, (6.0, 9.0), 1.1)], seconds=32.0)


@dataclass
class Written:
    """Stands in for the trained spotter and finds the candidates it was given."""

    candidates: list[Candidate]
    hitter: object = field(default_factory=object)

    def spot(self, ball, view, wrists, spans: Sequence[Span]) -> list[Candidate]:
        return [c for c in self.candidates if any(a <= c.frame <= b for a, b in spans)]


@dataclass
class Run:
    folder: Path
    recording: Played
    spotter: Written

    def events(self, rule: WinnerRule | None = None, log=quiet) -> list[Rally]:
        run_events(
            self.folder,
            self.recording.frames,
            self.recording.cam,
            spotter=cast(TrainedSpotter, self.spotter),
            winner_rule=rule,
            log=log,
        )
        return [r for g in load(EventLog, self.folder / "events.json").games for r in g.rallies]

    def files(self) -> list[bytes]:
        return [(self.folder / name).read_bytes() for name in FILES]


def candidates(seen: Seen, start: int, recording: Played) -> list[Candidate]:
    """The rally's candidates, with the serve 5 frames after `start`."""
    times = column(recording.frames, "t")
    cam = recording.cam
    size = (cam.image_size.width, cam.image_size.height)
    near = seen.server in ("p1", "p2")

    def at(frame: int, p: tuple[float, float, float], who: str | None, x: float, y: float):
        if not near:
            x, y = 20 - x, 44 - y
        height = 0.0 if p[1] else 2.0
        px = court_to_image(cam, np.array([[x, y, height]]), video_size=size)[0]
        hitter = None if who is None else tuple(float(who == q) for q in ("p1", "p2", "p3", "p4"))
        return Candidate(
            start + frame,
            float(times[start + frame]),
            *p,
            cast(tuple[float, float, float, float] | None, hitter),
            (float(px[0]), float(px[1])),
        )

    hit, bounce, net = (0.8, 0.0, 0.0), (0.0, 0.8, 0.0), (0.0, 0.0, 0.9)
    found = [
        at(5, hit, seen.server, 14, 44),
        at(35, bounce, None, 6, 8),
        at(45, hit, "p3" if near else "p1", 5, 0),
        at(75, bounce, None, 8, 36),
        at(85, hit, seen.server, 8, 42),
    ]
    if seen.ending == "server loses":
        found.append(at(100, net, None, 10, 22))
    elif seen.ending == "server wins":
        found += [at(105, bounce, None, 12, 10), at(125, bounce, None, 12, 4)]
    return found


def write(folder: Path, recording: Played, *games: list[Seen]) -> Run:
    """The run after the rallies stage, with these games one after the other."""
    times = column(recording.frames, "t")
    log = recording.log.model_dump(by_alias=True)
    template = log["games"][0]["rallies"][0]
    found: list[Candidate] = []
    written = []
    start = 30
    for g, game in enumerate(games, start=1):
        rallies = []
        for r, seen in enumerate(game, start=1):
            found += candidates(seen, start, recording)
            first, last = start + seen.starts_late, start + LENGTH
            rallies.append(
                template
                | {
                    "id": f"g{g}_r{r}",
                    "start_frame": first,
                    "end_frame": last,
                    "start_t": float(times[first]),
                    "end_t": float(times[last]),
                    "serve": {
                        "server": seen.server,
                        "side": "right",
                        "receiver": None,
                        "conf": seen.serve_conf,
                    },
                    "winner_team": seen.serves,
                    "winner_source": None if seen.serves is None else "next_serve",
                    "replay": seen.replay,
                    "conf": seen.conf,
                }
            )
            start += SPACING
        written.append(
            {
                "id": f"g{g}",
                "start_frame": rallies[0]["start_frame"],
                "end_frame": rallies[-1]["end_frame"],
                "start_t": rallies[0]["start_t"],
                "end_t": rallies[-1]["end_t"],
                "rallies": rallies,
            }
        )
    log |= {"segments": [], "games": written}
    made = Played(
        recording.frames,
        recording.ball,
        recording.players,
        EventLog.model_validate(log),
        recording.truth,
        recording.cam,
    )
    return Run(write_run(folder / "run", made), recording, Written(found))


def winners(rallies: Sequence[Rally]) -> list[tuple[Team | None, str | None, float]]:
    return [(r.winner_team, r.winner_source, pytest.approx(r.conf)) for r in rallies]


GAME = [
    # The same server serves next, so the serves settle A. The ball says A too.
    Seen("p1", "server wins", "A", 0.9),
    # The partner serves next, so the ball decides. The serves had guessed A.
    Seen("p1", "server loses", "A", 0.5),
    # The other team serves next. The ball doesn't show who won.
    Seen("p2", "nobody knows", "B", 0.9),
    # The game's last rally has no next serve.
    Seen("p3", "server wins", None, 0.55),
]


def test_without_a_rule_every_rally_keeps_the_serves_winner(tmp_path, recording):
    rallies = write(tmp_path, recording, GAME).events()

    assert winners(rallies) == [(s.serves, s.serves and "next_serve", s.conf) for s in GAME]
    assert [r.end_reason for r in rallies] == ["double_bounce", "net", None, "double_bounce"]


def test_a_rule_changes_only_the_winner_its_source_and_the_conf(tmp_path, recording):
    run = write(tmp_path, recording, GAME)
    before = run.events()
    _, found = run.files()
    picked = run.events(BALL_FIRST)

    changed = {"winner_team", "winner_source", "conf"}
    assert picked != before
    assert [r.model_dump(exclude=changed) for r in picked] == [
        r.model_dump(exclude=changed) for r in before
    ]
    assert run.files()[1] == found


def test_with_a_rule_the_ball_and_the_serves_give_each_winner(tmp_path, recording):
    assert winners(write(tmp_path, recording, GAME).events(BALL_FIRST)) == [
        ("A", "ball", 0.9),
        ("B", "ball", 0.5 * (1 - 0.5)),
        ("B", "next_serve", 0.9),
        ("B", "ball", 0.55),
    ]


def test_a_ball_and_serves_that_disagree_follow_the_rule(tmp_path, recording):
    """The other team serves next, so the serves settle that A lost. The ball shows that A won."""
    run = write(tmp_path, recording, [Seen("p1", "server wins", "B", 0.9), GAME[-1]])

    ball, serves, unsure = (run.events(r)[0] for r in (BALL_FIRST, SERVES_FIRST, NEVER_SURE))

    assert (ball.winner_team, ball.winner_source) == ("A", "ball")
    assert ball.conf <= 0.9 * (1 - 0.9) + 1e-9
    assert (serves.winner_team, serves.winner_source) == ("B", "next_serve")
    assert serves.conf <= 0.9 * (1 - 0.6) + 1e-9
    assert unsure == serves


def test_a_replay_gets_no_winner(tmp_path, recording):
    replay = Seen("p1", "server wins", None, 0.9, replay=True)
    picked = write(tmp_path, recording, [replay, *GAME[1:]]).events(BALL_FIRST)

    assert winners(picked)[0] == (None, None, 0.9)


def test_the_next_games_serve_says_nothing_about_a_games_last_rally(tmp_path, recording):
    """The rallies stage names no winner here. This one has one, to show that nothing backs it:
    if the next game's serve by the other team counted, it would settle the rally for B."""
    last = Seen("p1", "server wins", "B", 0.9)
    run = write(tmp_path, recording, [last], [Seen("p3", "server loses", None, 0.55)])

    first, second = run.events(NEVER_SURE)

    assert (first.winner_team, first.winner_source) == ("A", "ball")
    assert winners([second]) == [("A", "ball", 0.55)]


@pytest.mark.parametrize("rule", [BALL_FIRST, SERVES_FIRST, NEVER_SURE])
def test_a_second_run_picks_from_the_serves_answer_again(tmp_path, recording, rule):
    """Each rule also runs after another one, on the events.json that one wrote."""
    disagree = [Seen("p1", "server wins", "B", 0.9), Seen("p3", "server loses", "B", 0.9), GAME[-1]]
    run = write(tmp_path, recording, disagree)
    copy = (run.folder / "rallies_stage.json").read_bytes()
    run.events(rule)
    once = run.files()

    run.events(rule)
    assert run.files() == once
    for other in (None, BALL_FIRST, SERVES_FIRST):
        run.events(other)
    run.events(rule)
    assert run.files() == once
    assert (run.folder / "rallies_stage.json").read_bytes() == copy


def test_a_next_serve_that_moved_keeps_its_gap_from_the_rallies_stage(tmp_path, recording):
    """The next rally's start moves back 15 frames to its serve. The longest clear gap is between
    the gap after the move and the one before it, and the one before it counts."""
    late = Seen("p3", "server wins", None, 0.55, starts_late=20)
    run = write(tmp_path, recording, [Seen("p1", "server wins", "B", 0.9), late])
    here, after = load(EventLog, run.folder / "rallies_stage.json").games[0].rallies
    moved = run.events()[1]
    assert moved.start_frame == after.start_frame - 15
    limit = (moved.start_t + after.start_t) / 2 - here.end_t

    picked = run.events(WinnerRule(first="serves", ball_min_conf=0.6, clear_gap_s=limit))

    assert (picked[0].winner_team, picked[0].winner_source) == ("A", "ball")


def test_the_log_line_names_the_rule_only_when_there_is_one(tmp_path, recording):
    run = write(tmp_path, recording, GAME)
    lines: list[str] = []
    run.events(log=lines.append)
    run.events(SERVES_FIRST, log=lines.append)

    assert "winner" not in lines[0]
    assert lines[1] == f"{lines[0]}; winners picked with {SERVES_FIRST}"
