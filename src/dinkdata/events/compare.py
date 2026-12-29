"""Which inputs help the trained spotter (DESIGN 6.7): `dink events compare`.

It trains on the silver games of every camera but one, looks for the events of the camera left out,
and does that for each camera. It starts from the ball's motion alone and adds the other groups of
inputs one at a time, in the order of `GROUPS`, so each step's row is the "before" of the next. The
steps before the players name no hitter.

It scores the spotter alone. The rally decoder ends a rally at the first event it gets wrong, which
would hide what the inputs do. So every candidate that is likely enough for the decoder counts as
an event, of its likeliest kind and by its likeliest player. Events pair with the labels' as in
`dink eval`.

It looks at each labelled rally, the 10 frames before its serve and 2 frames after its end. An event
found before the serve is a false one (K21). A run's rally can start earlier still, and what the
spotter finds there doesn't show here.

Only silver labels of train games are read, as in training, and nothing is written.

`count_silver_end_reasons` and `end_reason_table` score a decoder's end reasons on the same silver
games, for picking its settings. They use the rules of the end-reason rows of `dink eval`, which
never reads silver. They count every reviewed rally, also in a game that isn't reviewed to its end.
"""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from dinkdata.contracts.catalog import SETUPS
from dinkdata.contracts.common import CameraSetup, PlayerId
from dinkdata.contracts.events import Bounce, Event, Hit, Net
from dinkdata.contracts.game_log import EventLog
from dinkdata.eval.bootstrap import estimate
from dinkdata.eval.end_reasons import EndReasons, count_end_reasons
from dinkdata.eval.events import TYPES, match_events
from dinkdata.eval.match import MAX_SERVE_GAP_S, match_starts
from dinkdata.eval.report import number
from dinkdata.events.candidate import Candidate
from dinkdata.events.decode import MIN_P
from dinkdata.events.inputs import GROUPS
from dinkdata.events.train import SilverGame, SpotterConfig, SpotterTrainError, fit, read_games
from dinkdata.events.wrists import PLAYER_IDS

STEPS: tuple[str, ...] = tuple(GROUPS)
"""Each group as it joins the ones before it."""
ALL = "all"


@dataclass
class Score:
    """Counts by kind of event, so the scores of several games add up."""

    labelled: Counter[str] = field(default_factory=Counter)
    found: Counter[str] = field(default_factory=Counter)
    paired: Counter[str] = field(default_factory=Counter)
    named: int = 0
    """The hits of `known` where the spotter names a player."""
    right: int = 0
    """The hits of `known` where it names the labelled one."""
    known: int = 0
    """The paired hits whose labelled player is matched to one of the run's there."""

    def add(self, other: "Score") -> None:
        self.labelled += other.labelled
        self.found += other.found
        self.paired += other.paired
        self.named += other.named
        self.right += other.right
        self.known += other.known

    def f1(self, kind: str) -> float | None:
        """None when nobody has such an event."""
        both = self.labelled[kind] + self.found[kind]
        return 2 * self.paired[kind] / both if both else None

    @property
    def hitter_accuracy(self) -> float | None:
        """The share of `known` that is right. None when the spotter names nobody at all."""
        return self.right / self.known if self.named and self.known else None


@dataclass(frozen=True)
class Row:
    step: str
    camera: str
    """The camera left out, or `all` for the sum of them."""
    score: Score


def compare(
    folder: Path, config: SpotterConfig, *, log: Callable[[str], None] = print
) -> list[Row]:
    """A row for each step and camera left out. The groups in `config` aren't used."""
    games = read_games(folder, config.run, players=True, log=log)
    cameras = sorted({game.camera_id for game in games})
    if len(cameras) < 2:
        raise SpotterTrainError("leaving a camera out needs games from at least 2 cameras")
    rows = []
    for n, step in enumerate(STEPS, 1):
        whole = Score()
        for camera in cameras:
            left_out = [game for game in games if game.camera_id == camera]
            others = [game for game in games if game.camera_id != camera]
            spotter = fit(others, config.model_copy(update={"inputs": list(GROUPS)[:n]}))
            found = [spotter.judge(g.ball, g.inputs, g.spans) for g in left_out]
            score = Score()
            for game, candidates in zip(left_out, found, strict=True):
                score.add(score_game(game, candidates))
            rows.append(Row(step, camera, score))
            whole.add(score)
        rows.append(Row(step, ALL, whole))
        log(f"{_label(step)}: done")
    return rows


def table(rows: Sequence[Row]) -> str:
    """The rows as a Markdown table. The count behind each number is what it rests on: the labelled
    events of that kind, and for the hitter the hits found whose labelled player is matched."""

    def shown(value: float | None, count: int) -> str:
        return f"none ({count})" if value is None else f"{value:.3f} ({count})"

    lines = [
        "| Inputs | Camera left out | Hit F1 | Bounce F1 | Net F1 | Hitter accuracy |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        score = row.score
        cells = [_label(row.step), row.camera]
        cells += [shown(score.f1(kind), score.labelled[kind]) for kind in TYPES]
        cells.append(shown(score.hitter_accuracy, score.known if score.named else 0))
        lines.append(f"| {' | '.join(cells)} |")
    return "\n".join(lines)


def _label(step: str) -> str:
    return step if step == STEPS[0] else f"+ {step}"


def score_game(game: SilverGame, candidates: Sequence[Candidate]) -> Score:
    """Count what a spotter found in the labelled rallies of one game."""
    score = Score()
    for (rally, names), (first, last) in zip(game.rallies, game.spans, strict=True):
        inside = [c for c in candidates if first <= c.frame <= last]
        found = [event for c in inside if (event := _event(c)) is not None]
        pairs = match_events(rally.events, found)
        score.labelled += Counter(e.type for e in rally.events)
        score.found += Counter(e.type for e in found)
        score.paired += Counter(label.type for label, _ in pairs)
        for label, event in pairs:
            if not (isinstance(label, Hit) and isinstance(event, Hit)):
                continue
            if names is not None and label.id in names.run_id:
                score.known += 1
                score.named += event.player is not None
                score.right += event.player == names.run_id[label.id]
    return score


def count_silver_end_reasons(game: SilverGame, run: EventLog) -> EndReasons:
    """Count the end reasons of `run`, a game log of the same video, against the reviewed silver
    rallies. They pair by serve within 3 s, as in the end-reason rows of `dink eval`."""
    labelled = [rally for rally, _ in game.rallies]
    found = [rally for g in run.games for rally in g.rallies]
    return count_end_reasons(match_starts(labelled, found, MAX_SERVE_GAP_S))


def end_reason_table(games: Sequence[tuple[CameraSetup, EndReasons]]) -> str:
    """Each game's camera setup and counts as a Markdown table, for all games and by setup. The
    intervals resample whole games, as in `dink eval`."""

    def share(parts: Sequence[tuple[int, int]]) -> str:
        measured = [(num, den) for num, den in parts if den]
        if not measured:
            return "none, n=0"
        value, lo, hi = estimate(
            measured, lambda some: sum(num for num, _ in some) / sum(den for _, den in some)
        )
        n = sum(den for _, den in measured)
        return f"{number(value)} ({number(lo)} to {number(hi)}), n={n}"

    lines = [
        "| Setup | End reason given | End reason right | Left out as unexplained |",
        "|---|---|---|---|",
    ]
    for setup in ("all", *SETUPS):
        some = [ends for s, ends in games if setup in ("all", s)]
        if some:
            given = share([(e.given, e.known) for e in some])
            right = share([(e.right, e.given) for e in some])
            lines.append(f"| {setup} | {given} | {right} | {sum(e.unexplained for e in some)} |")
    return "\n".join(lines)


def _event(c: Candidate) -> Event | None:
    """The candidate as an event of its likeliest kind, or None when it is less likely than the
    greedy decoder asks for."""
    p, kind = max((c.p_hit, "hit"), (c.p_bounce, "bounce"), (c.p_net, "net"))
    if p < MIN_P:
        return None
    same = {"id": f"e{c.frame}", "frame": c.frame, "t": c.t, "conf": p}
    if kind == "hit":
        player: PlayerId | None = None
        if c.hitter is not None:
            player = PLAYER_IDS[c.hitter.index(max(c.hitter))]
        return Hit(**same, type="hit", player=player, shot_index=1, volley=False)
    if kind == "bounce":
        return Bounce.model_validate(
            same
            | {"type": "bounce", "image_xy": None, "court_xy": None, "in": None}
            | {"close_call": False}
        )
    return Net(**same, type="net")
