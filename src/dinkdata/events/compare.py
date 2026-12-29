"""Which inputs help the trained spotter (DESIGN 6.7): `dink events compare`.

It trains on the silver games of every camera but one, looks for the events of the camera left out,
and does that for each camera. It starts from the ball's motion alone and adds the other groups of
inputs one at a time, in the order of `GROUPS`, so each step's row is the "before" of the next. The
rule spotter comes first, on the same rallies, because the steps before the players name no hitter
to compare with.

It scores the spotter alone. The rally decoder ends a rally at the first event it gets wrong, which
would hide what the inputs do. So every candidate that is likely enough for the decoder counts as
an event, of its likeliest kind and by its likeliest player. Events pair with the labels' as in
`dink eval`.

It looks at each labelled rally, the 10 frames before its serve and 2 frames after its end. An event
found before the serve is a false one (K21). A run's rally can start earlier still, and what the
spotter finds there doesn't show here.

Only silver labels of train games are read, as in training, and nothing is written.
"""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from dinkdata.contracts.common import PlayerId
from dinkdata.contracts.events import Bounce, Event, Hit, Net
from dinkdata.eval.events import TYPES, match_events
from dinkdata.events.decode import MIN_P
from dinkdata.events.inputs import GROUPS
from dinkdata.events.spot import Candidate, spot
from dinkdata.events.train import SilverGame, SpotterConfig, SpotterTrainError, fit, read_games
from dinkdata.events.wrists import PLAYER_IDS

RULES = "rules"
STEPS: tuple[str, ...] = (RULES, *GROUPS)
"""The rule spotter, then each group as it joins the ones before it."""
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
    for n, step in enumerate(STEPS):
        whole = Score()
        for camera in cameras:
            left_out = [game for game in games if game.camera_id == camera]
            if step == RULES:
                found = [spot(game.ball, game.view, game.wrists) for game in left_out]
            else:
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
    return step if step in (RULES, STEPS[1]) else f"+ {step}"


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


def _event(c: Candidate) -> Event | None:
    """The candidate as an event of its likeliest kind, or None when it is less likely than the
    decoder asks for."""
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
