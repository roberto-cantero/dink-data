"""Build report.html, the one page a recording's players read (DESIGN 3.1, 6.11). Owner: Robby.

The page has a section per game and a card per player, with the player's photo, their stats and
their landing map. A stat that didn't ship shows "Not measured" and a plain reason, and never its
value. The page shows no score and no number derived from it (ADR 0019), so nothing here reads a
rally's winner or counts rallies, and `_held_back` hides a count whose gaps would show which team
won. The photos are inside the file, so it opens anywhere.
"""

from base64 import b64encode
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from dinkdata.contracts.common import PlayerId
from dinkdata.contracts.game_log import EventLog, Game
from dinkdata.contracts.stats import (
    COUNT_STATS,
    Depth,
    LandingMap,
    Stat,
    StatName,
    Stats,
    check_stats,
)
from dinkdata.court import zones

TEMPLATE = "report.html.j2"

LABELS: dict[StatName, str] = {
    "serve_in_pct": "Serves in",
    "serve_depth": "Serve depth",
    "return_in_pct": "Returns in",
    "return_depth": "Return depth",
    "winners": "Winners",
    "net_errors": "Net errors",
    "out_errors": "Out errors",
    "serve_faults": "Serve faults",
    "landing_map": "Landing map",
}
"""Every stat's name on the page, in the order the page shows them."""

REASONS = {
    "no_rallies": "We found no rallies in this game.",
    "no_serves": "We saw no serve we could judge.",
    "no_returns": "We saw no return we could judge.",
    "no_serves_in": "None of the serves we saw landed in.",
    "no_returns_in": "None of the returns we saw landed in.",
    "no_bounces": "We saw no bounces to put on the map.",
    "near_court_not_visible": "The camera can't see the near side of the court.",
    "bounces_not_visible": "The camera couldn't see where the ball bounced.",
    "close_call_review": "A person still has to check a close line call.",
    "low_attribution_conf": "We couldn't tell which player hit the ball.",
    "winner_unknown": "We couldn't tell which team took some rallies.",
    "events_missing": "We couldn't follow the shots in some rallies.",
    "end_unknown": "We couldn't see how some rallies ended.",
    "low_conf": "We weren't sure enough to show this.",
}
"""The reasons in docs/STATS.md in plain words."""

OTHER_REASON = "We couldn't measure this from the video."
"""For a reason the contract allows and docs/STATS.md doesn't list."""

HELD_REASONS = (
    "events_missing",
    "end_unknown",
    "low_attribution_conf",
    "winner_unknown",
    "bounces_not_visible",
    "close_call_review",
)
"""Why a count is hidden for everyone, broadest first. The page shows the first that applies."""

MAP_MARGIN_FT = 3.0
"""Floor shown around the court. The map grows to fit a ball that bounced farther out."""


@dataclass(frozen=True)
class Row:
    label: str
    value: str | None
    """None when the stat didn't ship."""
    note: str | None
    """How many shots a percentage counts, or why a stat wasn't measured."""


@dataclass(frozen=True)
class CourtMap:
    """A landing map. Every number is in court feet (docs/COURT.md)."""

    view_box: str
    points: LandingMap


@dataclass(frozen=True)
class Card:
    label: str
    photo: str | None
    rows: list[Row]
    map: CourtMap | None


@dataclass(frozen=True)
class GameSection:
    number: int
    minutes: int
    cards: list[Card]


def render_report(
    log: EventLog, stats: Stats, photos: Mapping[PlayerId, bytes], recorded_on: date | None
) -> str:
    """The page's HTML. `photos` holds each player's photo crop as a JPEG.

    Raises ValueError when `stats` doesn't belong to `log` or misses a stat.
    """
    problems = check_stats(stats, log)
    if problems:
        raise ValueError("; ".join(problems))
    by_key = {(s.game, s.subject, s.stat): s for s in stats.stats}
    images = {p: "data:image/jpeg;base64," + b64encode(b).decode() for p, b in photos.items()}

    held = _held_back(stats)

    def card(game: Game, player: PlayerId, label: str) -> Card:
        try:
            mine = [by_key[game.id, player, name] for name in LABELS]
        except KeyError as error:
            raise ValueError(f"stats.json has no entry for {error}. Run stats again") from None
        points = next(s for s in mine if s.stat == "landing_map")
        shown = _court_map(points)
        rows = [
            _row(s, held.get((game.id, s.stat))) for s in mine if s is not points or shown is None
        ]
        return Card(label, images.get(player), rows, shown)

    sections = [
        GameSection(
            number=number,
            minutes=max(1, round((game.end_t - game.start_t) / 60)),
            cards=[card(game, p.id, p.label) for p in log.players],
        )
        for number, game in enumerate(log.games, start=1)
    ]
    environment = Environment(
        loader=FileSystemLoader(Path(__file__).parent),
        autoescape=True,
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    recorded = None if recorded_on is None else f"{recorded_on.day} {recorded_on:%B %Y}"
    return environment.get_template(TEMPLATE).render(
        games=sections, recorded_on=recorded, court=zones
    )


def _held_back(stats: Stats) -> dict[tuple[str, StatName], str]:
    """The counts to hide for all 4 players of a game, with the one reason they all show.

    When nobody knows who hit a rally's last shot, `compute_stats` leaves the rally out of a
    count for one team only: winners for the team that won it, errors for the team that lost it.
    If that stops the count shipping for that team while the other team's ships, the page shows
    which team won (K11). A stat gives only its most common reason, so an unknown hitter can hide
    behind any other one. So a count that rallies were left out of, and that didn't ship for one
    player, is hidden for everyone. `low_conf` means no rally was left out.
    """
    reasons: dict[tuple[str, StatName], set[str]] = {}
    for s in stats.stats:
        if s.stat in COUNT_STATS and s.reason not in (None, "low_conf"):
            reasons.setdefault((s.game, s.stat), set()).add(s.reason)
    rank = {reason: n for n, reason in enumerate(HELD_REASONS)}
    return {
        key: min(found, key=lambda r: (rank.get(r, len(rank)), r)) for key, found in reasons.items()
    }


def _row(stat: Stat, held: str | None) -> Row:
    """One stat's line. `held` is the reason it is hidden for every player, if it is."""
    label = LABELS[stat.stat]
    reason = held or stat.reason
    if reason is not None:
        return Row(label, None, REASONS.get(reason, OTHER_REASON))
    value = stat.value
    if isinstance(value, LandingMap):  # drawn as a map, so a row means it has no points
        return Row(label, None, REASONS["no_bounces"])
    if isinstance(value, Depth):
        counts = (("deep", value.deep), ("medium", value.medium), ("short", value.short))
        # A no-break space keeps each count with its word on a narrow phone.
        return Row(label, ", ".join(f"{n}\u00a0{bucket}" for bucket, n in counts), None)
    if stat.den is not None:
        return Row(label, f"{value:.0%}", f"{stat.num} of {stat.den}")
    return Row(label, str(value), None)


def _court_map(stat: Stat) -> CourtMap | None:
    """The player's landing map, or None when it didn't ship or has no points."""
    points = stat.value
    if not stat.shipped or not isinstance(points, LandingMap):
        return None
    every = [*points.serve, *points.return_, *points.out_error]
    if not every:
        return None
    xs, ys = zip(*every, strict=True)
    left = min(0.0, *xs) - MAP_MARGIN_FT
    top = min(0.0, *ys) - MAP_MARGIN_FT
    right = max(zones.WIDTH, *xs) + MAP_MARGIN_FT
    bottom = max(zones.LENGTH, *ys) + MAP_MARGIN_FT
    return CourtMap(f"{left:g} {top:g} {right - left:g} {bottom - top:g}", points)
