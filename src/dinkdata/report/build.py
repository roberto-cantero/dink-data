"""Build report.html, the one page a recording's players read (DESIGN 3.1, 6.11). Owner: Robby.

The page has a section per game and a card per player, with the player's photo, their stats and
their landing map. A stat that didn't ship shows "Not measured" and a plain reason, and never its
value. A stat in `NOT_ACCURATE_YET` shows the same, even when it shipped. The page shows no score
and no number derived from it (ADR 0019), so nothing here reads a rally's winner or counts
rallies, and `_held_back` hides a count whose gaps would show which team won. The photos are
inside the file, so it opens anywhere.
"""

from base64 import b64encode
from bisect import bisect_left
from collections import Counter
from collections.abc import Mapping, Sequence, Set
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
    "landing_map": "Landing map",
}
"""Each stat's name on the page, in the order the page shows them.

`serve_faults` is left out. Divided by the share of serves that weren't in, it gives the player's
serve total (see `_row`).
"""

NOT_ACCURATE_YET: frozenset[StatName] = frozenset(
    {
        "serve_in_pct",
        "serve_depth",
        "return_in_pct",
        "return_depth",
        "winners",
        "net_errors",
        "out_errors",
    }
)
"""Stats the page hides for every player, whatever stats.json says, because they haven't met the
shipping rules on test (#316, #319). docs/STATS.md says what takes a stat off this list."""

COURT_STATS: dict[str, frozenset[StatName]] = {
    "serve": frozenset({"serve_in_pct", "serve_depth"}),
    "return": frozenset({"return_in_pct", "return_depth"}),
    "out_error": frozenset({"out_errors"}),
}
"""The stats measured from the same shots as each court of the landing map. The page draws a court
only when none of its stats is in `NOT_ACCURATE_YET`."""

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
    "not_accurate_yet": "We can't measure this accurately enough yet.",
}
"""The reasons in docs/STATS.md in plain words. `not_accurate_yet` is the page's own, for
`NOT_ACCURATE_YET`, and never in stats.json."""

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
"""Floor shown around the court. A serve or return that bounced farther out shades this strip, and
the out-error court grows to fit its marks."""

SHARE_STEPS = (0.10, 0.25, 0.50)
"""The largest share of shots in each step of shading but the last. The map has steps, not exact
shares, so it can't be used to work out how many shots there were."""


@dataclass(frozen=True)
class Row:
    label: str
    value: str | None
    """None when the stat didn't ship."""
    note: str | None
    """Why a stat wasn't measured."""


@dataclass(frozen=True)
class Zone:
    """A shaded rectangle of floor, in court feet (docs/COURT.md)."""

    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True)
class CourtMap:
    """One court of a landing map. Every number is in court feet (docs/COURT.md)."""

    kind: str
    name: str
    view_box: str
    shades: dict[Zone, int]
    """How strong each zone's colour is, from 1 to 4."""
    marks: Sequence[zones.Point]


@dataclass(frozen=True)
class Card:
    label: str
    photo: str | None
    rows: list[Row]
    courts: list[CourtMap]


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
    drawn = {kind for kind, names in COURT_STATS.items() if NOT_ACCURATE_YET.isdisjoint(names)}

    def card(game: Game, player: PlayerId, label: str) -> Card:
        try:
            mine = {name: by_key[game.id, player, name] for name in LABELS}
        except KeyError as error:
            raise ValueError(f"stats.json has no entry for {error}. Run stats again") from None
        hidden = {
            name: "not_accurate_yet" if name in NOT_ACCURATE_YET else held.get((game.id, name))
            for name in LABELS
        }
        no_count = hidden["out_errors"] or mine["out_errors"].reason
        points = mine["landing_map"]
        courts = _landing_map(points, drawn if no_count is None else drawn - {"out_error"})
        if courts:
            del mine["landing_map"]
        elif not drawn:  # the same for all 4 players, whether or not their map shipped
            hidden["landing_map"] = "not_accurate_yet"
        elif points.shipped and isinstance(points.value, LandingMap):
            # Its only bounces are on courts left out.
            bounced = {kind for kind, found in _bounces(points.value).items() if found}
            if bounced - drawn:
                hidden["landing_map"] = "not_accurate_yet"
            elif bounced:
                hidden["landing_map"] = no_count
        rows = [_row(s, hidden[name]) for name, s in mine.items()]
        return Card(label, images.get(player), rows, courts)

    sections = [
        GameSection(
            number=number,
            minutes=max(1, round((game.end_t - game.start_t) / 60)),
            cards=[card(game, p.id, p.label) for p in log.players],
        )
        for number, game in enumerate(log.games, start=1)
    ]
    percentages = any(
        row.value and "%" in row.value for s in sections for c in s.cards for row in c.rows
    )
    environment = Environment(
        loader=FileSystemLoader(Path(__file__).parent),
        autoescape=True,
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    recorded = None if recorded_on is None else f"{recorded_on.day} {recorded_on:%B %Y}"
    return environment.get_template(TEMPLATE).render(
        games=sections, recorded_on=recorded, court=zones, percentages=percentages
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
    """One stat's line. `held` is the reason it is hidden for every player, if it is.

    Percentages and depths are rounded shares, with no count of shots. Partners' serve counts add
    up to about the rallies their team served, which can show which team lost (ADR 0019).
    """
    label = LABELS[stat.stat]
    reason = held or stat.reason
    if reason is not None:
        return Row(label, None, REASONS.get(reason, OTHER_REASON))
    value = stat.value
    if isinstance(value, LandingMap):  # drawn as a map, so a row means it has no points
        return Row(label, None, REASONS["no_bounces"])
    if isinstance(value, Depth):
        counts = (("deep", value.deep), ("medium", value.medium), ("short", value.short))
        total = sum(n for _, n in counts)
        if total == 0:
            none_in = "no_serves_in" if stat.stat == "serve_depth" else "no_returns_in"
            return Row(label, None, REASONS[none_in])
        # A no-break space keeps each share with its word on a narrow phone.
        return Row(
            label, ", ".join(f"{_share(n, total)}\u00a0{bucket}" for bucket, n in counts), None
        )
    if stat.num is not None and stat.den:
        return Row(label, _share(stat.num, stat.den), None)
    return Row(label, str(value), None)


def _share(part: int, total: int) -> str:
    """A share to the nearest 10%, halves up. A whole percentage of a few shots often fits only
    one total (K12)."""
    return f"{(20 * part + total) // (2 * total) * 10}%"


def _bounces(points: LandingMap) -> dict[str, list[zones.Point]]:
    """The map's bounces by the kind of court they go on."""
    return {"serve": points.serve, "return": points.return_, "out_error": points.out_error}


def _landing_map(stat: Stat, kinds: Set[str]) -> list[CourtMap]:
    """The player's landing map, a court for each kind of shot in `kinds`. Empty when it didn't
    ship or has no points on those courts.

    Serves and returns are shaded by share, because their marks could be counted (see `_row`).
    Out errors are marks, so the caller asks for them only when the table shows their count.
    """
    points = stat.value
    if not stat.shipped or not isinstance(points, LandingMap):
        return []
    courts = [
        CourtMap("serve", "Serves", _view_box([]), _shades(points.serve), []),
        CourtMap("return", "Returns", _view_box([]), _shades(points.return_), []),
        CourtMap("out_error", "Out errors", _view_box(points.out_error), {}, points.out_error),
    ]
    return [c for c in courts if c.kind in kinds and (c.shades or c.marks)]


def _view_box(points: Sequence[zones.Point]) -> str:
    """The floor to draw: the court, its margin and every point."""
    left = min([0.0, *(x for x, _ in points)]) - MAP_MARGIN_FT
    top = min([0.0, *(y for _, y in points)]) - MAP_MARGIN_FT
    right = max([zones.WIDTH, *(x for x, _ in points)]) + MAP_MARGIN_FT
    bottom = max([zones.LENGTH, *(y for _, y in points)]) + MAP_MARGIN_FT
    return f"{left:g} {top:g} {right - left:g} {bottom - top:g}"


def _shades(points: Sequence[zones.Point]) -> dict[Zone, int]:
    """Each zone with a bounce, and its step of shading by the share of the bounces in it."""
    found = Counter(_zone(p) for p in points)
    return {
        zone: bisect_left(SHARE_STEPS, n / len(points)) + 1
        for zone, n in sorted(found.items(), key=lambda item: (item[0].y, item[0].x))
    }


def _zone(point: zones.Point) -> Zone:
    """The zone a bounce is in. Zones split each half at the centre line, at the depth buckets in
    docs/STATS.md and at the kitchen line, and a strip around the court holds the balls out."""
    x = point[0]
    if x < 0:
        left, right = -MAP_MARGIN_FT, 0.0
    elif x <= zones.CENTRE_X:
        left, right = 0.0, zones.CENTRE_X
    elif x <= zones.WIDTH:
        left, right = zones.CENTRE_X, zones.WIDTH
    else:
        left, right = zones.WIDTH, zones.WIDTH + MAP_MARGIN_FT
    feet = zones.feet_to_baseline(point)
    if feet < 0:
        start, end = -MAP_MARGIN_FT, 0.0
    elif feet <= zones.DEEP_FT:
        start, end = 0.0, zones.DEEP_FT
    elif feet <= zones.MEDIUM_FT:
        start, end = zones.DEEP_FT, zones.MEDIUM_FT
    elif feet < zones.FAR_KITCHEN_Y:
        start, end = zones.MEDIUM_FT, zones.FAR_KITCHEN_Y
    else:
        start, end = zones.FAR_KITCHEN_Y, zones.NET_Y
    top = zones.LENGTH - end if zones.half(point) == "near" else start
    return Zone(left, top, right - left, end - start)
