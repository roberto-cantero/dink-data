"""The v1 stats as pure functions of the game log (docs/STATS.md).

`compute_stats` reads an `EventLog` and returns `Stats`: every v1 stat for every player in
every game. It reads no video and runs no model. Each stat collects items of evidence.

- A counted item adds to the stat. Its confidence is the lowest of the confidences of the events
  it used and one more. For an error or a winner that is the rally's `conf`. For a serve it is
  `serve.conf`, and for a return the higher of the two. The rally's `conf` also holds the doubt
  about who won, which says nothing about where a serve or a return landed (#272). A serve or
  return that only the end reason calls not in takes the rally's `conf` too.
- A left-out item might belong to the stat but couldn't be judged, such as a serve whose
  bounce the camera didn't see or an error by an unknown hitter. It carries a reason. A serve
  whose server is unknown (`serve.conf` below KNOWN_SERVER_CONF) is left out for both players
  of the serving team, in serve in %, serve depth, serve faults, winners and the landing map.

A team that plays from an end where the camera's framing misses the partner-identity target gets
no serve in %, serve depth or serve faults, and its landing map leaves out its serves
(`dinkdata.stats.serve_ends`). Its other stats and the other team's stats don't change.

A stat's confidence is the mean confidence of its counted items times the share of its evidence
that was counted. For a percentage, a depth or the landing map, that is the share of its items.
For the four counts it is the share of the game's rallies, because every rally that was judged
and wasn't the player's error or winner is evidence too. A stat with nothing counted takes the
mean `conf` of the game's rallies in place of its items' mean, because a count of 0 is only as
sure as the rallies are. The stat ships if its confidence reaches SHIP_THRESHOLD and, for a
percentage, depth or landing map, it has something to show. Otherwise its reason is the most
common reason its items were left out, or `low_conf`.

A count ships for no one in a game where more than MAX_LEFT_OUT of the rallies were left out of
that count, because too many of its errors or winners could be missing.
"""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from statistics import mean
from typing import get_args

from dinkdata.contracts.common import PlayerId, Team, team_of
from dinkdata.contracts.events import Hit
from dinkdata.contracts.game_log import EventLog, Game, Rally
from dinkdata.contracts.games import KNOWN_SERVER_CONF
from dinkdata.contracts.stats import (
    Depth,
    LandingMap,
    Reason,
    Stat,
    StatName,
    Stats,
    Value,
    check_stats,
)
from dinkdata.court.zones import (
    Point,
    depth_bucket,
    feet_to_baseline,
    half,
    in_court,
    in_service_court,
    other_half,
)
from dinkdata.stats.serve_ends import ServeView, teams_without_serve_stats
from dinkdata.stats.shots import (
    counted_rallies,
    first_bounce,
    hits,
    last_hit,
    next_hit,
    receivers_half,
    shot,
    team_half,
)

UNKNOWN_END = (None, "unexplained")
PLAYERS: tuple[PlayerId, ...] = get_args(PlayerId)
STAT_NAMES: tuple[StatName, ...] = get_args(StatName)

SHIP_THRESHOLD: dict[StatName, float] = dict.fromkeys(STAT_NAMES, 0.5)
"""Provisional. Beta-review corrections set the real values (docs/DESIGN.md 3.4)."""

MAX_LEFT_OUT = 0.15
"""The share of a game's rallies that can be left out of one count. Past it, that count ships
for no one. Provisional until real games set it."""

UNSURE: Reason = "low_attribution_conf"
"""Why a team gets no serve stats when its end misses the partner-identity target."""

NO_ATTRIBUTION: set[Reason] = {"low_attribution_conf", "winner_unknown", "events_missing"}
"""Reasons that mean the item isn't known to be this player's, so no landing map point."""


@dataclass(frozen=True)
class Item:
    """One piece of evidence for a stat.

    `players` is one player when the item is attributed, or every player it might belong to
    when it isn't. `left_out` is set when the item couldn't be judged.
    """

    players: tuple[PlayerId, ...]
    conf: float
    left_out: Reason | None = None
    landed_in: bool | None = None
    point: Point | None = None


def team(name: Team) -> tuple[PlayerId, ...]:
    return tuple(p for p in PLAYERS if team_of(p) == name)


def other_team(name: Team) -> Team:
    return "B" if name == "A" else "A"


def compute_stats(log: EventLog, run_id: str, view: ServeView | None = None) -> Stats:
    """Every v1 stat for every player in every game of the log.

    `view` holds the camera's framing and each team's half, for the rule that leaves out a team's
    serve stats (`dinkdata.stats.serve_ends`). Without it that rule is skipped, as for gold, where
    a person named every server.

    Raises ValueError if the result breaks a rule between stats.json and events.json, which
    would be a bug here.
    """
    stats = Stats.model_validate(
        {
            "schema": "dinkdata.stats/v2",
            "video_id": log.video.id,
            "run_id": run_id,
            "stats": [s for game in log.games for s in game_stats(game, view)],
        }
    )
    problems = check_stats(stats, log)
    if problems:
        raise ValueError("; ".join(problems))
    return stats


def game_stats(game: Game, view: ServeView | None = None) -> list[Stat]:
    """One game's stats, for each player in turn, in the order of `StatName`."""
    rallies = counted_rallies(game)
    if not rallies:
        return [_no_rallies(game.id, p, name) for p in PLAYERS for name in STAT_NAMES]
    fallback = mean(r.conf for r in rallies)
    serves = [i for r in rallies if (i := judge_serve(r)) is not None]
    returns = [i for r in rallies if (i := judge_return(r)) is not None]
    counts = judge_counts(rallies)
    no_hits = [
        Item(PLAYERS, r.conf, left_out="events_missing") for r in rallies if last_hit(r) is None
    ]
    no_end = [
        Item(PLAYERS, r.conf, left_out="end_unknown")
        for r in rallies
        if last_hit(r) is not None and r.end_reason in UNKNOWN_END
    ]

    blocked = {name: _too_many_left_out(rallies, name) for name in counts}
    no_serve_stats = frozenset() if view is None else teams_without_serve_stats(rallies, view)
    serves = [_server_unsure(i) if _team(i) in no_serve_stats else i for i in serves]

    out: list[Stat] = []
    for p in PLAYERS:
        unsure = team_of(p) in no_serve_stats
        no_serves = UNSURE if unsure else "no_serves"

        def mine(items: list[Item], player: PlayerId = p) -> list[Item]:
            return [i for i in items if player in i.players]

        out += [
            _ratio(game.id, p, "serve_in_pct", mine(serves), fallback, no_serves),
            _depth(game.id, p, "serve_depth", mine(serves), fallback, no_serves),
            _ratio(game.id, p, "return_in_pct", mine(returns), fallback, "no_returns"),
            _depth(game.id, p, "return_depth", mine(returns), fallback, "no_returns"),
            *(
                _count(
                    game.id,
                    p,
                    name,
                    mine(counts[name]) + no_hits + no_end,
                    fallback,
                    len(rallies),
                    blocked[name] or (UNSURE if unsure and name == "serve_faults" else None),
                )
                for name in ("net_errors", "out_errors", "serve_faults")
            ),
            _count(
                game.id,
                p,
                "winners",
                mine(counts["winners"]) + no_hits,
                fallback,
                len(rallies),
                blocked["winners"],
            ),
            _landing_map(
                game.id,
                p,
                [] if unsure else mine(serves),
                mine(returns),
                mine(counts["out_errors"]),
                fallback,
                UNSURE if unsure else "no_bounces",
            ),
        ]
    return out


def _team(item: Item) -> Team:
    """The team of an item that belongs to one team, such as a serve."""
    return team_of(item.players[0])


def _server_unsure(serve: Item) -> Item:
    """The serve left out for both partners, as when its server is unknown."""
    return replace(serve, players=team(_team(serve)), left_out=UNSURE)


def unknown_counts(game: Game) -> set[tuple[PlayerId, StatName]]:
    """The counts that are 0 only because every item that might be the player's was left out.

    The eval takes these as unknown in gold (docs/EVAL.md). A rally left out for all 4 players
    says nothing about one player, so it isn't an item here.
    """
    unknown: set[tuple[PlayerId, StatName]] = set()
    for name, items in judge_counts(counted_rallies(game)).items():
        counted, left = _split(items)
        known = {p for i in counted for p in i.players}
        unknown |= {(p, name) for i in left for p in i.players if p not in known}
    return unknown


def judge_counts(rallies: list[Rally]) -> dict[StatName, list[Item]]:
    """The errors and winners that ended these rallies, under the count each belongs to."""
    items: dict[StatName, list[Item]] = {
        "net_errors": [],
        "out_errors": [],
        "serve_faults": [],
        "winners": [],
    }
    for r in rallies:
        if (error := judge_error(r)) is not None:
            items[error[0]].append(error[1])
        if (winner := judge_winner(r)) is not None:
            items["winners"].append(winner)
    return items


def _too_many_left_out(rallies: list[Rally], name: StatName) -> Reason | None:
    """Why the count ships for no one in this game, or None when few enough rallies were left out.

    It is the most common reason the game's rallies were left out of the count. The limit and the
    reason are the same for all 4 players, so they don't show who won.
    """
    reasons = [reason for r in rallies if (reason := _left_out_of(r, name)) is not None]
    if len(reasons) / len(rallies) <= MAX_LEFT_OUT:
        return None
    return Counter(reasons).most_common(1)[0][0]


def _left_out_of(rally: Rally, name: StatName) -> Reason | None:
    """Why the rally was left out of the count for any player, if it was."""
    if last_hit(rally) is None:
        return "events_missing"
    if name != "winners" and rally.end_reason in UNKNOWN_END:
        return "end_unknown"
    items = judge_counts([rally])[name]
    return next((i.left_out for i in items if i.left_out is not None), None)


# Judging one rally


def judge_serve(rally: Rally) -> Item | None:
    """Whether the serve's first bounce was in the diagonal service court.

    None when the receiver hit the serve before it bounced, so there was nothing to judge. When
    the server is unknown, the item is left out for both players of the serving team. The rally's
    `conf` counts only when the end reason alone says the serve wasn't in, because it also holds
    the doubt about who won.
    """
    server = rally.serve.server
    unknown = _server_unknown(rally)
    players = team(team_of(server)) if unknown else (server,)
    serve = shot(rally, 1)
    if serve is None:
        return Item(players, rally.serve.conf, left_out="events_missing")
    conf = min(rally.serve.conf, serve.conf)
    item = _judge_landing(
        rally, serve, players, conf, lambda p: in_service_court(p, rally.serve.side)
    )
    if _failed(rally, serve):
        item = _not_in(item or Item(players, conf), rally)
    if item is not None and unknown:
        item = replace(item, left_out="low_attribution_conf")
    return item


def _server_unknown(rally: Rally) -> bool:
    return rally.serve.conf < KNOWN_SERVER_CONF


def judge_return(rally: Rally) -> Item | None:
    """Whether the return's first bounce was in the servers' half.

    A return hit before the serve bounced is a fault, so it counts as not in. None when the
    rally has no return, or the servers hit the return before it bounced.

    A return needs the serving team, not which partner served. `serve.conf` and the rally's `conf`
    are both at most as sure as the team is, so the higher one counts. Doubt about who won lowers
    only the rally's. When the end reason alone says the return wasn't in, the rally's `conf`
    counts too.
    """
    receiving = team(other_team(team_of(rally.serve.server)))
    team_conf = max(rally.conf, rally.serve.conf)
    ret = shot(rally, 2)
    if ret is None:
        return None if hits(rally) else Item(receiving, team_conf, left_out="events_missing")
    returner = ret.player or rally.serve.receiver
    players = (returner,) if returner is not None else receiving
    conf = min(team_conf, ret.conf)
    receivers = receivers_half(rally)
    servers = None if receivers is None else other_half(receivers)

    def landed_in(p: Point) -> bool:
        return in_court(p) and (servers is None or half(p) == servers)

    item = _judge_landing(rally, ret, players, conf, landed_in)
    if _failed(rally, ret):
        item = _not_in(item or Item(players, conf), rally)
    elif ret.volley:
        item = replace(item or Item(players, conf), left_out=None, landed_in=False)
    if item is not None and returner is None:
        item = replace(item, left_out="low_attribution_conf")
    return item


def judge_error(rally: Rally) -> tuple[StatName, Item] | None:
    """The net error, out error or serve fault that ended the rally, if it ended in one.

    An error belongs only to the shot that ended the rally. When the hitter is unknown, the
    item is left out for every player who might have hit it. For a serve fault that is the
    serving team, and the server is unknown when `serve.conf` is below KNOWN_SERVER_CONF. A
    serve that ended the rally `unreturned`, by bouncing on the server's own side, is a serve
    fault with no landing point. An `unreturned` rally shot is no error. None when the rally has
    no hits or an unknown end. `game_stats` leaves those out for all 4 players, because leaving
    them out for one team would show who won.
    """
    end = rally.end_reason
    if end not in ("net", "out", "unreturned"):
        return None
    losers = PLAYERS if rally.winner_team is None else team(other_team(rally.winner_team))
    name: StatName = "net_errors" if end == "net" else "out_errors"
    final = last_hit(rally)
    if end == "unreturned" and (final is None or final.shot_index != 1):
        return None
    if final is None:
        return None
    is_serve = final.shot_index == 1
    if is_serve:
        name = "serve_faults"
    hitter = final.player
    if is_serve:
        hitter = None if _server_unknown(rally) else rally.serve.server
        losers = team(team_of(rally.serve.server))
    conf = min(rally.conf, final.conf)
    left_out: Reason | None = None
    point: Point | None = None
    landing = first_bounce(rally, final) if end == "out" else None
    if landing is not None:
        conf = min(conf, landing.conf)
        point = landing.court_xy
        if landing.close_call and not rally.reviewed:
            left_out = "close_call_review"
    if hitter is None:
        return name, Item(losers, conf, left_out="low_attribution_conf", point=point)
    return name, Item((hitter,), conf, left_out=left_out, point=point)


def judge_winner(rally: Rally) -> Item | None:
    """The winner the rally's last shot was, if it was one.

    The last shot is a winner when the hitter's team won and no opponent returned it: the ball
    bounced twice on the opponents' side, it hit an opponent (a fault with no opponent hit
    after the shot), or the end is unknown but the ball bounced in on the opponents' half and
    nothing came after it, as when the second bounce leaves the picture. None when the rally has
    no hits, because `game_stats` leaves it out for all 4 players. When the last shot is a serve
    whose server is unknown, the item is left out for both players of the serving team, whoever
    won, so leaving it out doesn't show who won.
    """
    end = rally.end_reason
    if end in ("net", "out", "unreturned"):
        return None
    winning = rally.winner_team
    final = last_hit(rally)
    if final is None:
        return None
    conf = min(rally.conf, final.conf)
    if final.shot_index == 1 and _server_unknown(rally):
        return Item(team(team_of(rally.serve.server)), conf, left_out="low_attribution_conf")
    if winning is None:
        players = (final.player,) if final.player is not None else PLAYERS
        return Item(players, conf, left_out="winner_unknown")
    if final.player is None:
        return Item(team(winning), conf, left_out="low_attribution_conf")
    if team_of(final.player) != winning:
        return None
    hitter = (final.player,)
    if end in ("double_bounce", "fault"):
        return Item(hitter, conf)
    landing = first_bounce(rally, final)
    if landing is None or landing.court_xy is None:
        return Item(hitter, conf, left_out="bounces_not_visible")
    conf = min(conf, landing.conf)
    if landing.close_call and not rally.reviewed:
        return Item(hitter, conf, left_out="close_call_review")
    opponents = team_half(rally, other_team(winning))
    if opponents is None:
        return Item(hitter, conf, left_out="bounces_not_visible")
    if in_court(landing.court_xy) and half(landing.court_xy) == opponents:
        return Item(hitter, conf)
    return None


def _failed(rally: Rally, hit: Hit) -> bool:
    """Whether the end reason alone says the shot wasn't in.

    A `net` shot never got over the net. An `out` or `unreturned` shot whose first bounce has no
    position hit a wall first or landed out of view. One with a position is judged by it.
    """
    if last_hit(rally) is not hit:
        return False
    if rally.end_reason in ("out", "unreturned"):
        landing = first_bounce(rally, hit)
        return landing is None or landing.court_xy is None
    return rally.end_reason == "net"


def _not_in(item: Item, rally: Rally) -> Item:
    """The item as not in because of the end reason, so it takes the doubt in the rally's `conf`."""
    return replace(item, conf=min(item.conf, rally.conf), left_out=None, landed_in=False)


def _judge_landing(
    rally: Rally,
    hit: Hit,
    players: tuple[PlayerId, ...],
    conf: float,
    landed_in: Callable[[Point], bool],
) -> Item | None:
    """Judge a shot by its first bounce. None when the next shot was hit before it bounced."""
    landing = first_bounce(rally, hit)
    if landing is None:
        after = next_hit(rally, hit)
        if after is not None and after.volley:
            return None
        return Item(players, conf, left_out="bounces_not_visible")
    conf = min(conf, landing.conf)
    point = landing.court_xy
    if point is None:
        return Item(players, conf, left_out="bounces_not_visible")
    if landing.close_call and not rally.reviewed:
        return Item(players, conf, left_out="close_call_review", point=point)
    return Item(players, conf, landed_in=landed_in(point), point=point)


# Turning items into stats


def _confidence(counted: list[Item], left: list[Item], fallback: float) -> float:
    if not counted and not left:
        return round(fallback, 3)
    if not counted:
        return 0.0
    share = len(counted) / (len(counted) + len(left))
    return round(mean(i.conf for i in counted) * share, 3)


def _most_common(left: list[Item], otherwise: Reason) -> Reason:
    reasons = [i.left_out for i in left if i.left_out is not None]
    return Counter(reasons).most_common(1)[0][0] if reasons else otherwise


def _split(items: list[Item]) -> tuple[list[Item], list[Item]]:
    return [i for i in items if i.left_out is None], [i for i in items if i.left_out is not None]


def _stat(
    game: str,
    player: PlayerId,
    name: StatName,
    value: Value | None,
    conf: float,
    left: list[Item],
    blocked: Reason | None = None,
    num: int | None = None,
    den: int | None = None,
) -> Stat:
    """One stat entry. `blocked` is why it can't ship whatever its confidence.

    Otherwise it ships if its confidence reaches the threshold. If not, its reason is the most
    common reason items were left out, or `low_conf`.
    """
    reason = blocked
    if reason is None and conf < SHIP_THRESHOLD[name]:
        reason = _most_common(left, "low_conf")
    return Stat(
        game=game,
        subject=player,
        stat=name,
        value=value,
        num=num,
        den=den,
        conf=conf,
        shipped=reason is None,
        reason=reason,
    )


def _ratio(
    game: str,
    player: PlayerId,
    name: StatName,
    items: list[Item],
    fallback: float,
    no_items: Reason,
) -> Stat:
    judged, left = _split(items)
    num = sum(1 for i in judged if i.landed_in)
    den = len(judged)
    conf = _confidence(judged, left, fallback)
    if not den:
        return _stat(game, player, name, None, conf, left, _most_common(left, no_items), 0, 0)
    return _stat(game, player, name, num / den, conf, left, None, num, den)


def _depth(
    game: str,
    player: PlayerId,
    name: StatName,
    items: list[Item],
    fallback: float,
    no_items: Reason,
) -> Stat:
    """Bucket counts of the shots that landed in, by feet to the baseline they landed toward."""
    judged, left = _split(items)
    landed = [i.point for i in judged if i.landed_in and i.point is not None]
    conf = _confidence(judged, left, fallback)
    if not landed:
        blocked = f"{no_items}_in" if judged else _most_common(left, no_items)
        return _stat(game, player, name, None, conf, left, blocked)
    buckets = Counter(depth_bucket(feet_to_baseline(p)) for p in landed)
    value = Depth(deep=buckets["deep"], medium=buckets["medium"], short=buckets["short"])
    return _stat(game, player, name, value, conf, left)


def _count(
    game: str,
    player: PlayerId,
    name: StatName,
    items: list[Item],
    fallback: float,
    rallies: int,
    blocked: Reason | None,
) -> Stat:
    """A count. A rally gives a player at most one item, so `left` counts rallies left out."""
    counted, left = _split(items)
    sure = mean(i.conf for i in counted) if counted else fallback
    conf = round(sure * (rallies - len(left)) / rallies, 3)
    return _stat(game, player, name, len(counted), conf, left, blocked)


def _landing_map(
    game: str,
    player: PlayerId,
    serves: list[Item],
    returns: list[Item],
    out_errors: list[Item],
    fallback: float,
    no_points: Reason,
) -> Stat:
    """Where the player's serves, returns and out errors bounced, when the camera saw it.

    A serve or return into the net has no bounce, so it adds no point and isn't left out. An
    out error on an unreviewed close call is left out, as it is from the out error count.
    """
    points: dict[str, list[Point]] = {"serve": [], "return": [], "out_error": []}
    counted: list[Item] = []
    left: list[Item] = []
    for kind, items in (("serve", serves), ("return", returns), ("out_error", out_errors)):
        for i in items:
            if i.left_out in NO_ATTRIBUTION or (
                kind == "out_error" and i.left_out == "close_call_review"
            ):
                left.append(i)
            elif i.point is not None:
                points[kind].append(i.point)
                counted.append(i)
            elif i.left_out is not None or kind == "out_error":
                left.append(replace(i, left_out="bounces_not_visible"))
    value = LandingMap.model_validate(points)
    conf = _confidence(counted, left, fallback)
    blocked = None if counted else _most_common(left, no_points)
    return _stat(game, player, "landing_map", value, conf, left, blocked)


def _no_rallies(game: str, player: PlayerId, name: StatName) -> Stat:
    ratio = 0 if name in ("serve_in_pct", "return_in_pct") else None
    return _stat(game, player, name, None, 0.0, [], "no_rallies", ratio, ratio)
