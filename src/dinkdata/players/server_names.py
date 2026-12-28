"""The server names of a game, chosen together (DESIGN 6.6 step 6, #264). Owner: Marti.

One serve on its own often can't tell two partners apart, and a profile that learns serve by
serve carries an early mistake along. So every serve of a game names the servers of that game at
once. The tracks (`dinkdata.players.naming`) give each serve a first name. Each serve that shows
both partners of a team also gives the difference between their colours, whether the team serves
or receives. The names are the ones that make those differences agree best over the whole game.
Teams change ends between games, and near and far players look different, so games are named
separately, and each keeps the ids the tracks used most.

A serve's margin says how much its colours favour the name, against all the other serves of the
game. At `MIN_MARGIN` or more the colours decide, even when the name breaks the serving rules,
because players often break them (ADR 0019). Below it the serve is a tie. The side-out rules
(`serves.replay`) then compare both names in the serves around it. They pick the guess, and the
server is known only when the serves next to it are clear and the rules agree with the colours'
lean. Anything else is an unknown server, with `serve.conf` below 0.5. So is a server whose team
isn't sure. The replay's score stays in memory.

The two constants were picked together on the 17 tuning cameras (#264). Among settings that name
at least 95% of the known servers right, near and far, the pick names the most servers right. With
one camera left out in turn, every pick had a reach of 1 and a margin of 0.02 to 0.04. At the
settings that ship, 26 of 587 known servers are wrong. 17 of those serves have a wrong team or
side, which colours can't fix.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from dinkdata.contracts.common import PlayerId, Team, team_of
from dinkdata.contracts.games import KNOWN_SERVER_CONF
from dinkdata.players.rallies import ServeCall
from dinkdata.players.serve_check import PAIRS, PARTNER
from dinkdata.players.unknown import UNKNOWN_CONF
from dinkdata.serves.replay import ServeMark, replay_game
from dinkdata.serves.sequence import split_games

MIN_MARGIN = 0.02
"""The colours decide from this margin on. Tuned from 0 to 0.12."""
RULES_REACH = 1
"""How many serves on each side of a tie the side-out rules read. Tuned from 0 to 4."""


@dataclass(frozen=True)
class FormationColours:
    """The colours of one serve's four people, each the mean colour feature
    (`appearance.colour_feature`) over the formation's frames. None for one nobody saw."""

    server: np.ndarray | None
    partner: np.ndarray | None
    receiver: np.ndarray | None
    receiver_partner: np.ndarray | None


@dataclass(frozen=True)
class _Lean:
    """The name a serve's colours lean to, and by how much."""

    server: PlayerId
    margin: float


def name_servers(
    calls: Sequence[ServeCall], colours: Sequence[FormationColours]
) -> list[ServeCall]:
    """The time-ordered serves with their servers named together, game by game. `conf` is
    `team_conf` for a known server and at most `UNKNOWN_CONF` for an unknown one. The serving
    team never changes. A team that no two serves of a game show together keeps the name and the
    `conf` its tracks give, because there is nothing to compare."""
    if len(calls) != len(colours):
        raise ValueError(f"{len(calls)} serves need as many colours, got {len(colours)}")
    out: list[ServeCall] = []
    for game in split_games(calls):
        out += _name_game(game, colours[len(out) : len(out) + len(game)])
    return out


def _name_game(game: Sequence[ServeCall], colours: Sequence[FormationColours]) -> list[ServeCall]:
    leans = {**_team_leans(game, colours, "A"), **_team_leans(game, colours, "B")}
    names: list[PlayerId] = [
        leans[i].server if i in leans else c.server for i, c in enumerate(game)
    ]
    clear = [
        (leans[i].margin >= MIN_MARGIN if i in leans else c.server_known)
        and c.team_conf >= KNOWN_SERVER_CONF
        for i, c in enumerate(game)
    ]
    named: list[ServeCall] = []
    for i, call in enumerate(game):
        if i not in leans:
            named.append(call)
            continue
        known = leans[i].margin >= MIN_MARGIN
        if not known:
            ruled = _rules_pick(game, names, i)
            beside = [clear[j] for j in (i - 1, i + 1) if 0 <= j < len(game)]
            known = ruled == names[i] and all(beside)
            names[i] = ruled or names[i]
        known = known and call.team_conf >= KNOWN_SERVER_CONF
        conf = call.team_conf if known else min(call.team_conf, UNKNOWN_CONF)
        named.append(replace(call, server=names[i], conf=conf))
    return named


def _team_leans(
    game: Sequence[ServeCall], colours: Sequence[FormationColours], team: Team
) -> dict[int, _Lean]:
    """The lean of each serve by `team`, by its place in the game. Empty when fewer than two
    serves show both partners."""
    first, second = PAIRS[team]
    pairs: list[tuple[int, np.ndarray, np.ndarray]] = []
    votes: list[float] = []
    alone: list[int] = []
    for i, (call, look) in enumerate(zip(game, colours, strict=True)):
        serves = team_of(call.server) == team
        one, other = (
            (look.server, look.partner) if serves else (look.receiver, look.receiver_partner)
        )
        if one is not None and other is not None:
            pairs.append((i, _unit(one), _unit(other)))
            name = call.server if serves else call.receiver
            votes.append(0.0 if name is None else -1.0 if name == second else 1.0)
        elif serves and (one is not None or other is not None):
            alone.append(i)
    if len(pairs) < 2:
        return {}

    # +1 when the first of the two people is `first`, -1 when they are `second`.
    apart = np.stack([one - other for _, one, other in pairs])
    signs = _agree(apart, np.array(votes))
    total = signs @ apart
    leans: dict[int, _Lean] = {}
    for (i, _, _), s, d in zip(pairs, signs, apart, strict=True):
        if team_of(game[i].server) == team:
            others = (total - s * d) / (len(pairs) - 1)
            leans[i] = _Lean(first if s > 0 else second, float(s * d @ others) / 2)

    looks = {first: np.zeros(apart.shape[1]), second: np.zeros(apart.shape[1])}
    for (_, one, other), s in zip(pairs, signs, strict=True):
        looks[first] += one if s > 0 else other
        looks[second] += other if s > 0 else one
    between = _unit(looks[first]) - _unit(looks[second])
    for i in alone:
        server, partner = colours[i].server, colours[i].partner
        seen = server if server is not None else partner
        assert seen is not None
        fits = float(_unit(seen) @ between) / 2
        person = first if fits >= 0 else second
        leans[i] = _Lean(person if server is not None else PARTNER[person], abs(fits))
    return leans


def _agree(apart: np.ndarray, votes: np.ndarray) -> np.ndarray:
    """The signs that make the rows of `apart` agree best with each other. From the signs in
    `votes`, the row that disagrees most with all the others flips, until none does. Each flip
    raises the agreement, so it ends. It also ends when a colour isn't a number, and every margin
    is then unclear. The signs keep the side that most `votes` gave them. A vote of 0 has no say."""
    alike = apart @ apart.T
    np.fill_diagonal(alike, 0.0)
    signs = np.where(votes < 0, -1.0, 1.0)
    while True:
        agreement = signs * (alike @ signs)
        worst = int(np.argmin(agreement))
        if not agreement[worst] < -1e-9:
            break
        signs[worst] = -signs[worst]
    return -signs if signs @ votes < 0 else signs


def _rules_pick(game: Sequence[ServeCall], names: Sequence[PlayerId], i: int) -> PlayerId | None:
    """The name of serve `i` with which the serves around it break the side-out rules at fewer
    rallies, or None when both names break them as often."""
    nearby = range(max(0, i - RULES_REACH), min(len(game), i + RULES_REACH + 1))

    def broken(server: PlayerId) -> int:
        marks = [
            ServeMark(t=game[j].t, server=server if j == i else names[j], side=game[j].side)
            for j in nearby
        ]
        rallies = replay_game(marks, finished=False).rallies
        return sum(1 for r in rallies if r.deviations or r.unexplained)

    name = names[i]
    here, swapped = broken(name), broken(PARTNER[name])
    if here == swapped:
        return None
    return name if here < swapped else PARTNER[name]


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / (np.linalg.norm(v) or 1.0)
