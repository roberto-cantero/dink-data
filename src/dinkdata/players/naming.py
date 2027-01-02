"""Naming the four players p1 to p4 across a recording (DESIGN 6.6 steps 2, 4 and 5). Owner: Marti.

Ids follow GLOSSARY: p1 is the recording's first server, p2 their partner, p3 the first receiver
and p4 the receiver's partner. The first detected serve that shows all four players enrols each
player's colour profile from the frames of its formation. At every other serve the two teams
are named first, by which pairing of the two halves' pairs with the two teams' profiles fits
better, so an end switch can't swap teams. Then each team's two people are matched to its two
profiles as a pair (`identity.assign_pair`), and both profiles take in what they saw. When a
serve never shows the receiver (`formation.stance`), their partner takes the profile that fits
better. A serving player seen without their partner is named the same way. A lone person has no
partner to be told apart from, so the profiles don't learn from them.

The first detected serve can be false, such as a formation before play starts, and the real
first serve can be missed (K7). So the names come from the first serve that the serves after it
confirm. Each of the first few serves is tried as the game's first serve at `0-0-2`, and the
side-out rules (`serves.replay`) run over it and the serves that follow. The one whose serves
break the rules at the fewest rallies names p1 to p4, and the earliest wins a tie. Players
often break the rules, so this is weak evidence (ADR 0019): it only picks among the first few
serves, and the replay's score stays in memory. Only the names change. The profiles stay as
they are, so one person keeps one profile.

Games come from the named serves (`serves.sequence.split_games`), and team A's half in a game is
the half most of its serves put team A in, so one badly named serve doesn't move a team. In
every frame the two people nearest the lines in each half (`serve_check.halves`) are named from
their team's profiles. A track then takes the id most of its frames got. A track sometimes jumps
to the partner, so `pair_names` then names the two partners of each team together over the whole
recording (#297). Everyone else, such as a spectator, stays unnamed.
"""

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from dinkdata.contracts.common import PlayerId, Team, team_of
from dinkdata.court.zones import Half
from dinkdata.players.formation import FoundServe, People, find_serves
from dinkdata.players.identity import Profile, assign_pair
from dinkdata.players.pair_names import name_pairs
from dinkdata.players.serve_check import PAIRS, PARTNER, halves
from dinkdata.serves.replay import ServeMark, replay_game
from dinkdata.serves.sequence import SeenServe, split_games

FIRST_SERVE_CANDIDATES = 3
"""How many of the first detected serves may be the game's first serve. A first guess, not tuned
on any split."""
CONFIRM_SERVES = 6
"""How many serves, from a candidate on, the side-out rules check. The first serving team's
first lost rally is where a wrong first serve breaks the rules, and six serves usually reach it.
A first guess, not tuned on any split."""


ROLES = ("server", "partner", "receiver", "receiver_partner")
"""The people of a serve formation, as `formation.Stance` names them."""


@dataclass(frozen=True)
class Tracked:
    """The people on our court in every sampled frame, one row each, sorted by frame."""

    frame: np.ndarray
    t: np.ndarray
    feet: np.ndarray
    """n x 2 foot points in court feet."""
    colour: np.ndarray
    """n x d colour features (`appearance.colour_feature`)."""
    track: np.ndarray


@dataclass(frozen=True)
class _Seen:
    serve: FoundServe
    server: PlayerId
    receiver: PlayerId

    def as_seen(self) -> SeenServe:
        return SeenServe(
            t=self.serve.t, server=self.server, side=self.serve.side, half=self.serve.half
        )


def frames_of(tracked: Tracked) -> tuple[list[People], list[list[int]]]:
    """The sampled frames, and each frame's rows in the same order as its feet."""
    people: list[People] = []
    rows: list[list[int]] = []
    for i in range(len(tracked.frame)):
        if not rows or tracked.frame[i] != tracked.frame[rows[-1][0]]:
            rows.append([])
            people.append(People(int(tracked.frame[i]), float(tracked.t[i]), []))
        rows[-1].append(i)
    people = [
        People(p.frame, p.t, [tuple(tracked.feet[i]) for i in r])  # type: ignore[misc]
        for p, r in zip(people, rows, strict=True)
    ]
    return people, rows


def name_players(tracked: Tracked) -> list[PlayerId | None]:
    """Every row's player id, or None for someone who isn't one of the four players. Nobody is
    named when no serve shows all four."""
    people, rows = frames_of(tracked)

    def seen(serve: FoundServe, role: str) -> np.ndarray | None:
        in_frame = [(rows[i], getattr(s, role)) for i, s in serve.stances]
        picked = [frame_rows[k] for frame_rows, k in in_frame if k is not None]
        if not picked:
            return None
        return tracked.colour[picked].astype(np.float64).mean(axis=0)

    serves = find_serves(people)
    looks = [[seen(serve, role) for role in ROLES] for serve in serves]
    enrol = next((n for n, look in enumerate(looks) if all(f is not None for f in look)), None)
    if enrol is None:
        return [None] * len(tracked.frame)
    profiles: dict[PlayerId, Profile] = {
        player: Profile.of([f])
        for player, f in zip(("p1", "p2", "p3", "p4"), looks[enrol], strict=True)
        if f is not None
    }
    named: list[_Seen] = []
    for n, (serve, look) in enumerate(zip(serves, looks, strict=True)):
        if n == enrol:
            named.append(_Seen(serve, "p1", "p3"))
            continue
        serving, receiving = look[:2], look[2:]
        a_serves = _fit(serving, profiles, "A") + _fit(receiving, profiles, "B")
        b_serves = _fit(serving, profiles, "B") + _fit(receiving, profiles, "A")
        team: Team = "A" if a_serves >= b_serves else "B"
        server = _name_first(serving, PAIRS[team], profiles)
        receiver = _name_first(receiving, PAIRS["B" if team == "A" else "A"], profiles)
        named.append(_Seen(serve, server, receiver))

    names = _names_from(named[_first_serve(named)])
    profiles = {names[p]: profile for p, profile in profiles.items()}
    named = [replace(s, server=names[s.server], receiver=names[s.receiver]) for s in named]

    games = split_games([s.as_seen() for s in named])
    a_half: list[tuple[float, Half]] = []
    position = 0
    for game in games:
        votes: Counter[Half] = Counter(s.team_a_half for s in game)
        start = named[position].serve.formation_start_t
        a_half.append((start, votes.most_common(1)[0][0]))
        position += len(game)

    per_frame: list[PlayerId | None] = [None] * len(tracked.frame)
    for frame, frame_rows in zip(people, rows, strict=True):
        team_a = next((h for start, h in reversed(a_half) if start <= frame.t), a_half[0][1])
        for half, kept in halves(frame.feet).items():
            ids = PAIRS["A"] if half == team_a else PAIRS["B"]
            picked = [frame_rows[k] for k in kept]
            if not picked:
                continue
            for row, player in zip(
                picked, _name_pair(tracked.colour[picked], ids, profiles), strict=True
            ):
                per_frame[row] = player
    names = _by_track(tracked, rows, per_frame)
    return name_pairs(tracked.feet, tracked.colour, tracked.track, rows, names)


def _first_serve(serves: Sequence[_Seen]) -> int:
    """The index of the serve that names p1 to p4: of the first `FIRST_SERVE_CANDIDATES`, the
    one whose next `CONFIRM_SERVES` serves break the side-out rules at the fewest rallies, as
    the game's first serve. The earliest wins a tie. Every candidate is checked over the same
    number of serves, fewer when the last candidate has fewer after it, so a later candidate
    can't win by checking fewer rallies."""
    count = min(FIRST_SERVE_CANDIDATES, len(serves))
    window = min(CONFIRM_SERVES, len(serves) - count + 1)

    def rule_breaks(i: int) -> int:
        names = _names_from(serves[i])
        marks = [
            ServeMark(t=s.serve.t, server=names[s.server], side=s.serve.side)
            for s in serves[i : i + window]
        ]
        replayed = replay_game(marks, finished=False)
        return sum(1 for r in replayed.rallies if r.deviations or r.unexplained)

    return min(range(count), key=rule_breaks)


def _names_from(first: _Seen) -> dict[PlayerId, PlayerId]:
    """The new name of each current name, when `first` is the recording's first serve."""
    return {
        first.server: "p1",
        PARTNER[first.server]: "p2",
        first.receiver: "p3",
        PARTNER[first.receiver]: "p4",
    }


def _learn(
    pair: np.ndarray, ids: tuple[PlayerId, PlayerId], profiles: dict[PlayerId, Profile]
) -> tuple[PlayerId, PlayerId]:
    """Name a team's two people, and add what they look like to the profiles they got."""
    order, _ = assign_pair(pair, [profiles[p].vector for p in ids])
    named = (ids[order[0]], ids[order[1]])
    for feature, player in zip(pair, named, strict=True):
        profiles[player].add(feature)
    return named


def _name_first(
    pair: Sequence[np.ndarray | None],
    ids: tuple[PlayerId, PlayerId],
    profiles: dict[PlayerId, Profile],
) -> PlayerId:
    """The name of the first of a team's two people. With both seen, the profiles learn from
    them. With one, that person takes the profile that fits better and the other name follows."""
    both = [f for f in pair if f is not None]
    if len(both) == 2:
        return _learn(np.stack(both), ids, profiles)[0]
    (lone,) = _name_pair(np.stack(both), ids, profiles)
    return lone if pair[0] is not None else PARTNER[lone]


def _fit(pair: Sequence[np.ndarray | None], profiles: dict[PlayerId, Profile], team: Team) -> float:
    """How well two people fit a team's two profiles, in their better pairing. With only one
    of them seen, how well that one fits the closer profile."""
    units = [f / (np.linalg.norm(f) or 1.0) for f in pair if f is not None]
    p, q = (profiles[i].vector for i in PAIRS[team])
    if len(units) == 1:
        return float(max(units[0] @ p, units[0] @ q))
    a, b = units
    return float(max(a @ p + b @ q, a @ q + b @ p))


def _name_pair(
    features: np.ndarray, ids: tuple[PlayerId, PlayerId], profiles: dict[PlayerId, Profile]
) -> list[PlayerId]:
    if len(features) == 2:
        order, _ = assign_pair(features, [profiles[p].vector for p in ids])
        return [ids[order[0]], ids[order[1]]]
    f = features[0] / (np.linalg.norm(features[0]) or 1.0)
    return [max(ids, key=lambda p: float(f @ profiles[p].vector))]


def _by_track(
    tracked: Tracked, rows: Sequence[Sequence[int]], per_frame: list[PlayerId | None]
) -> list[PlayerId | None]:
    """Each named row takes its track's majority id, unless that names two people the same in
    one frame. Then that frame keeps its own names."""
    votes: dict[int, Counter[PlayerId]] = defaultdict(Counter)
    for row, player in enumerate(per_frame):
        if player is not None:
            votes[int(tracked.track[row])][player] += 1
    out: list[PlayerId | None] = list(per_frame)
    for frame_rows in rows:
        own: dict[int, PlayerId] = {r: p for r in frame_rows if (p := per_frame[r]) is not None}
        chosen: dict[int, PlayerId] = {
            r: votes[int(tracked.track[r])].most_common(1)[0][0] for r in own
        }
        same_teams = all(team_of(chosen[r]) == team_of(own[r]) for r in own)
        if len(set(chosen.values())) == len(chosen) and same_teams:
            for r, player in chosen.items():
                out[r] = player
    return out
