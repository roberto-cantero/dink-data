"""Naming the four players p1 to p4 across a recording (DESIGN 6.6 steps 2, 4 and 5). Owner: Marti.

Ids follow GLOSSARY: p1 is the recording's first server, p2 their partner, p3 the first receiver
and p4 the receiver's partner. The first serve enrols each player's colour profile from the
frames of its formation. At every later serve the two teams are named first, by which pairing
of the two halves' pairs with the two teams' profiles fits better, so an end switch can't swap
teams. Then each team's two people are matched to its two profiles as a pair
(`identity.assign_pair`), and both profiles take in what they saw.

Games come from the named serves (`serves.sequence.split_games`), and team A's half in a game is
the half most of its serves put team A in, so one badly named serve doesn't move a team. In
every frame the two people nearest the lines in each half (`serve_check.halves`) are named from
their team's profiles. A track then takes the id most of its frames got, because ByteTrack keeps
one person per track. Everyone else, such as a spectator, stays unnamed.
"""

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from dinkdata.contracts.common import PlayerId, Team, team_of
from dinkdata.court.zones import Half
from dinkdata.players.formation import FoundServe, People, find_serves
from dinkdata.players.identity import Profile, assign_pair
from dinkdata.players.serve_check import PAIRS, halves
from dinkdata.serves.sequence import SeenServe, split_games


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
    """Every row's player id, or None for someone who isn't one of the four players."""
    people, rows = frames_of(tracked)
    serves = find_serves(people)
    if not serves:
        return [None] * len(tracked.frame)

    def seen(serve: FoundServe, role: str) -> np.ndarray:
        picked = [rows[i][getattr(s, role)] for i, s in serve.stances]
        return tracked.colour[picked].astype(np.float64).mean(axis=0)

    first = serves[0]
    profiles: dict[PlayerId, Profile] = {
        "p1": Profile.of([seen(first, "server")]),
        "p2": Profile.of([seen(first, "partner")]),
        "p3": Profile.of([seen(first, "receiver")]),
        "p4": Profile.of([seen(first, "receiver_partner")]),
    }
    named = [_Seen(first, "p1")]
    for serve in serves[1:]:
        serving = np.stack([seen(serve, "server"), seen(serve, "partner")])
        receiving = np.stack([seen(serve, "receiver"), seen(serve, "receiver_partner")])
        a_serves = _fit(serving, profiles, "A") + _fit(receiving, profiles, "B")
        b_serves = _fit(serving, profiles, "B") + _fit(receiving, profiles, "A")
        team: Team = "A" if a_serves >= b_serves else "B"
        server = _learn(serving, PAIRS[team], profiles)[0]
        _learn(receiving, PAIRS["B" if team == "A" else "A"], profiles)
        named.append(_Seen(serve, server))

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
    return _by_track(tracked, rows, per_frame)


def _learn(
    pair: np.ndarray, ids: tuple[PlayerId, PlayerId], profiles: dict[PlayerId, Profile]
) -> tuple[PlayerId, PlayerId]:
    """Name a team's two people, and add what they look like to the profiles they got."""
    order, _ = assign_pair(pair, [profiles[p].vector for p in ids])
    named = (ids[order[0]], ids[order[1]])
    for feature, player in zip(pair, named, strict=True):
        profiles[player].add(feature)
    return named


def _fit(pair: np.ndarray, profiles: dict[PlayerId, Profile], team: Team) -> float:
    """How well two people fit a team's two profiles, in their better pairing."""
    a, b = (f / (np.linalg.norm(f) or 1.0) for f in pair)
    p, q = (profiles[i].vector for i in PAIRS[team])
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
