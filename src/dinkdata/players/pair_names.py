"""Naming a team's two partners as a pair over the whole recording (DESIGN 6.6 step 2, #297).
Owner: Marti.

`dinkdata.players.naming` gives every track the name most of its frames got. That goes wrong in
two ways. When partners cross, ByteTrack sometimes lets each track go on with the other person,
so one name covers two people. And when partners dress alike, a short track can take the wrong
name from a few unclear frames.

So the two people a frame shows on one team are named together. A name follows its track from
frame to frame. When only one partner's track goes on, a new track gets the name that is left.
Every frame's colours lean to one of the two ways to name the pair, and the names change inside
a track only when the colours keep saying so by more than `FLIP_COST`. The most likely names over
the whole recording come from a Viterbi pass.

How strong a lean is comes from the recording itself: the two partners' mean colours, and how much
frames scatter around them. Partners who dress alike lean weakly, so their tracks decide more.
The means start from the names the tracks got, separately for each half, because near and far
players look different. Then names and means take turns `ROUNDS` times.
"""

from collections.abc import Sequence

import numpy as np

from dinkdata.contracts.common import PlayerId
from dinkdata.court.zones import NET_Y
from dinkdata.players.sampling import STEP_S
from dinkdata.players.serve_check import PAIRS

FLIP_COST = 6.0
"""How much the colours must favour the other names, in log odds, before the names change while a
track goes on. Like the other constants here it is a first guess. On the 28 tuning games of #297,
3 to 12 gave about the same names."""
FRAME_WEIGHT = 0.1
"""The share of a frame's log odds that counts, because frames `STEP_S` apart look nearly the same.
Tried from 0.05 to 0.2 in #297, with a frame every 0.1 s. Try it again when `STEP_S` changes."""
MAX_LEAN = 1.5
"""The most one frame can lean, in log odds, so a shadow or a box on two people can't decide."""
ROUNDS = 4
"""How often the names and the partners' mean colours are worked out from each other."""
MIN_SEEN = round(5.0 / STEP_S)
"""Sampled frames, 5 s of them, each partner must be seen in a half before their colours count
there."""
MIN_FRAMES = 20
"""Frames with both partners, or with one, needed to know how much such frames scatter."""


def name_pairs(
    feet: np.ndarray,
    colour: np.ndarray,
    track: np.ndarray,
    frames: Sequence[Sequence[int]],
    names: Sequence[PlayerId | None],
) -> list[PlayerId | None]:
    """`names` with each team's partners named as a pair. `frames` lists each sampled frame's rows.
    Teams don't change, and nobody gets or loses a name. If most of a team's rows would swap, the
    whole team swaps back, so p1 to p4 stay who `names` says they are."""
    out = list(names)
    looks = colour.astype(np.float64)
    looks /= np.maximum(np.linalg.norm(looks, axis=1, keepdims=True), 1e-9)
    for first, second in PAIRS.values():
        seen = [m for f in frames if (m := [r for r in f if names[r] in (first, second)])]
        if not seen:
            continue
        one = np.array([m[0] for m in seen])
        other = np.array([m[1] if len(m) == 2 else -1 for m in seen])
        start = np.array([1.0 if names[r] == first else -1.0 for r in one])
        near = feet[one, 1] > NET_Y
        sign = start
        for _ in range(ROUNDS):
            sign = _follow(_leans(looks, one, other, near, sign, start), track, one, other)
        if (sign * start) @ np.where(other >= 0, 2, 1) < 0:
            sign = -sign
        for a, b, s in zip(one, other, sign, strict=True):
            out[a] = first if s > 0 else second
            if b >= 0:
                out[b] = second if s > 0 else first
    return out


def _leans(
    looks: np.ndarray,
    one: np.ndarray,
    other: np.ndarray,
    near: np.ndarray,
    sign: np.ndarray,
    start: np.ndarray,
) -> np.ndarray:
    """Each frame's log odds that its person `one` is the team's first partner. `sign` is +1 where
    the names so far say so and -1 elsewhere. Where a half shows too little, the names in `start`
    stand."""
    both = other >= 0
    leans = MAX_LEAN * start
    for half in (near, ~near):
        firsts = np.r_[one[half & (sign > 0)], other[half & both & (sign < 0)]]
        seconds = np.r_[one[half & (sign < 0)], other[half & both & (sign > 0)]]
        if min(len(firsts), len(seconds)) < MIN_SEEN:
            continue
        a, b = looks[firsts].mean(axis=0), looks[seconds].mean(axis=0)
        # A pair is compared with itself, and a lone person with the middle of the two partners.
        beside = np.where(both, looks[other] @ (a - b), (a + b) @ (a - b) / 2)
        gap = looks[one] @ (a - b) - beside
        for kind in (half & both, half & ~both):
            if kind.sum() < MIN_FRAMES:
                continue
            fits = gap[kind] * sign[kind]
            mean = max(float(fits.mean()), 0.0)
            scatter = float(((fits - mean) ** 2).mean()) + 1e-12
            odds = FRAME_WEIGHT * 2 * mean * gap[kind] / scatter
            leans[kind] = np.clip(odds, -MAX_LEAN, MAX_LEAN)
    return leans


def _follow(leans: np.ndarray, track: np.ndarray, one: np.ndarray, other: np.ndarray) -> np.ndarray:
    """The most likely names over all frames: +1 where person `one` is the team's first partner,
    and -1 where they are the second. With no track in common with the frame before, a frame
    starts afresh."""
    ones = track[one].tolist()
    others = [int(track[b]) if b >= 0 else None for b in other]
    # `yes` scores the best names so far with `one` as the first partner, and `no` as the second.
    # `came` holds, for each of the two, whether the best names before it were a `yes`.
    yes, no = leans[0] / 2, -leans[0] / 2
    came: list[tuple[bool, bool]] = []
    for j in range(1, len(leans)):
        same = ones[j] == ones[j - 1] or (others[j] is not None and others[j] == others[j - 1])
        crossed = ones[j] == others[j - 1] or others[j] == ones[j - 1]
        if same or crossed:
            # When the two rows changed places, keeping the names turns a `yes` into a `no`.
            to_yes = (yes, no - FLIP_COST) if same else (yes - FLIP_COST, no)
            to_no = (yes - FLIP_COST, no) if same else (yes, no - FLIP_COST)
        else:
            to_yes = to_no = (yes, no)
        came.append((to_yes[0] >= to_yes[1], to_no[0] >= to_no[1]))
        yes, no = max(to_yes) + leans[j] / 2, max(to_no) - leans[j] / 2
    state = yes >= no
    states = [state]
    for before_yes, before_no in reversed(came):
        state = before_yes if state else before_no
        states.append(state)
    return np.where(states[::-1], 1.0, -1.0)
