"""Silver labels for the event spotter: Claude's drafts, and how much a review changed them.

A draft and its reviewed file are both game logs (ADR 0022). `compare` counts what the reviewer
did, and each mark they corrected, added or removed counts once. The page can't move a mark or
change its kind, so a corrected mark is a removed one and a new one close by. `compare` pairs the
marks of one rally that are at most `MOVED_S` apart, first those of one kind and then the rest,
nearest in time first. A pair is one mark.

The reviewed file doesn't say which draft version a rally was reviewed on. So `same_in_every_draft`
stops the count when Claude's drafts differ on a reviewed rally, because Claude's own changes must
never count as the reviewer's.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from dinkdata.contracts.common import Split, load
from dinkdata.contracts.events import Event
from dinkdata.contracts.game_log import EventLog, Rally
from dinkdata.eval.match import overlap_length
from dinkdata.studio import store

KINDS = ("hit", "bounce", "net")
MOVED_S = 0.15
"""The furthest a mark moves and still counts as the same mark, 4 to 5 frames. A longer move
counts as one removed and one added."""


def require_train(video_id: str, split: Split | None) -> None:
    """Silver labels train, so dev and test games never get any."""
    if split != "train":
        raise ValueError(
            f"silver labels are for train games only, and {video_id} is in {split or 'no split'}"
        )


def load_draft(labels: Path, video_id: str, version: int | None = None) -> tuple[EventLog, int]:
    """Claude's draft of the video and its version: the latest, or the `version` given."""
    folder = store.silver_draft_folder(labels, video_id)
    path = store.latest(folder, ".json") if version is None else folder / f"v{version}.json"
    if path is None or not path.is_file():
        which = "" if version is None else f" v{version}"
        raise ValueError(
            f"there is no silver draft{which} for {video_id} in "
            f"labels/{folder.relative_to(labels)}/"
        )
    return _load(labels, path, video_id)


def load_every_draft(labels: Path, video_id: str) -> list[EventLog]:
    """Every version of Claude's draft that loads. A broken old one never opened, so no saved
    rally came from it."""
    folder = store.silver_draft_folder(labels, video_id)
    drafts = []
    for n in store.versions(folder, ".json"):
        try:
            drafts.append(_load(labels, folder / f"v{n}.json", video_id)[0])
        except ValueError:
            continue
    return drafts


def load_reviewed(labels: Path, video_id: str, labeller: str) -> tuple[EventLog, int]:
    """The labeller's latest silver file of the video, and its version."""
    folder = store.silver_folder(labels, video_id, labeller)
    path = store.latest(folder, ".json")
    if path is None:
        raise ValueError(f"{labeller} has no silver labels in labels/{folder.relative_to(labels)}/")
    return _load(labels, path, video_id)


def _load(labels: Path, path: Path, video_id: str) -> tuple[EventLog, int]:
    name = path.relative_to(labels)
    try:
        log = load(EventLog, path)
    except ValidationError as error:
        raise ValueError(f"{name} isn't a valid game log ({error.errors()[0]['msg']})") from None
    if log.video_id != video_id:
        raise ValueError(f"{name} is of another video, {log.video_id}")
    return log, int(path.stem[1:])


@dataclass
class Counts:
    """One kind of mark: how many the draft has, and what the review did to them."""

    draft: int = 0
    changed: int = 0
    added: int = 0
    removed: int = 0

    @property
    def touched(self) -> int:
        return self.changed + self.added + self.removed


@dataclass
class Changes:
    """What a review changed, over the rallies it finished."""

    kinds: dict[str, Counts]
    rallies: int
    unreviewed: list[str]
    starts: int = 0
    ends: int = 0
    end_reasons: int = 0

    @property
    def total(self) -> Counts:
        every = self.kinds.values()
        return Counts(
            sum(c.draft for c in every),
            sum(c.changed for c in every),
            sum(c.added for c in every),
            sum(c.removed for c in every),
        )


def compare(draft: EventLog, reviewed: EventLog) -> Changes:
    """Count the marks the review changed, added and removed, by kind. A mark turned into another
    kind is a change of the draft's kind.

    A rally that isn't reviewed yet is left out, because its marks are still the draft's.
    """
    before = {r.id: r for g in draft.games for r in g.rallies}
    after = {r.id: r for g in reviewed.games for r in g.rallies}
    if before.keys() != after.keys():
        raise ValueError(
            "the reviewed file has other rallies than the draft, so it was made from another "
            "draft version. Open it in the studio and save it once to bring them together."
        )
    changes = Changes(
        kinds={kind: Counts() for kind in KINDS},
        rallies=len(after),
        unreviewed=[r.id for r in after.values() if not r.reviewed],
    )
    for rally_id, new in after.items():
        if not new.reviewed:
            continue
        old = before[rally_id]
        changes.starts += old.start_frame != new.start_frame
        changes.ends += old.end_frame != new.end_frame
        changes.end_reasons += old.end_reason != new.end_reason
        _count(old.events, new.events, changes.kinds)
    return changes


def same_in_every_draft(draft: EventLog, reviewed: EventLog, drafts: Sequence[EventLog]) -> None:
    """Raise when one of `drafts` has a reviewed rally otherwise than `draft` does. Rallies are
    found by where they are in the video, because a new draft can shift their ids."""
    before = {r.id: r for g in draft.games for r in g.rallies}
    differ = []
    for new in (r for g in reviewed.games for r in g.rallies if r.reviewed):
        for other in drafts:
            there = [r for g in other.games for r in g.rallies if overlap_length(r, new) > 0]
            if not there or new.id not in before:
                continue
            closest = max(there, key=lambda r: overlap_length(r, new))
            if _drafted(closest) != _drafted(before[new.id]):
                differ.append(new.id)
                break
    if differ:
        raise ValueError(
            f"Claude's drafts differ on {', '.join(differ)}, and the reviewed file doesn't say "
            "which one was reviewed. If one draft has every rally as it was when it was "
            "reviewed, name it with --draft-version."
        )


def _drafted(r: Rally) -> tuple:
    """What a draft says about a rally that a reviewer can change."""
    return r.start_frame, r.end_frame, r.end_reason, [_mark(e) for e in r.events]


def render(changes: Changes, title: str) -> str:
    """The counts as markdown, ready to paste into the game's ticket."""
    lines = [
        f"### {title}",
        "",
        "| Kind | Draft | Changed | Added | Removed |",
        "|---|---|---|---|---|",
    ]
    total = changes.total
    for kind, c in [*changes.kinds.items(), ("all", total)]:
        lines.append(f"| {kind} | {c.draft} | {c.changed} | {c.added} | {c.removed} |")
    share = (
        f", {total.touched / total.draft:.1%} of the draft's {total.draft}" if total.draft else ""
    )
    done = changes.rallies - len(changes.unreviewed)
    lines += [
        "",
        f"- Marks changed, added and removed: {total.touched}{share}",
        f"- Rally starts moved: {changes.starts}",
        f"- Rally ends moved: {changes.ends}",
        f"- End reasons changed: {changes.end_reasons}",
        f"- Rallies reviewed: {done} of {changes.rallies}",
    ]
    if changes.unreviewed:
        lines.append(f"- Not reviewed, so not counted: {', '.join(changes.unreviewed)}")
    return "\n".join(lines)


def _count(old: Sequence[Event], new: Sequence[Event], kinds: dict[str, Counts]) -> None:
    """Pair one rally's marks and add up what differs."""
    near = sorted(
        (a.type != b.type, abs(a.t - b.t), i, j)
        for i, a in enumerate(old)
        for j, b in enumerate(new)
        if abs(a.t - b.t) <= MOVED_S
    )
    paired: dict[int, int] = {}
    for _, _, i, j in near:
        if i not in paired and j not in paired.values():
            paired[i] = j
    for i, a in enumerate(old):
        kinds[a.type].draft += 1
        if i not in paired:
            kinds[a.type].removed += 1
        elif _mark(a) != _mark(new[paired[i]]):
            kinds[a.type].changed += 1
    for j, b in enumerate(new):
        if j not in paired.values():
            kinds[b.type].added += 1


def _mark(e: Event) -> tuple:
    """What the labeller marked. The shot number and volley follow from it."""
    if e.type == "hit":
        return e.type, e.frame, e.player
    if e.type == "bounce":
        return e.type, e.frame, e.image_xy
    return e.type, e.frame
