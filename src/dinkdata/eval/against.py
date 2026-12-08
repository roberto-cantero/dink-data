"""`dink eval --run <new> --against <old>`: the before and after table and its verdicts.

Both runs' numbers come from their CSV rows, so nothing is scored again. docs/EVAL.md,
"Comparing two runs", has the rules that `compare` applies.
"""

import math
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from dinkdata.contracts.catalog import SETUPS
from dinkdata.contracts.eval_rows import EvalRow, from_csv
from dinkdata.data.r2 import Store
from dinkdata.eval.load import EvalInputError, gold_labels, read_catalog, read_input
from dinkdata.eval.metrics import Metric
from dinkdata.eval.report import cell, csv_path, number

FEW_GAMES = 2
"""A setup with this many games or fewer gives a warning, not a verdict."""

Outcome = Literal[
    "better", "better, within interval", "no change", "worse, within interval", "worse"
]
Key = tuple[str, str, str]
"""A row's stage, metric and setup."""


@dataclass(frozen=True)
class Eval:
    """One whole eval of a run: the rows `dink eval` appended together."""

    rows: list[EvalRow]
    eval_count: int
    """How many evals the run has on this split. This one is the latest."""


@dataclass(frozen=True)
class Change:
    """One metric for one setup, or `all`, measured in both runs."""

    new: EvalRow
    old: EvalRow
    verdict: str

    @property
    def change(self) -> float:
        """0 when the values differ only by rounding, to agree with the verdict."""
        return 0.0 if _same(self.new, self.old) else _value(self.new) - _value(self.old)


@dataclass(frozen=True)
class NotCompared:
    """A row that isn't ok in both runs. None when the run has no such row."""

    stage: str
    metric: str
    setup: str
    new: EvalRow | None
    old: EvalRow | None

    @property
    def waiting(self) -> bool:
        """Neither eval measures it yet, for the same reason."""
        return (
            self.new is not None
            and self.old is not None
            and self.new.status == self.old.status == "not_measured"
            and self.new.reason == self.old.reason
        )


@dataclass(frozen=True)
class Comparison:
    changes: list[Change]
    not_compared: list[NotCompared]


def against_report(
    store: Store, new_run: str, old_run: str, split: str | None, metrics: Sequence[Metric]
) -> str:
    """The markdown comparison of each run's latest eval on `split`.

    Without `split`, it is the one split both runs were scored on.
    """
    if split == "train":
        raise ValueError("eval scores dev or test, never train")
    if new_run == old_run:
        raise ValueError(f"--run and --against must name two different runs, not {new_run} twice")
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        new_evals = _latest_evals(store, new_run, work)
        old_evals = _latest_evals(store, old_run, work)
        catalog = read_catalog(store, work)
    chosen = split or _shared_split(new_run, new_evals, old_run, old_evals)
    for run_id, evals in ((new_run, new_evals), (old_run, old_evals)):
        if chosen not in evals:
            raise ValueError(f"{run_id} has no eval on {chosen}, only on {_join(evals)}")
    new, old = new_evals[chosen], old_evals[chosen]
    setup_of = {video_id: row.setup for video_id, row in catalog.items()}
    return render_comparison(new, old, compare(new.rows, old.rows, metrics, setup_of))


def compare(
    new_rows: Sequence[EvalRow],
    old_rows: Sequence[EvalRow],
    metrics: Sequence[Metric],
    setup_of: Mapping[str, str | None],
) -> Comparison:
    """Judge one eval of the new run against one eval of the old run.

    `setup_of` gives each gold video's camera setup, from the catalog. Raises ValueError when
    the evals are on different splits.
    """
    if not new_rows or not old_rows:
        raise ValueError("compare needs rows from both runs")
    new_split, old_split = new_rows[0].split, old_rows[0].split
    if new_split != old_split:
        raise ValueError(
            f"{new_rows[0].run_id} was scored on {new_split} and {old_rows[0].run_id} on "
            f"{old_split}. Compare runs on the same split."
        )
    new, old = _by_key(new_rows), _by_key(old_rows)
    declared = {(m.stage, m.name): m for m in metrics}
    changes: list[Change] = []
    not_compared: list[NotCompared] = []
    for stage, name in dict.fromkeys((s, m) for s, m, _ in [*new, *old]):
        pairs: dict[str, tuple[EvalRow, EvalRow]] = {}
        missing: dict[str, list[EvalRow]] = {}
        for setup in ("all", *SETUPS):
            a, b = new.get((stage, name, setup)), old.get((stage, name, setup))
            if a is None and b is None:
                continue
            if a is not None and b is not None and a.status == b.status == "ok":
                pairs[setup] = (a, b)
            else:
                missing[setup] = [r for r in (a, b) if r is not None and r.status == "ok"]
                not_compared.append(NotCompared(stage, name, setup, a, b))
        words = _verdicts(pairs, missing, declared.get((stage, name)), setup_of)
        changes += [Change(a, b, words[setup]) for setup, (a, b) in pairs.items()]
    return Comparison(changes, not_compared)


def render_comparison(new: Eval, old: Eval, comparison: Comparison) -> str:
    """The before and after table for the PR: one line per metric and camera setup."""
    first = new.rows[0]
    lines = [
        f"### Run {first.run_id} against {old.rows[0].run_id} on {first.split}",
        "",
        f"- New: {_describe(new)}",
        f"- Old: {_describe(old)}",
        "",
    ]
    if comparison.changes:
        lines += [
            "| Stage | Metric | Setup | Old | New | Change | Verdict |",
            "|---|---|---|---|---|---|---|",
        ]
        for c in comparison.changes:
            sign = "+" if c.change > 0 else ""
            lines.append(
                f"| {c.new.stage} | {c.new.metric} | {c.new.setup} | {cell(c.old)} "
                f"| {cell(c.new)} | {sign}{number(c.change)} | {c.verdict} |"
            )
    else:
        lines.append("No metric is measured in both evals.")
    if comparison.not_compared:
        lines += ["", "Not compared:"]
        lines += [
            f"- {x.stage} {x.metric} {x.setup}: old {_state(x.old)}, new {_state(x.new)}"
            for x in comparison.not_compared
            if not x.waiting
        ]
        if waiting := [x for x in comparison.not_compared if x.waiting]:
            names = ", ".join(f"{x.stage} {x.metric} {x.setup}" for x in waiting)
            lines.append(f"- Not measured in either eval, for the same reason: {names}")
    new_gold, old_gold = gold_labels(first.gold_versions), gold_labels(old.rows[0].gold_versions)
    only_old = [g for g in old_gold if g not in new_gold]
    only_new = [g for g in new_gold if g not in old_gold]
    if only_old or only_new:
        lines += [
            "",
            "The evals used different gold versions, so a change can come from the labels. "
            "Score both runs again to compare them on the same gold.",
            *(f"- Only old: {g}" for g in only_old),
            *(f"- Only new: {g}" for g in only_new),
        ]
    else:
        lines += ["", "Both evals used the same gold versions."]
    return "\n".join(lines) + "\n"


def _latest_evals(store: Store, run_id: str, work: Path) -> dict[str, Eval]:
    """Each split's latest eval in the run's CSV. Rows with one `evaluated_at` are one eval."""
    path = csv_path(run_id)
    rows = (
        read_input(store, path, work, lambda p: from_csv(p.read_text()))
        if store.exists(path)
        else []
    )
    if not rows:
        raise EvalInputError(
            path, f"the run has no eval yet. Score it with dink eval --run {run_id} --split dev"
        )
    by_split: dict[str, dict[datetime, list[EvalRow]]] = {}
    for row in rows:
        by_split.setdefault(row.split, {}).setdefault(row.evaluated_at, []).append(row)
    return {split: Eval(evals[max(evals)], len(evals)) for split, evals in by_split.items()}


def _shared_split(
    new_run: str, new: Mapping[str, Eval], old_run: str, old: Mapping[str, Eval]
) -> str:
    shared = sorted(set(new) & set(old))
    if not shared:
        raise ValueError(
            f"{new_run} was scored on {_join(new)} and {old_run} on {_join(old)}. "
            "Compare runs on the same split."
        )
    if len(shared) > 1:
        raise ValueError(f"Both runs were scored on {_join(shared)}. Pass --split to choose.")
    return shared[0]


def _verdicts(
    pairs: Mapping[str, tuple[EvalRow, EvalRow]],
    missing: Mapping[str, Sequence[EvalRow]],
    metric: Metric | None,
    setup_of: Mapping[str, str | None],
) -> dict[str, str]:
    """Each setup's verdict. The one for `all` is the metric's, and covers every setup.

    `missing` holds the setups that aren't ok in both evals, with the row that is ok, if any.
    """
    if metric is None:
        return dict.fromkeys(pairs, "no verdict: the metric declares no direction")
    if metric.better == "information":
        return dict.fromkeys(pairs, "information only")
    outcomes = {s: _outcome(new, old, metric.better) for s, (new, old) in pairs.items()}
    games = {s: min(_games(r, metric, setup_of) for r in pair) for s, pair in pairs.items()}
    few = {s for s in pairs if games[s] <= FEW_GAMES}
    unit = "game" if metric.gold else "sample"
    words: dict[str, str] = {
        s: f"warning: {o}, on {games[s]} {unit}{'' if games[s] == 1 else 's'}" if s in few else o
        for s, o in outcomes.items()
    }
    if "all" not in pairs:
        return words
    total = outcomes["all"]
    worse = [s for s in pairs if s != "all" and outcomes[s] == "worse"]
    judged = [s for s in worse if s not in few]
    one_sided = {s: _games(ok[0], metric, setup_of) for s, ok in missing.items() if ok}
    unknown = [s for s, count in one_sided.items() if count > FEW_GAMES]
    warned = [s for s in worse if s in few] + [s for s in one_sided if s not in unknown]
    if "all" not in few:
        if judged and total != "worse":
            words["all"] = f"worse in {', '.join(judged)}"
        elif unknown and total in ("better", "better, within interval"):
            words["all"] = f"no verdict: {', '.join(unknown)} not compared"
    if warned:
        words["all"] += f", with a warning in {', '.join(warned)}"
    return words


def _outcome(new: EvalRow, old: EvalRow, better: Literal["higher", "lower"]) -> Outcome:
    """Plain better and worse mean past the good or the bad end of the old run's interval."""
    assert old.lo is not None and old.hi is not None
    before, after = _value(old), _value(new)
    if _same(new, old):
        return "no change"
    inside = old.lo <= after <= old.hi
    if (after > before) == (better == "higher"):
        return "better, within interval" if inside else "better"
    return "worse, within interval" if inside else "worse"


def _games(row: EvalRow, metric: Metric, setup_of: Mapping[str, str | None]) -> int:
    """The games behind a row: the recordings with the metric's gold, on the row's setup.

    `n` can count frames or rallies, so it only lowers the number: 2 rallies are from at most
    2 games. A row doesn't say which recordings it left out, so one that skips some of its
    gold, such as precision without a run file, can count too many games.
    """
    if not metric.gold:
        return row.n
    videos = set()
    for label in gold_labels(row.gold_versions):
        video_id, kind = label.split(" ")[:2]
        if kind in metric.gold and row.setup in ("all", setup_of.get(video_id)):
            videos.add(video_id)
    return min(row.n, len(videos))


def _describe(used: Eval) -> str:
    row = used.rows[0]
    when = row.evaluated_at.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    which = "the only eval" if used.eval_count == 1 else f"the latest of {used.eval_count} evals"
    return (
        f"{row.run_id}, evaluated {when} with eval commit {row.eval_commit}, {which} on {row.split}"
    )


def _state(row: EvalRow | None) -> str:
    if row is None:
        return "has no row"
    return cell(row) if row.reason is None else f"{cell(row)} ({row.reason})"


def _join(splits: Iterable[str]) -> str:
    return " and ".join(sorted(splits))


def _by_key(rows: Sequence[EvalRow]) -> dict[Key, EvalRow]:
    return {(r.stage, r.metric, r.setup): r for r in rows}


def _same(new: EvalRow, old: EvalRow) -> bool:
    """The values differ by no more than rounding."""
    return math.isclose(_value(new), _value(old), rel_tol=1e-9, abs_tol=1e-9)


def _value(row: EvalRow) -> float:
    assert row.value is not None
    return row.value
