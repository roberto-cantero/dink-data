"""The load layer of `dink eval`: read every input once into an in-memory `EvalSet`.

All reading and validation happens here, so the scorers stay pure functions of the `EvalSet`.
Each video's split comes from the catalog, and `train` is refused. A run file that is missing
is None, and its stage's rows say `not_run`. A run, gold or calibration file that is present
but invalid raises `EvalInputError` with its path, so bad data never becomes a number. A
run.json that names another run of the same video isn't used, and a note says so.

Gold is the latest version of each kind. With two labellers of a kind, `gold_labellers` picks
one, or else the kind's gold owner in `GOLD_OWNERS`, or else the first handle in alphabetical
order. A note names the labeller used.

Scoring test also reads the dev videos' event gold, because the median-count baseline always
comes from dev. It lands in `baseline_videos`, where only the stat rows look.

A video with ball or event gold whose run names no calibration gets the latest one of its
catalog camera as `fallback_camera`. The ball rows take only the image size from it.
`gold_log` maps gold bounces to feet with it. It can be newer than the video, so those feet are
wrong if the camera moved in between.
"""

import re
import tempfile
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Generic, Literal, TypeVar, cast

import pyarrow as pa
from pydantic import TypeAdapter, ValidationError

from dinkdata.contracts.ball import BALL, BALL_LABELS
from dinkdata.contracts.camera import CameraCalibration, check_log_camera
from dinkdata.contracts.camera_clicks import CameraClicks
from dinkdata.contracts.candidates import CANDIDATES
from dinkdata.contracts.catalog import CATALOG, CatalogRow
from dinkdata.contracts.common import CameraSetup, Handle, load
from dinkdata.contracts.eval_rows import SCHEMA_NAME, EvalRow, Status
from dinkdata.contracts.feet import FOOT_LABELS
from dinkdata.contracts.game_log import EventLog
from dinkdata.contracts.highlights import Highlights, check_highlights
from dinkdata.contracts.named_feet import NAMED_FOOT_LABELS
from dinkdata.contracts.players import read_players
from dinkdata.contracts.rallies import RallyLabels
from dinkdata.contracts.run import RunRecord
from dinkdata.contracts.stats import Stats, check_stats
from dinkdata.court.calibration import CalibrationFileError, latest_calibration
from dinkdata.data import r2
from dinkdata.eval.match import TimeSpan
from dinkdata.eval.unfinished import unfinished_games

T = TypeVar("T")

CATALOG_PATH = "catalog/catalog.parquet"
GOLD_EVENTS = "gold-events"
GOLD_RALLIES = "gold-rallies"
BALL_KIND = "ball"
FEET_KIND = "feet"
NAMED_FEET_KIND = "named_feet"
GoldKind = Literal["gold-events", "gold-rallies", "ball", "feet", "named_feet"]
GOLD_KINDS: tuple[GoldKind, ...] = (
    GOLD_EVENTS,
    GOLD_RALLIES,
    BALL_KIND,
    FEET_KIND,
    NAMED_FEET_KIND,
)
EvalSplit = Literal["dev", "test"]
Listing = dict[str, dict[str, set[str]]]
"""A gold kind's files: video_id, then labeller, then the file names in that folder."""
GOLD_OWNERS: dict[GoldKind, str] = {GOLD_EVENTS: "robby", GOLD_RALLIES: "marti", BALL_KIND: "robby"}
"""Whose version counts when a video has two labellers of a kind (docs/EVAL.md, ADR 0022).
Robby reviews the full-event drafts and the ball clicks, and Marti the rally-level gold. Foot
and named foot clicks have no owner."""


_HANDLE: TypeAdapter[str] = TypeAdapter(Handle)


def parse_gold_labellers(values: Collection[str]) -> dict[GoldKind, str]:
    """`--gold-labeller` values as whose gold counts by kind. `KIND=HANDLE` picks one kind, and
    a bare handle picks every kind. A per-kind value wins over a bare handle. Raises ValueError
    for an unknown kind, a malformed handle or two bare handles."""
    bare = [v for v in values if "=" not in v]
    if len(bare) > 1:
        raise ValueError(f"--gold-labeller takes one bare handle, not {', '.join(bare)}")
    chosen: dict[GoldKind, str] = dict.fromkeys(GOLD_KINDS, bare[0]) if bare else {}
    for value in values:
        kind, per_kind, handle = value.partition("=")
        if not per_kind:
            kind, handle = "", value
        elif kind not in GOLD_KINDS:
            raise ValueError(
                f"--gold-labeller {value}: the kind must be one of {', '.join(GOLD_KINDS)}"
            )
        try:
            _HANDLE.validate_python(handle)
        except ValidationError:
            raise ValueError(
                f"--gold-labeller {value}: a labeller is a short lowercase handle, such as robby"
            ) from None
        if per_kind:
            chosen[cast(GoldKind, kind)] = handle
    return chosen


class EvalInputError(ValueError):
    """A file eval needs is missing or invalid. The message starts with its bucket path."""

    def __init__(self, path: str, problem: str) -> None:
        super().__init__(f"{path}: {problem}")
        self.path = path


@dataclass(frozen=True)
class GoldFile(Generic[T]):
    """One gold file and the version eval used."""

    kind: GoldKind
    video_id: str
    labeller: str
    version: int
    data: T

    def label(self, prefix: str = "") -> str:
        """The file's entry in `gold_versions`. A `prefix` makes its kind another one, which
        `--against` doesn't count as a scored game."""
        return f"{self.video_id} {prefix}{self.kind} {self.labeller} v{self.version}"


def gold_labels(gold_versions: str) -> list[str]:
    """The `GoldFile.label`s that `EvalSet.gold_versions` joined into one string."""
    return [label for label in gold_versions.split("; ") if label]


@dataclass(frozen=True)
class RunFiles:
    """A video's files in `runs/{run_id}/{video_id}/`. None when the run has no such file."""

    events: EventLog | None = None
    stats: Stats | None = None
    highlights: Highlights | None = None
    ball: pa.Table | None = None
    players: pa.Table | None = None
    candidates: pa.Table | None = None
    run: RunRecord | None = None
    """run.json: each stage's status, device and seconds. None too when `run_is_for_other`."""
    run_is_for_other: bool = False
    """Whether the folder has a run.json that names another run, which isn't used."""


@dataclass(frozen=True)
class VideoInputs:
    """Everything eval knows about one video."""

    video_id: str
    camera_id: str
    setup: CameraSetup | None
    """From the catalog. null until the camera is calibrated."""
    run: RunFiles
    gold_events: GoldFile[EventLog] | None
    gold_rallies: GoldFile[RallyLabels] | None
    gold_ball: GoldFile[pa.Table] | None
    camera: CameraCalibration | None
    """The calibration the run's events.json names. None without one."""
    fallback_camera: CameraCalibration | None = None
    """The latest calibration of the video's catalog camera. Loaded only when `camera` is None
    and the video has ball, event, foot or named foot gold."""
    gold_feet: GoldFile[pa.Table] | None = None
    """Foot clicks (`foot_labels`). The foot rows map their pixels with `camera`, the run's.
    `dink eval agreement` has no run, so it maps them with `fallback_camera`."""
    camera_clicks: CameraClicks | None = None
    """The `clicks.json` saved beside `camera`, for the review rows. None without `camera`,
    or when the bucket has no clicks.json for it."""
    gold_named_feet: GoldFile[pa.Table] | None = None
    """Named foot clicks (`named_foot_labels`), the gold for the marker rows. They map with
    `camera`, the run's, or with `best_camera` when the run skipped the video."""
    duration_s: float | None = None
    """The recording's length from the catalog, for the game-boundary rows. None when unknown."""

    @property
    def best_camera(self) -> CameraCalibration | None:
        """The run's calibration, or else the camera's latest. None when it has neither."""
        return self.camera if self.camera is not None else self.fallback_camera

    @property
    def event_gold_spans(self) -> list[TimeSpan]:
        """The games with finished full-event gold. Event rows score only inside them."""
        if self.gold_events is None:
            return []
        gold = self.gold_events.data
        left_out = unfinished_games(gold)
        return [TimeSpan(g.start_t, g.end_t) for g in gold.games if g.id not in left_out]

    @property
    def rally_gold_spans(self) -> list[TimeSpan]:
        """The games rally-level or finished full-event gold covers. Rally rows score only
        inside them."""
        spans = set(self.event_gold_spans)
        if self.gold_rallies is not None:
            spans.update(TimeSpan(g.start_t, g.end_t) for g in self.gold_rallies.data.games)
        return sorted(spans, key=lambda s: (s.start_t, s.end_t))


@dataclass(frozen=True)
class EvalSet:
    """One run's videos of one split, with their gold. Scorers read only this."""

    run_id: str
    split: EvalSplit
    videos: list[VideoInputs]
    notes: list[str] = field(default_factory=list)
    """Skipped videos and label files, labeller choices and unfinished gold games, for the
    report."""
    baseline_videos: list[VideoInputs] = field(default_factory=list)
    """The dev videos with event gold when `split` is test, for the median-count baseline only.
    Of the run they hold at most events.json. Empty when scoring dev, which has them in
    `videos`."""
    eval_commit: str = "unknown"
    evaluated_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    run_gold: list[GoldFile[Any]] = field(default_factory=list)
    """The gold that stands in for the run in `dink eval agreement`. Empty for a real run."""
    match_teams: bool = True
    """Whether each recording takes one A/B team choice (`dinkdata.eval.teams`). False in `dink
    eval agreement`, where a team swap between two labellers is a labelling mistake to see."""

    @property
    def gold_versions(self) -> str:
        files: list[tuple[str, GoldFile[Any] | None]] = []
        scored = [("", v) for v in self.videos]
        for use, v in scored + [("baseline-", v) for v in self.baseline_videos]:
            events = use if v.event_gold_spans else f"{use}unfinished-"
            files += [(events, v.gold_events), (use, v.gold_rallies), (use, v.gold_ball)]
            files += [(use, v.gold_feet), (use, v.gold_named_feet)]
        files += [("run-", f) for f in self.run_gold]
        return "; ".join(f.label(prefix) for prefix, f in files if f is not None)

    def row(
        self,
        stage: str,
        metric: str,
        setup: str,
        *,
        value: float | None = None,
        lo: float | None = None,
        hi: float | None = None,
        n: int = 0,
        status: Status = "ok",
        reason: str | None = None,
    ) -> EvalRow:
        """An `EvalRow` for this run, split, commit and gold. Raises ValueError naming the
        metric when the row is invalid."""
        try:
            return self._row(stage, metric, setup, value, lo, hi, n, status, reason)
        except ValidationError as error:
            raise ValueError(f"{stage} {metric} {setup}: {error}") from None

    def _row(
        self,
        stage: str,
        metric: str,
        setup: str,
        value: float | None,
        lo: float | None,
        hi: float | None,
        n: int,
        status: Status,
        reason: str | None,
    ) -> EvalRow:
        return EvalRow.model_validate(
            {
                "schema": SCHEMA_NAME,
                "run_id": self.run_id,
                "split": self.split,
                "setup": setup,
                "stage": stage,
                "metric": metric,
                "value": value,
                "lo": lo,
                "hi": hi,
                "n": n,
                "status": status,
                "reason": reason,
                "gold_versions": self.gold_versions,
                "eval_commit": self.eval_commit,
                "evaluated_at": self.evaluated_at,
            }
        )


RUN_READERS: dict[str, Callable[[Path], Any]] = {
    "events": lambda p: load(EventLog, p),
    "stats": lambda p: load(Stats, p),
    "highlights": lambda p: load(Highlights, p),
    "ball": BALL.read,
    "players": read_players,
    "candidates": CANDIDATES.read,
    "run": lambda p: load(RunRecord, p),
}
RUN_FILE_NAMES = {
    "events": "events.json",
    "stats": "stats.json",
    "highlights": "highlights.json",
    "ball": "ball.parquet",
    "players": "players.parquet",
    "candidates": "candidates.parquet",
    "run": "run.json",
}


def load_eval_set(
    store: r2.ListingStore,
    run_id: str,
    split: str,
    gold_labellers: Mapping[GoldKind, str] | None,
    *,
    eval_commit: str = "unknown",
    evaluated_at: datetime | None = None,
) -> EvalSet:
    """Read run `run_id` and the gold of every video in `split` from `store`.

    The set holds the run's videos of that split and the split's videos that have gold. Run
    videos from another split, or missing from the catalog, are skipped and listed in `notes`.
    """
    if split not in ("dev", "test"):
        raise ValueError(f"eval scores dev or test, never {split}: nobody tunes on train gold")
    eval_split: EvalSplit = "dev" if split == "dev" else "test"
    with tempfile.TemporaryDirectory() as work:
        reader = _Reader(store, Path(work), eval_split, dict(gold_labellers or {}))
        catalog = read_catalog(store, Path(work))
        run_videos = _first_parts(store.files(f"runs/{run_id}"))
        if not run_videos:
            raise EvalInputError(f"runs/{run_id}/", "the run has no files")
        gold_videos = {kind: _gold_listing(store, kind) for kind in GOLD_KINDS}
        chosen: set[str] = set()
        for video_id in sorted(run_videos):
            row = catalog.get(video_id)
            if row is None:
                reader.notes.append(f"Skipped {video_id}: it isn't in the catalog.")
            elif row.split != eval_split:
                reader.notes.append(
                    f"Skipped {video_id}: it is in the {row.split} split, not {eval_split}."
                )
            else:
                chosen.add(video_id)
        for listing in gold_videos.values():
            chosen.update(v for v in listing if v in catalog and catalog[v].split == eval_split)
        uncatalogued = {v for listing in gold_videos.values() for v in listing} - set(catalog)
        for video_id in sorted(uncatalogued - run_videos):
            reader.notes.append(f"Skipped gold for {video_id}: it isn't in the catalog.")
        videos = [
            reader.video(catalog[v], run_id if v in run_videos else None, gold_videos)
            for v in sorted(chosen)
        ]
        baseline_videos = []
        if eval_split != "dev":
            for video_id in sorted(gold_videos[GOLD_EVENTS]):
                row = catalog.get(video_id)
                if row is not None and row.split == "dev":
                    video = reader.baseline_video(
                        row, run_id if video_id in run_videos else None, gold_videos
                    )
                    if video.gold_events is not None:
                        baseline_videos.append(video)
    return EvalSet(
        run_id=run_id,
        split=eval_split,
        videos=videos,
        notes=reader.notes,
        baseline_videos=baseline_videos,
        eval_commit=eval_commit,
        evaluated_at=evaluated_at or datetime.now(UTC),
    )


def read_gold_video(
    store: r2.ListingStore, row: CatalogRow, split: EvalSplit, labeller: str, work: Path
) -> VideoInputs:
    """One video's gold from `labeller` alone, with no run, as `load_eval_set` reads it."""
    reader = _Reader(store, work, split, dict.fromkeys(GOLD_KINDS, labeller))
    listing = {kind: _gold_listing(store, kind) for kind in GOLD_KINDS}
    return reader.video(row, None, listing)


def read_input(store: r2.Store, path: str, work: Path, reader: Callable[[Path], T]) -> T:
    """Copy `path` into the folder `work` and read it. An invalid file raises EvalInputError."""
    local = work / Path(path).name
    store.get(path, local)
    try:
        return reader(local)
    except (ValidationError, ValueError, OSError) as error:
        raise EvalInputError(path, str(error)) from None


def read_catalog(store: r2.Store, work: Path) -> dict[str, CatalogRow]:
    """The catalog's rows by video_id."""
    if not store.exists(CATALOG_PATH):
        raise EvalInputError(CATALOG_PATH, "the bucket has no catalog")
    table = read_input(store, CATALOG_PATH, work, CATALOG.read)
    return {row.video_id: row for row in CATALOG.rows(table)}


@dataclass
class _Reader:
    store: r2.ListingStore
    work: Path
    split: EvalSplit
    gold_labellers: dict[GoldKind, str]
    """Whose gold counts, by kind, from --gold-labeller. Other kinds follow `GOLD_OWNERS`."""
    notes: list[str] = field(default_factory=list)
    latest_cameras: dict[str, CameraCalibration | None] = field(default_factory=dict)
    """`latest_camera` by camera_id, because several videos can share a camera."""

    def read(self, path: str, reader: Callable[[Path], T]) -> T:
        return read_input(self.store, path, self.work, reader)

    def video(self, row: CatalogRow, run_id: str | None, gold: dict[str, Listing]) -> VideoInputs:
        video_id = row.video_id
        run = self.run_files(run_id, video_id) if run_id is not None else RunFiles()
        events = self.gold_events(video_id, gold)
        rallies = self.gold(GOLD_RALLIES, video_id, gold, ".json", lambda p: load(RallyLabels, p))
        ball = self.clicks(BALL_KIND, video_id, gold, BALL_LABELS.read)
        feet = self.clicks(FEET_KIND, video_id, gold, FOOT_LABELS.read)
        named = self.clicks(NAMED_FEET_KIND, video_id, gold, NAMED_FOOT_LABELS.read)
        if rallies is not None and (rallies.data.video_id, rallies.data.labeller) != (
            video_id,
            rallies.labeller,
        ):
            raise EvalInputError(
                _gold_path(rallies, ".json"),
                f"is for {rallies.data.video_id} by {rallies.data.labeller}",
            )
        camera = self.camera(run.events, f"runs/{run_id}/{video_id}/events.json")
        needs_fallback = camera is None and any(g is not None for g in (ball, events, feet, named))
        return VideoInputs(
            video_id=video_id,
            camera_id=row.camera_id,
            setup=row.setup,
            run=run,
            gold_events=events,
            gold_rallies=rallies,
            gold_ball=ball,
            camera=camera,
            fallback_camera=self.latest_camera(row.camera_id) if needs_fallback else None,
            gold_feet=feet,
            camera_clicks=self.camera_clicks(camera),
            gold_named_feet=named,
            duration_s=row.duration_s,
        )

    def clicks(
        self,
        kind: GoldKind,
        video_id: str,
        listing: dict[str, Listing],
        reader: Callable[[Path], pa.Table],
    ) -> GoldFile[pa.Table] | None:
        """Ball, foot or named foot clicks. A file with no rows, or rows from another split, is
        skipped with a note."""
        found = self.gold(kind, video_id, listing, ".parquet", reader)
        if found is None:
            return None
        path = _gold_path(found, ".parquet")
        if len(found.data) == 0:
            self.notes.append(f"Skipped {path}: it has no rows.")
            return None
        label_split = found.data.column("split")[0].as_py()
        if label_split != self.split:
            self.notes.append(
                f"Skipped {path}: its rows are in the {label_split} split, not {self.split}."
            )
            return None
        return found

    def baseline_video(
        self, row: CatalogRow, run_id: str | None, gold: dict[str, Listing]
    ) -> VideoInputs:
        """A dev video's event gold and the calibration that maps it."""
        run = RunFiles() if run_id is None else self.run_files(run_id, row.video_id, ["events"])
        camera = self.camera(run.events, f"runs/{run_id}/{row.video_id}/events.json")
        return VideoInputs(
            video_id=row.video_id,
            camera_id=row.camera_id,
            setup=row.setup,
            run=run,
            gold_events=self.gold_events(row.video_id, gold),
            gold_rallies=None,
            gold_ball=None,
            camera=camera,
            fallback_camera=self.latest_camera(row.camera_id) if camera is None else None,
            duration_s=row.duration_s,
        )

    def run_files(
        self, run_id: str, video_id: str, keys: Collection[str] = tuple(RUN_FILE_NAMES)
    ) -> RunFiles:
        found: dict[str, Any] = {}
        for key in keys:
            path = f"runs/{run_id}/{video_id}/{RUN_FILE_NAMES[key]}"
            if self.store.exists(path):
                found[key] = self.read(path, RUN_READERS[key])
        events: EventLog | None = found.get("events")
        if events is not None and events.video_id != video_id:
            raise EvalInputError(
                f"runs/{run_id}/{video_id}/events.json", f"is for {events.video_id}"
            )
        stats: Stats | None = found.get("stats")
        if stats is not None:
            path = f"runs/{run_id}/{video_id}/stats.json"
            if events is None:
                raise EvalInputError(path, "the run has no events.json to time its games")
            if problems := check_stats(stats, events):
                raise EvalInputError(path, "; ".join(problems))
        highlights: Highlights | None = found.get("highlights")
        if highlights is not None:
            path = f"runs/{run_id}/{video_id}/highlights.json"
            if events is None:
                raise EvalInputError(path, "the run has no events.json with its clips' rallies")
            if problems := check_highlights(highlights, events):
                raise EvalInputError(path, "; ".join(problems))
        record: RunRecord | None = found.get("run")
        if record is not None and record.video_id != video_id:
            # The parquet files hold no video id, so only this shows they may be another video's.
            raise EvalInputError(
                f"runs/{run_id}/{video_id}/run.json",
                f"is for {record.video_id}, so the folder's other files may be too. Copy the "
                "right files into a new run id",
            )
        if record is not None and record.run_id != run_id:
            self.notes.append(
                f"{video_id}'s run.json is for run {record.run_id}, so the GPU time rows leave it "
                "out. Run dink run on the copied folder to update it."
            )
            found["run"] = None
            found["run_is_for_other"] = True
        return RunFiles(**found)

    def gold_events(self, video_id: str, listing: dict[str, Listing]) -> GoldFile[EventLog] | None:
        events = self.gold(GOLD_EVENTS, video_id, listing, ".json", lambda p: load(EventLog, p))
        if events is not None and events.data.video_id != video_id:
            raise EvalInputError(_gold_path(events, ".json"), f"is for {events.data.video_id}")
        if events is not None:
            self.notes += [
                f"{video_id} {game_id} has unfinished event gold. The event, attribution, bounce, "
                "stat, baseline and coverage rows leave it out."
                for game_id in unfinished_games(events.data)
            ]
        return events

    def gold(
        self,
        kind: GoldKind,
        video_id: str,
        listing: dict[str, Listing],
        suffix: str,
        reader: Callable[[Path], T],
    ) -> GoldFile[T] | None:
        pattern = re.compile(rf"v([1-9][0-9]*){re.escape(suffix)}")
        versions_by_handle = {
            handle: sorted(int(m.group(1)) for name in names if (m := pattern.fullmatch(name)))
            for handle, names in listing[kind].get(video_id, {}).items()
        }
        handles = sorted(h for h, versions in versions_by_handle.items() if versions)
        if not handles:
            return None
        chosen = self.gold_labellers.get(kind)
        if chosen is not None:
            if chosen not in handles:
                self.notes.append(f"{video_id} has no {kind} from {chosen}.")
                return None
            labeller = chosen
            if len(handles) > 1:
                self.notes.append(
                    f"{video_id} {kind}: used {chosen}, from --gold-labeller, "
                    f"of {', '.join(handles)}."
                )
        elif len(handles) > 1 and GOLD_OWNERS.get(kind) in handles:
            labeller = GOLD_OWNERS[kind]
            self.notes.append(
                f"{video_id} {kind}: used {labeller}, the gold owner, of {', '.join(handles)}."
            )
        else:
            labeller = handles[0]
            if len(handles) > 1:
                self.notes.append(
                    f"{video_id} {kind}: used {labeller}, the first of {', '.join(handles)}. "
                    "Pass --gold-labeller to choose."
                )
        folder = f"labels/{kind}/{video_id}/{labeller}"
        versions = versions_by_handle[labeller]
        version = versions[-1]
        data = self.read(f"{folder}/v{version}{suffix}", reader)
        return GoldFile(kind, video_id, labeller, version, data)

    def camera(self, events: EventLog | None, events_path: str) -> CameraCalibration | None:
        if events is None or events.camera is None:
            return None
        path = f"cameras/{events.camera.id}/v{events.camera.version}/camera.json"
        if not self.store.exists(path):
            raise EvalInputError(path, f"named by {events_path}, but the bucket doesn't have it")
        camera = self.read(path, lambda p: load(CameraCalibration, p))
        problems = check_log_camera(events, camera)
        if problems:
            raise EvalInputError(path, "; ".join(problems))
        return camera

    def camera_clicks(self, camera: CameraCalibration | None) -> CameraClicks | None:
        """The clicks.json beside `camera`, or None when there is none."""
        if camera is None:
            return None
        path = f"cameras/{camera.camera_id}/v{camera.version}/clicks.json"
        if not self.store.exists(path):
            return None
        clicks = self.read(path, lambda p: load(CameraClicks, p))
        if (clicks.camera_id, clicks.version) != (camera.camera_id, camera.version):
            raise EvalInputError(path, f"is {clicks.camera_id} v{clicks.version}")
        return clicks

    def latest_camera(self, camera_id: str) -> CameraCalibration | None:
        if camera_id not in self.latest_cameras:
            self.latest_cameras[camera_id] = self.read_latest_camera(camera_id)
        return self.latest_cameras[camera_id]

    def read_latest_camera(self, camera_id: str) -> CameraCalibration | None:
        try:
            return latest_calibration(self.store, camera_id)
        except CalibrationFileError as error:
            raise EvalInputError(error.path, error.problem) from None


def _first_parts(names: list[str]) -> set[str]:
    return {name.split("/")[0] for name in names if "/" in name}


def _gold_listing(store: r2.ListingStore, kind: str) -> Listing:
    """video_id, then labeller, then the file names directly in that labeller's folder."""
    found: Listing = {}
    for name in store.files(f"labels/{kind}"):
        parts = name.split("/")
        if len(parts) == 3:
            video_id, labeller, file = parts
            found.setdefault(video_id, {}).setdefault(labeller, set()).add(file)
    return found


def _gold_path(gold: GoldFile[Any], suffix: str) -> str:
    return f"labels/{gold.kind}/{gold.video_id}/{gold.labeller}/v{gold.version}{suffix}"
