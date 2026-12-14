"""`run.json`: what each stage of one run did to one video. Owners: both (DESIGN 5).

`dink run` writes it to `runs/{run_id}/{video_id}/`. Resume reads it to decide which stages to
run, and `dink eval` reads the device and seconds for its GPU time rows.

A stage has one entry, for the last time it finished or failed. One with no entry was never run,
or was stopped midway, so it runs. `skipped` means its files were already there and this run
didn't make them, such as a players.parquet copied from another run. A stage skipped on resume
keeps its `ok` entry, so its seconds count once.

`finished_at` orders the stages: a stage is out of date when an earlier one finished after it.
No two stages share a time, because the writer moves a tied time on by a microsecond.
"""

from typing import Annotated, Literal

from pydantic import AwareDatetime, Field, model_validator

from dinkdata.contracts.common import RunId, StrictModel, VideoId, check_unique

STAGE_NAMES = (
    "players",
    "background",
    "ball",
    "rallies",
    "events",
    "stats",
    "report",
    "highlights",
)
"""Every stage of `dink run`, in order. `dinkdata.run.stages` fills them."""

StageStatus = Literal["ok", "skipped", "failed"]
DeviceType = Literal["cuda", "mps", "cpu"]


class StageRun(StrictModel):
    """The last time one stage finished, failed or was skipped."""

    name: str = Field(pattern=r"^[a-z][a-z_]*$", description="Such as players.")
    status: StageStatus
    finished_at: AwareDatetime | None = Field(
        description="When it finished or failed. For a skipped stage, when the run its files "
        "were copied from made them, or null when nothing says."
    )
    device_type: DeviceType | None = Field(description="null when skipped.")
    device_name: Annotated[str, Field(min_length=1, max_length=100)] | None = Field(
        description="Such as NVIDIA GeForce RTX 4090. null when skipped."
    )
    wall_s: float | None = Field(
        ge=0, allow_inf_nan=False, description="Seconds the stage took. null when skipped."
    )
    error_type: Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")] | None = Field(
        description="The error's class name, set only when failed. Never its message, which can "
        "hold a file path."
    )

    @model_validator(mode="after")
    def _stage_rules(self) -> "StageRun":
        ran = (self.device_type, self.device_name, self.wall_s)
        if self.status == "skipped":
            if any(x is not None for x in ran):
                raise ValueError(f"{self.name}: a skipped stage has no device or wall_s")
        elif self.finished_at is None or any(x is None for x in ran):
            article = "an ok" if self.status == "ok" else "a failed"
            raise ValueError(f"{self.name}: {article} stage has finished_at, a device and wall_s")
        if (self.status == "failed") != (self.error_type is not None):
            raise ValueError(f"{self.name}: error_type is set only when a stage failed")
        return self


class RunRecord(StrictModel):
    """One run of one video. `code_commit`, `image_tag` and `started_at` describe the last
    command that ran a stage, or the one that made the file when none has. So a stage that
    finished before `started_at` may come from older code."""

    schema_: Literal["dinkdata.run/v1"] = Field(alias="schema")
    run_id: RunId
    video_id: VideoId
    code_commit: str = Field(
        pattern=r"^([0-9a-f]{7,40}(-dirty)?|unknown)$",
        description="With -dirty when the tree had uncommitted changes.",
    )
    image_tag: Annotated[str, Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$")] | None = Field(
        description="The Docker image's tag. null outside the image."
    )
    started_at: AwareDatetime
    stages: list[StageRun] = Field(description="In pipeline order.")

    @model_validator(mode="after")
    def _run_rules(self) -> "RunRecord":
        check_unique([s.name for s in self.stages], "stage")
        times = [s.finished_at for s in self.stages if s.finished_at is not None]
        if len(set(times)) != len(times):
            raise ValueError("two stages have the same finished_at, so resume can't order them")
        return self
