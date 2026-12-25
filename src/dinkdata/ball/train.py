"""Training the ball tracker's network (DESIGN 6.5 steps 3 and 5): `dink ball train`.

A step takes a few random windows of consecutive frames from the train clips, changes them at
random (`_augment`), and compares the heat maps with small Gaussian spots on the balls. The loss
is cross-entropy weighted by the square of each pixel's error, so the many empty pixels that are
already right don't drown the few that hold a ball.

`models/ball/{version}/` in the local bucket folder gets three files. `model.pt` is what
`dink run` loads. `training.json` records the settings, the label files, the commit and
device of each session, and the scores. `resume.pt` holds everything needed to go on after a
stop, and is saved every `SAVE_EVERY_S` seconds. The random choices of a step depend only on the
seed and the step's number, so a resumed run makes the choices the stopped one would have made.
"""

import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import Field

from dinkdata.ball.clips import Clip, half_labels, load_clips, train_labels
from dinkdata.ball.heatmap import (
    MODEL_FILE,
    MODELS,
    VISIBLE,
    autocast,
    find_peaks,
)
from dinkdata.ball.network import (
    HeatMapNet,
    NetworkConfig,
    load_network,
    save,
    save_network,
    stack,
)
from dinkdata.ball.sure import agreed, sure_clips, sure_files
from dinkdata.contracts.common import StrictModel
from dinkdata.run.commit import git_commit

RESUME_FILE = "resume.pt"
RECORD_FILE = "training.json"
SAVE_EVERY_S = 600.0
"""docs/OPERATIONS.md asks for a checkpoint at least every 30 minutes."""
LOG_EVERY = 100
WARMUP = 0.05
"""The share of the steps in which the learning rate climbs. It then falls to 0 on a cosine."""
MAX_GRADIENT = 1.0

SHIFT = 0.1
"""The farthest a crop moves, as a share of its width and height."""
GAIN = (0.7, 1.3)
OFFSET = 0.1
"""Brightness is multiplied by a value in GAIN, and up to OFFSET of full white is added or taken."""
BLUR_SHARE = 0.3
"""The share of windows that are blurred."""
BLUR = (0.4, 1.2)
"""The blur's standard deviation, in crop pixels."""


class TrainConfig(StrictModel):
    """The settings of a training run, saved in its folder."""

    network: NetworkConfig = Field(default_factory=lambda: NetworkConfig.model_validate({}))
    steps: int = Field(default=6000, gt=0)
    batch: int = Field(default=4, gt=0, description="Windows in a step.")
    learning_rate: float = Field(default=1e-3, gt=0)
    weight_decay: float = Field(default=1e-2, ge=0)
    spot: float = Field(
        default=1.5, gt=0, description="A target spot's standard deviation, crop pixels."
    )
    seed: int = Field(default=0, ge=0)
    holdout: int = Field(
        default=0,
        ge=0,
        description="Train videos kept out of training and scored at every save. The "
        "same court can be on both sides, so the scores read a little high.",
    )
    half: bool = Field(
        default=False,
        description="Train on half of the clips, with the same mix of camera setups. The seed "
        "picks them.",
    )
    sure_run: str | None = Field(
        default=None,
        description="Train on the rules tracker's sure rows of this run instead of clicked clips.",
    )
    sure_per_video: int = Field(default=10, gt=0, description="Clips a video gives `sure_run`.")
    sure_check: str | None = Field(
        default=None,
        description="Keep only the sure rows where this trained version has its best peak.",
    )
    start: str | None = Field(
        default=None, description="The version whose weights training starts from."
    )


class TrainError(ValueError):
    """Training can't start or go on."""


@dataclass(frozen=True)
class Score:
    """The ball gate's numbers on clips, by the rule of docs/EVAL.md, "Ball rows"."""

    step: int
    precision: float
    recall: float
    f1: float


def train(
    folder: Path,
    videos: Path,
    version: str,
    config: TrainConfig,
    *,
    device: str,
    only: Sequence[str] = (),
    save_every_s: float = SAVE_EVERY_S,
    log: Callable[[str], None] = print,
) -> Path:
    """Train version `version` on the train clips in `folder`, or go on with it after a stop.
    Returns its `model.pt`."""
    out = folder / MODELS / version
    if (out / MODEL_FILE).exists():
        raise TrainError(f"{out / MODEL_FILE} exists, and a finished version is never replaced")
    if config.half and config.holdout:
        raise TrainError("--holdout takes videos out of the half, which leaves less than half")
    if config.start is not None and config.holdout:
        raise TrainError(
            "--start-from can't be combined with --holdout. The version it starts from may have "
            "trained on the videos held out"
        )
    if config.sure_run is not None and (config.half or config.holdout or only):
        raise TrainError("--sure-rows can't be combined with --half, --holdout or --only")
    if config.sure_check is not None and config.sure_run is None:
        raise TrainError("--sure-check needs --sure-rows")
    if config.sure_run is not None:
        labels = sure_files(folder, config.sure_run)
    else:
        labels = train_labels(folder, only)
    if config.half:
        labels = half_labels(folder, labels, config.seed)
    record: dict[str, Any] = {
        "config": config.model_dump(),
        "labels": [file.path for file in labels],
        "sessions": [{"commit": git_commit(), "device": device}],
    }
    state = _resume(out, record)
    shape = config.network
    torch.manual_seed(config.seed)
    network = _first_network(folder, config, device)
    if config.sure_run is not None:
        clips = sure_clips(
            folder,
            videos,
            labels,
            per_video=config.sure_per_video,
            seed=config.seed,
            height=shape.height,
            width=shape.width,
            log=log,
        )
        if config.sure_check is not None:
            checker = _trained(folder, config.sure_check, shape, device)
            clips = agreed(clips, checker, shape.frames, device=device, log=log)
            del checker
    else:
        clips = load_clips(
            folder,
            videos,
            labels,
            frames=shape.frames,
            height=shape.height,
            width=shape.width,
            log=log,
        )
    clips, held = _hold_out(clips, config)
    optimizer = torch.optim.AdamW(
        network.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    first, seconds, scores = 0, 0.0, []
    if state is not None:
        network.load_state_dict(state["network"])
        optimizer.load_state_dict(state["optimizer"])
        first, seconds, scores = state["step"], state["seconds"], state["scores"]
        record["sessions"] = state["record"]["sessions"] + record["sessions"]
        log(f"going on from step {first} of {config.steps}")
    out.mkdir(parents=True, exist_ok=True)

    began = saved = time.monotonic()
    losses: list[torch.Tensor] = []
    for step in range(first, config.steps):
        for group in optimizer.param_groups:
            group["lr"] = _learning_rate(step, config)
        losses.append(_step(network, optimizer, clips, step, config, device))
        done = step + 1
        if done % LOG_EVERY == 0 or done == config.steps:
            log(f"step {done}: loss {torch.stack(losses).mean().item():.3f}")
            losses = []
        now = time.monotonic()
        if done == config.steps or now - saved >= save_every_s:
            if held:
                score = _score(network, held, shape.frames, done, device)
                scores.append(asdict(score))
                log(
                    f"step {done}: held-out precision {score.precision:.3f}, "
                    f"recall {score.recall:.3f}, F1 {score.f1:.3f}"
                )
            saved = time.monotonic()
            save(
                {
                    "record": record,
                    "network": network.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": done,
                    "seconds": seconds + saved - began,
                    "scores": scores,
                },
                out / RESUME_FILE,
            )
            log(f"step {done}: saved")
    record |= {
        "seconds": round(seconds + time.monotonic() - began, 3),
        "held_out_videos": sorted({clip.video_id for clip in held}),
        "held_out_scores": scores,
    }
    (out / RECORD_FILE).write_text(json.dumps(record, indent=2) + "\n")
    save_network(out / MODEL_FILE, network, shape)
    log(f"wrote {out / MODEL_FILE}")
    return out / MODEL_FILE


def _first_network(folder: Path, config: TrainConfig, device: str) -> HeatMapNet:
    """A network with random weights, or with those of the version `config.start`."""
    if config.start is None:
        return HeatMapNet(config.network).to(device)
    return _trained(folder, config.start, config.network, device)


def _trained(folder: Path, version: str, shape: NetworkConfig, device: str) -> HeatMapNet:
    """The network of a finished version, which must have the shape of the one in training."""
    path = folder / MODELS / version / MODEL_FILE
    if not path.exists():
        raise TrainError(f"{path} is missing. Copy it from R2 as docs/OPERATIONS.md says")
    network, own = load_network(path, device)
    if own != shape:
        raise TrainError(f"{version} has another network than the one to train")
    return network


def _resume(out: Path, record: dict[str, Any]) -> dict[str, Any] | None:
    """What a stopped run saved, or None. It must have had the same settings and labels."""
    path = out / RESUME_FILE
    if not path.exists():
        return None
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("config", "labels"):
        if state["record"][key] != record[key]:
            raise TrainError(
                f"{path} was trained with other {'settings' if key == 'config' else key}. "
                "Use the same ones to go on, or another version"
            )
    return state


def _hold_out(clips: list[Clip], config: TrainConfig) -> tuple[list[Clip], list[Clip]]:
    names = sorted({clip.video_id for clip in clips})
    if config.holdout >= len(names):
        raise TrainError(f"can't hold out {config.holdout} of {len(names)} videos")
    held = set(np.random.default_rng(config.seed).permutation(names)[: config.holdout])
    return (
        [c for c in clips if c.video_id not in held],
        [c for c in clips if c.video_id in held],
    )


def _learning_rate(step: int, config: TrainConfig) -> float:
    warm = max(1, round(WARMUP * config.steps))
    if step < warm:
        return config.learning_rate * (step + 1) / warm
    return (
        config.learning_rate * (1 + math.cos(math.pi * (step - warm) / (config.steps - warm))) / 2
    )


def _step(
    network: HeatMapNet,
    optimizer: torch.optim.Optimizer,
    clips: Sequence[Clip],
    step: int,
    config: TrainConfig,
    device: str,
) -> torch.Tensor:
    rng = np.random.default_rng((config.seed, step))
    pictures, xy, judged = _batch(clips, config, rng, device)
    network.train()
    with autocast(device):
        logits = network(pictures)
    loss = _loss(logits.float(), xy, judged, config.spot)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(network.parameters(), MAX_GRADIENT)
    optimizer.step()
    return loss.detach()


def _batch(
    clips: Sequence[Clip], config: TrainConfig, rng: np.random.Generator, device: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random windows as the network's input, their balls' places and which frames count."""
    size = config.network.frames
    starts = np.array([len(clip) - size + 1 for clip in clips])
    windows = []
    for pick in rng.choice(len(clips), config.batch, p=starts / starts.sum()):
        clip, start = clips[pick], int(rng.integers(starts[pick]))
        window = slice(start, start + size)
        windows.append(
            _move(clip.pictures[window], clip.background, clip.xy[window], rng)
            + (clip.judged[window],)
        )
    pictures, empties, xy, judged = (
        torch.from_numpy(np.stack(part)).to(
            device, torch.float32 if part[0].dtype.kind == "f" else None
        )
        for part in zip(*windows, strict=True)
    )
    return _light(stack(pictures, empties), rng), xy, judged


def _move(
    pictures: np.ndarray, background: np.ndarray, xy: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The window shifted by whole pixels, with black where the shift leaves nothing, and
    flipped left to right half of the time."""
    height, width = background.shape[:2]
    right, down = (round(rng.uniform(-SHIFT, SHIFT) * side) for side in (width, height))
    flip = rng.random() < 0.5

    def moved(image: np.ndarray) -> np.ndarray:
        out = np.zeros_like(image)
        out[..., max(0, down) : height + min(0, down), max(0, right) : width + min(0, right), :] = (
            image[
                ...,
                max(0, -down) : height - max(0, down),
                max(0, -right) : width - max(0, right),
                :,
            ]
        )
        return out[..., ::-1, :].copy() if flip else out

    places = xy + np.array([right, down])
    outside = ((places < 0) | (places >= [width, height])).any(axis=1)
    places[outside] = np.nan
    if flip:
        places[:, 0] = width - places[:, 0]
    return moved(pictures), moved(background), places


def _light(pictures: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Each window with its own brightness, and some of them blurred."""
    out = []
    for window in pictures:
        bright = window * rng.uniform(*GAIN) + rng.uniform(-OFFSET, OFFSET)
        bright = torch.where(window > 0, bright, 0).clamp(0, 1)  # what is blacked out stays black
        if rng.random() < BLUR_SHARE:
            near = torch.arange(-3, 4, device=window.device, dtype=torch.float32)
            line = torch.exp(-((near / rng.uniform(*BLUR)) ** 2) / 2)
            line = line / line.sum()
            planes = bright[:, None]
            planes = F.conv2d(planes, line.view(1, 1, 1, -1), padding=(0, 3))
            bright = F.conv2d(planes, line.view(1, 1, -1, 1), padding=(3, 0))[:, 0]
        out.append(bright)
    return torch.stack(out)


def _loss(
    logits: torch.Tensor, xy: torch.Tensor, judged: torch.Tensor, spot: float
) -> torch.Tensor:
    """Cross-entropy against a spot on each ball, weighted by each pixel's squared error, as a
    sum over the pixels and a mean over the judged frames."""
    height, width = logits.shape[-2:]
    across, down = (
        torch.exp(
            -((torch.arange(side, device=xy.device) + 0.5 - xy[..., axis, None]) ** 2)
            / (2 * spot**2)
        )
        for axis, side in ((0, width), (1, height))
    )
    target = torch.nan_to_num(down[..., :, None] * across[..., None, :])  # NaN is no ball
    weight = (logits.detach().sigmoid() - target) ** 2
    pixels = F.binary_cross_entropy_with_logits(logits, target, reduction="none") * weight
    return (pixels.sum((-1, -2)) * judged).sum() / judged.sum().clamp_min(1)


@torch.inference_mode()
def _score(network: HeatMapNet, clips: Sequence[Clip], size: int, step: int, device: str) -> Score:
    network.eval()
    hits = found = balls = 0
    for clip in clips:
        background = torch.from_numpy(clip.background)[None].to(device)
        mask = torch.from_numpy(clip.mask).to(device)
        for end in range(size, len(clip) + size, size):
            window = slice(min(end, len(clip)) - size, min(end, len(clip)))
            new = np.arange(window.start, window.stop) >= end - size
            pictures = torch.from_numpy(clip.pictures[window])[None].to(device)
            with autocast(device):
                logits = network(stack(pictures, background))[0]
            places, scores = find_peaks(logits.float().sigmoid() * mask)
            counts = new & clip.judged[window]
            seen = scores[:, 0] >= VISIBLE
            ball = ~np.isnan(clip.xy[window, 0])
            off = np.linalg.norm((places[:, 0] - clip.xy[window]) / clip.radius, axis=1)
            hits += int((counts & seen & ball & (np.nan_to_num(off, nan=np.inf) <= 1)).sum())
            found += int((counts & seen).sum())
            balls += int((counts & (ball | clip.masked[window])).sum())
    precision, recall = hits / max(found, 1), hits / max(balls, 1)
    f1 = 2 * hits / max(found + balls, 1)
    return Score(step, precision, recall, f1)
