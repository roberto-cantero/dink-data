"""The trained ball tracker's network (DESIGN 6.5 steps 2 and 3).

An encoder-decoder with skip connections, after TrackNetV2 (Sun et al., 2020): 10 convolutions
down to an eighth of the size, 8 back up, and one heat map for each input frame. It sees all of
a window's frames and the empty court at once, so it can use motion both ways in time. Written
from the paper, with no code from another project.

Importing this module imports PyTorch, so the stage and the trainer import it when they run.
"""

from pathlib import Path
from typing import Any

import torch
from pydantic import Field, model_validator
from torch import nn

from dinkdata.contracts.common import StrictModel

FIRST_SCORE = 0.01
"""The score every pixel starts training with. Almost no pixel holds a ball, and starting at 0.5
would spend the first steps unlearning that."""
SHRINKS = 8
"""The input's height and width are multiples of this, because it is halved 3 times."""


class NetworkConfig(StrictModel):
    """The network's shape. Saved with its weights."""

    frames: int = Field(default=8, ge=3, le=8, description="Consecutive frames in a window.")
    height: int = Field(default=576, gt=0, multiple_of=SHRINKS)
    width: int = Field(default=1024, gt=0, multiple_of=SHRINKS)
    channels: int = Field(default=64, gt=0, description="Channels of the first convolutions.")

    @model_validator(mode="after")
    def _shape(self) -> "NetworkConfig":
        if self.width < self.height:
            raise ValueError("the input must be at least as wide as it is high, like the video")
        return self


def _convolutions(inputs: int, outputs: int, count: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(count):
        layers += [
            nn.Conv2d(inputs if i == 0 else outputs, outputs, 3, padding=1, bias=False),
            nn.BatchNorm2d(outputs),
            nn.ReLU(inplace=True),
        ]
    return nn.Sequential(*layers)


class HeatMapNet(nn.Module):
    """Pictures in, one heat map of logits for each frame out."""

    def __init__(self, config: NetworkConfig) -> None:
        super().__init__()
        c = config.channels
        self.down1 = _convolutions(3 * (config.frames + 1), c, 2)
        self.down2 = _convolutions(c, 2 * c, 2)
        self.down3 = _convolutions(2 * c, 4 * c, 3)
        self.middle = _convolutions(4 * c, 8 * c, 3)
        self.up3 = _convolutions(12 * c, 4 * c, 3)
        self.up2 = _convolutions(6 * c, 2 * c, 2)
        self.up1 = _convolutions(3 * c, c, 2)
        self.head = nn.Conv2d(c, config.frames, 1)
        self.shrink = nn.MaxPool2d(2)
        self.grow = nn.Upsample(scale_factor=2, mode="nearest")
        nn.init.constant_(self.head.bias, float(torch.logit(torch.tensor(FIRST_SCORE))))  # type: ignore[arg-type]

    def forward(self, pictures: torch.Tensor) -> torch.Tensor:
        """`pictures` is batch x 3 (frames + 1) x height x width, from `stack`."""
        first = self.down1(pictures)
        second = self.down2(self.shrink(first))
        third = self.down3(self.shrink(second))
        x = self.middle(self.shrink(third))
        x = self.up3(torch.cat([self.grow(x), third], dim=1))
        x = self.up2(torch.cat([self.grow(x), second], dim=1))
        x = self.up1(torch.cat([self.grow(x), first], dim=1))
        return self.head(x)


def stack(frames: torch.Tensor, background: torch.Tensor) -> torch.Tensor:
    """The network's input, from uint8 or float pictures of 0 to 255.

    `frames` is batch x frames x height x width x 3 and `background` batch x height x width x 3.
    """
    pictures = torch.cat([frames, background[:, None]], dim=1).permute(0, 1, 4, 2, 3)
    return pictures.flatten(1, 2).float() / 255


def save_network(path: Path, network: HeatMapNet, config: NetworkConfig) -> None:
    """Write the weights and the network's shape, whole or not at all."""
    save({"network": config.model_dump(), "weights": network.state_dict()}, path)


def load_network(path: Path, device: str) -> tuple[HeatMapNet, NetworkConfig]:
    """The network in the file `save_network` wrote, ready to find balls."""
    data = torch.load(path, map_location=device, weights_only=True)
    config = NetworkConfig.model_validate(data["network"])
    network = HeatMapNet(config)
    network.load_state_dict(data["weights"])
    return network.to(device).eval(), config


def save(data: dict[str, Any], path: Path) -> None:
    """`torch.save` through a temporary file, so a stop halfway never leaves half a file."""
    part = path.with_name(path.name + ".part")
    torch.save(data, part)
    part.replace(path)
