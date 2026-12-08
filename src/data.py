from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .config import Config

VARIANTS = ("ordered", "shuffled", "single_frame")

# OpenCV threads can deadlock inside forked DataLoader workers.
cv2.setNumThreads(0)


class Video(NamedTuple):
    path: Path
    label: str


def load_split(
    config: Config,
    subset: str,
    classes: Sequence[str] | None = None,
    limit_per_class: int | None = None,
) -> list[Video]:
    """Read the official split 1 list. `subset` is "train" or "test"."""
    # Matching by lower-cased file name tolerates any folder layout and the casing
    # differences between the archive and the list files.
    files = {path.name.lower(): path for path in config.ucf_root.rglob("*.avi")}
    videos, seen = [], Counter()
    for line in (config.split_dir / f"{subset}list01.txt").read_text().split("\n"):
        if not line.strip():
            continue
        label, name = line.split()[0].split("/")
        if classes is not None and label not in classes:
            continue
        seen[label] += 1
        if limit_per_class is None or seen[label] <= limit_per_class:
            videos.append(Video(files[name.lower()], label))
    return videos


def clip_indices(total: int, num_frames: int, stride: int) -> np.ndarray:
    """Centre clip of `num_frames` frames. Short videos repeat their last frame."""
    start = max(total - ((num_frames - 1) * stride + 1), 0) // 2
    return np.minimum(start + np.arange(num_frames) * stride, total - 1)


def center_square(frame: np.ndarray, size: int) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = size / min(height, width)
    frame = cv2.resize(frame, (max(size, round(width * scale)), max(size, round(height * scale))))
    top, left = (frame.shape[0] - size) // 2, (frame.shape[1] - size) // 2
    return frame[top : top + size, left : left + size]


def read_clip(path: Path, config: Config) -> np.ndarray:
    """Return a (frames, height, width, RGB) uint8 array."""
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if not frames:
        raise ValueError(f"No frames decoded from {path}")

    picked = (frames[i] for i in clip_indices(len(frames), config.num_frames, config.frame_stride))
    return np.stack(
        [cv2.cvtColor(center_square(f, config.image_size), cv2.COLOR_BGR2RGB) for f in picked]
    )


class ClipDataset(Dataset):
    def __init__(self, videos: Sequence[Video], config: Config):
        self.videos = videos
        self.config = config

    def __len__(self) -> int:
        return len(self.videos)

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.from_numpy(read_clip(self.videos[index].path, self.config))


def clip_loader(
    videos: Sequence[Video], config: Config, batch_size: int | None = None, shuffle: bool = False
) -> DataLoader:
    return DataLoader(
        ClipDataset(videos, config),
        batch_size=batch_size or config.batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        # Shuffled loaders are reused every epoch, and restarting workers is slow on Windows.
        persistent_workers=shuffle and config.num_workers > 0,
    )


def apply_variant(clips: torch.Tensor, variant: str, generator: torch.Generator) -> torch.Tensor:
    """Change the temporal content of a (batch, frames, ...) tensor."""
    batch, frames = clips.shape[:2]
    if variant == "ordered":
        return clips
    if variant == "shuffled":
        order = torch.stack([torch.randperm(frames, generator=generator) for _ in range(batch)])
        return clips[torch.arange(batch)[:, None], order]
    if variant == "single_frame":
        return clips[:, [frames // 2] * frames]
    raise ValueError(f"Unknown variant: {variant}")
