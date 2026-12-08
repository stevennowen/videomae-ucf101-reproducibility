from dataclasses import dataclass
from pathlib import Path

MOTION_CLASSES = ("BodyWeightSquats", "Lunges", "JumpingJack", "JumpRope", "TaiChi")
APPEARANCE_CLASSES = ("PlayingGuitar", "PlayingPiano", "Billiards", "Surfing", "Typing")
SUBSET_CLASSES = MOTION_CLASSES + APPEARANCE_CLASSES
CLASS_GROUPS = {"motion": MOTION_CLASSES, "appearance": APPEARANCE_CLASSES}


@dataclass(frozen=True)
class Config:
    ucf_root: Path
    split_dir: Path
    results_dir: Path
    cache_dir: Path

    ssl_checkpoint: str = "MCG-NJU/videomae-base"
    k400_checkpoint: str = "MCG-NJU/videomae-base-finetuned-kinetics"
    clip_checkpoint: str = "openai/clip-vit-base-patch16"

    num_frames: int = 16
    frame_stride: int = 4
    image_size: int = 224
    batch_size: int = 4
    num_workers: int = 2

    head_epochs: int = 50
    head_batch_size: int = 64
    head_lr: float = 1e-3
    head_weight_decay: float = 0.05
    head_seeds: tuple[int, ...] = (0, 1, 2)

    # Follows the paper's UCF101 pre-training recipe (appendix), with far fewer epochs.
    surrogate_epochs: int = 20
    surrogate_batch_size: int = 8
    surrogate_mask_ratio: float = 0.75
    surrogate_base_lr: float = 3e-4

    seed: int = 42
