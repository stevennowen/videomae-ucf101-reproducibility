import gc
import math
import time
from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import VideoMAEConfig, VideoMAEForPreTraining

from .config import Config
from .models import IMAGENET_STATS, to_pixels


def build_pretraining_model(num_frames: int = 16) -> VideoMAEForPreTraining:
    """Randomly initialised ViT-B encoder with the paper's lightweight decoder."""
    return VideoMAEForPreTraining(VideoMAEConfig(num_frames=num_frames, use_mean_pooling=False))


def tube_mask(batch_size: int, model_config: VideoMAEConfig, ratio: float) -> torch.Tensor:
    """Mask the same spatial positions in every temporal slot."""
    spatial = (model_config.image_size // model_config.patch_size) ** 2
    masked = int(ratio * spatial)
    mask = torch.rand(batch_size, spatial).argsort(1).argsort(1) < masked
    return mask.repeat(1, model_config.num_frames // model_config.tubelet_size)


def _training_step(model, pixels, mask, optimizer, scaler) -> float:
    with torch.autocast(pixels.device.type, enabled=pixels.device.type == "cuda"):
        loss = model(pixel_values=pixels, bool_masked_pos=mask).loss
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    return loss.item()


def benchmark_pretraining(
    shapes: Sequence[tuple[int, int]], device: torch.device, steps: int = 5
) -> pd.DataFrame:
    """Time real training steps for each (batch size, frames) pair and record peak VRAM."""
    # Without a cap, Windows spills into shared memory instead of running out of memory.
    torch.cuda.set_per_process_memory_fraction(0.95)
    rows = []
    for batch_size, num_frames in shapes:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        row = {"batch_size": batch_size, "frames": num_frames}
        try:
            model = build_pretraining_model(num_frames).to(device).train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-4)
            scaler = torch.amp.GradScaler(device.type)
            pixels = torch.randn(batch_size, num_frames, 3, 224, 224, device=device)
            mask = tube_mask(batch_size, model.config, 0.9).to(device)
            times = []
            for _ in range(steps + 1):
                torch.cuda.synchronize()
                start = time.perf_counter()
                _training_step(model, pixels, mask, optimizer, scaler)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - start)
            row["step_seconds"] = float(np.median(times[1:]))  # the first step is warm-up
            row["videos_per_second"] = batch_size / row["step_seconds"]
            row["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 2**30
        except torch.cuda.OutOfMemoryError:
            row["out_of_memory"] = True
        model = optimizer = scaler = pixels = mask = None
        rows.append(row)
    torch.cuda.set_per_process_memory_fraction(1.0)
    return pd.DataFrame(rows).round(3)


def training_days(videos: int, epochs: int, videos_per_second: float) -> float:
    return round(videos * epochs / videos_per_second / 86_400, 1)


def pretrain(
    model: VideoMAEForPreTraining, loader: DataLoader, config: Config, device: torch.device
) -> list[float]:
    """Masked autoencoding on a shuffled clip loader. Returns the mean loss per epoch."""
    model.to(device).train()
    lr = config.surrogate_base_lr * config.surrogate_batch_size / 256
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    total_steps = len(loader) * config.surrogate_epochs
    warmup_steps = max(1, total_steps // 10)

    def schedule(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    history = []
    for epoch in range(config.surrogate_epochs):
        total = 0.0
        for clips in loader:
            pixels = to_pixels(clips.to(device), IMAGENET_STATS)
            mask = tube_mask(len(clips), model.config, config.surrogate_mask_ratio).to(device)
            total += _training_step(model, pixels, mask, optimizer, scaler) * len(clips)
            scheduler.step()
        history.append(total / len(loader.dataset))
        print(f"epoch {epoch + 1}/{config.surrogate_epochs}  loss {history[-1]:.4f}")
    model.eval()
    return history
