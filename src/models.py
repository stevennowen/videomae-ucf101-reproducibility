import json
import re
import time
import zlib
from collections.abc import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn
from transformers import CLIPModel, PreTrainedTokenizerBase, VideoMAEModel
from transformers.utils import cached_file

from .config import Config
from .data import Video, apply_variant, clip_loader

Encoder = Callable[[torch.Tensor], torch.Tensor]
Features = dict[tuple[str, str], np.ndarray]

IMAGENET_STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CLIP_STATS = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))

# Attention bias names in the released checkpoints and in current transformers modules.
LEGACY_BIASES = {"q_bias": "query.bias", "v_bias": "value.bias"}
PRETRAINING_ONLY = ("decoder.", "encoder_to_decoder.", "mask_token")


def load_videomae(model_class: type, checkpoint: str) -> tuple[nn.Module, int]:
    """Load a checkpoint and fail if any encoder weight would stay uninitialised.

    Returns the model and the number of attention biases that had to be restored by hand.
    """
    model, info = model_class.from_pretrained(checkpoint, output_loading_info=True)
    missing = set(info["missing_keys"])
    unexpected = set(info["unexpected_keys"])

    legacy = {key for key in unexpected if key.rsplit(".", 1)[-1] in LEGACY_BIASES}
    restored = _restore_biases(model, _read_state_dict(checkpoint), missing) if legacy else 0
    unexpected = {key for key in unexpected - legacy if not key.startswith(PRETRAINING_ONLY)}

    if missing or unexpected or info["mismatched_keys"]:
        raise RuntimeError(
            f"{checkpoint} did not load cleanly. "
            f"Missing {sorted(missing)[:5]}, unexpected {sorted(unexpected)[:5]}"
        )
    return model.eval(), restored


def _read_state_dict(checkpoint: str) -> dict[str, torch.Tensor]:
    path = cached_file(checkpoint, "model.safetensors", _raise_exceptions_for_missing_entries=False)
    if path:
        return load_file(path)
    path = cached_file(checkpoint, "pytorch_model.bin")
    return torch.load(path, map_location="cpu", weights_only=True)


@torch.no_grad()
def _restore_biases(model: nn.Module, state: dict[str, torch.Tensor], missing: set[str]) -> int:
    parameters = {name.removeprefix("videomae."): (name, p) for name, p in model.named_parameters()}
    restored = 0
    for key, value in state.items():
        stem, _, leaf = key.removeprefix("videomae.").rpartition(".")
        if leaf in LEGACY_BIASES and not stem.startswith(PRETRAINING_ONLY):
            name, parameter = parameters[f"{stem}.{LEGACY_BIASES[leaf]}"]
            parameter.copy_(value)
            missing.discard(name)
            restored += 1

    # VideoMAE has no key bias, so a missing one must be exactly zero.
    for name, parameter in parameters.values():
        if name in missing and name.endswith("key.bias"):
            parameter.zero_()
            missing.discard(name)
    return restored


def to_pixels(clips: torch.Tensor, stats: tuple) -> torch.Tensor:
    """(batch, frames, H, W, 3) uint8 to normalised (batch, frames, 3, H, W)."""
    mean, std = (torch.tensor(s, device=clips.device).view(3, 1, 1) for s in stats)
    return (clips.permute(0, 1, 4, 2, 3).float() / 255 - mean) / std


def videomae_encoder(backbone: VideoMAEModel, norm: nn.Module | None = None) -> Encoder:
    def encode(clips: torch.Tensor) -> torch.Tensor:
        tokens = backbone(pixel_values=to_pixels(clips, IMAGENET_STATS)).last_hidden_state
        pooled = tokens.mean(dim=1)
        return pooled if norm is None else norm(pooled)

    return encode


def clip_encoder(model: CLIPModel) -> Encoder:
    """CLIP with temporal mean pooling over per-frame embeddings."""

    def encode(clips: torch.Tensor) -> torch.Tensor:
        pixels = to_pixels(clips, CLIP_STATS)
        pooled = model.vision_model(pixel_values=pixels.flatten(0, 1)).pooler_output
        frames = F.normalize(model.visual_projection(pooled).float(), dim=-1)
        return F.normalize(frames.unflatten(0, pixels.shape[:2]).mean(dim=1), dim=-1)

    return encode


@torch.inference_mode()
def clip_text_features(
    model: CLIPModel, tokenizer: PreTrainedTokenizerBase, classes: Sequence[str]
) -> np.ndarray:
    prompts = [f"a video of {re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', c).lower()}." for c in classes]
    tokens = tokenizer(prompts, padding=True, return_tensors="pt").to(model.device)
    embeddings = model.text_projection(model.text_model(**tokens).pooler_output)
    return F.normalize(embeddings.float(), dim=-1).cpu().numpy()


@torch.inference_mode()
def extract_features(
    videos: Sequence[Video],
    encoders: dict[str, Encoder],
    variants: Sequence[str],
    config: Config,
    device: torch.device,
    cache_name: str | None = None,
) -> tuple[Features, dict[str, float]]:
    """Run every encoder on the same decoded frames.

    Returns features keyed by (encoder, variant) and the mean latency in ms per clip.
    """
    cache = None
    if cache_name:
        signature = json.dumps(
            [[v.path.name for v in videos], list(encoders), list(variants), repr(config)]
        )
        cache = config.cache_dir / f"{cache_name}_{zlib.crc32(signature.encode()):08x}.npz"
        if cache.exists():
            return _load_cache(cache)

    generator = torch.Generator().manual_seed(config.seed)
    batches: dict[tuple[str, str], list] = {(e, v): [] for e in encoders for v in variants}
    seconds = dict.fromkeys(["data_wait", *encoders], 0.0)
    clock = time.perf_counter()
    for clips in clip_loader(videos, config):
        seconds["data_wait"] += time.perf_counter() - clock
        for variant in variants:
            inputs = apply_variant(clips, variant, generator).to(device)
            for name, encode in encoders.items():
                start = time.perf_counter()
                with torch.autocast(device.type, enabled=device.type == "cuda"):
                    output = encode(inputs).float().cpu()  # .cpu() waits for the GPU
                seconds[name] += time.perf_counter() - start
                batches[name, variant].append(output.numpy())
        clock = time.perf_counter()

    features = {key: np.concatenate(value) for key, value in batches.items()}
    latency = {
        name: 1000 * total / (len(videos) * (1 if name == "data_wait" else len(variants)))
        for name, total in seconds.items()
    }
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        arrays = {f"{e}/{v}": value for (e, v), value in features.items()}
        np.savez(cache, latency=json.dumps(latency), **arrays)
    return features, latency


def _load_cache(path) -> tuple[Features, dict[str, float]]:
    with np.load(path) as data:
        features = {tuple(key.split("/")): data[key] for key in data.files if key != "latency"}
        return features, json.loads(str(data["latency"]))
