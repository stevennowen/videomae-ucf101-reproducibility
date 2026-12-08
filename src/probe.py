from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .config import Config
from .data import Video
from .models import Encoder, extract_features


@dataclass
class Result:
    outcomes: pd.DataFrame  # one row per test video, model, variant and seed
    predictions: dict[tuple[str, str], np.ndarray]  # (seeds, videos)
    labels: np.ndarray
    losses: dict[str, np.ndarray]  # (seeds, epochs)
    latency_ms: dict[str, float]


def train_head(
    features: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    config: Config,
    seed: int,
    device: torch.device,
):
    """Train a linear head on standardised frozen features."""
    torch.manual_seed(seed)
    x = torch.from_numpy(features).to(device)
    y = torch.from_numpy(labels).to(device)
    mean, std = x.mean(0), x.std(0) + 1e-6
    x = (x - mean) / std

    head = torch.nn.Linear(x.shape[1], num_classes).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=config.head_lr, weight_decay=config.head_weight_decay
    )
    losses = []
    for _ in range(config.head_epochs):
        total = 0.0
        for batch in torch.randperm(len(x)).split(config.head_batch_size):
            loss = F.cross_entropy(head(x[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        losses.append(total / len(x))

    @torch.inference_mode()
    def predict(test_features: np.ndarray) -> np.ndarray:
        inputs = (torch.from_numpy(test_features).to(device) - mean) / std
        return head(inputs).argmax(1).cpu().numpy()

    return predict, losses


def run_experiment(
    train: Sequence[Video],
    test: Sequence[Video],
    classes: Sequence[str],
    encoders: dict[str, Encoder],
    config: Config,
    device: torch.device,
    zero_shot: dict[str, np.ndarray] | None = None,
    variants: Sequence[str] = ("ordered",),
    cache_name: str | None = None,
) -> Result:
    """Evaluate every encoder on the test videos.

    Encoders listed in `zero_shot` are matched against their text features. All others
    get a linear head trained on ordered training clips.
    """
    zero_shot = zero_shot or {}
    index = {name: i for i, name in enumerate(classes)}
    train_labels = np.array([index[v.label] for v in train])
    test_labels = np.array([index[v.label] for v in test])

    probed = {name: e for name, e in encoders.items() if name not in zero_shot}
    train_features, _ = extract_features(
        train, probed, ["ordered"], config, device, cache_name and f"{cache_name}_train"
    )
    test_features, latency = extract_features(
        test, encoders, variants, config, device, cache_name and f"{cache_name}_test"
    )

    predictions, losses = {}, {}
    for name in probed:
        heads = [
            train_head(
                train_features[name, "ordered"], train_labels, len(classes), config, seed, device
            )
            for seed in config.head_seeds
        ]
        losses[name] = np.array([history for _, history in heads])
        for variant in variants:
            predictions[name, variant] = np.stack(
                [predict(test_features[name, variant]) for predict, _ in heads]
            )
    for name, text in zero_shot.items():
        for variant in variants:
            predictions[name, variant] = (test_features[name, variant] @ text.T).argmax(1)[None]

    outcomes = pd.concat(
        [
            pd.DataFrame(
                {
                    "model": name,
                    "variant": variant,
                    "seed": seed,
                    "class": np.array(classes)[test_labels],
                    "correct": predicted == test_labels,
                }
            )
            for (name, variant), runs in predictions.items()
            for seed, predicted in enumerate(runs)
        ],
        ignore_index=True,
    )
    return Result(outcomes, predictions, test_labels, losses, latency)


def summarize(
    outcomes: pd.DataFrame, groups: dict[str, Sequence[str]] | None = None
) -> pd.DataFrame:
    """Top-1 and mean class accuracy per group, as mean and std (%) over seeds."""
    keys = ["model", "variant", "seed"]
    per_class = outcomes.groupby([*keys, "class"])["correct"].mean().reset_index()
    columns = {"top1": outcomes.groupby(keys)["correct"].mean()}
    for group, members in (groups or {}).items():
        columns[group] = per_class[per_class["class"].isin(members)].groupby(keys)["correct"].mean()

    per_seed = (100 * pd.DataFrame(columns)).groupby(["model", "variant"])
    return per_seed.mean().join(per_seed.std(ddof=0), rsuffix="_std").round(2)


def per_class_accuracy(outcomes: pd.DataFrame) -> pd.DataFrame:
    ordered = outcomes[outcomes["variant"] == "ordered"]
    return (100 * ordered.groupby(["class", "model"])["correct"].mean()).unstack().round(2)
