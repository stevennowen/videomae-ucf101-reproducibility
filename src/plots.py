from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import Config
from .data import VARIANTS, Video, read_clip

MODEL_NAMES = {
    "clip_zeroshot": "CLIP zero-shot",
    "videomae_k400": "VideoMAE K400",
    "videomae_ssl": "VideoMAE SSL",
}
MODEL_COLORS = {
    "clip_zeroshot": "#1fab7a",
    "videomae_k400": "#2b78d4",
    "videomae_ssl": "#ec6a34",
}

# Figures are drawn at their printed size, in the same serif face as the report.
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "savefig.dpi": 220,
    }
)


def group_accuracy(summary: pd.DataFrame, groups: Sequence[str], path: Path) -> None:
    figure, axes = plt.subplots(
        1, len(groups), figsize=(6.4, 2.5), sharey=True, layout="constrained"
    )
    width = 0.27
    for axis, group, letter in zip(axes, groups, "ab"):
        for offset, (name, label) in enumerate(MODEL_NAMES.items()):
            rows = summary.loc[name].reindex(VARIANTS)
            bars = axis.bar(
                np.arange(len(VARIANTS)) + (offset - 1) * width,
                rows[group],
                width,
                yerr=rows[f"{group}_std"],
                color=MODEL_COLORS[name],
                label=label,
            )
            axis.bar_label(bars, fmt="%.0f", fontsize=7, padding=1)
        axis.set_xticks(range(len(VARIANTS)), [v.replace("_", " ") for v in VARIANTS])
        axis.set(title=f"({letter}) {group.capitalize()} classes", ylim=(0, 112))
    axes[0].set_ylabel("Mean class accuracy (%)")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    figure.savefig(path)


def confusion_matrices(
    predictions: dict[str, np.ndarray], labels: np.ndarray, classes: Sequence[str], path: Path
) -> None:
    figure, axes = plt.subplots(
        1, len(predictions), figsize=(6.4, 2.7), sharey=True, layout="constrained"
    )
    ticks = range(len(classes))
    for axis, (name, predicted) in zip(axes, predictions.items()):
        counts = np.zeros((len(classes), len(classes)))
        np.add.at(counts, (labels, predicted), 1)
        shares = counts / counts.sum(1, keepdims=True).clip(1)
        image = axis.imshow(shares, vmin=0, vmax=1, cmap="Blues")
        axis.set_xticks(ticks, classes, rotation=90, fontsize=6.5)
        axis.set_title(MODEL_NAMES[name])
    axes[0].set_yticks(ticks, classes, fontsize=6.5)
    figure.colorbar(image, ax=axes, shrink=0.6)
    figure.savefig(path)


def failure_cases(
    predictions: dict[str, np.ndarray],
    labels: np.ndarray,
    videos: Sequence[Video],
    classes: Sequence[str],
    config: Config,
    path: Path,
) -> None:
    """Four frames from up to two mistakes per model, taken from different classes."""
    mistakes = []
    for name, predicted in predictions.items():
        wrong = np.flatnonzero(predicted != labels)
        _, first_per_class = np.unique(labels[wrong], return_index=True)
        picks = wrong[first_per_class]
        # Motion classes come first, so the two ends cover both groups when both have mistakes.
        picks = picks[[0, -1]] if len(picks) > 2 else picks
        mistakes += [(name, i, predicted[i]) for i in picks]
    if not mistakes:
        return

    rows = (len(mistakes) + 1) // 2
    figure = plt.figure(figsize=(6.4, 1.12 * rows), layout="constrained")
    panels = figure.subfigures(rows, 2, squeeze=False, wspace=0.04).flat
    for panel, (name, i, guess) in zip(panels, mistakes):
        clip = read_clip(videos[i].path, config)
        frames = np.linspace(0, len(clip) - 1, 4).astype(int)
        for axis, frame in zip(panel.subplots(1, 4), frames):
            axis.imshow(clip[frame])
            axis.axis("off")
        panel.suptitle(
            f"{MODEL_NAMES[name]}\n{videos[i].label} predicted as {classes[guess]}", fontsize=8
        )
    figure.savefig(path)


def loss_curves(curves: dict[str, Sequence[float]], title: str, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(3.15, 2.1), layout="constrained")
    for name, values in curves.items():
        axis.plot(
            range(1, len(values) + 1),
            values,
            label=MODEL_NAMES.get(name),
            color=MODEL_COLORS.get(name),
        )
    axis.set(title=title, xlabel="Epoch", ylabel="Loss")
    if len(curves) > 1:
        axis.legend()
    figure.savefig(path)


def pretraining_benchmark(results: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(6.4, 2.2), layout="constrained")
    batch_sizes = sorted(results["batch_size"].unique())
    panels = [
        ("videos_per_second", "(a) Throughput", "Videos per second"),
        ("peak_vram_gb", "(b) Peak memory", "Peak VRAM (GB)"),
    ]
    for axis, (column, title, label) in zip(axes, panels):
        for frames, group in results.dropna(subset=[column]).groupby("frames"):
            axis.plot(group["batch_size"], group[column], marker="o", label=f"{frames} frames")
        axis.set_xscale("log", base=2)
        axis.set_xticks(batch_sizes, [str(size) for size in batch_sizes])
        axis.set(title=title, xlabel="Batch size", ylabel=label)
        axis.legend()
    figure.savefig(path)
