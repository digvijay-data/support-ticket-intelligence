"""Static report figures (PNG) used in the README."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE = "#257de0"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0f4a96"])

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110, "savefig.bbox": "tight",
})


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def _hbar(ax, labels, values, fmt="{:.0f}"):
    y = np.arange(len(labels))
    ax.barh(y, values, color=BLUE, height=0.6)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for yi, v in zip(y, values):
        ax.text(v, yi, " " + fmt.format(v), va="center", color=INK, fontsize=9)


def category_distribution(df: pd.DataFrame, path: Path):
    counts = df["category"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    _hbar(ax, counts.index, counts.values, "{:,}")
    ax.set_title("Tickets per category")
    ax.set_xlabel("Tickets")
    _save(fig, path)


def model_comparison(results: dict, path: Path):
    names = list(results)
    vals = [results[n]["macro_f1"] for n in names]
    fig, ax = plt.subplots(figsize=(7, 2.6))
    _hbar(ax, names, vals, "{:.3f}")
    ax.set_xlim(min(vals) - 0.05, 1.0)
    ax.set_title("Category model comparison (macro-F1, test set)")
    _save(fig, path)


def per_class_f1(res: dict, path: Path):
    rep = res["report"]
    labels = sorted(res["labels"], key=lambda c: rep[c]["f1-score"], reverse=True)
    vals = [rep[c]["f1-score"] for c in labels]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    _hbar(ax, labels, vals, "{:.3f}")
    ax.set_xlim(0.5, 1.0)
    ax.set_title("F1-score per category (best model)")
    _save(fig, path)


def confusion(res: dict, path: Path, title: str):
    cm = np.array(res["confusion_matrix"], dtype=float)
    norm = cm / cm.sum(1, keepdims=True).clip(min=1)
    labels = res["labels"]
    size = 6.5 if len(labels) > 4 else 4.6
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    ax.imshow(norm, cmap=BLUES, vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(len(labels)):
        for j in range(len(labels)):
            if norm[i, j] >= 0.01:
                ax.text(j, i, f"{norm[i, j]:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.55 else INK)
    ax.spines[:].set_visible(False)
    ax.set_title(title)
    _save(fig, path)


def sla_by_priority_channel(df: pd.DataFrame, path: Path):
    order = ["Urgent", "High", "Medium", "Low"]
    pv = df.pivot_table(index="priority", columns="channel", values="sla_breached", aggfunc="mean").loc[order]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.imshow(pv.values, cmap=BLUES, vmin=0, vmax=max(0.6, pv.values.max()), aspect="auto")
    ax.set_xticks(range(pv.shape[1]), pv.columns)
    ax.set_yticks(range(pv.shape[0]), pv.index)
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.values[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=9, color="white" if v > 0.4 else INK)
    ax.spines[:].set_visible(False)
    ax.set_title("SLA breach rate by priority and channel")
    _save(fig, path)


def monthly_volume(df: pd.DataFrame, path: Path):
    m = df.assign(month=pd.to_datetime(df["created_at"]).dt.to_period("M").dt.to_timestamp())
    pv = m.pivot_table(index="month", columns="priority", values="ticket_id", aggfunc="count").fillna(0)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for color, p in zip(SERIES, ["Urgent", "High", "Medium", "Low"]):
        if p in pv:
            ax.plot(pv.index, pv[p], color=color, linewidth=2, label=p)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_ylabel("Tickets")
    ax.set_title("Monthly ticket volume by priority")
    _save(fig, path)
