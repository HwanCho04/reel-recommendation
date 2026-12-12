"""Figures sized for an IEEE two-column paper (single column = 3.5 in)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BLUE = "#257de0"        # personalized models
GRAY = "#9c9c9c"        # non-personalized baselines / reference
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": TEXT_2,
    "axes.labelcolor": TEXT, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def model_bars(table: pd.DataFrame, path: Path, metric: str = "ndcg@10",
               baselines: tuple[str, ...] = (), labels: dict | None = None,
               title: str | None = None, width: float = 3.5):
    """Horizontal bars of a metric with 95% bootstrap CI whiskers."""
    t = table.iloc[::-1]
    names = [labels.get(m, m) if labels else m for m in t["model"]]
    colors = [GRAY if m in baselines else BLUE for m in t["model"]]
    err = [t[metric] - t["ndcg_ci_low"], t["ndcg_ci_high"] - t[metric]]
    fig, ax = plt.subplots(figsize=(width, 0.32 * len(t) + 0.6))
    ax.barh(names, t[metric], color=colors, height=0.6, xerr=err,
            error_kw={"ecolor": TEXT_2, "elinewidth": 0.8, "capsize": 2})
    for y, (v, hi) in enumerate(zip(t[metric], t["ndcg_ci_high"])):
        ax.text(hi, y, f" {v:.4f}", va="center", fontsize=6.5, color=TEXT)
    ax.set_xlabel(metric.upper().replace("@", "@"))
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlim(0, t["ndcg_ci_high"].max() * 1.25)
    if title:
        ax.set_title(title, loc="left", color=TEXT)
    _save(fig, path)


def alpha_sweep(sweep: pd.DataFrame, path: Path, best_alpha: float, metric: str = "ndcg@10"):
    """Validation NDCG@10 as the hybrid weight moves from content (0) to CF (1)."""
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    ax.fill_between(sweep["alpha"], sweep["ndcg_ci_low"], sweep["ndcg_ci_high"],
                    color=BLUE, alpha=0.15, linewidth=0)
    ax.plot(sweep["alpha"], sweep[metric], color=BLUE, linewidth=2, marker="o", markersize=4)
    best = sweep.loc[sweep["alpha"] == best_alpha, metric].iloc[0]
    ax.annotate(f"best alpha = {best_alpha:.1f}", (best_alpha, best), xytext=(0, 8),
                textcoords="offset points", ha="center", fontsize=6.5, color=TEXT)
    ax.set_xlabel("alpha (0 = content only, 1 = collaborative only)")
    ax.set_ylabel(f"Validation {metric.upper()}")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    _save(fig, path)


SERIES = ["#9c9c9c", "#257de0", "#f47230", "#00b894"]   # baseline gray, then fixed hue order


def group_bars(table: pd.DataFrame, path: Path, labels: dict | None = None,
               title: str | None = None, metric: str = "ndcg@10",
               order: list[str] | None = None):
    """NDCG@10 per user group (rows) for a few models (bars), with 95% CI whiskers.

    `order` fixes which model gets which color (first = gray baseline)."""
    import numpy as np

    groups = list(dict.fromkeys(table["group"]))
    models = order or list(dict.fromkeys(table["model"]))
    n = len(models)
    h = 0.8 / n
    fig, ax = plt.subplots(figsize=(3.5, 0.55 * len(groups) * n / 2 + 0.9))
    for j, m in enumerate(models):
        sub = table[table["model"] == m].set_index("group").reindex(groups)
        y = np.arange(len(groups)) + (j - (n - 1) / 2) * h
        err = [sub[metric] - sub["ndcg_ci_low"], sub["ndcg_ci_high"] - sub[metric]]
        ax.barh(y, sub[metric], height=h * 0.9, color=SERIES[j % len(SERIES)],
                label=labels.get(m, m) if labels else m, xerr=err,
                error_kw={"ecolor": TEXT_2, "elinewidth": 0.8, "capsize": 2})
    users = table.groupby("group")["users"].max().reindex(groups)
    ax.set_yticks(np.arange(len(groups)),
                  [f"{g.replace('_', ' ')}\n(n = {u:,})" for g, u in zip(groups, users)])
    ax.invert_yaxis()
    ax.set_xlabel(metric.upper())
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.45, 1.0),
              ncol=n, handlelength=1.2, columnspacing=1.0)
    if title:
        ax.set_title(title, loc="left", color=TEXT, pad=16)
    _save(fig, path)
