"""Static charts of the monitoring report."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
COLORS = {"all": "#257de0", "TRANSFER": "#f47230", "CASH_OUT": "#00b894"}
NAMES = {"all": "Both types", "TRANSFER": "Transfer", "CASH_OUT": "Cash out"}
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])


def _style(ax, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK, pad=22)
    ax.text(0, 1.03, subtitle, transform=ax.transAxes, fontsize=8.5, color=MUTED)
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED, length=0, labelsize=8.5)


def performance(rolling: pd.DataFrame, baseline: float, rules, path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), layout="constrained")
    panels = [
        ("recall", "Recall", "Share of fraud cases flagged, 3-day window. The floor applies to both types together", rules.recall_floor * baseline, "Retrain floor"),
        ("precision", "Precision", "Share of alerts that were fraud. Rises when legitimate volume falls", None, ""),
        ("review_rate", "Review rate", "Share of payments sent to an analyst. The limit applies to both types together", rules.max_review_rate, "Limit"),
        ("block_fpr", "False-block rate", "Share of legitimate payments blocked. The limit applies to both types together", rules.max_block_fpr, "Limit"),
    ]
    for ax, (column, title, subtitle, limit, name) in zip(axes.ravel(), panels):
        for scope, rows in rolling.groupby("scope", sort=False):
            ax.plot(pd.to_datetime(rows.day), rows[column], color=COLORS[scope], lw=2,
                    solid_capstyle="round", label=NAMES[scope])
        _style(ax, title, subtitle)
        if limit is not None:
            ax.axhline(limit, color=MUTED, lw=1.5, ls=(0, (6, 4)))
            ax.annotate(f"{name} {limit:.1%}", (1, limit), xycoords=("axes fraction", "data"), ha="right",
                        xytext=(-2, 4), textcoords="offset points", fontsize=8.5, color=INK)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=1 if column == "block_fpr" else 0))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
        ax.xaxis.set_major_locator(matplotlib.dates.DayLocator(interval=3))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def drift(table: pd.DataFrame, rules, path) -> None:
    wide = table.pivot(index="signal", columns="day", values="psi")
    wide = wide.loc[wide.max(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
    top = 2 * rules.psi_limit
    ax.pcolormesh(np.arange(wide.shape[1] + 1), np.arange(wide.shape[0] + 1), wide.to_numpy(),
                  cmap=BLUES, vmin=0, vmax=top, edgecolors="white", linewidth=2)
    for i, j in zip(*np.where(wide.to_numpy() >= rules.psi_limit)):
        ax.text(j + .5, i + .5, f"{wide.iat[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if wide.iat[i, j] > .7 * top else INK)
    ax.invert_yaxis()
    ax.set_yticks(np.arange(len(wide)) + .5, wide.index)
    ax.set_xticks(np.arange(wide.shape[1]) + .5, [pd.Timestamp(d).strftime("%d %b") for d in wide.columns])
    _style(ax, "Daily drift from the training data",
           f"PSI per signal. Darker is further from training; numbers mark values at or above the {rules.psi_limit} limit")
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.savefig(path, dpi=150)
    plt.close(fig)
