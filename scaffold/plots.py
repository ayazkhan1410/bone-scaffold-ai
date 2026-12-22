"""Matplotlib charts, saved as PNG files."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from .dataset import TARGETS
from .design import MATERIALS, BoneTarget

plt.switch_backend("Agg")  # draw to files only, so no window is needed

INK, MUTED, GRID, BAR = "#191919", "#666666", "#e6e6e6", "#257de0"
# One fixed colour and marker per material, the same in every chart.
MATERIAL_STYLE = dict(
    zip(
        MATERIALS,
        [("#257de0", "o"), ("#f47230", "s"), ("#00b894", "^")],
        strict=True,  # fail loudly if a new material has no style
    )
)
TARGET_LABELS = {
    TARGETS[0]: "elastic modulus (GPa)",
    TARGETS[1]: "compressive strength (MPa)",
}
SHORT_LABELS = {
    TARGETS[0]: "Elastic modulus",
    TARGETS[1]: "Compressive strength",
}

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": MUTED,
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "figure.facecolor": "white",
    }
)


def _plain_log(axis):
    """Label a log axis with plain numbers instead of powers of ten."""
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


class ChartWriter:
    """Draws each chart and saves it in one folder."""

    def __init__(self, folder: Path):
        """Create the output folder if it does not exist."""
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def _save(self, figure, name: str, title: str, note: str = ""):
        """Add the title and note, save the figure and free its memory."""
        figure.suptitle(
            title, x=0.01, ha="left", fontsize=13, fontweight="bold"
        )
        if note:
            figure.text(0.01, 0.0, note, fontsize=8.5, color=MUTED, va="top")
        try:
            figure.savefig(
                self.folder / name,
                dpi=150,
                bbox_inches="tight",
                pad_inches=0.2,
            )
        finally:
            plt.close(figure)

    def parity(
        self, name, title, note, data: pd.DataFrame, predicted: pd.DataFrame
    ):
        """Plot predicted against actual values."""
        figure, axes = plt.subplots(
            1, 2, figsize=(10, 4.8), layout="constrained"
        )
        for ax, target in zip(axes, TARGETS):
            both = np.concatenate([data[target], predicted[target]])
            limits = [both.min() * 0.7, both.max() * 1.4]
            ax.plot(
                limits,
                limits,
                color=MUTED,
                lw=1,
                ls="--",
                label="Perfect prediction",
            )
            for material, (colour, marker) in MATERIAL_STYLE.items():
                rows = data.material == material
                ax.scatter(
                    data.loc[rows, target],
                    predicted.loc[rows, target],
                    s=42,
                    c=colour,
                    marker=marker,
                    edgecolors="white",
                    linewidths=0.8,
                    label=material,
                )
            ax.set(
                xscale="log",
                yscale="log",
                xlim=limits,
                ylim=limits,
                aspect="equal",
                title=SHORT_LABELS[target],
                xlabel=f"Actual {TARGET_LABELS[target]}",
                ylabel="Predicted",
            )
            _plain_log(ax.xaxis)
            _plain_log(ax.yaxis)
            ax.grid(True)
        axes[0].legend(loc="upper left", fontsize=9)
        self._save(figure, name, title, note)

    def _bars(self, ax, labels, values, unit="%"):
        """Draw horizontal bars with a value label at the end of each."""
        ax.barh(labels, values, color=BAR, height=0.55)
        ax.invert_yaxis()
        ax.set_xlim(0, max(values) * 1.18)
        ax.grid(True, axis="x")
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        for i, value in enumerate(values):
            ax.text(
                value + max(values) * 0.015,
                i,
                f"{value:.0f}{unit}",
                va="center",
                fontsize=9,
            )

    def model_comparison(self, scores: pd.DataFrame):
        """Compare the median error of every model on both tests."""
        tests = list(dict.fromkeys(scores.tested_on))
        figure, axes = plt.subplots(
            len(tests),
            2,
            figsize=(10.5, 2.8 * len(tests)),
            layout="constrained",
        )
        for row, test in zip(axes, tests):
            for ax, target in zip(row, TARGETS):
                rows = scores[
                    (scores.tested_on == test) & (scores.target == target)
                ]
                self._bars(ax, list(rows.model), list(rows.median_error_pct))
                ax.set_title(f"{SHORT_LABELS[target]}, {test}")
        for ax in axes[-1]:
            ax.set_xlabel("Median error (lower is better)")
        self._save(
            figure,
            "3_model_comparison.png",
            "Prediction error of each model",
            "The formula row is Gibson-Ashby with no learning. It also "
            "generated the synthetic data, so the synthetic test favours it.",
        )

    def error_by_porosity(self, table: pd.DataFrame, model_name: str):
        """Show how the error changes from dense to very porous designs."""
        tests = list(dict.fromkeys(table.tested_on))
        figure, axes = plt.subplots(
            len(tests), 2, figsize=(10.5, 6), layout="constrained"
        )
        for row, test in zip(axes, tests):
            for ax, target in zip(row, TARGETS):
                rows = table[
                    (table.tested_on == test) & (table.target == target)
                ]
                labels = [
                    f"{p}  (n={n})" for p, n in zip(rows.porosity, rows.n)
                ]
                self._bars(ax, labels, list(rows.median_error_pct))
                ax.set_title(f"{SHORT_LABELS[target]}, {test}")
        for ax in axes[-1]:
            ax.set_xlabel("Median error (lower is better)")
        self._save(
            figure,
            "4_error_by_porosity.png",
            f"Error across the porosity range: {model_name}",
            "n = number of designs. Bands with few designs are uncertain.",
        )

    def feature_importance(self, table: pd.DataFrame, model_name: str):
        """Show how much each input contributes to the predictions."""
        figure, axes = plt.subplots(
            1, 2, figsize=(10.5, 3.4), layout="constrained"
        )
        for ax, target in zip(axes, TARGETS):
            rows = table[table.target == target].sort_values(
                "share_pct", ascending=False
            )
            self._bars(ax, list(rows.feature), list(rows.share_pct))
            ax.set(
                title=SHORT_LABELS[target], xlabel="Share of total importance"
            )
        self._save(
            figure,
            "5_feature_importance.png",
            f"Which inputs matter most: {model_name}",
            "Measured by shuffling one input at a time. Pore size and strut "
            "thickness act mainly through porosity, so their own share is "
            "small.",
        )

    def design_search(
        self, grid: pd.DataFrame, best: pd.DataFrame, target: BoneTarget
    ):
        """Plot stiffness against porosity and mark the best designs."""
        figure, ax = plt.subplots(figsize=(9, 5.4), layout="constrained")
        low, high = target.modulus_gpa
        ax.axhspan(low, high, color="#f0f0f0", zorder=0)
        ax.text(
            0.405,
            high * 0.93,
            f"{target.name.capitalize()} bone: {low:g}-{high:g} GPa",
            va="top",
            color=MUTED,
            fontsize=9,
        )
        for material, (colour, _) in MATERIAL_STYLE.items():
            rows = grid[grid.material == material]
            if len(rows):
                ax.scatter(
                    rows.porosity,
                    rows[TARGETS[0]],
                    s=5,
                    c=colour,
                    alpha=0.35,
                    linewidths=0,
                    label=material,
                    rasterized=True,
                )
        if len(best):
            ax.scatter(
                best.porosity,
                best[TARGETS[0]],
                s=130,
                marker="*",
                c=INK,
                edgecolors="white",
                linewidths=0.9,
                label="Best designs",
                zorder=3,
            )
        ax.set(
            yscale="log",
            xlabel="Porosity",
            ylabel="Predicted elastic modulus (GPa)",
            xlim=(0.4, 0.91),
        )
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
        _plain_log(ax.yaxis)
        ax.grid(True)
        legend = ax.legend(loc="lower left", fontsize=9)
        for handle in (
            legend.legend_handles[:-1] if len(best) else legend.legend_handles
        ):
            handle.set_sizes([40])
            handle.set_alpha(1)
        self._save(
            figure,
            "6_design_search.png",
            f"Designs searched for {target.name} bone",
            "Each dot is one buildable design. The shaded band is the "
            "stiffness of bone. Stars also meet the strength requirement.",
        )
