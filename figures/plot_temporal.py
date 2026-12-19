"""Redraw Figure 3 from test-set mean spatial relative L2 errors per run and frame.

CSV columns are task,method,seed,step,relative_l2. Use unscaled positive errors,
three seeds per AFM curve and one seed per baseline. Each run must include all
40 Burgers steps or all 10 Navier-Stokes frames from 11 through 20.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np

from figure_output import output_directory, save_figure


DATA = Path(__file__).with_name("temporal.csv")
INK, GRAY, BLUE = "#233541", "#737E86", "#226D97"
PANELS = {
    "burgers": (
        "(a) Burgers", 1000, range(1, 41),
        ("AFM", "OFormer", "MgNO", "LNO", "FNO", "LinearNO", "HPM", "AM-FNO"),
    ),
    "navier_stokes": (
        "(b) Navier-Stokes", 200, range(11, 21),
        ("AFM (10 frames)", "AFM (1 frame)", "FNO", "LinearNO", "Transolver", "HPM", "OFormer"),
    ),
}
# Keep each baseline's marker, dash pattern and color consistent across panels.
STYLES = {
    "AFM": (BLUE, "-", "o"),
    "AFM (10 frames)": (BLUE, "-", "o"),
    "AFM (1 frame)": ("#356478", (0, (3.5, 2.1)), "s"),
    "OFormer": ("#A48524", (0, (5, 1.5)), "v"),
    "MgNO": ("#328579", (0, (1.8, 1.2)), "s"),
    "LNO": ("#9B6240", (0, (5, 1.5, 1, 1.5)), "P"),
    "FNO": (GRAY, (0, (4, 2)), "s"),
    "LinearNO": ("#71578E", (0, (4, 1.6, 1, 1.6)), "D"),
    "HPM": ("#7B8D37", (0, (2, 1.5)), "^"),
    "AM-FNO": ("#A13F66", (0, (5, 1.6, 1, 1.6)), "h"),
    "Transolver": ("#B55465", (0, (3, 1.5, 1, 1.5)), "X"),
}


def read_curves(path):
    runs = {(task, method): {} for task, (_, _, _, methods) in PANELS.items() for method in methods}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != ["task", "method", "seed", "step", "relative_l2"]:
            raise ValueError(f"{path} requires task,method,seed,step,relative_l2")
        for line, row in enumerate(reader, start=2):
            try:
                task, method, seed, step, error = row
                seed, step, error = int(seed), int(step), float(error)
                if (task, method) not in runs or step not in PANELS[task][2]:
                    raise ValueError("unexpected task, method or forecast step")
                if not np.isfinite(error) or error <= 0:
                    raise ValueError("logarithmic axes require finite positive errors")
                points = runs[task, method].setdefault(seed, {})
                if step in points:
                    raise ValueError("duplicate point for this run")
                points[step] = error
            except ValueError as exc:
                raise ValueError(f"{path}:{line}: {exc}") from exc

    curves = {}
    for (task, method), seeds in runs.items():
        steps = PANELS[task][2]
        count = 3 if method.startswith("AFM") else 1
        if len(seeds) != count or any(len(points) != len(steps) for points in seeds.values()):
            raise ValueError(f"Expected {count} complete runs for {task} {method}")
        values = np.array([[seeds[s][step] for step in steps] for s in sorted(seeds)])
        mean = values.mean(axis=0)
        sd = values.std(axis=0, ddof=1) if count > 1 else None
        if sd is not None and np.any(mean <= sd):
            raise ValueError(f"Cannot show a nonpositive lower band on the log axis for {task} {method}")
        curves[task, method] = mean, sd
    return curves


def draw(curves, out):
    # Geometry in points at the manuscript width. Use common log limits for both tasks.
    width, height = 369, 238.84
    fig = plt.figure(figsize=(width / 72, height / 72), facecolor="white")
    limits = [0.001, 0.4]
    for mean, sd in curves.values():
        spread = 0 if sd is None else sd
        limits[0] = min(limits[0], 0.9 * (mean - spread).min())
        limits[1] = max(limits[1], 1.1 * (mean + spread).max())

    for left, (task, (title, count, steps, methods)) in zip((40, 223), PANELS.items()):
        x = left / width
        fig.text(x, 230.24 / height, title, va="center", fontsize=9.5, weight="bold")
        fig.text(x, 217.24 / height, f"{count:,} test trajectories", va="center", fontsize=7.3, color=GRAY)
        ax = fig.add_axes([x, 27.24 / height, 137 / width, 138 / height])
        ax.set_yscale("log")
        ax.set_ylim(limits)
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5)))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DCE3E8", linewidth=1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRAY)
        ax.tick_params(labelsize=8, length=3, width=1, pad=2)
        ax.tick_params(which="minor", length=1.5, width=1)
        burgers = task == "burgers"
        pad = 0.55 if burgers else 0.17
        ax.set_xlim(steps[0] - pad, steps[-1] + pad)
        ax.set_xticks([1, 10, 20, 30, 40] if burgers else steps)
        ax.set_xlabel("Simulation step", labelpad=3)
        ax.set_ylabel(r"Relative $L^2$ error", labelpad=3)

        for index, method in enumerate(methods):
            mean, sd = curves[task, method]
            color, style, marker = STYLES[method]
            if sd is not None:
                ax.fill_between(steps, mean - sd, mean + sd, color=color, alpha=0.2, linewidth=0)
            # Stagger the markers on the closely spaced Burgers curves.
            marks = list(range(index % 7, len(steps), 7)) if burgers else None
            ax.plot(steps, mean, label=method, color=color, linestyle=style, marker=marker,
                    markevery=marks, ms=2.8, mfc="white", mew=1,
                    linewidth=1.7 if sd is not None else 1.15, zorder=6 if sd is not None else 3)
        fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(x, 208.24 / height),
                   ncol=2, frameon=False, fontsize=7.3, handlelength=1.65, columnspacing=0.95,
                   handletextpad=0.4, borderaxespad=0, borderpad=0, labelspacing=0.35)

    save_figure(fig, out, "figure3", dpi=400)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DATA, help="Input CSV (defaults to the paper runs).")
    parser.add_argument("--out", type=Path, required=True, help="Directory for figure3.png and figure3.pdf.")
    args = parser.parse_args()
    out = output_directory(parser, args.out)
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 8.5, "mathtext.fontset": "stix",
        "pdf.fonttype": 42, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 1,
    }):
        draw(read_curves(args.csv), out)


if __name__ == "__main__":
    main()
