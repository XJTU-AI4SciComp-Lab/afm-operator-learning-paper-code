"""Plot Figure 2 from the Darcy and Airfoil checkpoints and test fields."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.tri import Triangulation


INK, GREY, BLUE = "#233541", "#697982", "#226D97"
WIDTH, HEIGHT = 369, 310.5  # points
DARCY_ERROR_TITLES = {
    "nogate": "No-mod.\nerror",
    "fixed_rff": "Input-indep.\nerror",
    "main": "AFM\nerror",
}


def worst(scores):
    """Break ties in descending test error by ascending source index."""
    return min(scores, key=lambda index: (-scores[index], index))


def relative_error(prediction, target):
    """Use every mesh node, including those outside the Airfoil viewport."""
    reference = np.asarray(target, dtype=np.float64)
    denominator = np.linalg.norm(reference)
    if prediction.shape != reference.shape or not np.isfinite(denominator) or denominator <= 0:
        raise ValueError("Expected matching fields and a finite, nonzero reference norm")
    if not np.isfinite(prediction).all():
        raise ValueError("Non-finite field prediction")
    return float(np.linalg.norm(prediction - reference) / denominator)


def error_label(error):
    if error == 0:
        return r"$e_{\mathrm{rel}}=0$"
    coefficient, exponent = f"{error:.2e}".split("e")
    return rf"$e_{{\mathrm{{rel}}}}={coefficient}\times10^{{{int(exponent)}}}$"


def airfoil_mesh(xy):
    """Split the supplied quads without connecting nodes across the wing or wake."""
    x, y = xy.astype(float).reshape(2, -1)
    nodes = np.arange(x.size).reshape(xy.shape[1:])
    a, b, c, d = (part.ravel() for part in
                  (nodes[:-1, :-1], nodes[1:, :-1], nodes[1:, 1:], nodes[:-1, 1:]))
    triangles = np.vstack((np.column_stack((a, b, c)), np.column_stack((a, c, d))))
    i, j, k = triangles.T
    area = (x[j] - x[i]) * (y[k] - y[i]) - (x[k] - x[i]) * (y[j] - y[i])
    clockwise = area < 0
    triangles[clockwise] = triangles[clockwise][:, [0, 2, 1]]
    mesh = Triangulation(x, y, triangles, mask=np.abs(area) < 1e-14)

    # The two coincident ends of the inner C-grid edge form the wake cut.
    edge = xy[:, :, 0]
    paired = np.isclose(edge, edge[:, ::-1], rtol=1e-6, atol=1e-7).all(axis=0)
    distinct = np.flatnonzero(~paired)
    if not len(distinct) or distinct[0] == 0:
        raise ValueError("Cannot locate the trailing edge of the Airfoil mesh")
    start = int(distinct[0]) - 1
    wall = edge[:, start:edge.shape[1] - start]
    return mesh, wall


def limits(upper, *fields):
    """Keep the paper scale when possible and expand it to avoid clipping new runs."""
    return Normalize(min(0., *(float(v.min()) for v in fields)),
                     max(upper, *(float(v.max()) for v in fields)))


def text(fig, x, y, label, size, color=INK, **style):
    fig.text(x / WIDTH, y / HEIGHT, label, fontsize=size, color=color, va="center",
             ha=style.pop("ha", "center"), linespacing=1.05, **style)


def axes(fig, x, y, width, height):
    return fig.add_axes([x / WIDTH, y / HEIGHT, width / WIDTH, height / HEIGHT])


def panel(fig, x, top, width, height, first, yticks):
    ax = axes(fig, x, top - height, width, height)
    ax.set(xticks=[0, 1], yticks=yticks)
    ax.tick_params(labelsize=7, colors=GREY, length=2, width=1, pad=2, labelleft=first)
    for spine in ax.spines.values():
        spine.set(color=INK, linewidth=1)
    return ax


def colorbar(fig, x, y, width, norm, cmap, label, power=0):
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=axes(fig, x, y, width, 5),
                      orientation="horizontal")
    if isinstance(norm, BoundaryNorm):
        ticks = [3, 12]
    else:
        low = 0 if abs(norm.vmin) < .01 * norm.vmax else norm.vmin
        ticks = np.linspace(low, norm.vmax, 3)
    cb.set_ticks(ticks, labels=[f"{value / 10**power:.3g}" for value in ticks])
    cb.ax.tick_params(labelsize=7, colors=GREY, length=2, width=1, pad=2)
    cb.ax.minorticks_off()
    cb.outline.set(linewidth=1, edgecolor=INK)
    if power:
        label += rf" ($\times 10^{{{power}}}$)"
    text(fig, x + width / 2, y - 20, label, 7.5)


def draw_darcy(fig, coefficient, target, predictions, note):
    text(fig, 9, 298.5, "(a) Darcy", 9.5, ha="left", weight="bold")
    text(fig, 360, 298.5, note, 7.5, GREY, ha="right")
    ordered = [predictions[variant] for variant in DARCY_ERROR_TITLES]
    errors = [np.abs(p - target) for p in ordered]
    labels = [error_label(relative_error(p, target)) for p in ordered]
    solution = limits(.015, target, *ordered)
    absolute = limits(.0004, *errors)
    levels = BoundaryNorm([-1.5, 7.5, 16.5], 2)
    colors = ListedColormap(["#DBEAF2", BLUE])
    titles = [r"Input $a$", "Reference", "AFM", *DARCY_ERROR_TITLES.values()]
    subtitles = ["Coefficient", "Solution", "Prediction", *labels]
    fields = [coefficient, target, predictions["main"], *errors]
    for col, values in enumerate(fields):
        x = 22 + 57.5 * col
        text(fig, x + 25.25, 278.5 if col < 3 else 281.5, titles[col],
             8 if col < 3 else 7.5, BLUE if col in (2, 5) else INK)
        text(fig, x + 25.25, 266.5, subtitles[col], 7.1, GREY)
        ax = panel(fig, x, 255.5, 50.5, 50.5, col == 0, [0, 1])
        norm, cmap = (levels, colors) if col == 0 else (
            (solution, "viridis") if col < 3 else (absolute, "magma"))
        ax.imshow(values, origin="lower", extent=(0, 1, 0, 1), interpolation="nearest",
                  norm=norm, cmap=cmap)
        ax.get_xticklabels()[0].set_ha("left")
        ax.get_xticklabels()[-1].set_ha("right")
    colorbar(fig, 22, 184.4, 50.5, levels, colors, "Coefficient")
    colorbar(fig, 79.5, 184.4, 101, solution, "viridis", "Solution", -2)
    colorbar(fig, 194.5, 184.4, 165.5, absolute, "magma", "Absolute error", -4)


def draw_airfoil(fig, xy, target, prediction, note):
    text(fig, 9, 141.5, "(b) Airfoil", 9.5, ha="left", weight="bold")
    text(fig, 360, 141.5, note, 7.5, GREY, ha="right")
    error = np.abs(prediction - target)
    mesh, wall = airfoil_mesh(xy)
    chord = float(np.ptp(wall[0]))
    center = (float(wall[1].min()) + float(wall[1].max())) / 2
    xlim = (float(wall[0].min()) - .3 * chord, float(wall[0].max()) + .3 * chord)
    ylim = (center - .55 * chord, center + .55 * chord)
    mach, absolute = limits(1.8, target, prediction), limits(.4, error)
    titles = ["Input geometry", "Reference", "AFM", "Absolute error"]
    subtitles = ["Physical mesh", "Mach number", "Prediction", error_label(relative_error(prediction, target))]
    for col, values in enumerate([None, target, prediction, error]):
        x = 22 + 87.5 * col
        text(fig, x + 37.75, 127.2, titles[col], 8, BLUE if col == 2 else INK)
        text(fig, x + 37.75, 115.2, subtitles[col], 7.5, GREY)
        ax = panel(fig, x, 104.2, 75.5, 75.5 * 1.1 / 1.6, col == 0, [-.5, 0, .5])
        if values is None:
            for i in np.linspace(0, xy.shape[1] - 1, 17).round().astype(int):
                ax.plot(*xy[:, i, :], color="#A6BAC6", lw=1)
            for j in (0, 4, 8, 12, 16, 24, 32, 40, 50):
                ax.plot(*xy[:, :, j], color="#A6BAC6", lw=1)
        else:
            ax.tripcolor(mesh, values.ravel(), shading="gouraud", rasterized=True,
                         norm=mach if col < 3 else absolute, cmap="viridis" if col < 3 else "magma")
        ax.fill(*wall, facecolor="white", edgecolor=INK, lw=1, zorder=4)
        ax.set(xlim=xlim, ylim=ylim, aspect="equal")
    colorbar(fig, 109.5, 32, 159, mach, "viridis", "Mach number")
    colorbar(fig, 284.5, 32, 75.5, absolute, "magma", "Absolute error")


def main():
    from afm_inputs import arguments, errors, field, write_figure

    args = arguments(__doc__)
    if args.selection == "local":
        no_modulation = errors(args, "darcy", "nogate")
        afm_airfoil = errors(args, "airfoil", "main")
        darcy, airfoil = worst(no_modulation), worst(afm_airfoil)
        notes = "Worst case for no modulation", "Worst case for AFM"
    else:
        darcy, airfoil = 61, 2345
        notes = f"Paper sample {darcy}", f"Paper sample {airfoil}"
    print(f"Seed {args.seed}, source indices: Darcy {darcy}, Airfoil {airfoil}")
    coefficient, target, afm = field(args, "darcy", "main", darcy)
    predictions = {"main": afm}
    for variant in ("nogate", "fixed_rff"):
        x, y, prediction = field(args, "darcy", variant, darcy)
        if not np.allclose(x, coefficient) or not np.allclose(y, target):
            raise ValueError(f"Darcy sample {darcy} differs for {variant}")
        predictions[variant] = prediction
    xy, mach, forecast = field(args, "airfoil", "main", airfoil)
    if args.selection == "local":
        for prediction, truth, recorded in [(predictions["nogate"], target, no_modulation[darcy]),
                                            (forecast, mach, afm_airfoil[airfoil])]:
            if not np.isclose(relative_error(prediction, truth), recorded, rtol=1e-3, atol=1e-6):
                raise ValueError("Selected error disagrees with the saved evaluation. Check weights and split.")
    with plt.rc_context({"font.family": "DejaVu Sans", "mathtext.fontset": "stix", "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), facecolor="white")
        draw_darcy(fig, coefficient, target, predictions, notes[0])
        fig.add_artist(Line2D([9 / WIDTH, 360 / WIDTH], [153.5 / HEIGHT] * 2,
                              color="#DCE3E8", lw=1, transform=fig.transFigure))
        draw_airfoil(fig, xy, mach, forecast, notes[1])
        write_figure(fig, args.out, "figure2")


if __name__ == "__main__":
    main()
