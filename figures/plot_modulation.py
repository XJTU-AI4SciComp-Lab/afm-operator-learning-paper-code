"""Plot the real analysis and synthesis functions for the Fourier mode (3, 2)."""

from contextlib import ExitStack
from typing import NamedTuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
import numpy as np
import torch


class Panel(NamedTuple):
    task: str
    variant: str
    index: int       # Zero-based index in the source file
    percentile: int
    channel: int     # Zero-based, fixed across layers
    layers: tuple    # One-based layer numbers
    fft_size: int


PANELS = (
    Panel("darcy", "main", 67, 75, 6, (1, 2, 3, 4), 94),
    Panel("navier_stokes", "single_frame", 1178, 45, 28, (1, 3, 6, 8), 64),
)


def nearest_rank(errors, percentile):
    """Break ties by the source index. The paper ranks are 150 and 90 of 200."""
    indices = sorted(errors, key=lambda i: (errors[i], i))
    return indices[(len(indices) * percentile + 99) // 100 - 1]


@torch.inference_mode()
def modulation(model, x, panel):
    """Capture the actual gate outputs, including pre-RMSNorm for single-frame NS."""
    h, w = x.shape[-2:]
    n = panel.fft_size
    gates = []

    def capture(module, inputs, outputs):
        # Crop the physical domain only after the model has applied its padding.
        if outputs[0].shape[-2:] != (n, n):
            raise ValueError(f"Expected a {n} × {n} Fourier grid for {panel.task}")
        gates.append(np.stack([g[0, panel.channel, :h, :w].numpy() for g in outputs]))

    with ExitStack() as stack:
        for layer in panel.layers:
            stack.enter_context(model.blocks[layer - 1].gate.register_forward_hook(capture))
        model.eval()(x)

    # Real part of the orthonormal Fourier mode on the full n × n FFT grid.
    y, z = np.indices((h, w))
    reference = np.cos(2 * np.pi * (3 * y / n + 2 * z / n)) / n
    functions = reference * np.stack(gates)
    if not np.isfinite(functions).all():
        raise ValueError(f"Non-finite gate values for {panel.task}")
    return reference, functions[:, 0], functions[:, 1]


def draw(fields):
    """Use the same symmetric scale for all nine functions within each panel."""
    width, height = 369, 390  # points at manuscript width
    fig = plt.figure(figsize=(width / 72, height / 72), facecolor="white")
    ink, gray, blue, orange = "#233541", "#536571", "#21698f", "#ac511e"

    def axes(x, y, w, h):
        return fig.add_axes([x / width, y / height, w / width, h / height])

    def label(x, y, text, size=8, color=ink, ha="center", **kwargs):
        fig.text(x / width, y / height, text, size=size, color=color, ha=ha, va="center", **kwargs)

    def tile(x, y, side, matrix, edge, norm, cmap="RdBu_r"):
        ax = axes(x, y, side, side)
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set(color=edge, linewidth=0.9)
        return ax.imshow(matrix, origin="lower", interpolation="nearest", norm=norm, cmap=cmap)

    def bar(x, y, length, image, title, ticks, scale=1):
        label(x + length / 2, y + 10, title, 7, gray)
        cb = fig.colorbar(image, cax=axes(x, y, length, 4), orientation="horizontal", ticks=ticks)
        cb.set_ticklabels([f"{v * scale:.2f}" if v and scale != 1 else f"{v:g}" for v in ticks])
        cb.ax.tick_params(labelsize=7, colors=gray, pad=1.5, length=2)
        cb.outline.set(color=ink, linewidth=0.7)

    for panel, (raw, ref, analysis, synthesis), base in zip(PANELS, fields, (195, 0)):
        darcy = panel.task == "darcy"
        title = "(a) Darcy" if darcy else "(b) Navier–Stokes"
        frame = "" if darcy else "Frame 10   ·   "
        label(9, base + 184, title, 9.5, ha="left", weight="bold")
        label(360, base + 184, frame + f"Channel {panel.channel}   ·   " + r"$(k_y,k_x)=(3,2)$",
              8, gray, ha="right")
        label(36, base + 167, "Input")
        label(36, base + 95, "Reference", color=gray)
        if darcy:
            cmap = ListedColormap(["#dae8ef", "#246f97"])
            image = tile(9, base + 103, 54, raw, ink, BoundaryNorm([0, 7.5, 15], 2), cmap)
            bar(9, base + 14, 54, image, "Coefficient", [3, 12])
        else:
            bound = max(3, np.ceil(np.abs(raw).max()))
            image = tile(9, base + 103, 54, raw, ink, Normalize(-bound, bound))
            bar(9, base + 14, 54, image, "Vorticity", [-bound, 0, bound])

        limit = 1 / panel.fft_size
        norm = Normalize(-limit, limit)
        image = tile(9, base + 33, 54, ref, gray, norm)
        label(84, base + 130, "Analysis", color=blue, rotation=90)
        label(84, base + 60, "Synthesis", color=orange, rotation=90)
        for j, layer in enumerate(panel.layers):
            x = 101 + 67 * j
            label(x + 29, base + 167, f"Layer {layer}")
            tile(x, base + 101, 58, analysis[j], blue, norm)
            tile(x, base + 31, 58, synthesis[j], orange, norm)
        bar(142, base + 14, 176, image, r"Function value ($\times 10^{-2}$)", [-limit, 0, limit], 100)
    return fig


def main():
    from afm_inputs import arguments, errors, load_case, write_figure

    args = arguments(__doc__)
    fields = []
    for panel in PANELS:
        index = panel.index
        if args.selection == "local":
            index = nearest_rank(errors(args, panel.task, panel.variant), panel.percentile)
        model, x, raw, _ = load_case(args, panel.task, panel.variant, index)
        fields.append((raw, *modulation(model, x, panel)))
        print(f"{panel.task} {panel.variant} seed={args.seed} sample={index} channel={panel.channel}")
    with plt.rc_context({"font.family": "DejaVu Sans", "mathtext.fontset": "stix", "pdf.fonttype": 42}):
        fig = draw(fields)
        write_figure(fig, args.out, "figure4")


if __name__ == "__main__":
    main()
