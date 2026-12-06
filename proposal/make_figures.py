"""Figures for the foundation-models proposal.

    python -I proposal/make_figures.py RUNS_DIR

Figure 1: measured surfaces beside surfaces from language-model-written programs.
Figure 2: proposed architecture.
Figure 3: which parameters the language-model programs match.
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from surfgen import io, params

OUT = Path(__file__).parent / "figures"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
BLUE_RAMP = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#c2c2c2"})

PROGRAMS = {
    "Claude Opus 5.5": ["anthropic_claude-opus-5-5_high_A", "anthropic_claude-opus-5-5_high_B", "anthropic_claude-opus-5-5_high_C"],
    "GPT-6.2 Sol": ["openai_gpt-6.2-sol_high_A", "openai_gpt-6.2-sol_high_B"],
    "Gemini 4 Neon": ["gemini_gemini-4-neon_high_A", "gemini_gemini-4-neon_high_B", "gemini_gemini-4-neon_high_C"],
}
FAM = {"Height": ["Sa", "Sq", "Ssk", "Sku", "Sp", "Sv", "Sz"],
       "Functional / volume": ["Sk", "Spk", "Svk", "Smr1", "Smr2", "Vmp", "Vmc", "Vvc", "Vvv"],
       "Spatial": ["Sal", "Str", "Std"], "Hybrid": ["Sdq", "Sdr"],
       "Feature": ["Spd", "Spc", "S10z", "Sda", "Sha", "Sdv", "Shv"]}


def run_dir(runs: Path, suffix: str) -> Path:
    hits = sorted(runs.glob(f"*_codegen_{suffix}"))
    if not hits:
        raise SystemExit(f"no run directory ends with {suffix}")
    return hits[-1]


def figure1(runs: Path):
    rows = [("Sample_25", "Laser powder bed fusion, Inconel 625"), ("Sample_19", "Digital light processing, polymer")]
    cols = [("Measured", None)] + [(m, v[0]) for m, v in PROGRAMS.items()]
    fig, axes = plt.subplots(2, 4, figsize=(7.1, 4.5), gridspec_kw={'hspace': 0.3, 'wspace': 0.12})
    for i, (sample, label) in enumerate(rows):
        ref = io.reference(sample)
        dx = ref["dx_um"]
        z_ref = params.prepare(ref["z_um"], dx, 0.0)
        lim = np.percentile(np.abs(z_ref), 99.5)
        extent = [0, z_ref.shape[1] * dx / 1000, z_ref.shape[0] * dx / 1000, 0]
        for j, (name, suffix) in enumerate(cols):
            ax = axes[i, j]
            if suffix is None:
                z = z_ref
            else:
                z = params.prepare(np.loadtxt(run_dir(runs, suffix) / "surfaces" / sample / "run1" / "stage2.csv", delimiter=","), dx, 0.0)
            im = ax.imshow(z, cmap="viridis", vmin=-lim, vmax=lim, extent=extent)
            step = 0.5 if extent[1] > 1 else 0.2
            ticks = np.arange(0, extent[1] + 1e-9, step)
            ax.set_xticks(ticks); ax.set_yticks(ticks)
            ax.tick_params(labelsize=6.5, length=2, color=INK2, labelcolor=INK2)
            ax.set_xlabel("x (mm)", fontsize=7, color=INK2, labelpad=1)
            if j == 0:
                ax.set_ylabel("y (mm)", fontsize=7, color=INK2, labelpad=1)
            else:
                ax.tick_params(labelleft=False)
            for s in ax.spines.values():
                s.set_linewidth(0.5); s.set_color(INK2)
            if i == 0:
                ax.set_title(name if suffix is None else f"{name}\nprogram output", fontsize=8, color=INK2, pad=4)
            if j == 0:
                ax.text(0.0, 1.0 + (0.34 if i == 0 else 0.07), f"{label}  ·  {extent[1]:.2f} mm field of view", transform=ax.transAxes,
                        ha="left", va="bottom", fontsize=8, color=INK, fontweight="bold")
        cb = fig.colorbar(im, ax=axes[i, :], shrink=0.82, pad=0.015, aspect=18)
        cb.set_label("height (µm)", fontsize=8)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=7.5, length=2)
    fig.savefig(OUT / "fig1_baseline_surfaces.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _box(ax, x, y, w, h, text, face, edge, lw=1.0, ls="-", size=7.6, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.03", fc=face, ec=edge, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, fontweight=weight, linespacing=1.25)


def _arrow(ax, p0, p1, color=INK2, lw=1.0, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9, lw=lw, color=color, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=1.5, shrinkB=1.5))


def figure2():
    frozen, trained, edge_f, edge_t, guide = "#efefef", "#cce3fd", "#9c9c9c", "#1b64be", "#c2410c"
    fig, ax = plt.subplots(figsize=(7.1, 3.9))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 10); ax.set_ylim(0, 5.45); ax.axis("off")
    fs = 6.7
    ys = (3.95, 2.7, 1.45)
    ins = ("ISO 25178-2 parameter vector\n(five families, any subset)", "Process description\n\"ground 316 stainless steel\"",
           "Image of the part\n(intensity image or\nneighboring patch)")
    encs = (("Parameter encoder\nfamily tokens + mask", trained, edge_t), ("Text encoder\n(frozen)", frozen, edge_f),
            ("Vision encoder (frozen)\n+ trained adapter", frozen, edge_f))
    for y, t, (e, fc, ec) in zip(ys, ins, encs):
        _box(ax, 0.05, y, 2.5, 0.9, t, "white", "#c2c2c2", size=fs)
        _box(ax, 2.95, y, 1.85, 0.9, e, fc, ec, size=fs)
        _arrow(ax, (2.55, y + 0.45), (2.95, y + 0.45))
        _arrow(ax, (4.8, y + 0.45), (5.25, min(max(y + 0.45, 2.1), 4.3)))
    ax.text(3.875, 5.05, "encoders", ha="center", va="center", fontsize=6.4, color=INK2)
    ax.text(1.3, 5.05, "conditioning inputs", ha="center", va="center", fontsize=6.4, color=INK2)
    # backbone
    ax.add_patch(FancyBboxPatch((5.25, 1.7), 1.95, 2.9, boxstyle="round,pad=0.012,rounding_size=0.03", fc=frozen, ec=edge_f, lw=1.0))
    ax.text(6.225, 3.55, "Pretrained\ndiffusion backbone\n(frozen)", ha="center", va="center", fontsize=7.6, color=INK,
            fontweight="bold", linespacing=1.3)
    _box(ax, 5.45, 1.88, 1.55, 0.55, "LoRA adapters\n(trained)", trained, edge_t, size=fs)
    _box(ax, 5.5, 4.9, 1.45, 0.42, "noisy latent  $x_t$", "white", "#c2c2c2", size=fs)
    _arrow(ax, (6.225, 4.9), (6.225, 4.6))
    _box(ax, 7.6, 2.72, 1.15, 0.86, "decode to\nheight map  $\\hat{z}$", "white", "#c2c2c2", size=fs)
    _arrow(ax, (7.2, 3.15), (7.6, 3.15))
    _box(ax, 9.05, 2.72, 0.9, 0.86, "generated\nsurface", "white", INK, lw=1.2, size=fs, weight="bold")
    _arrow(ax, (8.75, 3.15), (9.05, 3.15))
    # guidance loop
    _box(ax, 7.35, 0.3, 2.6, 0.9, "Differentiable ISO 25178-2\noperators  $P(\\hat{z})$", "white", guide, lw=1.3, ls="--", size=fs)
    _arrow(ax, (8.18, 2.72), (8.4, 1.2), color=guide, lw=1.2)
    _box(ax, 4.95, 0.3, 2.05, 0.9, "loss  $\\| P(\\hat{z}) - p^{*} \\|$\nagainst target values", "white", guide, lw=1.3, ls="--", size=fs)
    _arrow(ax, (7.35, 0.75), (7.0, 0.75), color=guide, lw=1.2)
    _arrow(ax, (5.95, 1.2), (5.95, 1.7), color=guide, lw=1.2)
    ax.text(3.75, 0.75, "metric guidance: the gradient\nsteers the sample at each\ndenoising step", ha="center", va="center",
            fontsize=6.4, color=guide, linespacing=1.3)
    entries = ((frozen, edge_f, "-", "pretrained, frozen"), (trained, edge_t, "-", "trained"),
               ("white", guide, "--", "analytic, no parameters"))
    for k, (fc, ec, ls, t) in enumerate(entries):
        ly = 1.0 - 0.3 * k
        ax.add_patch(FancyBboxPatch((0.08, ly - 0.09), 0.28, 0.18, boxstyle="round,pad=0.005,rounding_size=0.02", fc=fc, ec=ec, lw=1.0, ls=ls))
        ax.text(0.46, ly, t, ha="left", va="center", fontsize=6.4, color=INK2)
    fig.savefig(OUT / "fig2_architecture.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure3(runs: Path):
    names = [n for fam in FAM.values() for n in fam]
    table = np.zeros((len(PROGRAMS), len(names)))
    for i, (model, suffixes) in enumerate(PROGRAMS.items()):
        per_prog = []
        for suffix in suffixes:
            err = defaultdict(list)
            with (run_dir(runs, suffix) / "parameters.csv").open() as fh:
                for r in csv.DictReader(fh):
                    if r["stage"] == "2":
                        err[(r["sample"], r["parameter"])].append(float(r["relative_error"]))
            samples = sorted({s for s, _ in err})
            per_prog.append([np.mean([np.mean(err[(s, n)]) <= 0.10 for s in samples]) for n in names])
        table[i] = np.mean(per_prog, axis=0) * 100
    fig, ax = plt.subplots(figsize=(7.1, 1.95))
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    ax.imshow(table, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.0 if v >= 100 else 6.6, color="white" if v >= 60 else INK)
    ax.set_xticks(range(len(names)), names, fontsize=7, rotation=90)
    ax.set_yticks(range(len(PROGRAMS)), list(PROGRAMS), fontsize=7.6)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(names)), minor=True); ax.set_yticks(np.arange(-0.5, len(PROGRAMS)), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", length=0)
    pos = 0
    for fam, members in FAM.items():
        ax.text(pos + len(members) / 2 - 0.5, -0.78, fam, ha="center", va="bottom", fontsize=7.6, color=INK, fontweight="bold")
        if pos:
            ax.axvline(pos - 0.5, color="white", lw=5)
        pos += len(members)
    fig.savefig(OUT / "fig3_parameter_match.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return names, table


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    runs = Path(sys.argv[1])
    figure2()
    names, table = figure3(runs)
    for model, row in zip(PROGRAMS, table):
        print(model, " ".join(f"{n}={v:.0f}" for n, v in zip(names, row)))
    figure1(runs)
    print("figures written to", OUT)
