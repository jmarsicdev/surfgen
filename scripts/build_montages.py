"""One comparison sheet per surface: the measured scan beside every program's surface, plus all spectra.

    python -I scripts/build_montages.py results/official-2026-12-04/montages RUN_DIR [RUN_DIR ...]

Writes <surface>_stage1.jpg and <surface>_stage2.jpg. Uses run 1 of each program. All panels of a
sheet share one colour scale, set from the measured scan (99.5th percentile of |height|), and each panel
has a colour bar and states its own full height range.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from surfgen import io, params

SHORT = {"claude-opus-5-5": "Opus 5.5", "gpt-6.2-sol": "GPT-6.2 Sol", "gemini-4-neon": "Gemini 4 Neon"}
COLOR = {"claude-opus-5-5": "tab:orange", "gpt-6.2-sol": "tab:green", "gemini-4-neon": "tab:blue"}
ORDER = list(SHORT)
# Surfaces whose tallest features far exceed the shared scale also get sheets drawn over the full measured range.
FULL_RANGE = {"Sample_25"}


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    progs = []
    for r in map(Path, sys.argv[2:]):
        rec = json.loads((r / "record.json").read_text())
        summary = json.loads((r / "summary.json").read_text()) if (r / "summary.json").exists() else []
        progs.append({"run": r, "model": rec["model"], "tag": rec.get("tag", "?"), "summary": summary})
    progs.sort(key=lambda p: (ORDER.index(p["model"]), p["tag"]))
    samples = [s for s, row in io.catalog().items() if row.get("priority") == "high"]
    for sample in samples:
        ref = io.reference(sample)
        dx = ref["dx_um"]
        z_ref = params.prepare(ref["z_um"], dx, 0.0)
        lim = np.percentile(np.abs(z_ref), 99.5)
        process = io.catalog()[sample]["process"]
        sheets = [(1, False), (2, False)] + ([(1, True), (2, True)] if sample in FULL_RANGE else [])
        for stage, full in sheets:
            vmin, vmax = (float(z_ref.min()), float(z_ref.max())) if full else (-lim, lim)
            n = len(progs) + 2
            cols = 4
            rows = int(np.ceil(n / cols))
            fig, axes = plt.subplots(rows, cols, figsize=(4.9 * cols, 4.7 * rows))
            axes = axes.ravel()
            extent = [0, z_ref.shape[1] * dx / 1000, z_ref.shape[0] * dx / 1000, 0]
            im = axes[0].imshow(z_ref, cmap="viridis", vmin=vmin, vmax=vmax, extent=extent)
            fig.colorbar(im, ax=axes[0], label="height (µm)", shrink=0.8, extend="both")
            axes[0].set_title(f"Measured scan\nheights {z_ref.min():.3g} to {z_ref.max():.3g} µm", fontsize=10.5, fontweight="bold")
            psd_ax = axes[n - 1]
            f, pw = params.radial_psd(z_ref, dx)
            psd_ax.loglog(f, pw, color="black", lw=2.2, label="measured")
            for ax, p in zip(axes[1:], progs):
                path = p["run"] / "surfaces" / sample / "run1" / f"stage{stage}.csv"
                entry = next((e for e in p["summary"] if e["sample"] == sample and e["run"] == 1 and e["stage"] == stage), None)
                name = f"{SHORT[p['model']]}, Code {p['tag']}"
                if not path.exists() or not entry or not entry["valid"]:
                    ax.text(0.5, 0.5, "no valid output", ha="center", va="center", transform=ax.transAxes, fontsize=12)
                    ax.set_title(name, fontsize=11)
                    ax.set_xticks([]); ax.set_yticks([])
                    continue
                z = params.prepare(np.loadtxt(path, delimiter=",", ndmin=2), dx, 0.0)
                im = ax.imshow(z, cmap="viridis", vmin=vmin, vmax=vmax, extent=extent)
                fig.colorbar(im, ax=ax, label="height (µm)", shrink=0.8, extend="both")
                ax.set_title(f"{name}\n{entry['within10']} of 28 matched, PSD diff {entry['psd_log10_rms']:.2f}\n"
                             f"heights {z.min():.3g} to {z.max():.3g} µm", fontsize=10)
                f, pw = params.radial_psd(z, dx)
                psd_ax.loglog(f, pw, color=COLOR[p["model"]], lw=0.9, alpha=0.8)
            for m in ORDER:
                psd_ax.plot([], [], color=COLOR[m], label=SHORT[m])
            psd_ax.set(title="Radially averaged PSD", xlabel="spatial frequency (1/µm)", ylabel="PSD (µm⁴)")
            psd_ax.grid(alpha=0.3, which="both", lw=0.4)
            psd_ax.legend(fontsize=9)
            for ax in axes[:n - 1]:
                ax.set_xlabel("x (mm)", fontsize=9)
                ax.set_ylabel("y (mm)", fontsize=9)
                ax.tick_params(labelsize=8)
            for ax in axes[n:]:
                ax.axis("off")
            scale = (f"Full-range version: every panel uses the same colour scale, {vmin:.3g} to {vmax:.3g} µm, the full range of the "
                     f"measured scan, so no measured height is clipped." if full else
                     f"Every panel uses the same colour scale, ±{lim:.3g} µm (99.5th percentile of the measured |height|); "
                     f"values beyond it are drawn at the end colours.")
            fig.suptitle(f"{sample} ({process}): stage {stage} surfaces, run 1. Heights after least-squares plane removal. {scale}",
                         fontsize=12, wrap=True)
            fig.tight_layout(rect=[0, 0, 1, 0.96], h_pad=2.2)
            fig.savefig(out / f"{sample}_stage{stage}{'_fullrange' if full else ''}.jpg", dpi=75, pil_kwargs={"quality": 85})
            plt.close(fig)
        print("wrote", sample)


if __name__ == "__main__":
    main()
