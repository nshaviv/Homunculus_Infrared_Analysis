#!/usr/bin/env python3
"""Figure 7 in paper style (Claude, 2026-11-17).

Same data and computation as src/make_figure7_alpha_mixture.py (anchor at R_1,
draw 11155, alpha = 0.615 from the two-face Figure-8 run, no rescaling).
Changes are presentation only: axes cropped to the nebula, larger panels for
a full-width figure, STIX serif fonts as in Figure 6, vertical colour bar.
"""
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from make_figure7_alpha_mixture import gaussian_smooth  # noqa: E402

MAPS = Path(__file__).resolve().parent / "maps"  # good run (Claude, 2026-11-23)
ALPHA_RUN = Path(__file__).resolve().parent / "fig8_trapped"
OUT = Path(__file__).resolve().parent / "figures"
STEM = "residual_flux_2d_comparison_alpha_mixture_no_rescaling_paper"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIX Two Text", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.0, "axes.labelsize": 9.5, "axes.titlesize": 9.5,
    "xtick.labelsize": 8.0, "ytick.labelsize": 8.0, "axes.linewidth": 0.7,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

d = np.load(MAPS / "figure2_2d_emission.npz")
alpha = float(json.loads((ALPHA_RUN / "summary.json").read_text())["posterior"]["alpha"]["median"])
x = d["transverse_arcsec"]; y = d["projected_polar_arcsec"]
obs_raw = d["observed_reprojected_jy_arcsec2"]; fp = d["observed_footprint"].astype(bool)
a1 = d["area1_jy_arcsec2"]; a2 = d["area2_jy_arcsec2"]
support = (a1 > 0) | (a2 > 0)
mix = alpha * a1 + (1 - alpha) * a2
inside = fp & support
obs = np.where(inside, obs_raw, np.nan)
obs = np.where(np.isfinite(obs), gaussian_smooth(np.where(np.isfinite(obs), obs, np.nanmedian(obs)), 1.0), np.nan)
panels = [obs, np.where(a1 > 0, a1, np.nan), np.where(a2 > 0, a2, np.nan), np.where(mix > 0, mix, np.nan)]
pos = np.concatenate([p[np.isfinite(p) & (p > 0)] for p in panels])
norm = LogNorm(vmin=max(float(np.percentile(pos, 2.0)), 0.5), vmax=float(np.percentile(pos, 99.5)), clip=True)
cmap = plt.get_cmap("magma").copy(); cmap.set_bad("white")
extent = [float(x.min()), float(x.max()), float(y.min()), float(y.max())]
titles = [r"(a) Observed", r"(b) Area 1-normalized", r"(c) Area 2-normalized",
          rf"(d) $\alpha$(b)$+(1-\alpha)$(c)"]

fig, axes = plt.subplots(1, 4, figsize=(7.2, 3.75), sharex=True, sharey=True,
                         layout="constrained")
fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.0)
for ax, img, t in zip(axes, panels, titles):
    im = ax.imshow(img, origin="lower", extent=extent, interpolation="bicubic",
                   cmap=cmap, norm=norm, aspect="equal", rasterized=True)
    ax.contour(x, y, support.astype(float), levels=[0.5], colors="0.5", linewidths=0.4)
    ax.plot(0, 0, "+", color="#202020", ms=5, mew=1.3); ax.plot(0, 0, "+", color="white", ms=5, mew=0.6)
    ax.set_title(t, pad=3)
    ax.set_xlim(-5.0, 5.0); ax.set_ylim(-9.0, 9.0)
    ax.set_xticks([-4, 0, 4]); ax.minorticks_on()
axes[0].set_ylabel("Polar-axis offset (arcsec)")
fig.supxlabel("Transverse offset (arcsec)", fontsize=9.5)
cb = fig.colorbar(im, ax=axes, orientation="vertical", fraction=0.03, pad=0.01, aspect=30)
cb.set_label(r"18 $\mu$m surface brightness (Jy arcsec$^{-2}$)")
OUT.mkdir(exist_ok=True)
fig.savefig(OUT / f"{STEM}.pdf", dpi=600)
fig.savefig(OUT / f"{STEM}.png", dpi=600, facecolor="white")
print(OUT / f"{STEM}.pdf", "alpha", alpha)
