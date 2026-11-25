#!/usr/bin/env python3
"""Figure 8 in paper style (Claude, 2026-11-17).

Re-plots the stored posterior-predictive components of the two-face
energy-constrained run (results/figure8_temperature_energy_constrained_twoface,
anchor at R_1, alpha = 0.615).  No refit.  Same curves and line colours as
src/mcmc_figure8_temperature_energy_constrained.py; serif (STIX) fonts as in
Figure 6, single-column-friendly layout, legend below the axes.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter, FixedLocator, FixedFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RUN = Path(__file__).resolve().parent / "fig8_trapped"
OUT = Path(__file__).resolve().parent / "figures"
STEM = "figure8_temperature_energy_constrained_twoface_paper"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIX Two Text", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10.0, "axes.labelsize": 10.5, "legend.fontsize": 8.3,
    "xtick.labelsize": 9.0, "ytick.labelsize": 9.0, "axes.linewidth": 0.8,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 4.0, "ytick.major.size": 4.0,
    "xtick.minor.size": 2.2, "ytick.minor.size": 2.2,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})

c = np.load(RUN / "posterior_predictive_components.npz")
w = c["wavelength_micron"]
fig, ax = plt.subplots(figsize=(7.15, 4.9), constrained_layout=True)
ax.fill_between(w, c["total_q16_jy"], c["total_q84_jy"], color="#a33a32", alpha=0.16, lw=0)
ax.plot(w, c["observed_flux_jy"], color="black", lw=1.6, label="Observed", zorder=9)
styles = {
    "baseline": ("#2f6473", (0, (5, 2.4)), r"Lobe mixture $\alpha F_{\nu,1}+(1-\alpha)F_{\nu,2}$"),
    "background_intrinsic": ("#d17a35", (0, (1, 1.8)), "Background before screen"),
    "background_transmitted": ("#b65d24", (0, (4, 2)), "Background transmitted"),
    "background_absorbed": ("#e5a56d", (0, (2, 2)), "Background absorbed by screen"),
    "foreground_heating": ("#6c4c93", (0, (3, 1.8)), "Additional screen emission (heating)"),
    "foreground_ordinary": ("#8d82a8", (0, (6, 2)), "Screen without heating (comparison)"),
}
for name, (col, ls, lab) in styles.items():
    ax.plot(w, c[f"{name}_median_jy"], color=col, lw=1.1, ls=ls, label=lab)
ax.plot(w, c["total_median_jy"], color="#a33a32", lw=1.6, label="Total model", zorder=8)
ax.set(xscale="log", yscale="log", xlim=(5.0, 100.0), ylim=(1.0e1, 3.0e5))
ax.set_xlabel(r"Wavelength ($\mu$m)")
ax.set_ylabel(r"$F_\nu$ (Jy)")
ticks = [5, 7, 10, 20, 30, 50, 70, 100]
ax.xaxis.set_major_locator(FixedLocator(ticks))
ax.xaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))
ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2.0, 10.0)))
ax.xaxis.set_minor_formatter(NullFormatter())
ax.yaxis.set_minor_formatter(NullFormatter())
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False,
          handlelength=2.6, columnspacing=1.6)
OUT.mkdir(exist_ok=True)
fig.savefig(OUT / f"{STEM}.pdf")
fig.savefig(OUT / f"{STEM}.png", dpi=600, facecolor="white")
print(OUT / f"{STEM}.pdf")
