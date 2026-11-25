#!/usr/bin/env python3
"""Figure 7 with an alpha-mixture panel.  Written by Claude (Anthropic), 2026-11-16.

Panels: (a) observed 18 micron, (b) Area-1-normalized model, (c) Area-2-
normalized model, (d) alpha * (b) + (1 - alpha) * (c).

Inputs
- Maps: results/whole_nebula/figure2_flux_anchored_beta0_medianA/
  (column shape from the paper's Figure 2, beta = 0, s = 1, representative
  posterior draw 11155 whose amplitude A = 1.0415 is the posterior median).
- alpha: posterior median of the two-face energy-constrained Figure-8 MCMC,
  results/figure8_temperature_energy_constrained_twoface/summary.json.

Nothing is refitted.  GPT's make_figure7_current.py and its outputs are not
modified; this script writes new file names only.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAPS = ROOT / "results" / "whole_nebula" / "figure2_beta0_medianA_no_rescaling"
ALPHA_RUN = ROOT / "results" / "figure8_temperature_energy_constrained_twoface"
FIGURES = ROOT / "figures"
STEM = "residual_flux_2d_comparison_alpha_mixture_no_rescaling"


def gaussian_smooth(image: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Separable Gaussian filter (numpy only; same role as scipy's, display only)."""
    radius = int(np.ceil(4.0 * sigma))
    t = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (t / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(image, radius, mode="reflect")
    rows = np.apply_along_axis(lambda r: np.convolve(r, kernel, mode="valid"), 1, padded)
    return np.apply_along_axis(lambda c: np.convolve(c, kernel, mode="valid"), 0, rows)


def main() -> None:
    data = np.load(MAPS / "figure2_2d_emission.npz", allow_pickle=False)
    summary = json.loads((MAPS / "summary.json").read_text(encoding="utf-8"))
    alpha_post = json.loads((ALPHA_RUN / "summary.json").read_text(encoding="utf-8"))
    alpha = float(alpha_post["posterior"]["alpha"]["median"])
    alpha_lo = float(alpha_post["posterior"]["alpha"]["q16"])
    alpha_hi = float(alpha_post["posterior"]["alpha"]["q84"])

    x = np.asarray(data["transverse_arcsec"], dtype=float)
    y = np.asarray(data["projected_polar_arcsec"], dtype=float)
    observed_raw = np.asarray(data["observed_reprojected_jy_arcsec2"], dtype=float)
    footprint = np.asarray(data["observed_footprint"], dtype=bool)
    area1_raw = np.asarray(data["area1_jy_arcsec2"], dtype=float)
    area2_raw = np.asarray(data["area2_jy_arcsec2"], dtype=float)
    support = (area1_raw > 0.0) | (area2_raw > 0.0)
    mixture_raw = alpha * area1_raw + (1.0 - alpha) * area2_raw

    # Integrated fluxes (Jy) over the model support, before any display smoothing.
    pixel_area = abs(float(np.mean(np.diff(x))) * float(np.mean(np.diff(y))))
    inside = footprint & support
    obs_valid = inside & np.isfinite(observed_raw)
    flux = {
        "observed_inside_model_support_jy": float(np.nansum(observed_raw[obs_valid]) * pixel_area),
        "area1_jy": float(area1_raw[support].sum() * pixel_area),
        "area2_jy": float(area2_raw[support].sum() * pixel_area),
        "alpha_mixture_jy": float(mixture_raw[support].sum() * pixel_area),
    }
    for key in ("area1_jy", "area2_jy", "alpha_mixture_jy"):
        flux[key.replace("_jy", "_fraction_of_observed")] = (
            flux[key] / flux["observed_inside_model_support_jy"]
        )

    # Display: observed cut to model support and lightly smoothed, as in GPT's Figure 7.
    observed = np.where(inside, observed_raw, np.nan)
    fill = float(np.nanmedian(observed))
    observed = np.where(
        np.isfinite(observed),
        gaussian_smooth(np.where(np.isfinite(observed), observed, fill), 1.0),
        np.nan,
    )
    area1 = np.where(area1_raw > 0.0, area1_raw, np.nan)
    area2 = np.where(area2_raw > 0.0, area2_raw, np.nan)
    mixture = np.where(mixture_raw > 0.0, mixture_raw, np.nan)

    positive = np.concatenate(
        [m[np.isfinite(m) & (m > 0.0)] for m in (observed, area1, area2, mixture)]
    )
    norm = LogNorm(
        vmin=max(float(np.percentile(positive, 2.0)), 0.5),
        vmax=float(np.percentile(positive, 99.5)),
        clip=True,
    )
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("white")
    extent = [float(x.min()), float(x.max()), float(y.min()), float(y.max())]

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif"})
    fig, axes = plt.subplots(
        1, 4, figsize=(15.6, 4.6), sharex=True, sharey=True, constrained_layout=True
    )
    panels = (
        (observed, r"(a) Observed 18 $\mu$m"),
        (area1, "(b) Area 1-normalized"),
        (area2, "(c) Area 2-normalized"),
        (mixture, rf"(d) $\alpha$(b) + $(1-\alpha)$(c),  $\alpha={alpha:.3f}$"),
    )
    image = None
    for axis, (img, title) in zip(axes, panels):
        image = axis.imshow(
            img, origin="lower", extent=extent, interpolation="bilinear",
            cmap=cmap, norm=norm, aspect="equal", rasterized=True,
        )
        axis.contour(x, y, support.astype(float), levels=[0.5], colors="0.55", linewidths=0.45)
        axis.plot(0.0, 0.0, "+", color="#202020", ms=6.5, mew=1.5)
        axis.plot(0.0, 0.0, "+", color="white", ms=6.5, mew=0.7)
        axis.set_title(title, fontsize=11)
        axis.set_xlabel("Transverse offset (arcsec)")
        axis.tick_params(top=True, right=True, direction="in")
        axis.minorticks_on()
    axes[0].set_ylabel("Projected polar-axis offset (arcsec)")
    cbar = fig.colorbar(image, ax=axes, orientation="horizontal", shrink=0.6, pad=0.05)
    cbar.set_label(r"18 $\mu$m surface brightness (Jy arcsec$^{-2}$)")

    FIGURES.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(FIGURES / f"{STEM}.{suffix}", dpi=600, facecolor="white")

    payload = {
        "author": "Claude (Anthropic), 2026-11-16",
        "script": "publication_code/src/make_figure7_alpha_mixture.py",
        "maps": str(MAPS.relative_to(ROOT)),
        "representative_posterior_index": summary.get("representative_posterior_index"),
        "global_calibration_amplitude": summary.get("global_calibration_amplitude"),
        "alpha_source": str(ALPHA_RUN.relative_to(ROOT)),
        "alpha_median": alpha,
        "alpha_q16": alpha_lo,
        "alpha_q84": alpha_hi,
        "temperature_reference": {
            "area1": [summary["area1"]["temperature_reference_dense_K"],
                      summary["area1"]["temperature_reference_rare_K"]],
            "area2": [summary["area2"]["temperature_reference_dense_K"],
                      summary["area2"]["temperature_reference_rare_K"]],
            "area2_temperature_reference_label": summary["area2"].get("temperature_reference"),
        },
        "integrated_flux": flux,
        "any_post_fit_rescaling": False,
        "beta": 0.0,
        "color_scale": "log, 2nd to 99.5th percentile, common to all panels",
        "observed_display": "cut to model support, Gaussian sigma = 1 pixel (display only)",
        "saved_stem": STEM,
    }
    (MAPS / "figure7_metadata.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
