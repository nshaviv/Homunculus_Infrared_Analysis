#!/usr/bin/env python3
"""Figure 6, paper version: identical to src/make_figure6_medianA.py except that
alpha is shown to two decimals (0.62) in the legend and the outputs get a _paper stem.
Claude (Anthropic), 2026-11-20.  Original (2026-11-16) docstring follows.

Figure 6 (major-axis profile) from the median-A maps.

Same construction as GPT's make_figure6_current.py, but reads
results/whole_nebula/figure2_flux_anchored_beta0_medianA (draw 11155,
A = 1.0415 = posterior median) so that Figures 6 and 7 use the same maps.
Temperatures are removed from the legend (they go in the caption), and the
in-panel annotation is dropped.  GPT's script and outputs are untouched.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from make_figure7_alpha_mixture import gaussian_smooth

ROOT = Path(__file__).resolve().parents[3]
MAPS = Path(__file__).resolve().parent / "maps"  # good run (Claude, 2026-11-23)
ALPHA_RUN = Path(__file__).resolve().parent / "fig8_trapped"
FIGURES = Path(__file__).resolve().parent / "figures"
STEM = "residual_flux_major_axis_profile_no_rescaling_paper"


_trapz = getattr(np, "trapezoid", None) or np.trapz


def main() -> None:
    data = np.load(MAPS / "figure2_2d_emission.npz", allow_pickle=False)
    summary = json.loads((MAPS / "summary.json").read_text(encoding="utf-8"))
    alpha_post = json.loads((ALPHA_RUN / "summary.json").read_text(encoding="utf-8"))
    alpha = float(alpha_post["posterior"]["alpha"]["median"])
    alpha_q16 = float(alpha_post["posterior"]["alpha"]["q16"])
    alpha_q84 = float(alpha_post["posterior"]["alpha"]["q84"])
    x = np.asarray(data["transverse_arcsec"], dtype=float)
    y = np.asarray(data["projected_polar_arcsec"], dtype=float)
    observed = np.asarray(data["observed_reprojected_jy_arcsec2"], dtype=float)
    footprint = np.asarray(data["observed_footprint"], dtype=bool)
    area1 = np.asarray(data["area1_jy_arcsec2"], dtype=float)
    area2 = np.asarray(data["area2_jy_arcsec2"], dtype=float)
    dx = float(abs(x[1] - x[0]))
    dy = float(abs(y[1] - y[0]))

    observed = np.where(footprint, observed, np.nan)
    fill = float(np.nanmedian(observed))
    observed = np.where(
        np.isfinite(observed),
        gaussian_smooth(np.where(np.isfinite(observed), observed, fill), 1.0),
        np.nan,
    )
    obs_profile = np.nansum(np.where(np.isfinite(observed), observed, 0.0), axis=1) * dx
    a1_profile = np.sum(area1, axis=1) * dx
    a2_profile = np.sum(area2, axis=1) * dx
    good = (np.sum(area1 + area2, axis=1) > 0.0) & np.isfinite(obs_profile)
    y, obs_profile, a1_profile, a2_profile = (
        y[good], obs_profile[good], a1_profile[good], a2_profile[good]
    )

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIX Two Text", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10.0, "axes.labelsize": 10.5, "legend.fontsize": 8.5,
        "xtick.labelsize": 9.0, "ytick.labelsize": 9.0, "axes.linewidth": 0.8,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True, "savefig.bbox": "tight",
    })
    fig, ax = plt.subplots(figsize=(7.15, 4.45), constrained_layout=True)
    ax.plot(y, obs_profile, color="black", lw=1.75, label="Observed")
    ax.plot(y, a1_profile, color="0.28", lw=1.4, ls="--", label="Area 1-normalized model")
    ax.plot(y, a2_profile, color="0.55", lw=1.55, ls="-.", label="Area 2-normalized model")
    mix_profile = alpha * a1_profile + (1.0 - alpha) * a2_profile
    ax.plot(y, mix_profile, color="black", lw=1.4, ls=(0, (1.2, 1.4)),
            label=rf"$\alpha$ mixture, $\alpha={alpha:.2f}$")
    ax.axvline(0.0, color="0.35", lw=0.75, ls=":")
    ax.set_xlim(float(np.nanmin(y)), float(np.nanmax(y)))
    ax.set_ylim(bottom=0.0)
    ax.set_xlabel("Offset along the major axis (arcsec)")
    ax.set_ylabel(r"Minor-axis-integrated $18\,\mu$m flux (Jy arcsec$^{-1}$)")
    ax.minorticks_on()
    ax.legend(loc="upper right", frameon=False)
    for suffix in ("png", "pdf"):
        fig.savefig(FIGURES / f"{STEM}.{suffix}", dpi=600, facecolor="white")

    integral = {
        "observed_jy": float(_trapz(obs_profile, y)),
        "area1_jy": float(_trapz(a1_profile, y)),
        "area2_jy": float(_trapz(a2_profile, y)),
    }
    def resid(a: float) -> float:
        return float(_trapz(obs_profile - (a * a1_profile + (1 - a) * a2_profile), y))
    integral["alpha"] = alpha
    integral["alpha_mixture_jy"] = float(_trapz(mix_profile, y))
    integral["I_resid_obs_minus_mixture_jy"] = resid(alpha)
    integral["I_resid_at_alpha_q16_jy"] = resid(alpha_q16)
    integral["I_resid_at_alpha_q84_jy"] = resid(alpha_q84)
    integral["I_resid_over_observed"] = resid(alpha) / integral["observed_jy"]
    pos = np.clip(obs_profile - mix_profile, 0.0, None)
    integral["positive_part_only_jy"] = float(_trapz(pos, y))
    integral["alpha_mixture_fraction"] = integral["alpha_mixture_jy"] / integral["observed_jy"]
    integral["area1_fraction"] = integral["area1_jy"] / integral["observed_jy"]
    integral["area2_fraction"] = integral["area2_jy"] / integral["observed_jy"]
    payload = {
        "author": "Claude (Anthropic), 2026-11-16",
        "script": "publication_code/results/claude_reff/paper_style/make_figure6_paper.py",
        "maps": str(MAPS.relative_to(ROOT)),
        "representative_posterior_index": summary.get("representative_posterior_index"),
        "global_calibration_amplitude": summary.get("global_calibration_amplitude"),
        "area1_anchor_temperatures_K": [summary["area1"]["temperature_reference_dense_K"],
                                         summary["area1"]["temperature_reference_rare_K"]],
        "profile_integrals": integral,
        "any_post_fit_rescaling": False,
        "beta": 0.0,
        "saved_stem": STEM,
    }
    (FIGURES / "figure6_paper_metadata.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
