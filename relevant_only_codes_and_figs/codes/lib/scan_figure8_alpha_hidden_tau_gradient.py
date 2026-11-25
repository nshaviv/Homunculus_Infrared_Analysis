#!/usr/bin/env python3
"""Scan alpha and hidden optical depth with the layered foreground.

Reducing tau_h at 100 micron makes the 800-K source relatively brighter near
its short-wavelength energy peak while exact 100-micron closure forces a larger
projected source.  The short-wave luminosity is absorbed by the foreground and
reradiated by the depth-resolved screen.  Foreground tau remains fixed at the
accepted value; only alpha and the hidden column normalization are scanned.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np

import build_figure8_depth_resolved_foreground as layered
import build_figure8_geometric_foreground_heating as heating
import scan_figure8_alpha_hidden_temperature_gradient as helpers
import two_phase_ratio_model as physical
from make_calibrated_fit_figures import configure_style


ROOT = Path(__file__).resolve().parents[1]
INPUT_RESULTS = ROOT / "results" / "figure8_alpha_hidden_exact_lognormal"
POSTERIOR_RESULTS = (
    ROOT
    / "results"
    / "two_phase_ratio_global_calibration_3jy"
    / "exact_lognormal"
)
OUTPUT_RESULTS = ROOT / "results" / "figure8_alpha_hidden_tau_gradient_scan"
FIGURE_PDF = ROOT / "figures" / "figure8_alpha_hidden_tau_gradient_scan.pdf"
FIGURE_PNG = ROOT / "figures" / "figure8_alpha_hidden_tau_gradient_scan.png"

ALPHA_VALUES = np.round(np.arange(0.600, 0.691, 0.005), 3)
TAU_HIDDEN_VALUES = np.asarray(
    [0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70, 1.00]
)
HIDDEN_TEMPERATURE_K = 800.0
DEPTH_ZONES = 24
ANGLES = 3
M_SUN_G = 1.98847e33


def total_mass_for_reference_area(
    state: dict[str, float],
    area_arcsec2: float,
    tau_hidden_100: float,
    tau_foreground_100: float,
) -> float:
    kappa_100 = float(
        physical.build_kappas(
            state, np.asarray([100.0]), np.asarray([100.0])
        )["dense_2_front"][0]
    )
    physical_area = (
        area_arcsec2 * (heating.DISTANCE_CM * heating.ARCSEC_RAD) ** 2
    )
    dust_column = (tau_hidden_100 + tau_foreground_100) / kappa_100
    return 100.0 * dust_column * physical_area / M_SUN_G


def main() -> None:
    OUTPUT_RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURE_PDF.parent.mkdir(parents=True, exist_ok=True)

    with np.load(
        INPUT_RESULTS / "accepted_posterior_draw_products.npz",
        allow_pickle=False,
    ) as archive:
        accepted = {name: np.asarray(archive[name]) for name in archive.files}
    with np.load(
        POSTERIOR_RESULTS / "posterior_samples.npz", allow_pickle=False
    ) as archive:
        all_samples = np.asarray(archive["samples"], dtype=float)

    representative_posterior_index = int(
        accepted["representative_posterior_index"]
    )
    retained = np.flatnonzero(
        np.asarray(accepted["posterior_index"], dtype=int)
        == representative_posterior_index
    )
    if len(retained) != 1:
        raise RuntimeError("Representative posterior draw is not uniquely retained.")
    retained_index = int(retained[0])

    wavelength = np.asarray(accepted["wavelength_micron"], dtype=float)
    observed = np.asarray(accepted["observed_flux_jy"], dtype=float)
    area1 = np.asarray(accepted["area1"], dtype=float)[retained_index]
    area2 = np.asarray(accepted["area2"], dtype=float)[retained_index]
    reference_area = float(accepted["area_arcsec2"][retained_index])
    tau_foreground_100 = float(
        accepted["tau_foreground_100"][retained_index]
    )
    sample = all_samples[representative_posterior_index]
    state = physical.derive_state(sample[:10])

    records: list[dict[str, float]] = []
    spectra: list[np.ndarray] = []
    components: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    total_states = len(TAU_HIDDEN_VALUES) * len(ALPHA_VALUES)
    completed = 0
    for tau_hidden_100 in TAU_HIDDEN_VALUES:
        hidden_reference = helpers.hidden_flux_at_reference_area(
            state,
            wavelength,
            reference_area,
            tau_foreground_100,
            HIDDEN_TEMPERATURE_K,
            tau_hidden_100=float(tau_hidden_100),
        )
        reference_mass = total_mass_for_reference_area(
            state,
            reference_area,
            float(tau_hidden_100),
            tau_foreground_100,
        )
        for alpha in ALPHA_VALUES:
            baseline = alpha * area1 + (1.0 - alpha) * area2
            result = layered.solve_one_draw(
                sample,
                wavelength,
                observed,
                baseline,
                hidden_reference,
                reference_area,
                reference_mass,
                tau_foreground_100,
                DEPTH_ZONES,
                ANGLES,
                hidden_temperature_K=HIDDEN_TEMPERATURE_K,
                tau_hidden_100=float(tau_hidden_100),
            )
            total = np.asarray(result["total"], dtype=float)
            hidden = np.asarray(result["hidden"], dtype=float)
            screen = np.asarray(result["screen_increment"], dtype=float)
            records.append(
                {
                    "alpha": float(alpha),
                    "tau_hidden_100": float(tau_hidden_100),
                    "area_arcsec2": float(result["area_arcsec2"]),
                    "conditional_mass_Msun": float(result["mass_Msun"]),
                    "hidden_facing_temperature_K": float(
                        result["temperature_inner_K"]
                    ),
                    "observer_facing_temperature_K": float(
                        result["temperature_outer_K"]
                    ),
                    "rms_log_5_18": helpers.log_rms(
                        wavelength, total, observed, 5.0, 18.0
                    ),
                    "max_fractional_5_18": helpers.maximum_fractional_residual(
                        wavelength, total, observed, 5.0, 18.0
                    ),
                    "rms_log_30_60": helpers.log_rms(
                        wavelength, total, observed, 30.0, 60.0
                    ),
                    "rms_log_5_100": helpers.log_rms(
                        wavelength, total, observed, 5.0, 100.0
                    ),
                    "ratio_8p66": helpers.ratio_at(
                        wavelength, total, observed, 8.66
                    ),
                    "ratio_18": helpers.ratio_at(
                        wavelength, total, observed, 18.0
                    ),
                    "ratio_30": helpers.ratio_at(
                        wavelength, total, observed, 30.0
                    ),
                    "ratio_40": helpers.ratio_at(
                        wavelength, total, observed, 40.0
                    ),
                    "ratio_50": helpers.ratio_at(
                        wavelength, total, observed, 50.0
                    ),
                    "ratio_60": helpers.ratio_at(
                        wavelength, total, observed, 60.0
                    ),
                    "ratio_100": helpers.ratio_at(
                        wavelength, total, observed, 100.0
                    ),
                }
            )
            spectra.append(total)
            components.append((baseline, hidden, screen))
            completed += 1
            if completed % 25 == 0 or completed == total_states:
                print(f"completed {completed}/{total_states} scan states", flush=True)

    eligible = [
        index
        for index, record in enumerate(records)
        if record["rms_log_5_18"] <= 0.08
        and record["max_fractional_5_18"] <= 0.15
    ]
    if not eligible:
        raise RuntimeError("No state preserves the 5--18 micron spectrum.")
    constrained_best_index = min(
        eligible, key=lambda index: records[index]["rms_log_30_60"]
    )
    global_best_index = int(
        np.argmin([record["rms_log_5_100"] for record in records])
    )
    best = records[constrained_best_index]
    best_total = spectra[constrained_best_index]
    best_baseline, best_hidden, best_screen = components[constrained_best_index]

    with (OUTPUT_RESULTS / "alpha_hidden_tau_scan.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    summary = {
        "status": "representative-posterior alpha/hidden-tau diagnostic",
        "representative_posterior_index": representative_posterior_index,
        "hidden_temperature_K_fixed": HIDDEN_TEMPERATURE_K,
        "tau_foreground_100_fixed": tau_foreground_100,
        "selection_rule": (
            "minimum 30--60 micron RMS log residual among states with "
            "5--18 micron RMS <=0.08 and maximum fractional residual <=0.15"
        ),
        "constrained_best": best,
        "unconstrained_global_best": records[global_best_index],
    }
    (OUTPUT_RESULTS / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    np.savez_compressed(
        OUTPUT_RESULTS / "best_spectrum.npz",
        wavelength_micron=wavelength,
        observed_flux_jy=observed,
        baseline_jy=best_baseline,
        hidden_jy=best_hidden,
        screen_heating_jy=best_screen,
        total_jy=best_total,
    )

    configure_style()
    figure, axis = plt.subplots(figsize=(7.25, 4.25))
    axis.plot(wavelength, observed, color="black", lw=1.75,
              label="Observed spectrum", zorder=7)
    axis.plot(wavelength, best_baseline, color="#2f6473", lw=1.35,
              ls=(0, (5.0, 2.4)), label=rf"$\alpha={best['alpha']:.3f}$ mixture")
    axis.plot(wavelength, best_hidden, color="#d17a35", lw=1.15,
              ls=(0, (1.3, 2.0)), label="Transmitted hidden component")
    axis.plot(wavelength, best_screen, color="#6c4c93", lw=1.15,
              ls=(0, (4.0, 2.0)), label="Depth-resolved foreground heating")
    axis.plot(wavelength, best_total, color="#a33a32", lw=1.8,
              label=rf"Total, $\tau_{{h,100}}={best['tau_hidden_100']:.2f}$",
              zorder=6)
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlim(5.0, 100.0)
    axis.set_ylim(1.0e2, 1.1e5)
    axis.set_xlabel(r"Wavelength, $\lambda$ [$\mu$m]")
    axis.set_ylabel(r"$F_\nu$ [Jy]")
    axis.xaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,)))
    axis.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2.0, 10.0)))
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.tick_params(direction="in", which="both", top=True, right=True)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, 1.25), ncol=2,
                frameon=False, fontsize=8.0, handlelength=2.5, columnspacing=1.0)
    figure.subplots_adjust(left=0.105, right=0.99, bottom=0.13, top=0.77)
    figure.savefig(FIGURE_PDF, bbox_inches="tight", pad_inches=0.025)
    figure.savefig(FIGURE_PNG, dpi=450, bbox_inches="tight", pad_inches=0.025)
    plt.close(figure)

    print(json.dumps(summary, indent=2))
    print(FIGURE_PNG)


if __name__ == "__main__":
    main()
