#!/usr/bin/env python3
"""Scan alpha and hidden temperature with the depth-resolved screen.

This is a controlled diagnostic on one actual posterior-representative draw.
For every (alpha, T_hidden) pair, the Area-1/Area-2 mixture is reconstructed,
the intrinsic hidden spectrum is recalculated, the depth-dependent foreground
temperature is solved, and the common hidden/screen area is adjusted for exact
100-micron closure.  Foreground and hidden optical depths are not changed.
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
OUTPUT_RESULTS = ROOT / "results" / "figure8_alpha_temperature_gradient_scan"
FIGURE_PDF = ROOT / "figures" / "figure8_alpha_temperature_gradient_scan.pdf"
FIGURE_PNG = ROOT / "figures" / "figure8_alpha_temperature_gradient_scan.png"

ALPHA_VALUES = np.round(np.arange(0.620, 0.691, 0.005), 3)
TEMPERATURE_VALUES_K = np.arange(800.0, 1501.0, 100.0)
DEPTH_ZONES = 24
ANGLES = 3


def log_rms(
    wavelength: np.ndarray,
    model: np.ndarray,
    observed: np.ndarray,
    lower: float,
    upper: float,
) -> float:
    keep = (wavelength >= lower) & (wavelength <= upper)
    return float(np.sqrt(np.mean(np.log(model[keep] / observed[keep]) ** 2)))


def maximum_fractional_residual(
    wavelength: np.ndarray,
    model: np.ndarray,
    observed: np.ndarray,
    lower: float,
    upper: float,
) -> float:
    keep = (wavelength >= lower) & (wavelength <= upper)
    return float(np.max(np.abs(model[keep] / observed[keep] - 1.0)))


def ratio_at(
    wavelength: np.ndarray,
    model: np.ndarray,
    observed: np.ndarray,
    requested: float,
) -> float:
    ratio = model / observed
    return float(np.exp(np.interp(np.log(requested), np.log(wavelength), np.log(ratio))))


def hidden_flux_at_reference_area(
    state: dict[str, float],
    wavelength: np.ndarray,
    area_arcsec2: float,
    tau_foreground_100: float,
    temperature_K: float,
    tau_hidden_100: float = heating.TAU_HIDDEN_100,
) -> np.ndarray:
    kappa = physical.build_kappas(state, wavelength, wavelength)["dense_2_front"]
    kappa_100 = float(np.exp(np.interp(np.log(100.0), np.log(wavelength), np.log(kappa))))
    tau_hidden = tau_hidden_100 * kappa / kappa_100
    tau_foreground = tau_foreground_100 * kappa / kappa_100
    return (
        area_arcsec2
        * heating.ARCSEC2_SR
        * heating.planck_nu(wavelength, temperature_K)
        * (-np.expm1(-tau_hidden))
        * np.exp(-tau_foreground)
        / heating.JY_CGS
    )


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
    locations = np.flatnonzero(
        np.asarray(accepted["posterior_index"], dtype=int)
        == representative_posterior_index
    )
    if len(locations) != 1:
        raise RuntimeError("Representative posterior draw is not uniquely retained.")
    retained_index = int(locations[0])

    wavelength = np.asarray(accepted["wavelength_micron"], dtype=float)
    observed = np.asarray(accepted["observed_flux_jy"], dtype=float)
    area1 = np.asarray(accepted["area1"], dtype=float)[retained_index]
    area2 = np.asarray(accepted["area2"], dtype=float)[retained_index]
    accepted_hidden = np.asarray(accepted["hidden"], dtype=float)[retained_index]
    reference_area = float(accepted["area_arcsec2"][retained_index])
    reference_mass = float(accepted["hidden_total_mass"][retained_index])
    tau_foreground_100 = float(
        accepted["tau_foreground_100"][retained_index]
    )
    sample = all_samples[representative_posterior_index]
    state = physical.derive_state(sample[:10])

    reconstructed_800 = hidden_flux_at_reference_area(
        state,
        wavelength,
        reference_area,
        tau_foreground_100,
        800.0,
    )
    positive = accepted_hidden > 1.0e-8 * np.max(accepted_hidden)
    reconstruction_error = float(
        np.max(
            np.abs(reconstructed_800[positive] / accepted_hidden[positive] - 1.0)
        )
    )
    if reconstruction_error > 2.0e-3:
        raise RuntimeError(
            f"The reconstructed 800-K hidden spectrum differs by {reconstruction_error:.3g}."
        )

    records: list[dict[str, float]] = []
    spectra: list[np.ndarray] = []
    components: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    total_states = len(ALPHA_VALUES) * len(TEMPERATURE_VALUES_K)
    completed = 0
    for temperature in TEMPERATURE_VALUES_K:
        hidden_reference = hidden_flux_at_reference_area(
            state,
            wavelength,
            reference_area,
            tau_foreground_100,
            float(temperature),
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
                hidden_temperature_K=float(temperature),
            )
            total = np.asarray(result["total"], dtype=float)
            hidden = np.asarray(result["hidden"], dtype=float)
            screen = np.asarray(result["screen_increment"], dtype=float)
            record = {
                "alpha": float(alpha),
                "hidden_temperature_K": float(temperature),
                "area_scale": float(result["area_scale"]),
                "area_arcsec2": float(result["area_arcsec2"]),
                "conditional_mass_Msun": float(result["mass_Msun"]),
                "hidden_facing_temperature_K": float(
                    result["temperature_inner_K"]
                ),
                "observer_facing_temperature_K": float(
                    result["temperature_outer_K"]
                ),
                "rms_log_5_18": log_rms(
                    wavelength, total, observed, 5.0, 18.0
                ),
                "max_fractional_5_18": maximum_fractional_residual(
                    wavelength, total, observed, 5.0, 18.0
                ),
                "rms_log_30_60": log_rms(
                    wavelength, total, observed, 30.0, 60.0
                ),
                "rms_log_5_100": log_rms(
                    wavelength, total, observed, 5.0, 100.0
                ),
                "ratio_8p66": ratio_at(
                    wavelength, total, observed, 8.66
                ),
                "ratio_18": ratio_at(wavelength, total, observed, 18.0),
                "ratio_30": ratio_at(wavelength, total, observed, 30.0),
                "ratio_40": ratio_at(wavelength, total, observed, 40.0),
                "ratio_50": ratio_at(wavelength, total, observed, 50.0),
                "ratio_60": ratio_at(wavelength, total, observed, 60.0),
                "ratio_100": ratio_at(wavelength, total, observed, 100.0),
            }
            records.append(record)
            spectra.append(total)
            components.append((baseline, hidden, screen))
            completed += 1
            if completed % 20 == 0 or completed == total_states:
                print(f"completed {completed}/{total_states} scan states", flush=True)

    global_best_index = int(
        np.argmin([record["rms_log_5_100"] for record in records])
    )
    eligible = [
        index
        for index, record in enumerate(records)
        if record["rms_log_5_18"] <= 0.08
        and record["max_fractional_5_18"] <= 0.15
    ]
    if not eligible:
        raise RuntimeError("No scan state preserves the 5--18 micron spectrum.")
    constrained_best_index = min(
        eligible, key=lambda index: records[index]["rms_log_30_60"]
    )
    best = records[constrained_best_index]
    best_total = spectra[constrained_best_index]
    best_baseline, best_hidden, best_screen = components[constrained_best_index]

    with (OUTPUT_RESULTS / "alpha_temperature_scan.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    summary = {
        "status": "representative-posterior diagnostic scan",
        "representative_posterior_index": representative_posterior_index,
        "alpha_grid": [float(value) for value in ALPHA_VALUES],
        "hidden_temperature_grid_K": [
            float(value) for value in TEMPERATURE_VALUES_K
        ],
        "tau_foreground_100_fixed": tau_foreground_100,
        "tau_hidden_100_fixed": heating.TAU_HIDDEN_100,
        "hidden_800K_reconstruction_max_fractional_error": reconstruction_error,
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
              label=rf"Total, $T_h={best['hidden_temperature_K']:.0f}$ K", zorder=6)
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
