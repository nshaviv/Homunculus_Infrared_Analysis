#!/usr/bin/env python3
"""Fit a beta=0 mixture of the Area-1- and Area-2-anchored spectra.

The two whole-nebula spectra are kept unchanged.  The fitted model is

    F_mix(lambda) = alpha F_Area1(lambda)
                    + (1-alpha) F_Area2(lambda),

with 0 <= alpha <= 1.  The fit uses equal weight per logarithmic wavelength
interval because the digitized ISO curve is not sampled uniformly and has no
independent point-by-point covariance table.

Two results are reported:

1. the unconstrained minimum-RMS logarithmic fit;
2. the best fit subject to F_mix <= F_observed over the selected constraint
   band.  The second version is the appropriate input for a later non-negative
   additive hidden-component calculation.

The corresponding mass is calculated exactly as requested,

    M_mix = alpha M_Area1 + (1-alpha) M_Area2,

sample by sample from the joint posterior.  This interpretation is conditional
on alpha representing a fraction of the nebula occupied by the two modeled
regimes, rather than merely a phenomenological spectral weight.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar

import build_universal_fraction_whole_nebula_flux as universal
import build_whole_nebula_products as whole
import two_phase_aligned as physical_model
from project_paths import (
    HIDDEN_COMPONENT_RESULTS,
    OBSERVED_DATA_DIR,
    RESULTS_ROOT,
    TWO_PHASE_RESULTS,
    WHOLE_NEBULA_RESULTS,
)


DEFAULT_ISO_RESULTS = WHOLE_NEBULA_RESULTS / "iso_nominal_aperture_beta0"
DEFAULT_OUTPUT = RESULTS_ROOT / "heterogeneous_alpha_beta0"
DEFAULT_PARAMETER_FILE = (
    WHOLE_NEBULA_RESULTS
    / "parameters"
    / "beta_p0p00"
    / "parameter_summary.csv"
)
DEFAULT_POSTERIOR_FILE = TWO_PHASE_RESULTS / "posterior_samples.npz"
DEFAULT_OBSERVED_SPECTRUM = OBSERVED_DATA_DIR / "homunculus_obs_flux_cgs.csv"


def positive_log_interpolate(
    wavelength: np.ndarray,
    values: np.ndarray,
    requested: np.ndarray,
) -> np.ndarray:
    """Interpolate a positive spectrum in log wavelength and log flux."""
    valid = (
        np.isfinite(wavelength)
        & np.isfinite(values)
        & (wavelength > 0.0)
        & (values > 0.0)
    )
    if np.count_nonzero(valid) < 2:
        raise ValueError("A positive spectrum requires at least two samples.")
    x = np.asarray(wavelength[valid], dtype=float)
    y = np.asarray(values[valid], dtype=float)
    order = np.argsort(x)
    return np.exp(
        np.interp(
            np.log(requested),
            np.log(x[order]),
            np.log(y[order]),
        )
    )


def mixture(alpha: float, area1: np.ndarray, area2: np.ndarray) -> np.ndarray:
    return alpha * area1 + (1.0 - alpha) * area2


def feasible_alpha_interval(
    observed: np.ndarray,
    area1: np.ndarray,
    area2: np.ndarray,
) -> tuple[float, float]:
    """Return alpha bounds for which the mixture never exceeds observed."""
    lower = 0.0
    upper = 1.0
    for obs, first, second in zip(observed, area1, area2):
        difference = first - second
        if np.isclose(difference, 0.0, rtol=0.0, atol=1.0e-14):
            if second > obs:
                raise ValueError("No alpha can remove a common model excess.")
            continue
        boundary = (obs - second) / difference
        if difference < 0.0:
            lower = max(lower, float(boundary))
        else:
            upper = min(upper, float(boundary))
    lower = max(0.0, lower)
    upper = min(1.0, upper)
    if lower > upper:
        raise ValueError("No alpha in [0,1] satisfies the additive constraint.")
    return lower, upper


def fit_alpha(
    observed_wavelength: np.ndarray,
    observed_flux: np.ndarray,
    model_wavelength: np.ndarray,
    area1_flux: np.ndarray,
    area2_flux: np.ndarray,
    fit_min_micron: float,
    fit_max_micron: float,
    constraint_min_micron: float,
    constraint_max_micron: float,
) -> dict[str, float]:
    """Fit unconstrained and additive-compatible alpha values."""
    fit_wavelength = np.geomspace(fit_min_micron, fit_max_micron, 256)
    fit_observed = positive_log_interpolate(
        observed_wavelength, observed_flux, fit_wavelength
    )
    fit_area1 = positive_log_interpolate(
        model_wavelength, area1_flux, fit_wavelength
    )
    fit_area2 = positive_log_interpolate(
        model_wavelength, area2_flux, fit_wavelength
    )

    def objective(alpha: float) -> float:
        predicted = mixture(alpha, fit_area1, fit_area2)
        return float(np.sqrt(np.mean(np.log(predicted / fit_observed) ** 2)))

    free = minimize_scalar(
        objective,
        bounds=(0.0, 1.0),
        method="bounded",
        options={"xatol": 1.0e-13},
    )

    constraint_mask = (
        (observed_wavelength >= constraint_min_micron)
        & (observed_wavelength <= constraint_max_micron)
    )
    constraint_area1 = positive_log_interpolate(
        model_wavelength,
        area1_flux,
        observed_wavelength[constraint_mask],
    )
    constraint_area2 = positive_log_interpolate(
        model_wavelength,
        area2_flux,
        observed_wavelength[constraint_mask],
    )
    constraint_observed = observed_flux[constraint_mask]
    lower, upper = feasible_alpha_interval(
        constraint_observed, constraint_area1, constraint_area2
    )
    constrained = minimize_scalar(
        objective,
        bounds=(lower, upper),
        method="bounded",
        options={"xatol": 1.0e-13},
    )
    # A bounded optimizer may stop infinitesimally below the exact feasible
    # boundary.  Clamp to the closed interval before validating the sign.
    constrained_alpha = min(upper, max(lower, float(constrained.x)))

    return {
        "alpha_unconstrained": float(free.x),
        "rms_log_unconstrained": float(free.fun),
        "alpha_additive_feasible": constrained_alpha,
        "rms_log_additive_feasible": objective(constrained_alpha),
        "feasible_alpha_min": lower,
        "feasible_alpha_max": upper,
    }


def posterior_mass_summary(
    posterior_path: Path,
    alpha_values: dict[str, float],
) -> list[dict[str, float | str]]:
    """Propagate the existing joint posterior through the requested mixture."""
    with np.load(posterior_path, allow_pickle=False) as archive:
        samples = np.asarray(archive["samples"], dtype=float)
    mass = physical_model.calculate_mass_arrays(samples)
    conversion = physical_model.base.TOTAL_TO_DUST_FACTOR
    area1 = conversion * mass["dust_corrected_1"]
    area2 = conversion * mass["dust_corrected_2_front"]

    rows: list[dict[str, float | str]] = []
    for label, alpha in alpha_values.items():
        values = alpha * area1 + (1.0 - alpha) * area2
        q16, median, q84 = np.percentile(values, [16.0, 50.0, 84.0])
        rows.append(
            {
                "solution": label,
                "alpha": alpha,
                "posterior_q16_total_mass_Msun": float(q16),
                "posterior_median_total_mass_Msun": float(median),
                "posterior_q84_total_mass_Msun": float(q84),
            }
        )
    return rows


def write_dict_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_figure(
    output: Path,
    wavelength: np.ndarray,
    observed: np.ndarray,
    area1: np.ndarray,
    area2: np.ndarray,
    alpha_free: float,
    alpha_feasible: float,
) -> None:
    mixed_free = mixture(alpha_free, area1, area2)
    mixed_feasible = mixture(alpha_feasible, area1, area2)

    figure, (spectrum_axis, ratio_axis) = plt.subplots(
        2,
        1,
        figsize=(9.2, 7.2),
        sharex=True,
        gridspec_kw={"height_ratios": [3.1, 1.0]},
        constrained_layout=True,
    )
    spectrum_axis.loglog(wavelength, observed, color="black", lw=2.3, label="Observed ISO spectrum")
    spectrum_axis.loglog(wavelength, area1, color="0.55", lw=1.2, ls=":", label="Area 1 anchor")
    spectrum_axis.loglog(wavelength, area2, color="0.55", lw=1.2, ls="--", label="Area 2 anchor")
    spectrum_axis.loglog(
        wavelength,
        mixed_free,
        color="#126782",
        lw=2.0,
        label=rf"Unconstrained fit: $\alpha={alpha_free:.3f}$",
    )
    spectrum_axis.loglog(
        wavelength,
        mixed_feasible,
        color="#c65d21",
        lw=2.2,
        label=rf"Additive-compatible fit: $\alpha={alpha_feasible:.3f}$",
    )
    spectrum_axis.set_ylabel(r"Flux density $F_\nu$ (Jy)")
    spectrum_axis.set_title(r"Heterogeneous whole-nebula baseline; fixed $\beta=0$")
    spectrum_axis.grid(alpha=0.18, which="both")
    spectrum_axis.legend(frameon=False, fontsize=9, ncol=2)

    ratio_axis.semilogx(
        wavelength,
        mixed_free / observed,
        color="#126782",
        lw=1.8,
    )
    ratio_axis.semilogx(
        wavelength,
        mixed_feasible / observed,
        color="#c65d21",
        lw=2.0,
    )
    ratio_axis.axhline(1.0, color="black", lw=1.0)
    ratio_axis.fill_between(
        wavelength,
        0.0,
        1.0,
        color="0.92",
        zorder=-2,
        label="Positive additive residual",
    )
    ratio_axis.set(
        xlabel=r"Wavelength ($\mu$m)",
        ylabel="Model / observed",
        xlim=(5.0, 100.0),
        ylim=(0.0, 1.9),
    )
    ratio_axis.grid(alpha=0.18, which="both")

    figure.savefig(output / "heterogeneous_alpha_fit.png", dpi=260)
    figure.savefig(output / "heterogeneous_alpha_fit.pdf")
    plt.close(figure)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-min-micron", type=float, default=5.0)
    parser.add_argument("--fit-max-micron", type=float, default=45.2)
    parser.add_argument("--constraint-min-micron", type=float, default=5.0)
    parser.add_argument("--constraint-max-micron", type=float, default=50.0)
    parser.add_argument("--iso-results", type=Path, default=DEFAULT_ISO_RESULTS)
    parser.add_argument("--parameter-file", type=Path, default=DEFAULT_PARAMETER_FILE)
    parser.add_argument("--posterior-file", type=Path, default=DEFAULT_POSTERIOR_FILE)
    parser.add_argument("--observed-spectrum", type=Path, default=DEFAULT_OBSERVED_SPECTRUM)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    model_table = np.genfromtxt(
        args.iso_results / "nominal_iso_spectrum.csv",
        delimiter=",",
        names=True,
        encoding="utf-8",
    )
    observed_table = np.genfromtxt(
        args.iso_results / "nominal_iso_spectrum_at_observed_wavelengths.csv",
        delimiter=",",
        names=True,
        encoding="utf-8",
    )
    model_wavelength = np.asarray(model_table["wavelength_micron"], dtype=float)
    area1_model = np.asarray(model_table["area1_nominal_iso_flux_jy"], dtype=float)
    area2_model = np.asarray(model_table["area2_nominal_iso_flux_jy"], dtype=float)
    observed_wavelength = np.asarray(observed_table["wavelength_micron"], dtype=float)
    observed_flux = np.asarray(observed_table["observed_iso_flux_jy"], dtype=float)

    fitted = fit_alpha(
        observed_wavelength,
        observed_flux,
        model_wavelength,
        area1_model,
        area2_model,
        args.fit_min_micron,
        args.fit_max_micron,
        args.constraint_min_micron,
        args.constraint_max_micron,
    )
    alpha_values = {
        "unconstrained_log_RMS": fitted["alpha_unconstrained"],
        "additive_feasible": fitted["alpha_additive_feasible"],
    }
    mass_rows = posterior_mass_summary(args.posterior_file, alpha_values)
    write_dict_rows(output / "mixed_mass_summary.csv", mass_rows)

    observed_on_model = positive_log_interpolate(
        observed_wavelength, observed_flux, model_wavelength
    )
    mixed_free = mixture(
        fitted["alpha_unconstrained"], area1_model, area2_model
    )
    mixed_feasible = mixture(
        fitted["alpha_additive_feasible"], area1_model, area2_model
    )
    spectrum_rows = [
        {
            "wavelength_micron": float(wave),
            "observed_iso_flux_jy": float(obs),
            "area1_nominal_iso_flux_jy": float(first),
            "area2_nominal_iso_flux_jy": float(second),
            "unconstrained_mixed_flux_jy": float(free),
            "additive_feasible_mixed_flux_jy": float(feasible),
        }
        for wave, obs, first, second, free, feasible in zip(
            model_wavelength,
            observed_on_model,
            area1_model,
            area2_model,
            mixed_free,
            mixed_feasible,
        )
        if 5.0 <= wave <= 100.0
    ]
    write_dict_rows(output / "mixed_spectrum.csv", spectrum_rows)

    # Prepare the next-stage hidden-component input, but do not fit that
    # component here.  The user can inspect and approve the alpha graph first.
    theta = whole.read_parameter_vector(args.parameter_file, "maximum_posterior")
    universal.configure_temperature_beta(0.0)
    state = physical_model.derive_state(theta)
    in_hidden_range = (model_wavelength >= 5.0) & (model_wavelength <= 100.0)
    hidden_wavelength = model_wavelength[in_hidden_range]
    hidden_kappa = physical_model.powerlaw_mixed_kappa(
        state["p_size"],
        state["a_dense_2_front"],
        hidden_wavelength,
        state["corundum_2"],
    )
    hidden_rows = [
        {
            "wavelength_micron": float(wave),
            "observed_flux_Jy": float(obs),
            "baseline_flux_Jy": float(base),
            "kappa_cm2_g_dust": float(kappa),
        }
        for wave, obs, base, kappa in zip(
            hidden_wavelength,
            observed_on_model[in_hidden_range],
            mixed_feasible[in_hidden_range],
            hidden_kappa,
        )
    ]
    write_dict_rows(output / "hidden_component_input_beta0.csv", hidden_rows)

    plot_keep = (
        (model_wavelength >= 5.0)
        & (model_wavelength <= 100.0)
        & np.isfinite(area1_model)
        & np.isfinite(area2_model)
    )
    make_figure(
        output,
        model_wavelength[plot_keep],
        observed_on_model[plot_keep],
        area1_model[plot_keep],
        area2_model[plot_keep],
        fitted["alpha_unconstrained"],
        fitted["alpha_additive_feasible"],
    )

    constraint_mask = (
        (observed_wavelength >= args.constraint_min_micron)
        & (observed_wavelength <= args.constraint_max_micron)
    )
    constrained_at_data = mixture(
        fitted["alpha_additive_feasible"],
        positive_log_interpolate(
            model_wavelength, area1_model, observed_wavelength[constraint_mask]
        ),
        positive_log_interpolate(
            model_wavelength, area2_model, observed_wavelength[constraint_mask]
        ),
    )
    maximum_ratio = float(
        np.max(constrained_at_data / observed_flux[constraint_mask])
    )
    if maximum_ratio > 1.0 + 5.0e-12:
        raise RuntimeError("The additive-compatible baseline still overshoots.")

    summary = {
        "status": "beta=0 heterogeneous baseline diagnostic",
        "alpha_definition": "alpha*Area1 + (1-alpha)*Area2",
        "fit_metric": "RMS logarithmic flux residual with equal weight per log wavelength",
        "fit_band_micron": [args.fit_min_micron, args.fit_max_micron],
        "additive_constraint_band_micron": [
            args.constraint_min_micron,
            args.constraint_max_micron,
        ],
        **fitted,
        "maximum_additive_baseline_over_observed_in_constraint_band": maximum_ratio,
        "mass_interpretation": "conditional alpha-weighted combination of correlated joint-posterior masses",
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    print(json.dumps(summary, indent=2))
    for row in mass_rows:
        print(
            f"{row['solution']}: M={row['posterior_median_total_mass_Msun']:.6f} "
            f"(-{row['posterior_median_total_mass_Msun']-row['posterior_q16_total_mass_Msun']:.6f}, "
            f"+{row['posterior_q84_total_mass_Msun']-row['posterior_median_total_mass_Msun']:.6f}) Msun"
        )
    print(output / "heterogeneous_alpha_fit.png")


if __name__ == "__main__":
    main()
