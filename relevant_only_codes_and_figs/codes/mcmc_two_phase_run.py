#!/usr/bin/env python3
"""Run the 3-Jy, globally calibrated identifiable two-phase MCMC."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import warnings
from datetime import datetime, timezone
from pathlib import Path


os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "eta_car_calibration_matplotlib_cache"),
)

import emcee  # noqa: E402
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import two_phase_ratio_global_calibration_model as model  # noqa: E402
from project_paths import RESULTS_ROOT  # noqa: E402
from run_two_phase_ratio_validation import (  # noqa: E402
    sha256,
    split_rhat,
    write_csv,
    write_json,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = (
    RESULTS_ROOT / "two_phase_ratio_global_calibration_3jy" / "primary"
)
SMITH_PDF = (
    PACKAGE_ROOT.parent
    / "Infrared-three-colors-from-Smith"
    / "Smith-Homonculus-mass-2003.pdf"
)


def chain_diagnostics(raw_chain, acceptance_fraction, burn):
    post_chain = np.asarray(raw_chain[burn:], dtype=float)
    number_post_steps, number_walkers, _ = post_chain.shape
    warning_text = None
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tau = np.asarray(
                emcee.autocorr.integrated_time(
                    post_chain, tol=0, quiet=True
                ),
                dtype=float,
            )
            if caught:
                warning_text = "; ".join(str(item.message) for item in caught)
    except Exception as error:
        tau = np.full(len(model.PARAMETER_NAMES), np.nan)
        warning_text = f"{type(error).__name__}: {error}"
    ess = np.divide(
        number_post_steps * number_walkers,
        tau,
        out=np.full_like(tau, np.nan),
        where=np.isfinite(tau) & (tau > 0.0),
    )
    steps_per_tau = np.divide(
        number_post_steps,
        tau,
        out=np.full_like(tau, np.nan),
        where=np.isfinite(tau) & (tau > 0.0),
    )
    rhat = split_rhat(post_chain)
    rows = list(
        zip(model.PARAMETER_NAMES, tau, ess, steps_per_tau, rhat)
    )
    summary = {
        "acceptance_fraction_mean": float(np.mean(acceptance_fraction)),
        "acceptance_fraction_median": float(np.median(acceptance_fraction)),
        "acceptance_fraction_minimum": float(np.min(acceptance_fraction)),
        "acceptance_fraction_maximum": float(np.max(acceptance_fraction)),
        "post_burn_steps_per_walker": int(number_post_steps),
        "number_walkers": int(number_walkers),
        "autocorrelation_estimation_warning": warning_text,
        "autocorrelation_time_steps": tau.tolist(),
        "effective_sample_size_estimate": ess.tolist(),
        "post_burn_steps_per_tau": steps_per_tau.tolist(),
        "walker_split_rhat_heuristic": rhat.tolist(),
        "tau_based_stopping_rule_used": False,
    }
    return summary, rows


def prediction_log10(theta, area1_data, area2_data):
    flux_1, flux_2, _, _ = model.evaluate_models(
        theta, area1_data[0], area2_data[0]
    )
    return np.log10(np.concatenate([flux_1, flux_2]))


def numerical_prediction_jacobian(theta, samples, area1_data, area2_data):
    posterior_scale = np.std(samples, axis=0, ddof=1)
    fallback_scale = np.asarray(
        [1.0, 1.0, 0.1, 0.1, 0.5, 0.2, 0.1, 0.1, 0.1, 0.001, 0.05]
    )
    posterior_scale = np.where(
        np.isfinite(posterior_scale) & (posterior_scale > 0.0),
        posterior_scale,
        fallback_scale,
    )
    base_steps = np.asarray(
        [
            0.02, 0.02, 2.0e-4, 2.0e-4, 5.0e-4, 2.0e-4,
            2.0e-4, 2.0e-4, 2.0e-4, 2.0e-6, 1.0e-5,
        ]
    )
    log_error = np.concatenate(
        [
            model.exact_sigma_log10(area1_data[1], area1_data[2]),
            model.exact_sigma_log10(area2_data[1], area2_data[2]),
        ]
    )
    trials = []
    chosen_jacobian = None
    chosen_scaled = None
    for factor in (0.5, 1.0, 2.0):
        jacobian = np.empty((len(log_error), len(theta)))
        for index, base_step in enumerate(base_steps):
            step = factor * base_step
            plus = np.asarray(theta, dtype=float).copy()
            minus = np.asarray(theta, dtype=float).copy()
            plus[index] += step
            minus[index] -= step
            jacobian[:, index] = (
                prediction_log10(plus, area1_data, area2_data)
                - prediction_log10(minus, area1_data, area2_data)
            ) / (2.0 * step)
        scaled = jacobian * posterior_scale[None, :] / log_error[:, None]
        singular_values = np.linalg.svd(scaled, compute_uv=False)
        tolerance = (
            max(scaled.shape) * np.finfo(float).eps * singular_values[0]
        )
        rank = int(np.sum(singular_values > tolerance))
        trials.append(
            {
                "finite_difference_step_factor": factor,
                "rank": rank,
                "singular_values": singular_values.tolist(),
                "matrix_rank_tolerance": float(tolerance),
            }
        )
        if factor == 1.0:
            chosen_jacobian = jacobian
            chosen_scaled = scaled
    singular_values = np.linalg.svd(chosen_scaled, compute_uv=False)
    tolerance = (
        max(chosen_scaled.shape) * np.finfo(float).eps * singular_values[0]
    )
    rank = int(np.sum(singular_values > tolerance))
    summary = {
        "prediction_space": "log10 calibrated flux, whitened by adopted log-flux errors",
        "parameter_column_scaling": "posterior standard deviation",
        "rank": rank,
        "number_predictions": int(chosen_scaled.shape[0]),
        "number_parameters": int(chosen_scaled.shape[1]),
        "ordinary_residual_degrees_of_freedom": int(
            chosen_scaled.shape[0] - rank
        ),
        "singular_values": singular_values.tolist(),
        "condition_number": float(singular_values[0] / singular_values[-1]),
        "matrix_rank_tolerance": float(tolerance),
        "posterior_parameter_scale": posterior_scale.tolist(),
        "finite_difference_base_steps": base_steps.tolist(),
        "step_sensitivity_trials": trials,
    }
    return summary, chosen_jacobian, chosen_scaled


def posterior_predictive(samples, area1_data, area2_data, args):
    generator = np.random.default_rng(args.seed + 104729)
    number_draws = min(args.predictive_draws, len(samples))
    selected_indices = generator.choice(
        len(samples), size=number_draws, replace=False
    )
    selected = samples[selected_indices]
    wavelength_grid = np.logspace(
        np.log10(model.base.WAVELENGTH_MIN_MICRON),
        np.log10(model.base.WAVELENGTH_MAX_MICRON),
        args.predictive_grid_points,
    )
    grid_1 = np.empty((number_draws, len(wavelength_grid)))
    grid_2 = np.empty_like(grid_1)
    grid_front = np.empty_like(grid_1)
    grid_rear = np.empty_like(grid_1)
    data_1 = np.empty((number_draws, len(area1_data[0])))
    data_2 = np.empty((number_draws, len(area2_data[0])))
    for index, theta in enumerate(selected):
        flux_1, flux_2, state, _ = model.evaluate_models(
            theta, wavelength_grid, wavelength_grid
        )
        grid_1[index] = flux_1
        grid_2[index] = flux_2
        grid_front[index] = state["front_flux"]
        grid_rear[index] = state["back_seen_flux"]
        predicted_1, predicted_2, _, _ = model.evaluate_models(
            theta, area1_data[0], area2_data[0]
        )
        data_1[index] = predicted_1
        data_2[index] = predicted_2

    grid_quantiles = {
        "area1": np.percentile(grid_1, [16.0, 50.0, 84.0], axis=0),
        "area2": np.percentile(grid_2, [16.0, 50.0, 84.0], axis=0),
        "area2_front": np.percentile(
            grid_front, [16.0, 50.0, 84.0], axis=0
        ),
        "area2_rear": np.percentile(
            grid_rear, [16.0, 50.0, 84.0], axis=0
        ),
    }
    latent_1 = np.percentile(data_1, [16.0, 50.0, 84.0], axis=0)
    latent_2 = np.percentile(data_2, [16.0, 50.0, 84.0], axis=0)
    log_error_1 = model.exact_sigma_log10(area1_data[1], area1_data[2])
    log_error_2 = model.exact_sigma_log10(area2_data[1], area2_data[2])
    replicated_1 = 10.0 ** (
        np.log10(data_1)
        + generator.normal(size=data_1.shape) * log_error_1[None, :]
    )
    replicated_2 = 10.0 ** (
        np.log10(data_2)
        + generator.normal(size=data_2.shape) * log_error_2[None, :]
    )
    replicated_quantiles_1 = np.percentile(
        replicated_1, [16.0, 50.0, 84.0], axis=0
    )
    replicated_quantiles_2 = np.percentile(
        replicated_2, [16.0, 50.0, 84.0], axis=0
    )
    return {
        "number_draws": number_draws,
        "selected_indices": selected_indices,
        "wavelength_grid": wavelength_grid,
        "grid_quantiles": grid_quantiles,
        "latent_at_data_area1": latent_1,
        "latent_at_data_area2": latent_2,
        "replicated_at_data_area1": replicated_quantiles_1,
        "replicated_at_data_area2": replicated_quantiles_2,
    }


def amplitude_degeneracy(samples):
    pearson = np.corrcoef(samples, rowvar=False)
    spearman = np.asarray(spearmanr(samples, axis=0).statistic, dtype=float)
    amplitude_index = len(model.PARAMETER_NAMES) - 1
    rows = []
    for index, name in enumerate(model.PARAMETER_NAMES[:-1]):
        rows.append(
            (
                name,
                pearson[amplitude_index, index],
                spearman[amplitude_index, index],
            )
        )
    column_indices = (6, 7, 8)
    column_names = [model.PARAMETER_NAMES[index] for index in column_indices]
    column_pearson = {
        name: float(pearson[amplitude_index, index])
        for name, index in zip(column_names, column_indices)
    }
    column_spearman = {
        name: float(spearman[amplitude_index, index])
        for name, index in zip(column_names, column_indices)
    }
    predictors = samples[:, column_indices]
    predictors = (
        predictors - np.mean(predictors, axis=0)
    ) / np.std(predictors, axis=0, ddof=1)
    design = np.column_stack([np.ones(len(samples)), predictors])
    amplitude = samples[:, amplitude_index]
    coefficients, _, _, _ = np.linalg.lstsq(design, amplitude, rcond=None)
    fitted = design @ coefficients
    r_squared = 1.0 - np.sum((amplitude - fitted) ** 2) / np.sum(
        (amplitude - np.mean(amplitude)) ** 2
    )
    mass_arrays = model.calculate_mass_arrays(samples)
    mass_correlations = {
        "area1_LOS_corrected_mass": float(
            np.corrcoef(amplitude, mass_arrays["dust_corrected_1"])[0, 1]
        ),
        "area2_front_LOS_corrected_mass": float(
            np.corrcoef(
                amplitude, mass_arrays["dust_corrected_2_front"]
            )[0, 1]
        ),
    }
    maximum_abs = max(abs(value) for value in column_pearson.values())
    if maximum_abs >= 0.8:
        interpretation = "strong but not necessarily exact posterior degeneracy"
    elif maximum_abs >= 0.5:
        interpretation = "moderate posterior degeneracy"
    else:
        interpretation = "weak pairwise posterior degeneracy"
    summary = {
        "amplitude_pearson_correlations_with_log_columns": column_pearson,
        "amplitude_spearman_correlations_with_log_columns": column_spearman,
        "maximum_absolute_amplitude_column_pearson_correlation": maximum_abs,
        "linear_R_squared_predicting_amplitude_from_three_log_columns": float(
            r_squared
        ),
        "amplitude_mass_pearson_correlations": mass_correlations,
        "interpretation": interpretation,
        "important_caveat": (
            "Correlation diagnoses posterior trade-off, not an exact null "
            "direction; Jacobian rank and singular values test local exactness."
        ),
    }
    return summary, rows, pearson, spearman


def save_predictive_tables(output_directory, predictive, area1_data, area2_data):
    wavelength = predictive["wavelength_grid"]
    q = predictive["grid_quantiles"]
    rows = []
    for area, key in (("Area 1", "area1"), ("Area 2", "area2")):
        for values in zip(wavelength, q[key][0], q[key][1], q[key][2]):
            rows.append((area, *values))
    write_csv(
        output_directory / "posterior_predictive_spectra.csv",
        ["area", "wavelength_micron", "flux_q16_cgs", "flux_median_cgs", "flux_q84_cgs"],
        rows,
    )
    component_rows = []
    for component, key in (
        ("foreground_80deg", "area2_front"),
        ("attenuated_rear_28p43deg", "area2_rear"),
    ):
        for values in zip(wavelength, q[key][0], q[key][1], q[key][2]):
            component_rows.append((component, *values))
    write_csv(
        output_directory / "posterior_predictive_area2_components.csv",
        ["component", "wavelength_micron", "flux_q16_cgs", "flux_median_cgs", "flux_q84_cgs"],
        component_rows,
    )
    data_rows = []
    for area, data, latent, replicated in (
        (
            "Area 1", area1_data,
            predictive["latent_at_data_area1"],
            predictive["replicated_at_data_area1"],
        ),
        (
            "Area 2", area2_data,
            predictive["latent_at_data_area2"],
            predictive["replicated_at_data_area2"],
        ),
    ):
        for index in range(len(data[0])):
            data_rows.append(
                (
                    area, data[0][index], data[1][index], data[2][index],
                    latent[0, index], latent[1, index], latent[2, index],
                    replicated[0, index], replicated[1, index],
                    replicated[2, index],
                )
            )
    write_csv(
        output_directory / "posterior_predictive_at_observed_wavelengths.csv",
        [
            "area", "wavelength_micron", "observed_flux_cgs", "sigma_F_cgs",
            "latent_flux_q16_cgs", "latent_flux_median_cgs", "latent_flux_q84_cgs",
            "replicated_flux_q16_cgs", "replicated_flux_median_cgs",
            "replicated_flux_q84_cgs",
        ],
        data_rows,
    )


def save_fit_figure(output_directory, predictive, area1_data, area2_data):
    wavelength = predictive["wavelength_grid"]
    q = predictive["grid_quantiles"]
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    for axis, data, key, title in (
        (axes[0], area1_data, "area1", "Area 1: ratio model + global calibration"),
        (axes[1], area2_data, "area2", "Area 2: independent front/rear masks"),
    ):
        axis.errorbar(
            data[0], data[1], yerr=data[2], fmt="o", color="black",
            capsize=2.5, label="Data (5% + 3 Jy)", zorder=5,
        )
        axis.fill_between(
            wavelength, q[key][0], q[key][2], color="#b43c2d", alpha=0.24,
            label="Posterior 16–84%",
        )
        axis.plot(
            wavelength, q[key][1], color="#9f2f1f", lw=2.2,
            label="Posterior median",
        )
        axis.set_title(title)
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlim(model.base.WAVELENGTH_MIN_MICRON, model.base.WAVELENGTH_MAX_MICRON)
        axis.set_ylim(1.0e-26, 1.0e-19)
        axis.set_xlabel(r"Wavelength [$\mu$m]")
        axis.grid(alpha=0.3)
    axes[1].plot(
        wavelength, q["area2_front"][1], "--", color="#2f6f9f", lw=1.6,
        label=r"Median $80^\circ$ foreground",
    )
    axes[1].plot(
        wavelength, q["area2_rear"][1], ":", color="#d17b20", lw=1.9,
        label=r"Median attenuated $28.43^\circ$ rear",
    )
    axes[0].set_ylabel("Flux [CGS]")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output_directory / "joint_fit_posterior_predictive.png", dpi=220)
    plt.close(figure)


def save_trace_figure(output_directory, raw_chain, burn):
    number_steps = raw_chain.shape[0]
    stride = max(1, number_steps // 2500)
    step_axis = np.arange(0, number_steps, stride)
    figure, axes = plt.subplots(6, 2, figsize=(14, 17), sharex=True)
    for index, (axis, name) in enumerate(zip(axes.flat, model.PARAMETER_NAMES)):
        axis.plot(
            step_axis, raw_chain[::stride, :, index], color="black",
            alpha=0.11, lw=0.42,
        )
        axis.axvline(burn, color="#b02a37", lw=1.0, ls="--")
        axis.set_ylabel(name, fontsize=8)
        axis.grid(alpha=0.2)
    axes.flat[-1].axis("off")
    axes[-1, 0].set_xlabel("MCMC step")
    figure.suptitle("Walker traces; dashed line marks fixed burn-in", y=0.995)
    figure.tight_layout()
    figure.savefig(output_directory / "trace_diagnostics.png", dpi=180)
    plt.close(figure)


def metadata_payload(args):
    data_files = [
        model.base.resolve_input("lobe.edge.data"),
        model.base.resolve_input("lobeedgedata2"),
        model.base.resolve_input("eps_Sil"),
        model.base.resolve_input("corundumAl203data"),
        model.base.resolve_input("iron_ordaldata"),
    ]
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": "Eta Carinae identifiable two-phase model with global calibration",
        "parameter_names": list(model.PARAMETER_NAMES),
        "number_sampled_parameters": len(model.PARAMETER_NAMES),
        "number_identifiable_physical_parameters": 10,
        "number_calibration_nuisance_parameters": 1,
        "number_positive_flux_measurements": 11,
        "sampler": {
            "package": "emcee.EnsembleSampler",
            "walkers": args.walkers,
            "steps": args.steps,
            "burn": args.burn,
            "thin_for_saved_posterior": args.thin,
            "seed": args.seed,
            "fixed_length": True,
            "tau_based_stopping_rule": False,
        },
        "flux_uncertainty": {
            "formula": "sqrt((0.05*F_obs)^2 + (3 Jy)^2)",
            "fractional_term": model.FRACTIONAL_FLUX_ERROR,
            "background_floor_Jy": model.BACKGROUND_NOISE_JY,
            "likelihood_space": "Gaussian in log10 flux",
            "sigma_log10_formula": (
                "sqrt(log(1+(sigma_F/F_obs)^2))/ln(10)"
            ),
        },
        "global_calibration": {
            "coordinate": "A",
            "prior": "Normal(1, 0.15^2), truncated to A>0",
            "operation": (
                "one common A multiplies the complete predicted spectrum at "
                "all wavelengths in both areas after radiative transfer"
            ),
            "does_not_scale": (
                "optical depths, physical columns, temperatures, grain sizes, "
                "LOS/radial factors, or masses"
            ),
        },
        "density_ratio_prior": {
            "coordinate": "log10(rho_dense,1/rho_rare,1)",
            "distribution": "uniform",
            "minimum": model.physical.LOG_RATIO_MIN,
            "maximum": args.log_ratio_max,
        },
        "temperature_law": {
            "beta": model.geometry.EMISSIVITY_BETA,
            "distance_exponent": model.geometry.TEMPERATURE_DISTANCE_EXPONENT,
        },
        "posterior_predictive": {
            "draws": args.predictive_draws,
            "grid_points": args.predictive_grid_points,
            "principal_curve": "median calibrated latent model flux",
            "band": "16th–84th percentile calibrated latent model flux",
            "replicated_data": (
                "also saved at observed wavelengths using adopted log-flux noise"
            ),
        },
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "emcee": emcee.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "source_hashes_sha256": {
            "two_phase_ratio_model.py": sha256(Path(model.physical.__file__).resolve()),
            "two_phase_ratio_global_calibration_model.py": sha256(Path(model.__file__).resolve()),
            "run_two_phase_ratio_global_calibration.py": sha256(Path(__file__).resolve()),
        },
        "input_hashes_sha256": {
            str(path.relative_to(PACKAGE_ROOT)): sha256(path) for path in data_files
        },
        "smith_2003_pdf_sha256": sha256(SMITH_PDF) if SMITH_PDF.is_file() else None,
    }


def write_validation_note(output_directory, parameter_rows, mass_rows, fit_summary, diagnostics, jacobian, degeneracy):
    parameters = {row[0]: row for row in parameter_rows}
    amplitude = parameters["global_calibration_amplitude"]
    ratio = parameters["area1_log10_rho_dense_over_rare"]
    masses = {row[0]: row for row in mass_rows}
    area1_mass = masses["area1_total_mass_with_LOS_correction"]
    area2_mass = masses["area2_FRONT_ONLY_mass_with_LOS_correction"]
    note = f"""# Validation note: identifiable ratio model with global calibration

## Specification implemented

The fit has 11 sampled coordinates: 10 identifiable physical coordinates and
one positive global calibration amplitude `A`.  The same `A` multiplies the
complete predicted flux at every wavelength in Area 1 and Area 2.  For Area 2,
the independent foreground emission and foreground-attenuated rear emission
are physically formed and summed first.  `A` changes only the reported flux;
it does not enter optical depths, columns, temperatures, grain sizes,
LOS/radial conversions, or masses.  This is the literal interpretation of
"multiplies everything."

The prior is `A ~ Normal(1, 0.15^2)` with `A>0`.  Linear flux errors are
`sqrt((0.05 F_obs)^2 + (3 Jy)^2)` and are propagated into the adopted
log10-flux likelihood.  The temperature law remains beta=0, Area-2 front/rear
projected masks remain independent, and no post-fit scale correction is used.

## Principal posterior results

- `A` = {amplitude[2]:.5g} (-{amplitude[2]-amplitude[1]:.3g}, +{amplitude[3]-amplitude[2]:.3g}).
- `log10(rho_dense/rho_rare)` = {ratio[2]:.5g} (-{ratio[2]-ratio[1]:.3g}, +{ratio[3]-ratio[2]:.3g}).
- Posterior-median-parameter chi-square is {fit_summary['chi_square_total_at_posterior_median_parameters']:.5g}; the posterior chi-square median and 16–84% interval are {fit_summary['posterior_chi_square_median']:.5g} [{fit_summary['posterior_chi_square_q16']:.5g}, {fit_summary['posterior_chi_square_q84']:.5g}].
- LOS-corrected Area-1 mass = {area1_mass[2]:.5g} (-{area1_mass[2]-area1_mass[1]:.3g}, +{area1_mass[3]-area1_mass[2]:.3g}) Msun.
- LOS-corrected Area-2 foreground mass = {area2_mass[2]:.5g} (-{area2_mass[2]-area2_mass[1]:.3g}, +{area2_mass[3]-area2_mass[2]:.3g}) Msun.  The rear consistency value is not added as a second Homunculus.

The joint-fit figure and spectrum tables use posterior-predictive medians and
16–84% bands, not a MAP curve.  The mass table contains posterior medians and
16–84% intervals only; no MAP mass is used.

## Parameter count and calibration/column trade-off

The numerical prediction Jacobian has rank {jacobian['rank']} for 11 fluxes
and 11 sampled coordinates, giving an ordinary residual count of
11-{jacobian['rank']}={jacobian['ordinary_residual_degrees_of_freedom']}.
The informative calibration prior still contributes information, so a reduced
chi-square interpretation is not appropriate.

The largest absolute Pearson correlation between `A` and the three fitted log
columns is {degeneracy['maximum_absolute_amplitude_column_pearson_correlation']:.4f};
their joint linear R-squared for predicting `A` is
{degeneracy['linear_R_squared_predicting_amplitude_from_three_log_columns']:.4f}.
This is classified as {degeneracy['interpretation']}.  It is not an exact null
direction if the Jacobian remains full rank; optical-depth nonlinearity and
the two spectral shapes can break a pure amplitude-column scaling symmetry.

## Convergence

Mean acceptance fraction is {diagnostics['acceptance_fraction_mean']:.4f}.
Estimated autocorrelation times span
{min(diagnostics['autocorrelation_time_steps']):.1f}–{max(diagnostics['autocorrelation_time_steps']):.1f}
steps; estimated ESS spans
{min(diagnostics['effective_sample_size_estimate']):.0f}–{max(diagnostics['effective_sample_size_estimate']):.0f}.
The largest walker-split Rhat heuristic is
{max(diagnostics['walker_split_rhat_heuristic']):.4f}.  The sampler used a
fixed step count and no autocorrelation-time stopping rule.
"""
    (output_directory / "validation_note.md").write_text(note, encoding="utf-8")


def run(args):
    output_directory = Path(args.output_dir).expanduser().resolve()
    if output_directory.exists() and any(output_directory.iterdir()):
        if not args.allow_overwrite:
            raise FileExistsError(f"Refusing to overwrite {output_directory}")
    output_directory.mkdir(parents=True, exist_ok=True)
    model.geometry.configure_temperature_beta(args.temperature_beta)
    area1_data = model.load_flux_data("lobe.edge.data")
    area2_data = model.load_flux_data("lobeedgedata2")
    number_data = len(area1_data[0]) + len(area2_data[0])
    generator = np.random.default_rng(args.seed)
    np.random.seed(args.seed)
    initial_positions = model.initialize_walkers(
        args.walkers, generator, args.log_ratio_max
    )

    print("\n============================================================")
    print("IDENTIFIABLE TWO-PHASE MCMC + GLOBAL CALIBRATION")
    print("============================================================")
    print(f"Data / sampled coordinates = {number_data} / {len(model.PARAMETER_NAMES)}")
    print("sigma_F^2 = (0.05 F_obs)^2 + (3 Jy)^2")
    print("A ~ Normal(1, 0.15^2), A>0")
    print("One A multiplies every predicted wavelength in both complete spectra.")
    print("Fixed run length; no autocorrelation-time stopping rule.")

    model.evaluate_models(initial_positions[0], area1_data[0], area2_data[0])
    sampler = emcee.EnsembleSampler(
        args.walkers,
        len(model.PARAMETER_NAMES),
        model.log_probability,
        args=(area1_data, area2_data, args.log_ratio_max),
    )
    sampler.run_mcmc(
        initial_positions, args.steps, progress=not args.no_progress
    )
    raw_chain = np.asarray(sampler.get_chain(), dtype=float)
    raw_log_probability = np.asarray(sampler.get_log_prob(), dtype=float)
    samples = np.asarray(
        sampler.get_chain(discard=args.burn, thin=args.thin, flat=True),
        dtype=float,
    )
    log_probability = np.asarray(
        sampler.get_log_prob(discard=args.burn, thin=args.thin, flat=True),
        dtype=float,
    )
    q16, median, q84 = np.percentile(samples, [16.0, 50.0, 84.0], axis=0)
    parameter_rows = list(zip(model.PARAMETER_NAMES, q16, median, q84))
    likelihood_1, likelihood_2 = model.log_likelihood_components(
        median, area1_data, area2_data
    )
    prior_values = np.asarray(
        [model.log_prior(theta, args.log_ratio_max) for theta in samples]
    )
    posterior_chi_square = -2.0 * (log_probability - prior_values)

    diagnostics, diagnostic_rows = chain_diagnostics(
        raw_chain, sampler.acceptance_fraction, args.burn
    )
    jacobian, raw_jacobian, scaled_jacobian = numerical_prediction_jacobian(
        median, samples, area1_data, area2_data
    )
    degeneracy, correlation_rows, pearson, spearman = amplitude_degeneracy(samples)
    predictive = posterior_predictive(samples, area1_data, area2_data, args)
    mass_rows = model.mass_rows(samples)
    fit_summary = {
        "number_positive_flux_measurements": number_data,
        "number_sampled_coordinates": len(model.PARAMETER_NAMES),
        "number_identifiable_physical_coordinates": 10,
        "number_calibration_nuisance_coordinates": 1,
        "jacobian_rank_at_posterior_median": jacobian["rank"],
        "ordinary_residual_degrees_of_freedom": number_data - int(jacobian["rank"]),
        "chi_square_area1_at_posterior_median_parameters": float(-2.0 * likelihood_1),
        "chi_square_area2_at_posterior_median_parameters": float(-2.0 * likelihood_2),
        "chi_square_total_at_posterior_median_parameters": float(-2.0 * (likelihood_1 + likelihood_2)),
        "posterior_chi_square_q16": float(np.percentile(posterior_chi_square, 16.0)),
        "posterior_chi_square_median": float(np.percentile(posterior_chi_square, 50.0)),
        "posterior_chi_square_q84": float(np.percentile(posterior_chi_square, 84.0)),
        "mean_acceptance_fraction": diagnostics["acceptance_fraction_mean"],
        "temperature_beta": model.geometry.EMISSIVITY_BETA,
        "temperature_distance_exponent": model.geometry.TEMPERATURE_DISTANCE_EXPONENT,
        "background_noise_floor_Jy": model.BACKGROUND_NOISE_JY,
        "calibration_prior_mean": model.CALIBRATION_PRIOR_MEAN,
        "calibration_prior_sigma": model.CALIBRATION_PRIOR_SIGMA,
        "principal_curve": "posterior predictive median",
        "principal_band": "posterior predictive 16th–84th percentiles",
        "MAP_curve_or_mass_used": False,
        "tau_based_stopping_rule_used": False,
    }

    write_csv(
        output_directory / "parameter_summary.csv",
        ["parameter", "posterior_q16", "posterior_median", "posterior_q84"],
        parameter_rows,
    )
    write_csv(
        output_directory / "mass_summary.csv",
        ["mass_quantity", "posterior_q16_Msun", "posterior_median_Msun", "posterior_q84_Msun", "units"],
        mass_rows,
    )
    write_csv(
        output_directory / "autocorrelation_ess_rhat.csv",
        ["parameter", "integrated_autocorrelation_time_steps", "effective_sample_size_estimate", "post_burn_steps_per_tau", "walker_split_rhat_heuristic"],
        diagnostic_rows,
    )
    write_csv(
        output_directory / "acceptance_fraction_by_walker.csv",
        ["walker", "acceptance_fraction"],
        enumerate(sampler.acceptance_fraction),
    )
    write_csv(
        output_directory / "amplitude_parameter_correlations.csv",
        ["parameter", "pearson_correlation_with_A", "spearman_correlation_with_A"],
        correlation_rows,
    )
    write_csv(
        output_directory / "jacobian_singular_values.csv",
        ["index", "singular_value"],
        enumerate(jacobian["singular_values"], start=1),
    )
    write_json(output_directory / "metadata.json", metadata_payload(args))
    write_json(output_directory / "fit_summary.json", fit_summary)
    write_json(output_directory / "chain_diagnostics.json", diagnostics)
    write_json(output_directory / "jacobian_rank.json", jacobian)
    write_json(output_directory / "amplitude_column_degeneracy.json", degeneracy)
    save_predictive_tables(output_directory, predictive, area1_data, area2_data)
    save_fit_figure(output_directory, predictive, area1_data, area2_data)
    save_trace_figure(output_directory, raw_chain, args.burn)
    np.savez_compressed(
        output_directory / "posterior_samples.npz",
        samples=samples,
        log_probability=log_probability,
        parameter_names=np.asarray(model.PARAMETER_NAMES),
        posterior_median=median,
        posterior_chi_square=posterior_chi_square,
    )
    random_state = sampler.random_state
    np.savez_compressed(
        output_directory / "raw_chain.npz",
        chain=raw_chain,
        log_probability=raw_log_probability,
        initial_positions=initial_positions,
        acceptance_fraction=np.asarray(sampler.acceptance_fraction),
        parameter_names=np.asarray(model.PARAMETER_NAMES),
        random_state_algorithm=np.asarray(str(random_state[0])),
        random_state_keys=np.asarray(random_state[1]),
        random_state_position=np.asarray(random_state[2]),
        random_state_has_gaussian=np.asarray(random_state[3]),
        random_state_cached_gaussian=np.asarray(random_state[4]),
    )
    np.savez_compressed(
        output_directory / "prediction_jacobian_at_posterior_median.npz",
        jacobian_log10_flux=raw_jacobian,
        whitened_posterior_scaled_jacobian=scaled_jacobian,
        parameter_names=np.asarray(model.PARAMETER_NAMES),
    )
    np.savez_compressed(
        output_directory / "posterior_predictive_draw_selection.npz",
        posterior_indices=predictive["selected_indices"],
        wavelength_grid=predictive["wavelength_grid"],
    )
    np.savez_compressed(
        output_directory / "posterior_correlation_matrices.npz",
        pearson=pearson,
        spearman=spearman,
        parameter_names=np.asarray(model.PARAMETER_NAMES),
    )
    write_validation_note(
        output_directory, parameter_rows, mass_rows, fit_summary,
        diagnostics, jacobian, degeneracy,
    )
    print("\n--- Posterior result summary ---")
    print(
        "chi2 at posterior-median parameters, Area1 / Area2 / total = "
        f"{-2*likelihood_1:.6f} / {-2*likelihood_2:.6f} / "
        f"{-2*(likelihood_1+likelihood_2):.6f}"
    )
    print(f"Jacobian rank = {jacobian['rank']} / {len(model.PARAMETER_NAMES)}")
    print(f"Mean acceptance fraction = {diagnostics['acceptance_fraction_mean']:.6f}")
    print(f"Saved complete run to {output_directory}")


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Identifiable two-phase MCMC with global calibration amplitude."
    )
    parser.add_argument("--walkers", type=int, default=50)
    parser.add_argument("--steps", type=int, default=24000)
    parser.add_argument("--burn", type=int, default=6000)
    parser.add_argument("--thin", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261113)
    parser.add_argument("--log-ratio-max", type=float, default=6.0)
    parser.add_argument("--temperature-beta", type=float, default=0.0)
    parser.add_argument("--predictive-draws", type=int, default=2000)
    parser.add_argument("--predictive-grid-points", type=int, default=500)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--allow-overwrite", action="store_true")
    args = parser.parse_args()
    if args.walkers < 2 * len(model.PARAMETER_NAMES):
        parser.error(f"walkers must be at least {2*len(model.PARAMETER_NAMES)}")
    if args.burn < 0 or args.burn >= args.steps:
        parser.error("burn must satisfy 0 <= burn < steps")
    if args.thin < 1 or args.steps < 2:
        parser.error("thin must be >=1 and steps must be >=2")
    if args.predictive_draws < 1 or args.predictive_grid_points < 20:
        parser.error("predictive settings are too small")
    return args


if __name__ == "__main__":
    run(parse_arguments())
