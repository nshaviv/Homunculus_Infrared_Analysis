#!/usr/bin/env python3
"""Run and document the identifiable ten-coordinate two-phase validation.

The run length is fixed by command-line arguments.  Autocorrelation time is
estimated after the run only as a diagnostic; it is never used for a
convergence or stopping rule.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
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
    str(Path(tempfile.gettempdir()) / "eta_car_ratio_matplotlib_cache"),
)

import emcee  # noqa: E402
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import two_phase_ratio_model as model  # noqa: E402
from project_paths import RESULTS_ROOT  # noqa: E402


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PUBLICATION_POSTERIOR = RESULTS_ROOT / "two_phase" / "posterior_samples.npz"
PUBLICATION_MASS_SUMMARY = RESULTS_ROOT / "two_phase" / "mass_summary.csv"
DEFAULT_OUTPUT_ROOT = RESULTS_ROOT / "two_phase_ratio_validation"
DEFAULT_OUTPUT_DIR = DEFAULT_OUTPUT_ROOT / "primary_uniform_logratio_0_6"

MASS_HEADER = [
    "mass_quantity",
    "posterior_q16_Msun",
    "posterior_median_Msun",
    "posterior_q84_Msun",
    "maximum_posterior_Msun",
    "units",
]


def write_csv(path: Path, header: list[str], rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_difference(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    denominator = np.maximum(np.maximum(np.abs(a), np.abs(b)), 1.0e-300)
    return float(np.max(np.abs(a - b) / denominator))


def split_rhat(chain: np.ndarray) -> np.ndarray:
    """Return ordinary split-Rhat, treating each walker as a chain."""
    chain = np.asarray(chain, dtype=float)
    number_steps, number_walkers, number_parameters = chain.shape
    half = number_steps // 2
    if half < 2:
        return np.full(number_parameters, np.nan)
    first = np.transpose(chain[:half], (1, 0, 2))
    second = np.transpose(chain[-half:], (1, 0, 2))
    split = np.concatenate([first, second], axis=0)
    within = np.mean(np.var(split, axis=1, ddof=1), axis=0)
    between = half * np.var(np.mean(split, axis=1), axis=0, ddof=1)
    variance = (half - 1.0) / half * within + between / half
    return np.sqrt(
        np.divide(
            variance,
            within,
            out=np.full_like(variance, np.nan),
            where=within > 0.0,
        )
    )


def chain_diagnostics(
    raw_chain: np.ndarray,
    acceptance_fraction: np.ndarray,
    burn: int,
) -> tuple[dict[str, object], list[tuple[object, ...]]]:
    post_chain = np.asarray(raw_chain[burn:], dtype=float)
    number_post_steps, number_walkers, _ = post_chain.shape
    autocorrelation_warning = None
    try:
        # tol=0 disables emcee's chain-length threshold.  Tau is a
        # post-run estimate only and is not a stopping rule.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tau = np.asarray(
                emcee.autocorr.integrated_time(
                    post_chain, tol=0, quiet=True
                ),
                dtype=float,
            )
            if caught:
                autocorrelation_warning = "; ".join(
                    str(item.message) for item in caught
                )
    except Exception as error:  # diagnostic failure must not discard a run
        tau = np.full(len(model.PARAMETER_NAMES), np.nan)
        autocorrelation_warning = f"{type(error).__name__}: {error}"

    effective_sample_size = np.divide(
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
        zip(
            model.PARAMETER_NAMES,
            tau,
            effective_sample_size,
            steps_per_tau,
            rhat,
        )
    )
    summary: dict[str, object] = {
        "acceptance_fraction_mean": float(np.mean(acceptance_fraction)),
        "acceptance_fraction_median": float(np.median(acceptance_fraction)),
        "acceptance_fraction_minimum": float(np.min(acceptance_fraction)),
        "acceptance_fraction_maximum": float(np.max(acceptance_fraction)),
        "post_burn_steps_per_walker": int(number_post_steps),
        "number_walkers": int(number_walkers),
        "autocorrelation_estimation_warning": autocorrelation_warning,
        "autocorrelation_time_steps": tau.tolist(),
        "effective_sample_size_estimate": effective_sample_size.tolist(),
        "post_burn_steps_per_tau": steps_per_tau.tolist(),
        "split_rhat": rhat.tolist(),
        "tau_based_stopping_rule_used": False,
    }
    return summary, rows


def prediction_log10(theta: np.ndarray, area1_data, area2_data) -> np.ndarray:
    flux_1, flux_2, _, _ = model.evaluate_models(
        theta, area1_data[0], area2_data[0]
    )
    return np.log10(np.concatenate([flux_1, flux_2]))


def numerical_prediction_jacobian(
    theta: np.ndarray,
    posterior_samples: np.ndarray,
    area1_data,
    area2_data,
) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    """Finite-difference the whitened log-flux prediction at the MAP."""
    theta = np.asarray(theta, dtype=float)
    posterior_scale = np.std(posterior_samples, axis=0, ddof=1)
    fallback_scale = np.asarray(
        [1.0, 1.0, 0.1, 0.1, 0.5, 0.2, 0.1, 0.1, 0.1, 0.001]
    )
    posterior_scale = np.where(
        np.isfinite(posterior_scale) & (posterior_scale > 0.0),
        posterior_scale,
        fallback_scale,
    )
    base_steps = np.asarray(
        [0.02, 0.02, 2.0e-4, 2.0e-4, 5.0e-4,
         2.0e-4, 2.0e-4, 2.0e-4, 2.0e-4, 2.0e-6]
    )
    log_error = np.concatenate(
        [
            area1_data[2] / (area1_data[1] * np.log(10.0)),
            area2_data[2] / (area2_data[1] * np.log(10.0)),
        ]
    )
    rank_trials: list[dict[str, object]] = []
    chosen_jacobian = None
    chosen_scaled = None
    for factor in (0.5, 1.0, 2.0):
        jacobian = np.empty((len(log_error), len(theta)), dtype=float)
        for index, base_step in enumerate(base_steps):
            step = factor * base_step
            plus = theta.copy()
            minus = theta.copy()
            plus[index] += step
            minus[index] -= step
            jacobian[:, index] = (
                prediction_log10(plus, area1_data, area2_data)
                - prediction_log10(minus, area1_data, area2_data)
            ) / (2.0 * step)
        scaled = jacobian * posterior_scale[None, :] / log_error[:, None]
        singular_values = np.linalg.svd(scaled, compute_uv=False)
        tolerance = (
            max(scaled.shape)
            * np.finfo(float).eps
            * singular_values[0]
        )
        rank = int(np.sum(singular_values > tolerance))
        rank_trials.append(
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

    assert chosen_jacobian is not None and chosen_scaled is not None
    singular_values = np.linalg.svd(chosen_scaled, compute_uv=False)
    tolerance = (
        max(chosen_scaled.shape)
        * np.finfo(float).eps
        * singular_values[0]
    )
    rank = int(np.sum(singular_values > tolerance))
    result: dict[str, object] = {
        "prediction_space": "log10(flux), whitened by observational log10 errors",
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
        "step_sensitivity_trials": rank_trials,
    }
    return result, chosen_jacobian, chosen_scaled


def validate_legacy_invariance_and_equivalence(
    area1_data,
    area2_data,
) -> dict[str, object]:
    """Numerically validate the removed null coordinate and exact mapping."""
    # Importing this module selects the publication independent-overlap
    # transfer while preserving its original aligned evaluator internally.
    import two_phase_fit as legacy

    with np.load(PUBLICATION_POSTERIOR, allow_pickle=False) as archive:
        old_samples = np.asarray(archive["samples"], dtype=float)
        old_log_probability = np.asarray(archive["log_probability"], dtype=float)
    old_map = old_samples[int(np.argmax(old_log_probability))]
    ratio_map = model.old_to_ratio_theta(old_map)

    old_flux_1, old_flux_2, old_state, _ = legacy.evaluate_models(
        old_map, area1_data[0], area2_data[0]
    )
    new_flux_1, new_flux_2, new_state, _ = model.evaluate_models(
        ratio_map, area1_data[0], area2_data[0]
    )
    map_prediction_relative_difference = max(
        relative_difference(old_flux_1, new_flux_1),
        relative_difference(old_flux_2, new_flux_2),
    )

    selected_indices = np.linspace(
        0, len(old_samples) - 1, 32, dtype=int
    )
    selected_prediction_difference = 0.0
    for index in selected_indices:
        old_theta = old_samples[index]
        new_theta = model.old_to_ratio_theta(old_theta)
        reference_1, reference_2, _, _ = legacy.evaluate_models(
            old_theta, area1_data[0], area2_data[0]
        )
        mapped_1, mapped_2, _, _ = model.evaluate_models(
            new_theta, area1_data[0], area2_data[0]
        )
        selected_prediction_difference = max(
            selected_prediction_difference,
            relative_difference(reference_1, mapped_1),
            relative_difference(reference_2, mapped_2),
        )

    shifts = np.asarray([-5.0, -2.0, 0.0, 2.0, 5.0])
    shift_likelihoods = []
    shift_prediction_differences = []
    for shift in shifts:
        shifted = old_map.copy()
        shifted[5] += shift
        shifted[6] += shift
        flux_1, flux_2, _, _ = legacy.evaluate_models(
            shifted, area1_data[0], area2_data[0]
        )
        likelihood_1, likelihood_2 = legacy.aligned.log_likelihood_components(
            shifted, area1_data, area2_data
        )
        shift_likelihoods.append(float(likelihood_1 + likelihood_2))
        shift_prediction_differences.append(
            max(
                relative_difference(old_flux_1, flux_1),
                relative_difference(old_flux_2, flux_2),
            )
        )

    derived_pairs = {
        "sigma_dense_1_weighted_los": (
            old_state["sigma_dense_1_weighted_los"],
            new_state["sigma_dense_1_weighted_los"],
        ),
        "sigma_rare_1_weighted_los": (
            old_state["sigma_rare_1_weighted_los"],
            new_state["sigma_rare_1_weighted_los"],
        ),
        "a_rare_1": (old_state["a_rare_1"], new_state["a_rare_1"]),
        "a_dense_2_front": (
            old_state["a_dense_2_front"],
            new_state["a_dense_2_front"],
        ),
        "a_rare_2_front": (
            old_state["a_rare_2_front"],
            new_state["a_rare_2_front"],
        ),
        "a_dense_2_back": (
            old_state["a_dense_2_back"],
            new_state["a_dense_2_back"],
        ),
        "a_rare_2_back": (
            old_state["a_rare_2_back"],
            new_state["a_rare_2_back"],
        ),
        "rho_dense_2_front_over_rho_dense_1": (
            old_state["rho_dense_2_front"] / old_state["rho_dense_1"],
            new_state["rho_dense_2_front_over_rho_dense_1"],
        ),
        "rho_rare_2_front_over_rho_rare_1": (
            old_state["rho_rare_2_front"] / old_state["rho_rare_1"],
            new_state["rho_rare_2_front_over_rho_rare_1"],
        ),
    }
    derived_relative_differences = {
        name: relative_difference(np.asarray(old), np.asarray(new))
        for name, (old, new) in derived_pairs.items()
    }
    old_likelihood_1, old_likelihood_2 = (
        legacy.aligned.log_likelihood_components(old_map, area1_data, area2_data)
    )
    new_likelihood_1, new_likelihood_2 = model.log_likelihood_components(
        ratio_map, area1_data, area2_data
    )
    return {
        "publication_map_log10_density_ratio": float(
            old_map[5] - old_map[6]
        ),
        "common_log_density_shifts_tested": shifts.tolist(),
        "shifted_log_likelihoods": shift_likelihoods,
        "shifted_log_likelihood_peak_to_peak": float(
            np.ptp(shift_likelihoods)
        ),
        "maximum_shifted_prediction_relative_difference": float(
            max(shift_prediction_differences)
        ),
        "mapped_map_prediction_relative_difference": (
            map_prediction_relative_difference
        ),
        "maximum_mapped_prediction_relative_difference_over_32_old_samples": (
            selected_prediction_difference
        ),
        "mapped_map_log_likelihood_difference": float(
            (new_likelihood_1 + new_likelihood_2)
            - (old_likelihood_1 + old_likelihood_2)
        ),
        "maximum_derived_relative_difference": float(
            max(derived_relative_differences.values())
        ),
        "derived_relative_differences": derived_relative_differences,
        "publication_map_chi_square_area1": float(-2.0 * old_likelihood_1),
        "publication_map_chi_square_area2": float(-2.0 * old_likelihood_2),
        "publication_map_chi_square_total": float(
            -2.0 * (old_likelihood_1 + old_likelihood_2)
        ),
    }


def derived_rows(state: dict[str, object]) -> list[tuple[str, object]]:
    names = (
        "T_dense_1",
        "T_rare_1",
        "T_dense_2_front",
        "T_rare_2_front",
        "T_dense_2_back",
        "T_rare_2_back",
        "p_size",
        "q_density_size",
        "a_dense_1",
        "a_rare_1",
        "a_dense_2_front",
        "a_rare_2_front",
        "a_dense_2_back",
        "a_rare_2_back",
        "log10_density_ratio_1",
        "density_ratio_1",
        "rho_rare_1_over_rho_dense_1",
        "rho_dense_2_front_over_rho_dense_1",
        "rho_rare_2_front_over_rho_rare_1",
        "rho_dense_2_back_over_rho_dense_1",
        "rho_rare_2_back_over_rho_rare_1",
        "weight_dense_1",
        "weight_rare_1",
        "sigma_total_1_los",
        "sigma_dense_1_weighted_los",
        "sigma_rare_1_weighted_los",
        "sigma_dense_1_weighted_radial",
        "sigma_rare_1_weighted_radial",
        "sigma_dense_2_total_los",
        "sigma_rare_2_total_los",
        "sigma_dense_2_front_los",
        "sigma_rare_2_front_los",
        "sigma_dense_2_back_los",
        "sigma_rare_2_back_los",
        "sigma_dense_2_front_radial",
        "sigma_rare_2_front_radial",
        "sigma_dense_2_back_radial",
        "sigma_rare_2_back_radial",
    )
    rows = [(name, state[name]) for name in names]
    rows.extend(
        [
            ("temperature_emissivity_beta", model.geometry.EMISSIVITY_BETA),
            (
                "temperature_distance_exponent",
                model.geometry.TEMPERATURE_DISTANCE_EXPONENT,
            ),
            (
                "area2_front_temperature_scale",
                model.geometry.AREA2_FRONT_TEMPERATURE_SCALE,
            ),
            (
                "area2_back_temperature_scale",
                model.geometry.AREA2_BACK_TEMPERATURE_SCALE,
            ),
            (
                "C_front_80deg",
                model.geometry.AREA2_FRONT_LOS_TO_RADIAL,
            ),
            (
                "C_back_28p4287deg",
                model.geometry.AREA2_BACK_LOS_TO_RADIAL,
            ),
            (
                "Smith_back_to_front_radial_ratio",
                model.geometry.AREA2_BACK_TO_FRONT_RADIAL_COLUMN_RATIO,
            ),
            (
                "front_LOS_fraction_of_total",
                model.geometry.AREA2_FRONT_LOS_FRACTION_OF_TOTAL,
            ),
            (
                "back_LOS_fraction_of_total",
                model.geometry.AREA2_BACK_LOS_FRACTION_OF_TOTAL,
            ),
        ]
    )
    return rows


def save_fit_figure(
    output_directory: Path,
    maximum: np.ndarray,
    area1_data,
    area2_data,
) -> None:
    wavelength_plot = np.logspace(
        np.log10(model.base.WAVELENGTH_MIN_MICRON),
        np.log10(model.base.WAVELENGTH_MAX_MICRON),
        1000,
    )
    plot_flux_1, plot_flux_2, plot_state, _ = model.evaluate_models(
        maximum, wavelength_plot, wavelength_plot
    )
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    axes[0].errorbar(
        area1_data[0], area1_data[1], yerr=area1_data[2],
        fmt="o", color="black", label="Data",
    )
    axes[0].plot(
        wavelength_plot, plot_flux_1, color="#9f2f1f", lw=2.0,
        label="10-coordinate fit",
    )
    axes[0].set_title("Area 1: density-ratio parameterization")
    axes[1].errorbar(
        area2_data[0], area2_data[1], yerr=area2_data[2],
        fmt="o", color="black", label="Data",
    )
    axes[1].plot(
        wavelength_plot, plot_flux_2, color="#9f2f1f", lw=2.2,
        label="Total",
    )
    axes[1].plot(
        wavelength_plot, plot_state["front_flux"], "--", color="#2f6f9f",
        lw=1.8, label=r"$80^\circ$ foreground",
    )
    axes[1].plot(
        wavelength_plot, plot_state["back_seen_flux"], ":", color="#d17b20",
        lw=2.0, label=r"Attenuated $28.43^\circ$ rear",
    )
    axes[1].set_title("Area 2: independent front/rear masks")
    for axis in axes:
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlim(
            model.base.WAVELENGTH_MIN_MICRON,
            model.base.WAVELENGTH_MAX_MICRON,
        )
        axis.set_ylim(1.0e-26, 1.0e-19)
        axis.set_xlabel(r"Wavelength [$\mu$m]")
        axis.grid(alpha=0.3)
        axis.legend()
    axes[0].set_ylabel("Flux [CGS]")
    figure.tight_layout()
    figure.savefig(output_directory / "joint_fit.png", dpi=220)
    figure.savefig(output_directory / "joint_fit.pdf")
    plt.close(figure)


def save_trace_figure(
    output_directory: Path,
    raw_chain: np.ndarray,
    burn: int,
) -> None:
    number_steps = raw_chain.shape[0]
    stride = max(1, number_steps // 2500)
    step_axis = np.arange(0, number_steps, stride)
    figure, axes = plt.subplots(5, 2, figsize=(14, 15), sharex=True)
    for index, (axis, name) in enumerate(
        zip(axes.flat, model.PARAMETER_NAMES)
    ):
        axis.plot(
            step_axis,
            raw_chain[::stride, :, index],
            color="black",
            alpha=0.12,
            lw=0.45,
        )
        axis.axvline(burn, color="#b02a37", lw=1.0, ls="--")
        axis.set_ylabel(name, fontsize=8)
        axis.grid(alpha=0.2)
    axes[-1, 0].set_xlabel("MCMC step")
    axes[-1, 1].set_xlabel("MCMC step")
    figure.suptitle("Walker traces; dashed line marks fixed burn-in", y=0.995)
    figure.tight_layout()
    figure.savefig(output_directory / "trace_diagnostics.png", dpi=180)
    plt.close(figure)


def publication_transformed_samples() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(PUBLICATION_POSTERIOR, allow_pickle=False) as archive:
        old = np.asarray(archive["samples"], dtype=float)
        log_probability = np.asarray(archive["log_probability"], dtype=float)
    transformed = np.column_stack(
        [
            old[:, 0], old[:, 1], old[:, 2], old[:, 3], old[:, 4],
            old[:, 5] - old[:, 6], old[:, 7], old[:, 8], old[:, 9],
            old[:, 10],
        ]
    )
    old_map = model.old_to_ratio_theta(old[int(np.argmax(log_probability))])
    return transformed, log_probability, old_map


def write_old_new_comparison(
    output_directory: Path,
    samples: np.ndarray,
    maximum: np.ndarray,
    fit_summary: dict[str, object],
    invariance: dict[str, object],
) -> None:
    old_samples, _, old_map = publication_transformed_samples()
    old_q16, old_median, old_q84 = np.percentile(
        old_samples, [16.0, 50.0, 84.0], axis=0
    )
    new_q16, new_median, new_q84 = np.percentile(
        samples, [16.0, 50.0, 84.0], axis=0
    )
    rows = []
    for index, name in enumerate(model.PARAMETER_NAMES):
        rows.append(
            (
                "parameter",
                name,
                old_q16[index], old_median[index], old_q84[index], old_map[index],
                new_q16[index], new_median[index], new_q84[index], maximum[index],
                new_median[index] - old_median[index],
            )
        )

    old_mass_rows = {
        row["mass_quantity"]: row
        for row in read_csv_dicts(PUBLICATION_MASS_SUMMARY)
    }
    new_mass_rows = {
        str(row[0]): row for row in model.mass_rows(samples, maximum)
    }
    for name, old_row in old_mass_rows.items():
        if name not in new_mass_rows:
            continue
        new_row = new_mass_rows[name]
        rows.append(
            (
                "mass_Msun",
                name,
                old_row["posterior_q16_Msun"],
                old_row["posterior_median_Msun"],
                old_row["posterior_q84_Msun"],
                old_row["maximum_posterior_Msun"],
                new_row[1], new_row[2], new_row[3], new_row[4],
                float(new_row[2]) - float(old_row["posterior_median_Msun"]),
            )
        )
    rows.append(
        (
            "fit_statistic",
            "chi_square_total_at_MAP",
            "", invariance["publication_map_chi_square_total"], "", "",
            "", fit_summary["chi_square_total_at_MAP"], "", "",
            float(fit_summary["chi_square_total_at_MAP"])
            - float(invariance["publication_map_chi_square_total"]),
        )
    )
    write_csv(
        output_directory / "comparison_to_publication_11_coordinate.csv",
        [
            "quantity_type", "quantity", "old_q16", "old_median", "old_q84",
            "old_MAP", "new_q16", "new_median", "new_q84", "new_MAP",
            "new_minus_old_median_or_value",
        ],
        rows,
    )


def write_prior_sensitivity_comparison(
    primary_directory: Path,
    sensitivity_directory: Path,
) -> Path:
    with np.load(
        primary_directory / "posterior_samples.npz", allow_pickle=False
    ) as archive:
        primary_samples = np.asarray(archive["samples"], dtype=float)
    with np.load(
        sensitivity_directory / "posterior_samples.npz", allow_pickle=False
    ) as archive:
        sensitivity_samples = np.asarray(archive["samples"], dtype=float)
    p_q = np.percentile(primary_samples, [16.0, 50.0, 84.0], axis=0)
    s_q = np.percentile(sensitivity_samples, [16.0, 50.0, 84.0], axis=0)
    rows = []
    for index, name in enumerate(model.PARAMETER_NAMES):
        rows.append(
            (
                "parameter", name,
                p_q[0, index], p_q[1, index], p_q[2, index],
                s_q[0, index], s_q[1, index], s_q[2, index],
                s_q[1, index] - p_q[1, index],
            )
        )
    for primary_row, sensitivity_row in zip(
        read_csv_dicts(primary_directory / "mass_summary.csv"),
        read_csv_dicts(sensitivity_directory / "mass_summary.csv"),
    ):
        rows.append(
            (
                "mass_Msun", primary_row["mass_quantity"],
                primary_row["posterior_q16_Msun"],
                primary_row["posterior_median_Msun"],
                primary_row["posterior_q84_Msun"],
                sensitivity_row["posterior_q16_Msun"],
                sensitivity_row["posterior_median_Msun"],
                sensitivity_row["posterior_q84_Msun"],
                float(sensitivity_row["posterior_median_Msun"])
                - float(primary_row["posterior_median_Msun"]),
            )
        )
    primary_summary = json.loads(
        (primary_directory / "fit_summary.json").read_text(encoding="utf-8")
    )
    sensitivity_summary = json.loads(
        (sensitivity_directory / "fit_summary.json").read_text(encoding="utf-8")
    )
    rows.append(
        (
            "fit_statistic", "chi_square_total_at_MAP",
            "", primary_summary["chi_square_total_at_MAP"], "",
            "", sensitivity_summary["chi_square_total_at_MAP"], "",
            sensitivity_summary["chi_square_total_at_MAP"]
            - primary_summary["chi_square_total_at_MAP"],
        )
    )
    output_path = primary_directory.parent / "prior_sensitivity_comparison.csv"
    write_csv(
        output_path,
        [
            "quantity_type", "quantity",
            "primary_q16", "primary_median_or_value", "primary_q84",
            "sensitivity_q16", "sensitivity_median_or_value", "sensitivity_q84",
            "sensitivity_minus_primary",
        ],
        rows,
    )
    return output_path


def format_interval(row: dict[str, str], prefix: str = "posterior_") -> str:
    low = float(row[f"{prefix}q16_Msun"])
    middle = float(row[f"{prefix}median_Msun"])
    high = float(row[f"{prefix}q84_Msun"])
    return f"{middle:.4g} (-{middle-low:.3g}, +{high-middle:.3g})"


def write_validation_note(
    primary_directory: Path,
    sensitivity_directory: Path,
) -> Path:
    primary_summary = json.loads(
        (primary_directory / "fit_summary.json").read_text(encoding="utf-8")
    )
    sensitivity_summary = json.loads(
        (sensitivity_directory / "fit_summary.json").read_text(encoding="utf-8")
    )
    invariance = json.loads(
        (primary_directory / "identifiability_validation.json").read_text(
            encoding="utf-8"
        )
    )
    jacobian = json.loads(
        (primary_directory / "jacobian_rank.json").read_text(encoding="utf-8")
    )
    diagnostics = json.loads(
        (primary_directory / "chain_diagnostics.json").read_text(
            encoding="utf-8"
        )
    )
    primary_parameters = {
        row["parameter"]: row
        for row in read_csv_dicts(primary_directory / "parameter_summary.csv")
    }
    old_comparison = read_csv_dicts(
        primary_directory / "comparison_to_publication_11_coordinate.csv"
    )
    old_by_name = {row["quantity"]: row for row in old_comparison}
    primary_masses = {
        row["mass_quantity"]: row
        for row in read_csv_dicts(primary_directory / "mass_summary.csv")
    }
    ratio_row = primary_parameters["area1_log10_rho_dense_over_rare"]
    ratio_old = old_by_name["area1_log10_rho_dense_over_rare"]
    ratio_median = float(ratio_row["posterior_median"])
    ratio_q16 = float(ratio_row["posterior_q16"])
    ratio_q84 = float(ratio_row["posterior_q84"])
    old_ratio_median = float(ratio_old["old_median"])

    sensitivity_parameters = {
        row["parameter"]: row
        for row in read_csv_dicts(
            sensitivity_directory / "parameter_summary.csv"
        )
    }
    sensitivity_ratio = float(
        sensitivity_parameters["area1_log10_rho_dense_over_rare"][
            "posterior_median"
        ]
    )
    area1_mass = primary_masses["area1_total_mass_with_LOS_correction"]
    area2_mass = primary_masses[
        "area2_FRONT_ONLY_mass_with_LOS_correction"
    ]

    note = f"""# Validation note: identifiable two-phase density-ratio model

## Outcome

The publication independent-front/rear transfer model was reparameterized to
10 fitted coordinates for 11 positive flux measurements.  Area 1 is now
sampled with `log10(rho_dense/rho_rare)` and its phase columns are obtained
directly from the analytic weights
`f1*r/(f1*r+1-f1)` and `(1-f1)/(f1*r+1-f1)`.  No absolute Area-1 density or
inferred path length appears in the revised model.  Area 2 retains its
independent projected foreground/rear masks, separately attenuated rear-wall
emission, beta=0 distance-temperature scaling, and the publication LOS/radial
mass convention.

The primary prior is uniform in `log10(rho_dense/rho_rare)` on [0, 6], a
scale-invariant contrast prior spanning 1 to 1e6.  This is not the triangular
ratio prior induced by two independent bounded log-density coordinates.  A
shorter [0, 4] run tests the only subjective bound.

## Identifiability checks

- A common shift of both archived log densities over {invariance['common_log_density_shifts_tested']} changed the old log likelihood by at most {invariance['shifted_log_likelihood_peak_to_peak']:.3e} and the predictions by at most {invariance['maximum_shifted_prediction_relative_difference']:.3e} in relative terms.
- Mapping the archived 11-coordinate MAP into the ratio form changed its predictions by {invariance['mapped_map_prediction_relative_difference']:.3e}; over 32 archived posterior states the maximum relative prediction difference was {invariance['maximum_mapped_prediction_relative_difference_over_32_old_samples']:.3e}.
- The whitened model-prediction Jacobian has numerical rank {jacobian['rank']} in all tested finite-difference step sizes.  Thus the identifiable parameter count is {jacobian['rank']} and the ordinary residual degrees of freedom are 11-{jacobian['rank']}={jacobian['ordinary_residual_degrees_of_freedom']}.

## Primary posterior and fit

- `log10(rho_dense/rho_rare)` = {ratio_median:.5g} (-{ratio_median-ratio_q16:.3g}, +{ratio_q84-ratio_median:.3g}); the archived transformed median is {old_ratio_median:.5g}.
- MAP chi-square: Area 1 = {primary_summary['chi_square_area1_at_MAP']:.5g}, Area 2 = {primary_summary['chi_square_area2_at_MAP']:.5g}, total = {primary_summary['chi_square_total_at_MAP']:.5g}.  The archived 11-coordinate MAP total is {invariance['publication_map_chi_square_total']:.5g}.
- LOS-corrected total mass: Area 1 = {format_interval(area1_mass)} Msun; Area 2 foreground normalization = {format_interval(area2_mass)} Msun.  The rear-wall consistency mass is not added as a second Homunculus.
- Mean walker acceptance fraction = {diagnostics['acceptance_fraction_mean']:.4f}.  Autocorrelation times, effective sample sizes, split-Rhat values, and walker traces are saved with the run.  The sampler used a fixed step count and no autocorrelation-time stopping rule.

## Prior sensitivity

Changing the explicit upper bound from 6 to 4 gives a ratio median of
{sensitivity_ratio:.5g} versus {ratio_median:.5g} in the primary run and a MAP
chi-square of {sensitivity_summary['chi_square_total_at_MAP']:.5g} versus
{primary_summary['chi_square_total_at_MAP']:.5g}.  Full parameter and mass
differences are in `prior_sensitivity_comparison.csv`.  Any larger differences
in the short sensitivity chain should be interpreted together with its saved
trace, autocorrelation, ESS, and split-Rhat diagnostics.

## Interpretation

The revised fit removes one exactly null coordinate; it does not add spectral
information.  Differences from the archived posterior can therefore arise
from replacing its induced ratio prior, finite-chain Monte Carlo variation,
and the fact that the new MAP was searched on an unthinned post-burn chain.
The likelihood, opacity/composition inputs, flux/error data, covering
fractions, temperature law, and physical mass conversions are unchanged.
"""
    output_path = primary_directory.parent / "validation_note.md"
    output_path.write_text(note, encoding="utf-8")
    return output_path


def metadata_payload(args: argparse.Namespace) -> dict[str, object]:
    data_files = [
        model.base.resolve_input("lobe.edge.data"),
        model.base.resolve_input("lobeedgedata2"),
        model.base.resolve_input("eps_Sil"),
        model.base.resolve_input("corundumAl203data"),
        model.base.resolve_input("iron_ordaldata"),
    ]
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": "Eta Carinae independent-overlap two-phase ratio validation",
        "parameter_names": list(model.PARAMETER_NAMES),
        "number_parameters": len(model.PARAMETER_NAMES),
        "number_positive_flux_measurements": 11,
        "ordinary_residual_degrees_of_freedom_if_full_rank": 1,
        "sampler": {
            "package": "emcee.EnsembleSampler",
            "walkers": args.walkers,
            "steps": args.steps,
            "burn": args.burn,
            "thin_for_posterior_summary_only": args.thin,
            "seed": args.seed,
            "fixed_length": True,
            "tau_based_stopping_rule": False,
        },
        "density_ratio_prior": {
            "coordinate": "log10(rho_dense,1/rho_rare,1)",
            "distribution": "uniform",
            "minimum": model.LOG_RATIO_MIN,
            "maximum": args.log_ratio_max,
            "interpretation": (
                "log-uniform density contrast; independent of the removed "
                "absolute density scale"
            ),
        },
        "temperature_law": {
            "beta": model.geometry.EMISSIVITY_BETA,
            "distance_exponent": model.geometry.TEMPERATURE_DISTANCE_EXPONENT,
            "area2_front_scale": model.geometry.AREA2_FRONT_TEMPERATURE_SCALE,
            "area2_back_scale": model.geometry.AREA2_BACK_TEMPERATURE_SCALE,
        },
        "projected_covering_fractions": {
            "area1_dense": model.base.AREA1_FILLING_FRACTION,
            "area2_dense_front": model.base.AREA2_FILLING_FRACTION,
            "area2_dense_rear": model.base.AREA2_FILLING_FRACTION,
            "area2_front_rear_masks": "statistically independent",
        },
        "los_radial_convention": (
            "LOS columns only in emission likelihood; LOS-to-radial factors "
            "only in grain-size cross-area ratios and physical masses"
        ),
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "emcee": emcee.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "source_hashes_sha256": {
            "two_phase_ratio_model.py": sha256(
                Path(model.__file__).resolve()
            ),
            "run_two_phase_ratio_validation.py": sha256(
                Path(__file__).resolve()
            ),
        },
        "input_hashes_sha256": {
            str(path.relative_to(PACKAGE_ROOT)): sha256(path)
            for path in data_files
        },
        "publication_posterior_sha256": sha256(PUBLICATION_POSTERIOR),
    }


def run(args: argparse.Namespace) -> None:
    output_directory = Path(args.output_dir).expanduser().resolve()
    if output_directory.exists() and any(output_directory.iterdir()):
        if not args.allow_overwrite:
            raise FileExistsError(
                f"Refusing to overwrite non-empty output directory: "
                f"{output_directory}"
            )
    output_directory.mkdir(parents=True, exist_ok=True)

    model.geometry.configure_temperature_beta(args.temperature_beta)
    area1_data = model.base.load_flux_data("lobe.edge.data")
    area2_data = model.base.load_flux_data("lobeedgedata2")
    number_data = len(area1_data[0]) + len(area2_data[0])
    if number_data != 11:
        raise RuntimeError(f"Expected 11 positive fluxes, found {number_data}.")

    generator = np.random.default_rng(args.seed)
    np.random.seed(args.seed)
    initial_positions = model.initialize_walkers(
        args.walkers, generator, args.log_ratio_max
    )

    print("\n============================================================")
    print("IDENTIFIABLE TWO-PHASE DENSITY-RATIO VALIDATION")
    print("============================================================")
    print(f"Data points / fitted parameters = {number_data} / {len(model.PARAMETER_NAMES)}")
    print(
        "Prior: uniform log10(rho_dense/rho_rare) on "
        f"[{model.LOG_RATIO_MIN:g}, {args.log_ratio_max:g}]"
    )
    print(
        f"Temperature beta={model.geometry.EMISSIVITY_BETA:g}; "
        f"distance exponent={model.geometry.TEMPERATURE_DISTANCE_EXPONENT:g}"
    )
    print("Area-2 foreground/rear projected masks are independent.")
    print("LOS columns enter the likelihood; radial factors remain physical only.")
    print("Fixed run length; no autocorrelation-time stopping rule.")

    # Build the shared opacity table before progress reporting begins.
    model.evaluate_models(
        initial_positions[0], area1_data[0], area2_data[0]
    )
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
    log_probability_values = np.asarray(
        sampler.get_log_prob(
            discard=args.burn, thin=args.thin, flat=True
        ),
        dtype=float,
    )
    if len(samples) == 0:
        raise RuntimeError("No posterior samples remain after burn/thinning.")

    post_burn_chain = raw_chain[args.burn:]
    post_burn_log_probability = raw_log_probability[args.burn:]
    best_flat_index = int(np.argmax(post_burn_log_probability))
    maximum = post_burn_chain.reshape(-1, len(model.PARAMETER_NAMES))[
        best_flat_index
    ]
    maximum_log_probability = float(
        post_burn_log_probability.reshape(-1)[best_flat_index]
    )
    q16, median, q84 = np.percentile(
        samples, [16.0, 50.0, 84.0], axis=0
    )
    best_flux_1, best_flux_2, state, _ = model.evaluate_models(
        maximum, area1_data[0], area2_data[0]
    )
    likelihood_1, likelihood_2 = model.log_likelihood_components(
        maximum, area1_data, area2_data
    )

    diagnostics, diagnostic_rows = chain_diagnostics(
        raw_chain, sampler.acceptance_fraction, args.burn
    )
    jacobian_summary, jacobian, scaled_jacobian = (
        numerical_prediction_jacobian(
            maximum, samples, area1_data, area2_data
        )
    )
    invariance = validate_legacy_invariance_and_equivalence(
        area1_data, area2_data
    )

    fit_summary: dict[str, object] = {
        "number_positive_flux_measurements": number_data,
        "number_fitted_coordinates": len(model.PARAMETER_NAMES),
        "jacobian_rank_at_MAP": jacobian_summary["rank"],
        "ordinary_residual_degrees_of_freedom": (
            number_data - int(jacobian_summary["rank"])
        ),
        "maximum_log_probability": maximum_log_probability,
        "chi_square_area1_at_MAP": float(-2.0 * likelihood_1),
        "chi_square_area2_at_MAP": float(-2.0 * likelihood_2),
        "chi_square_total_at_MAP": float(-2.0 * (likelihood_1 + likelihood_2)),
        "mean_acceptance_fraction": diagnostics["acceptance_fraction_mean"],
        "temperature_beta": model.geometry.EMISSIVITY_BETA,
        "temperature_distance_exponent": (
            model.geometry.TEMPERATURE_DISTANCE_EXPONENT
        ),
        "log10_density_ratio_prior_minimum": model.LOG_RATIO_MIN,
        "log10_density_ratio_prior_maximum": args.log_ratio_max,
        "fixed_sampler_steps": args.steps,
        "tau_based_stopping_rule_used": False,
    }

    write_csv(
        output_directory / "parameter_summary.csv",
        [
            "parameter", "posterior_q16", "posterior_median",
            "posterior_q84", "maximum_posterior",
        ],
        zip(model.PARAMETER_NAMES, q16, median, q84, maximum),
    )
    write_csv(
        output_directory / "maximum_posterior_derived.csv",
        ["derived_quantity", "maximum_posterior_value"],
        derived_rows(state),
    )
    write_csv(
        output_directory / "mass_summary.csv",
        MASS_HEADER,
        model.mass_rows(samples, maximum),
    )
    write_csv(
        output_directory / "autocorrelation_ess_rhat.csv",
        [
            "parameter", "integrated_autocorrelation_time_steps",
            "effective_sample_size_estimate", "post_burn_steps_per_tau",
            "split_rhat",
        ],
        diagnostic_rows,
    )
    write_csv(
        output_directory / "acceptance_fraction_by_walker.csv",
        ["walker", "acceptance_fraction"],
        enumerate(sampler.acceptance_fraction),
    )
    write_csv(
        output_directory / "jacobian_singular_values.csv",
        ["index", "singular_value"],
        enumerate(jacobian_summary["singular_values"], start=1),
    )
    required_front = area2_data[1] - state["back_seen_flux"]
    write_csv(
        output_directory / "maximum_posterior_area2_components.csv",
        [
            "wavelength_micron", "observed_flux_cgs", "model_total_flux_cgs",
            "model_front_flux_cgs", "model_attenuated_back_flux_cgs",
            "observed_minus_back_flux_cgs", "front_flux_fraction",
            "attenuated_back_flux_fraction", "tau_dense_front",
            "tau_rare_front", "tau_dense_back", "tau_rare_back",
        ],
        zip(
            area2_data[0], area2_data[1], best_flux_2,
            state["front_flux"], state["back_seen_flux"], required_front,
            state["front_flux_fraction"], state["back_flux_fraction"],
            state["tau_dense_front"], state["tau_rare_front"],
            state["tau_dense_back"], state["tau_rare_back"],
        ),
    )
    write_csv(
        output_directory / "maximum_posterior_predictions.csv",
        ["area", "wavelength_micron", "observed_flux_cgs", "error_cgs", "model_flux_cgs"],
        [
            ("Area 1", *values)
            for values in zip(area1_data[0], area1_data[1], area1_data[2], best_flux_1)
        ]
        + [
            ("Area 2", *values)
            for values in zip(area2_data[0], area2_data[1], area2_data[2], best_flux_2)
        ],
    )
    write_json(output_directory / "metadata.json", metadata_payload(args))
    write_json(output_directory / "fit_summary.json", fit_summary)
    write_json(output_directory / "chain_diagnostics.json", diagnostics)
    write_json(output_directory / "jacobian_rank.json", jacobian_summary)
    write_json(
        output_directory / "identifiability_validation.json", invariance
    )

    np.savez_compressed(
        output_directory / "posterior_samples.npz",
        samples=samples,
        log_probability=log_probability_values,
        parameter_names=np.asarray(model.PARAMETER_NAMES),
        maximum_posterior=maximum,
        maximum_log_probability=maximum_log_probability,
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
        output_directory / "prediction_jacobian_at_MAP.npz",
        jacobian_log10_flux=jacobian,
        whitened_posterior_scaled_jacobian=scaled_jacobian,
        parameter_names=np.asarray(model.PARAMETER_NAMES),
        prediction_labels=np.asarray(
            [f"area1_{value:g}_micron" for value in area1_data[0]]
            + [f"area2_{value:g}_micron" for value in area2_data[0]]
        ),
    )

    save_fit_figure(output_directory, maximum, area1_data, area2_data)
    save_trace_figure(output_directory, raw_chain, args.burn)
    write_old_new_comparison(
        output_directory, samples, maximum, fit_summary, invariance
    )

    print("\n--- Result summary ---")
    print(
        "chi2 Area 1 / Area 2 / total = "
        f"{-2.0*likelihood_1:.6f} / {-2.0*likelihood_2:.6f} / "
        f"{-2.0*(likelihood_1+likelihood_2):.6f}"
    )
    print(
        f"Jacobian rank / residual dof = {jacobian_summary['rank']} / "
        f"{fit_summary['ordinary_residual_degrees_of_freedom']}"
    )
    print(
        f"Mean acceptance fraction = "
        f"{diagnostics['acceptance_fraction_mean']:.6f}"
    )
    print(f"Saved complete run to {output_directory}")

    if args.reference_run:
        reference_directory = Path(args.reference_run).expanduser().resolve()
        comparison_path = write_prior_sensitivity_comparison(
            reference_directory, output_directory
        )
        note_path = write_validation_note(reference_directory, output_directory)
        print(f"Saved prior comparison to {comparison_path}")
        print(f"Saved validation note to {note_path}")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the ten-coordinate Eta Carinae two-phase density-ratio "
            "validation."
        )
    )
    parser.add_argument("--walkers", type=int, default=50)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--burn", type=int, default=3000)
    parser.add_argument("--thin", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261019)
    parser.add_argument(
        "--log-ratio-max", type=float, default=model.LOG_RATIO_DEFAULT_MAX
    )
    parser.add_argument("--temperature-beta", type=float, default=0.0)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--reference-run",
        help=(
            "Primary result directory; when supplied, write the prior-"
            "sensitivity comparison and validation note after this run"
        ),
    )
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--allow-overwrite", action="store_true")
    args = parser.parse_args()
    if args.walkers < 2 * len(model.PARAMETER_NAMES):
        parser.error(
            f"walkers must be at least {2*len(model.PARAMETER_NAMES)}"
        )
    if args.steps < 2:
        parser.error("steps must be at least 2")
    if args.burn < 0 or args.burn >= args.steps:
        parser.error("burn must satisfy 0 <= burn < steps")
    if args.thin < 1:
        parser.error("thin must be at least 1")
    if args.log_ratio_max <= model.LOG_RATIO_MIN:
        parser.error("log-ratio-max must exceed zero")
    if not np.isfinite(args.temperature_beta) or args.temperature_beta <= -4.0:
        parser.error("temperature-beta must be finite and greater than -4")
    return args


if __name__ == "__main__":
    run(parse_arguments())
