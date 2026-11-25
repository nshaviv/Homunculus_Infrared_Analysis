#!/usr/bin/env python3
"""Run the fixed-tau single-phase fit with one shared calibration amplitude."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import emcee
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import calculate_single_phase_mass as mass_model
import single_phase_fit as publication
import single_phase_global_calibration_model as model
from project_paths import MODEL_INPUT_DIR, PACKAGE_ROOT, SMITH_GEOMETRY_DIR
from run_two_phase_ratio_validation import split_rhat


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def write_csv(path: Path, header, rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def percentile_rows(names, samples):
    quantiles = np.percentile(samples, [16.0, 50.0, 84.0], axis=0)
    return [
        (name, quantiles[0, i], quantiles[1, i], quantiles[2, i])
        for i, name in enumerate(names)
    ]


def calculate_kappa_reference(samples, opacity, size_integration_points):
    reference_grid = publication.interpolate_wavelength_grid(
        opacity.mixture, np.asarray([18.0])
    )
    values = np.empty(len(samples))
    for index, sample in enumerate(samples):
        values[index] = publication.effective_kappa_powerlaw(
            sample[2],
            sample[3],
            sample[4],
            reference_grid,
            size_integration_points,
        )[0]
    return values


def derived_and_mass_products(samples, kappa_reference):
    number_a50 = publication.distribution_quantile(
        samples[:, 2], samples[:, 3], samples[:, 4], 0.5, False
    )
    mass_a50 = publication.distribution_quantile(
        samples[:, 2], samples[:, 3], samples[:, 4], 0.5, True
    )
    sigma_dust1 = 0.3 / kappa_reference
    sigma_dust2 = 0.1 / kappa_reference
    derived = {
        "a50_number_micron": number_a50,
        "a50_mass_micron": mass_a50,
        "kappa_18_cm2_g_dust": kappa_reference,
        "sigma_dust_area1_LOS_g_cm2": sigma_dust1,
        "sigma_dust_area2_LOS_g_cm2": sigma_dust2,
    }

    velocity_latitude, velocity = mass_model.load_two_column_csv(
        SMITH_GEOMETRY_DIR / "v_vs_theta.csv", "theta", "v"
    )
    mass_latitude, mass_shape = mass_model.load_two_column_csv(
        SMITH_GEOMETRY_DIR / "Mass-per-SolidAngle.csv", "theta", "dMdOmega"
    )
    anchors = {}
    for area in (mass_model.AREA_1, mass_model.AREA_2):
        anchors[area.name] = mass_model.calculate_area_mass(
            area,
            velocity_latitude,
            velocity,
            mass_latitude,
            mass_shape,
            kappa_18_cm2_g_dust=1.0,
            total_to_dust=100.0,
            distance_pc=2300.0,
            age_years=160.0,
        )
    masses = {
        "area1_total_mass_without_LOS_correction": (
            anchors["Area 1"]["mass_uncorrected_msun"] / kappa_reference
        ),
        "area1_total_mass_with_LOS_correction": (
            anchors["Area 1"]["mass_los_corrected_msun"] / kappa_reference
        ),
        "area2_total_mass_without_LOS_correction": (
            anchors["Area 2"]["mass_uncorrected_msun"] / kappa_reference
        ),
        "area2_total_mass_with_LOS_correction": (
            anchors["Area 2"]["mass_los_corrected_msun"] / kappa_reference
        ),
    }
    return derived, masses


def chain_diagnostics(sampler, raw_chain, burn):
    tau_warning = None
    try:
        tau = np.asarray(sampler.get_autocorr_time(tol=0), dtype=float)
    except Exception as error:  # pragma: no cover - emcee version dependent
        tau = np.full(raw_chain.shape[-1], np.nan)
        tau_warning = repr(error)
    post_steps = raw_chain.shape[0] - burn
    effective_sample_size = raw_chain.shape[1] * post_steps / tau
    rhat = split_rhat(raw_chain[burn:])
    acceptance = np.asarray(sampler.acceptance_fraction)
    return {
        "number_walkers": int(raw_chain.shape[1]),
        "post_burn_steps_per_walker": int(post_steps),
        "acceptance_fraction_mean": float(np.mean(acceptance)),
        "acceptance_fraction_median": float(np.median(acceptance)),
        "acceptance_fraction_minimum": float(np.min(acceptance)),
        "acceptance_fraction_maximum": float(np.max(acceptance)),
        "autocorrelation_time_steps": tau.tolist(),
        "effective_sample_size_estimate": effective_sample_size.tolist(),
        "post_burn_steps_per_tau": (post_steps / tau).tolist(),
        "walker_split_rhat_heuristic": rhat.tolist(),
        "autocorrelation_estimation_warning": tau_warning,
        "tau_based_stopping_rule_used": False,
    }


def prediction_log10(prepared, theta_physical):
    transformed = model.physical_to_transformed(theta_physical)
    flux1, flux2, _ = prepared.evaluate_transformed(transformed)
    return np.log10(np.concatenate([flux1, flux2]))


def numerical_jacobian(prepared, median, samples):
    scale = np.std(samples, axis=0, ddof=1)
    base_steps = np.maximum(1.0e-6 * np.maximum(np.abs(median), 1.0), 1.0e-6 * scale)
    sigma_log = np.concatenate(
        [prepared.sigma_log10_area1, prepared.sigma_log10_area2]
    )
    trials = []
    saved_jacobian = None
    saved_scaled = None
    for factor in (0.5, 1.0, 2.0):
        jacobian = np.empty((len(sigma_log), len(median)))
        for column in range(len(median)):
            step = factor * base_steps[column]
            upper = median.copy()
            lower = median.copy()
            upper[column] += step
            lower[column] -= step
            jacobian[:, column] = (
                prediction_log10(prepared, upper)
                - prediction_log10(prepared, lower)
            ) / (2.0 * step)
        scaled = jacobian * scale[np.newaxis, :] / sigma_log[:, np.newaxis]
        singular = np.linalg.svd(scaled, compute_uv=False)
        tolerance = max(scaled.shape) * np.finfo(float).eps * singular[0]
        rank = int(np.sum(singular > tolerance))
        trials.append(
            {
                "finite_difference_step_factor": factor,
                "rank": rank,
                "matrix_rank_tolerance": float(tolerance),
                "singular_values": singular.tolist(),
            }
        )
        if factor == 1.0:
            saved_jacobian = jacobian
            saved_scaled = scaled
    singular = np.linalg.svd(saved_scaled, compute_uv=False)
    summary = {
        "number_predictions": 11,
        "number_parameters": 6,
        "rank": trials[1]["rank"],
        "ordinary_residual_degrees_of_freedom": 5,
        "prediction_space": "log10 calibrated flux whitened by exact lognormal widths",
        "parameter_column_scaling": "posterior standard deviation",
        "posterior_parameter_scale": scale.tolist(),
        "finite_difference_base_steps": base_steps.tolist(),
        "singular_values": singular.tolist(),
        "condition_number": float(singular[0] / singular[-1]),
        "step_sensitivity_trials": trials,
    }
    return summary, saved_jacobian, saved_scaled


def posterior_predictive(samples, opacity, prepared, args):
    generator = np.random.default_rng(args.seed + 1)
    count = min(args.predictive_draws, len(samples))
    indices = generator.choice(len(samples), size=count, replace=False)
    selected = samples[indices]
    wavelength = np.logspace(np.log10(2.0), np.log10(100.0), args.predictive_grid_points)
    flux1 = np.empty((count, len(wavelength)))
    flux2 = np.empty_like(flux1)
    observed1 = np.empty((count, len(prepared.area1.flux_cgs)))
    observed2 = np.empty((count, len(prepared.area2.flux_cgs)))
    for index, sample in enumerate(selected):
        flux1[index], flux2[index], _ = model.evaluate_physical_on_grid(
            sample,
            wavelength,
            opacity,
            size_integration_points=args.size_integration_points,
        )
        transformed = model.physical_to_transformed(sample)
        observed1[index], observed2[index], _ = prepared.evaluate_transformed(transformed)
    q1 = np.percentile(flux1, [16.0, 50.0, 84.0], axis=0)
    q2 = np.percentile(flux2, [16.0, 50.0, 84.0], axis=0)
    oq1 = np.percentile(observed1, [16.0, 50.0, 84.0], axis=0)
    oq2 = np.percentile(observed2, [16.0, 50.0, 84.0], axis=0)
    replicated1 = 10.0 ** (
        np.log10(observed1)
        + generator.normal(size=observed1.shape) * prepared.sigma_log10_area1
    )
    replicated2 = 10.0 ** (
        np.log10(observed2)
        + generator.normal(size=observed2.shape) * prepared.sigma_log10_area2
    )
    rq1 = np.percentile(replicated1, [16.0, 50.0, 84.0], axis=0)
    rq2 = np.percentile(replicated2, [16.0, 50.0, 84.0], axis=0)
    return {
        "indices": indices,
        "wavelength": wavelength,
        "area1": q1,
        "area2": q2,
        "observed_area1": oq1,
        "observed_area2": oq2,
        "replicated_area1": rq1,
        "replicated_area2": rq2,
    }


def save_predictive(output, predictive, prepared):
    rows = []
    for area, quantiles in (("Area 1", predictive["area1"]), ("Area 2", predictive["area2"])):
        rows.extend(
            (area, wavelength, quantiles[0, i], quantiles[1, i], quantiles[2, i])
            for i, wavelength in enumerate(predictive["wavelength"])
        )
    write_csv(
        output / "posterior_predictive_spectra.csv",
        ["area", "wavelength_micron", "flux_q16_cgs", "flux_median_cgs", "flux_q84_cgs"],
        rows,
    )
    observed_rows = []
    for area, data, latent, replicated in (
        ("Area 1", prepared.area1, predictive["observed_area1"], predictive["replicated_area1"]),
        ("Area 2", prepared.area2, predictive["observed_area2"], predictive["replicated_area2"]),
    ):
        for i, wavelength in enumerate(data.wavelength_micron):
            observed_rows.append(
                (
                    area,
                    wavelength,
                    data.flux_cgs[i],
                    data.error_cgs[i],
                    latent[0, i], latent[1, i], latent[2, i],
                    replicated[0, i], replicated[1, i], replicated[2, i],
                )
            )
    write_csv(
        output / "posterior_predictive_at_observed_wavelengths.csv",
        [
            "area", "wavelength_micron", "observed_flux_cgs", "sigma_F_cgs",
            "latent_flux_q16_cgs", "latent_flux_median_cgs", "latent_flux_q84_cgs",
            "replicated_flux_q16_cgs", "replicated_flux_median_cgs", "replicated_flux_q84_cgs",
        ],
        observed_rows,
    )


def save_figures(output, predictive, prepared, raw_chain, burn):
    figure, axes = plt.subplots(1, 2, figsize=(15, 5.8), sharey=True)
    for axis, area, data, quantiles, color in (
        (axes[0], "Area 1", prepared.area1, predictive["area1"], "#9b2226"),
        (axes[1], "Area 2", prepared.area2, predictive["area2"], "#005f73"),
    ):
        axis.fill_between(
            predictive["wavelength"], quantiles[0], quantiles[2], color=color, alpha=0.20,
            label="Posterior 16-84%",
        )
        axis.plot(predictive["wavelength"], quantiles[1], color=color, lw=2.2, label="Posterior median")
        axis.errorbar(
            data.wavelength_micron, data.flux_cgs, yerr=data.error_cgs, fmt="o", color="black",
            capsize=3, label="Data (5% + 3 Jy)", zorder=5,
        )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlim(4.0, 32.0)
        axis.set_xlabel(r"Wavelength [$\mu$m]")
        axis.set_title(f"{area}: fixed-tau single phase")
        axis.grid(alpha=0.22, which="both")
        axis.legend(fontsize=8)
    axes[0].set_ylabel(r"Flux [CGS]")
    figure.tight_layout()
    figure.savefig(output / "joint_fit_posterior_predictive.png", dpi=220, bbox_inches="tight")
    plt.close(figure)

    trace_figure, trace_axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True)
    for index, (axis, name) in enumerate(zip(trace_axes.flat, model.PARAMETER_NAMES)):
        axis.plot(raw_chain[:, :, index], color="black", alpha=0.10, lw=0.35)
        axis.axvline(burn, color="C3", ls="--", lw=1)
        axis.set_ylabel(name)
    trace_axes[-1, 0].set_xlabel("MCMC step")
    trace_axes[-1, 1].set_xlabel("MCMC step")
    trace_figure.suptitle("Single-phase walker traces; dashed line is fixed burn-in")
    trace_figure.tight_layout()
    trace_figure.savefig(output / "trace_diagnostics.png", dpi=180, bbox_inches="tight")
    plt.close(trace_figure)


def run(args):
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    opacity = publication.build_or_load_opacity_grid(
        MODEL_INPUT_DIR, output, args.opacity_cache, False
    )
    area1 = model.load_region_data(MODEL_INPUT_DIR, "lobe.edge.data", "Area 1")
    area2 = model.load_region_data(MODEL_INPUT_DIR, "lobeedgedata2", "Area 2")
    prepared = model.PreparedSinglePhaseModel(
        area1,
        area2,
        opacity,
        size_integration_points=args.size_integration_points,
    )

    generator = np.random.default_rng(args.seed)
    np.random.seed(args.seed)
    initial = prepared.initialize_walkers(args.walkers, generator)
    sampler = emcee.EnsembleSampler(args.walkers, len(model.PARAMETER_NAMES), prepared.log_probability)
    print(f"Running single-phase global-calibration MCMC: {args.walkers} walkers x {args.steps} steps...")
    sampler.run_mcmc(initial, args.steps, progress=not args.no_progress)

    raw_transformed = sampler.get_chain()
    raw_chain = model.transformed_to_physical(raw_transformed)
    raw_log_probability = sampler.get_log_prob()
    posterior_transformed = sampler.get_chain(discard=args.burn, thin=args.thin, flat=True)
    posterior = model.transformed_to_physical(posterior_transformed)
    posterior_log_probability = sampler.get_log_prob(discard=args.burn, thin=args.thin, flat=True)
    median = np.median(posterior, axis=0)

    posterior_chi = np.empty(len(posterior))
    for index, theta in enumerate(posterior_transformed):
        _, _, chi1, chi2, _, _ = prepared.likelihood_components(theta)
        posterior_chi[index] = chi1 + chi2
    median_transformed = model.physical_to_transformed(median)
    _, _, chi1, chi2, residual1, residual2 = prepared.likelihood_components(median_transformed)

    kappa_reference = calculate_kappa_reference(posterior, opacity, args.size_integration_points)
    derived, masses = derived_and_mass_products(posterior, kappa_reference)
    parameter_rows = percentile_rows(model.PARAMETER_NAMES, posterior)
    derived_rows = [
        (name, *np.percentile(values, [16.0, 50.0, 84.0]))
        for name, values in derived.items()
    ]
    mass_rows = [
        (name, *np.percentile(values, [16.0, 50.0, 84.0]), "Msun")
        for name, values in masses.items()
    ]
    write_csv(output / "parameter_summary.csv", ["parameter", "posterior_q16", "posterior_median", "posterior_q84"], parameter_rows)
    write_csv(output / "derived_summary.csv", ["quantity", "posterior_q16", "posterior_median", "posterior_q84"], derived_rows)
    write_csv(output / "mass_summary.csv", ["mass_quantity", "posterior_q16_Msun", "posterior_median_Msun", "posterior_q84_Msun", "units"], mass_rows)

    np.savez_compressed(
        output / "raw_chain.npz",
        chain=raw_chain,
        chain_transformed=raw_transformed,
        log_probability=raw_log_probability,
        initial_positions_transformed=initial,
        acceptance_fraction=sampler.acceptance_fraction,
        parameter_names=np.asarray(model.PARAMETER_NAMES),
    )
    np.savez_compressed(
        output / "posterior_samples.npz",
        samples=posterior,
        samples_transformed=posterior_transformed,
        log_probability=posterior_log_probability,
        posterior_median=median,
        posterior_chi_square=posterior_chi,
        parameter_names=np.asarray(model.PARAMETER_NAMES),
    )

    diagnostics = chain_diagnostics(sampler, raw_chain, args.burn)
    write_json(output / "chain_diagnostics.json", diagnostics)
    write_csv(
        output / "autocorrelation_ess_rhat.csv",
        ["parameter", "integrated_autocorrelation_time_steps", "effective_sample_size_estimate", "post_burn_steps_per_tau", "walker_split_rhat_heuristic"],
        zip(
            model.PARAMETER_NAMES,
            diagnostics["autocorrelation_time_steps"],
            diagnostics["effective_sample_size_estimate"],
            diagnostics["post_burn_steps_per_tau"],
            diagnostics["walker_split_rhat_heuristic"],
        ),
    )

    jacobian_summary, jacobian, scaled_jacobian = numerical_jacobian(prepared, median, posterior)
    write_json(output / "jacobian_rank.json", jacobian_summary)
    np.savez_compressed(
        output / "prediction_jacobian_at_posterior_median.npz",
        jacobian_log10_flux=jacobian,
        whitened_posterior_scaled_jacobian=scaled_jacobian,
        parameter_names=np.asarray(model.PARAMETER_NAMES),
    )

    residual_rows = []
    for area, data, residual in (("Area 1", area1, residual1), ("Area 2", area2, residual2)):
        residual_rows.extend(
            (area, wavelength, value, value**2)
            for wavelength, value in zip(data.wavelength_micron, residual)
        )
    write_csv(
        output / "chi_square_contributions_at_posterior_median.csv",
        ["area", "wavelength_micron", "standardized_log_residual", "chi_square_contribution"],
        residual_rows,
    )

    correlation = np.corrcoef(posterior, rowvar=False)
    amplitude_correlations = {
        name: float(correlation[-1, index])
        for index, name in enumerate(model.PARAMETER_NAMES[:-1])
    }
    write_json(
        output / "amplitude_parameter_degeneracy.json",
        {
            "amplitude_pearson_correlations": amplitude_correlations,
            "maximum_absolute_nonamplitude_correlation": float(
                max(abs(value) for value in amplitude_correlations.values())
            ),
            "interpretation": "posterior trade-off; inspect with Jacobian rank and singular values",
        },
    )

    predictive = posterior_predictive(posterior, opacity, prepared, args)
    save_predictive(output, predictive, prepared)
    np.savez_compressed(
        output / "posterior_predictive_draw_selection.npz",
        posterior_indices=predictive["indices"],
        wavelength_grid=predictive["wavelength"],
    )
    save_figures(output, predictive, prepared, raw_chain, args.burn)

    fit_summary = {
        "number_positive_flux_measurements": 11,
        "number_physical_coordinates": 5,
        "number_calibration_nuisance_coordinates": 1,
        "number_sampled_coordinates": 6,
        "ordinary_residual_degrees_of_freedom": 5,
        "chi_square_area1_at_posterior_median_parameters": chi1,
        "chi_square_area2_at_posterior_median_parameters": chi2,
        "chi_square_total_at_posterior_median_parameters": chi1 + chi2,
        "posterior_chi_square_q16": float(np.percentile(posterior_chi, 16.0)),
        "posterior_chi_square_median": float(np.median(posterior_chi)),
        "posterior_chi_square_q84": float(np.percentile(posterior_chi, 84.0)),
        "minimum_chi_square_in_saved_posterior": float(np.min(posterior_chi)),
        "jacobian_rank_at_posterior_median": jacobian_summary["rank"],
        "mean_acceptance_fraction": diagnostics["acceptance_fraction_mean"],
        "principal_curve": "posterior predictive median",
        "principal_band": "posterior predictive 16th-84th percentiles",
        "MAP_curve_or_mass_used": False,
        "tau_based_stopping_rule_used": False,
    }
    write_json(output / "fit_summary.json", fit_summary)

    archived = json.loads((PACKAGE_ROOT / "results" / "single_phase" / "summary.json").read_text(encoding="utf-8"))
    comparison_rows = []
    new_by_name = {row[0]: row[1:] for row in parameter_rows}
    for name in publication.PARAMETER_NAMES:
        old = archived["parameters"][name]
        new = new_by_name[name]
        comparison_rows.append((name, old["q16"], old["median"], old["q84"], *new))
    comparison_rows.append(("global_calibration_amplitude", "", "", "", *new_by_name["global_calibration_amplitude"]))
    write_csv(
        output / "comparison_to_archived_single_phase.csv",
        ["parameter", "archived_q16", "archived_median", "archived_q84", "new_q16", "new_median", "new_q84"],
        comparison_rows,
    )

    input_paths = [
        MODEL_INPUT_DIR / name
        for name in ("eps_Sil", "corundumAl203data", "iron_ordaldata", "lobe.edge.data", "lobeedgedata2")
    ]
    source_paths = [
        Path(__file__).resolve(),
        Path(model.__file__).resolve(),
        Path(publication.__file__).resolve(),
        Path(mass_model.__file__).resolve(),
    ]
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": "fixed-tau single-phase power-law grain distribution with one shared calibration amplitude",
        "parameter_names": list(model.PARAMETER_NAMES),
        "number_positive_flux_measurements": 11,
        "number_physical_parameters": 5,
        "number_calibration_nuisance_parameters": 1,
        "number_sampled_parameters": 6,
        "fixed_optical_depths": {"area1_tau18": 0.3, "area2_tau18": 0.1},
        "flux_uncertainty": {
            "formula": "sqrt((0.05*F_obs)^2 + (3 Jy)^2)",
            "fractional_term": 0.05,
            "background_floor_Jy": 3.0,
            "likelihood_space": "Gaussian in log10 flux",
            "sigma_log10_formula": "sqrt(log(1+(sigma_F/F_obs)^2))/ln(10)",
        },
        "global_calibration": {
            "operation": "one common A multiplies complete Area-1 and Area-2 spectra at every wavelength after transfer",
            "prior": "Normal(1, 0.15^2), restricted to A>0",
            "does_not_scale": "tau, kappa, surface density, grain distribution, or mass",
        },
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
        "posterior_predictive": {
            "draws": min(args.predictive_draws, len(posterior)),
            "grid_points": args.predictive_grid_points,
        },
        "input_hashes_sha256": {str(path.relative_to(PACKAGE_ROOT)): sha256(path) for path in input_paths},
        "source_hashes_sha256": {path.name: sha256(path) for path in source_paths},
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "emcee": emcee.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    write_json(output / "metadata.json", metadata)

    amplitude_row = new_by_name["global_calibration_amplitude"]
    mass_by_name = {row[0]: row[1:] for row in mass_rows}
    note = f"""# Single-phase global-calibration validation

This independent run preserves the archived fixed optical depths, composition,
power-law grain distribution, data, and LOS/radial mass calculation.  It adds
one positive global calibration amplitude shared by both areas and all
wavelengths.  Pointwise errors are `sqrt((0.05 F_obs)^2 + (3 Jy)^2)` and the
log-flux likelihood uses the exact moment-matched lognormal width
`sqrt(log(1+(sigma_F/F_obs)^2))/ln(10)`.

The posterior calibration amplitude is {amplitude_row[1]:.4f}
[{amplitude_row[0]:.4f}, {amplitude_row[2]:.4f}].  Chi-square at the
posterior-median parameter vector is {chi1 + chi2:.3f}
({chi1:.3f} Area 1 and {chi2:.3f} Area 2).  There are 11 positive fluxes and
6 sampled coordinates, hence 5 ordinary residual degrees of freedom.  The
prediction Jacobian rank is {jacobian_summary['rank']}/6.

LOS-corrected masses are
{mass_by_name['area1_total_mass_with_LOS_correction'][1]:.4f} Msun for Area 1
and {mass_by_name['area2_total_mass_with_LOS_correction'][1]:.4f} Msun for
Area 2 (posterior medians).  Principal curves, bands, parameters, and masses
are posterior summaries; no MAP curve or MAP mass is used.

Mean acceptance is {diagnostics['acceptance_fraction_mean']:.4f}; estimated
autocorrelation times span {np.nanmin(diagnostics['autocorrelation_time_steps']):.1f}-
{np.nanmax(diagnostics['autocorrelation_time_steps']):.1f} steps, ESS spans
{np.nanmin(diagnostics['effective_sample_size_estimate']):.0f}-
{np.nanmax(diagnostics['effective_sample_size_estimate']):.0f}, and the
largest walker-split R-hat heuristic is
{np.nanmax(diagnostics['walker_split_rhat_heuristic']):.4f}.  The sampler was
fixed-length and used no tau-based stopping rule.  Archived single-phase
source and result files were not overwritten.
"""
    (output / "validation_note.md").write_text(note, encoding="utf-8")

    print("\n--- Single-phase posterior result summary ---")
    print(f"chi2 Area1 / Area2 / total = {chi1:.6f} / {chi2:.6f} / {chi1 + chi2:.6f}")
    print(f"Jacobian rank = {jacobian_summary['rank']} / 6")
    print(f"Mean acceptance fraction = {diagnostics['acceptance_fraction_mean']:.6f}")
    print(f"Saved complete run to {output}")


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PACKAGE_ROOT / "results" / "single_phase_global_calibration_3jy" / "primary",
    )
    parser.add_argument(
        "--opacity-cache",
        type=Path,
        default=PACKAGE_ROOT / "results" / "single_phase" / "opacity_cache.npz",
    )
    parser.add_argument("--size-integration-points", type=int, default=64)
    parser.add_argument("--walkers", type=int, default=50)
    parser.add_argument("--steps", type=int, default=25000)
    parser.add_argument("--burn", type=int, default=5000)
    parser.add_argument("--thin", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261114)
    parser.add_argument("--predictive-draws", type=int, default=2000)
    parser.add_argument("--predictive-grid-points", type=int, default=500)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    if args.walkers < 2 * len(model.PARAMETER_NAMES):
        parser.error("walkers must be at least twice the parameter count")
    if not (0 <= args.burn < args.steps):
        parser.error("burn must satisfy 0 <= burn < steps")
    if args.thin < 1 or args.size_integration_points < 16:
        parser.error("thin must be positive and size integration points at least 16")
    return args


if __name__ == "__main__":
    run(parse_arguments())
