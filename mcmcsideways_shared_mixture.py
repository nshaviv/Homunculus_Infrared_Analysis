#!/usr/bin/env python3
"""Joint two-area MCMC with one shared dust mixture.

The two areas are fitted simultaneously.  They share exactly one set of dust
mass fractions, while retaining separate temperatures, columns/densities, and
grain-size distributions.

Shared between Area 1 and Area 2
--------------------------------
* silicate, corundum, iron, graphite, and SiC mass fractions;
* corundum = 0.005 and iron = 0.005 are fixed;
* graphite and SiC are optional fitted fractions;
* silicate = 0.990 - graphite - SiC, so all fractions sum to one.

Independent for the two areas
-----------------------------
* dense and rare temperatures;
* the original Area-1 volume densities and total column;
* the original Area-2 dense and rare columns;
* w_small, a_small, and a_large.

The Area-1 sideways-slab and Area-2 standard transfer equations are unchanged.
The opacity readers and optical constants come from
``mcmcsideways_graphite_sic.py``.  No result is passed from one area to the
other except the shared composition inside the joint likelihood.

The default run compares baseline, graphite, and graphite+SiC joint fits.  A
raw chi-square decrease is not enough to establish an added dust species, so
the script also prints AIC/BIC and convergence diagnostics.  There are only 11
combined data points but 15-17 free parameters; the code reports this explicit
identifiability warning rather than presenting the composition as a detection.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import emcee as mc
import numpy as np

import mcmcsideways_graphite_sic as base
import matplotlib.pyplot as plt


BASE_PARAMETER_COUNT = 15


@dataclass(frozen=True)
class JointFitResult:
    mode: str
    parameter_names: tuple[str, ...]
    median: np.ndarray
    q16: np.ndarray
    q84: np.ndarray
    maximum_likelihood: np.ndarray
    composition: dict[str, float]
    wavelength_area1: np.ndarray
    flux_area1: np.ndarray
    error_area1: np.ndarray
    wavelength_area2: np.ndarray
    flux_area2: np.ndarray
    error_area2: np.ndarray
    wavelength_model: np.ndarray
    model_area1: np.ndarray
    model_area2: np.ndarray
    chi2_area1: float
    chi2_area2: float
    chi2_total: float
    n_data: int
    n_parameters: int
    degrees_of_freedom: int
    reduced_chi2: float
    aic: float
    bic: float
    acceptance_fraction: float
    tau_max: float
    converged_50tau: bool


# =============================================================================
# JOINT PARAMETERIZATION
# =============================================================================

def parameter_names(mode: str) -> tuple[str, ...]:
    names = [
        # Area 1: same eight parameters and order as mcmcsideways.py.
        "area1_log10_rho_dense",
        "area1_log10_rho_rare",
        "area1_T_dense_K",
        "area1_T_rare_K",
        "area1_w_small",
        "area1_a_small_micron",
        "area1_a_large_micron",
        "area1_log10_sigma_total",
        # Area 2: original parameters except composition, which is shared.
        "area2_T_dense_K",
        "area2_T_rare_K",
        "area2_log10_sigma_dense",
        "area2_log10_sigma_rare",
        "area2_w_small",
        "area2_a_small_micron",
        "area2_a_large_micron",
    ]
    if mode in ("graphite", "graphite_sic"):
        names.append("shared_graphite_fraction")
    if mode == "graphite_sic":
        names.append("shared_sic_fraction")
    return tuple(names)


def initial_guess_and_noise(mode: str) -> tuple[np.ndarray, np.ndarray]:
    initial = [
        -16.0,
        -18.0,
        130.0,
        480.0,
        0.6,
        0.2,
        3.8,
        -4.0,
        150.0,
        250.0,
        -2.5,
        -4.5,
        0.5,
        0.1,
        4.0,
    ]
    noise = [
        0.3,
        0.3,
        5.0,
        5.0,
        0.05,
        0.05,
        0.5,
        0.2,
        5.0,
        5.0,
        0.2,
        0.2,
        0.05,
        0.05,
        0.5,
    ]
    if mode in ("graphite", "graphite_sic"):
        initial.append(0.02)
        noise.append(0.01)
    if mode == "graphite_sic":
        initial.append(0.01)
        noise.append(0.008)
    return np.asarray(initial), np.asarray(noise)


def shared_composition(mode: str, theta: np.ndarray) -> dict[str, float]:
    graphite = 0.0
    sic = 0.0
    if mode in ("graphite", "graphite_sic"):
        graphite = float(theta[BASE_PARAMETER_COUNT])
    if mode == "graphite_sic":
        sic = float(theta[BASE_PARAMETER_COUNT + 1])
    return {
        "silicate": base.BASE_SILICATE_FRACTION - graphite - sic,
        "corundum": base.AREA1_CORUNDUM_FRACTION,
        "iron": base.AREA1_IRON_FRACTION,
        "graphite": graphite,
        "sic": sic,
    }


def log_prior(mode: str, theta: np.ndarray) -> float:
    if len(theta) != len(parameter_names(mode)):
        return -np.inf

    (
        log_rho_dense_1,
        log_rho_rare_1,
        temperature_dense_1,
        temperature_rare_1,
        small_weight_1,
        small_radius_1,
        large_radius_1,
        log_sigma_total_1,
        temperature_dense_2,
        temperature_rare_2,
        log_sigma_dense_2,
        log_sigma_rare_2,
        small_weight_2,
        small_radius_2,
        large_radius_2,
    ) = theta[:BASE_PARAMETER_COUNT]

    area1_valid = (
        -20.0 <= log_rho_dense_1 <= -14.0
        and -22.0 <= log_rho_rare_1 <= -16.0
        and 50.0 <= temperature_dense_1 <= 800.0
        and 50.0 <= temperature_rare_1 <= 800.0
        and temperature_dense_1 <= temperature_rare_1
        and 0.2 <= small_weight_1 <= 1.0
        and 0.1 <= small_radius_1 <= 0.4
        and 0.1 <= large_radius_1 <= 7.0
        and small_radius_1 < large_radius_1
        and -6.0 <= log_sigma_total_1 <= -1.0
        and log_rho_dense_1 > log_rho_rare_1
    )
    area2_valid = (
        50.0 <= temperature_dense_2 <= 800.0
        and 50.0 <= temperature_rare_2 <= 800.0
        and temperature_dense_2 <= temperature_rare_2
        and -3.0 <= log_sigma_dense_2 <= -1.0
        and -6.0 <= log_sigma_rare_2 <= -3.5
        and 0.2 <= small_weight_2 <= 1.0
        and 0.1 <= small_radius_2 <= 0.4
        and 0.1 <= large_radius_2 <= 7.0
        and small_radius_2 < large_radius_2
    )
    if not area1_valid or not area2_valid:
        return -np.inf

    composition = shared_composition(mode, theta)
    if composition["graphite"] < 0.0 or composition["sic"] < 0.0:
        return -np.inf
    if composition["silicate"] < 0.0:
        return -np.inf
    return 0.0


def initialize_walkers(
    mode: str,
    walkers: int,
    generator: np.random.Generator,
) -> np.ndarray:
    initial, noise = initial_guess_and_noise(mode)
    positions: list[np.ndarray] = []
    attempts = 0
    while len(positions) < walkers:
        trial = initial + noise * generator.standard_normal(len(initial))
        attempts += 1
        if np.isfinite(log_prior(mode, trial)):
            positions.append(trial)
        if attempts > 100000:
            raise RuntimeError(f"Could not initialize walkers for {mode}")
    return np.vstack(positions)


# =============================================================================
# JOINT MODEL AND LIKELIHOOD
# =============================================================================

def evaluate_models(
    mode: str,
    theta: np.ndarray,
    opacity: dict[str, object],
    wavelength_area1: np.ndarray,
    wavelength_area2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    composition = shared_composition(mode, theta)
    (
        log_rho_dense_1,
        log_rho_rare_1,
        temperature_dense_1,
        temperature_rare_1,
        small_weight_1,
        small_radius_1,
        large_radius_1,
        log_sigma_total_1,
        temperature_dense_2,
        temperature_rare_2,
        log_sigma_dense_2,
        log_sigma_rare_2,
        small_weight_2,
        small_radius_2,
        large_radius_2,
    ) = theta[:BASE_PARAMETER_COUNT]

    # Same composition, evaluated through different size distributions.
    kappa_area1 = base.mixture_kappa(
        opacity,
        composition,
        small_weight_1,
        small_radius_1,
        large_radius_1,
    )
    kappa_area2 = base.mixture_kappa(
        opacity,
        composition,
        small_weight_2,
        small_radius_2,
        large_radius_2,
    )

    flux_area1 = base.model_sideways(
        kappa_area1,
        10.0**log_rho_dense_1,
        10.0**log_rho_rare_1,
        temperature_dense_1,
        temperature_rare_1,
        0.500,
        10.0**log_sigma_total_1,
        wavelength_area1,
    )
    flux_area2 = base.model_standard(
        kappa_area2,
        temperature_dense_2,
        temperature_rare_2,
        0.444,
        10.0**log_sigma_dense_2,
        10.0**log_sigma_rare_2,
        wavelength_area2,
    )
    return flux_area1, flux_area2, composition


def chi_square_components(
    mode: str,
    theta: np.ndarray,
    opacity: dict[str, object],
    data_area1: tuple[np.ndarray, ...],
    data_area2: tuple[np.ndarray, ...],
) -> tuple[float, float]:
    wavelength_1, observed_1, error_1 = data_area1
    wavelength_2, observed_2, error_2 = data_area2
    model_1, model_2, _ = evaluate_models(
        mode, theta, opacity, wavelength_1, wavelength_2
    )
    if (
        not np.all(np.isfinite(model_1))
        or not np.all(np.isfinite(model_2))
        or np.any(model_1 <= 0.0)
        or np.any(model_2 <= 0.0)
    ):
        return np.inf, np.inf
    log_error_1 = error_1 / (observed_1 * np.log(10.0))
    log_error_2 = error_2 / (observed_2 * np.log(10.0))
    chi2_1 = float(
        np.sum(((np.log10(model_1) - np.log10(observed_1)) / log_error_1) ** 2)
    )
    chi2_2 = float(
        np.sum(((np.log10(model_2) - np.log10(observed_2)) / log_error_2) ** 2)
    )
    return chi2_1, chi2_2


def run_joint_fit(
    data_dir: Path,
    output_dir: Path,
    opacity: dict[str, object],
    mode: str,
    walkers: int,
    steps: int,
    burn: int,
    thin: int,
    seed: int,
    progress: bool,
) -> JointFitResult:
    names = parameter_names(mode)
    ndim = len(names)
    if walkers < 2 * ndim:
        raise ValueError(f"{mode} requires at least {2 * ndim} walkers")

    data_area1 = base.load_region_data(data_dir, "area1")
    data_area2 = base.load_region_data(data_dir, "area2")
    generator = np.random.default_rng(seed)
    np.random.seed(seed)
    positions = initialize_walkers(mode, walkers, generator)

    def log_probability(theta: np.ndarray) -> float:
        prior = log_prior(mode, theta)
        if not np.isfinite(prior):
            return -np.inf
        chi2_1, chi2_2 = chi_square_components(
            mode, theta, opacity, data_area1, data_area2
        )
        if not np.isfinite(chi2_1 + chi2_2):
            return -np.inf
        return prior - 0.5 * (chi2_1 + chi2_2)

    print(f"\nRunning joint fit: {base.MODE_LABELS[mode]} ({steps} steps)...")
    sampler = mc.EnsembleSampler(walkers, ndim, log_probability)
    sampler.run_mcmc(positions, steps, progress=progress)

    samples = sampler.get_chain(discard=burn, thin=thin, flat=True)
    log_probabilities = sampler.get_log_prob(discard=burn, thin=thin, flat=True)
    if len(samples) == 0:
        raise RuntimeError("No post-burn samples; decrease --burn or --thin")
    q16, median, q84 = np.percentile(samples, [16, 50, 84], axis=0)
    maximum_likelihood = samples[int(np.argmax(log_probabilities))]

    chi2_area1, chi2_area2 = chi_square_components(
        mode, maximum_likelihood, opacity, data_area1, data_area2
    )
    chi2_total = chi2_area1 + chi2_area2
    n_data = len(data_area1[0]) + len(data_area2[0])
    n_parameters = ndim
    degrees_of_freedom = n_data - n_parameters
    reduced_chi2 = chi2_total / degrees_of_freedom if degrees_of_freedom > 0 else np.nan
    aic = chi2_total + 2.0 * n_parameters
    bic = chi2_total + n_parameters * np.log(n_data)

    try:
        tau = sampler.get_autocorr_time(tol=0)
        tau_max = float(np.max(tau))
        converged = bool(steps >= 50.0 * tau_max)
    except (mc.autocorr.AutocorrError, ValueError):
        tau_max = np.nan
        converged = False

    wavelength_model = np.logspace(
        np.log10(base.LAM_MIN_MICRON), np.log10(base.LAM_MAX_MICRON), 1000
    )
    model_area1, model_area2, composition = evaluate_models(
        mode, median, opacity, wavelength_model, wavelength_model
    )
    result = JointFitResult(
        mode=mode,
        parameter_names=names,
        median=median,
        q16=q16,
        q84=q84,
        maximum_likelihood=maximum_likelihood,
        composition=composition,
        wavelength_area1=data_area1[0],
        flux_area1=data_area1[1],
        error_area1=data_area1[2],
        wavelength_area2=data_area2[0],
        flux_area2=data_area2[1],
        error_area2=data_area2[2],
        wavelength_model=wavelength_model,
        model_area1=model_area1,
        model_area2=model_area2,
        chi2_area1=chi2_area1,
        chi2_area2=chi2_area2,
        chi2_total=chi2_total,
        n_data=n_data,
        n_parameters=n_parameters,
        degrees_of_freedom=degrees_of_freedom,
        reduced_chi2=reduced_chi2,
        aic=aic,
        bic=bic,
        acceptance_fraction=float(np.mean(sampler.acceptance_fraction)),
        tau_max=tau_max,
        converged_50tau=converged,
    )

    np.savez_compressed(
        output_dir / f"joint_{mode}_posterior.npz",
        samples=samples,
        log_probability=log_probabilities,
        parameter_names=np.asarray(names),
    )
    print_result(result)
    return result


# =============================================================================
# OUTPUT
# =============================================================================

def print_result(result: JointFitResult) -> None:
    print(f"--- Joint fit | {base.MODE_LABELS[result.mode]} ---")
    for name, q16, median, q84 in zip(
        result.parameter_names, result.q16, result.median, result.q84
    ):
        print(
            f"{name:28s}: {median:.6g} "
            f"(-{median - q16:.3g}, +{q84 - median:.3g})"
        )
    print("Shared composition mass fractions at posterior median:")
    for species, fraction in result.composition.items():
        print(f"  {species:10s}: {fraction:.6f}")
    print(f"chi2 Area 1              : {result.chi2_area1:.6g}")
    print(f"chi2 Area 2              : {result.chi2_area2:.6g}")
    print(f"chi2 total               : {result.chi2_total:.6g}")
    print(f"data points / parameters : {result.n_data} / {result.n_parameters}")
    if result.degrees_of_freedom <= 0:
        print(
            "WARNING: parameters >= data points; the shared composition is "
            "not statistically identifiable from these data alone."
        )
    print(f"reduced chi2             : {result.reduced_chi2:.6g}")
    print(f"AIC                      : {result.aic:.6g}")
    print(f"BIC                      : {result.bic:.6g}")
    print(f"mean acceptance fraction : {result.acceptance_fraction:.4f}")
    if np.isfinite(result.tau_max):
        print(f"maximum autocorr. time   : {result.tau_max:.2f} steps")
    else:
        print("maximum autocorr. time   : unavailable")
    print(f"chain >= 50 tau          : {result.converged_50tau}")


def print_comparison(results: list[JointFitResult]) -> None:
    print("\n================ JOINT MODEL COMPARISON ================")
    baseline = next((item for item in results if item.mode == "baseline"), None)
    print("model                     chi2_1    chi2_2    chi2_total       AIC       BIC")
    for result in results:
        suffix = ""
        if baseline is not None:
            suffix = (
                f"  DeltaAIC={result.aic - baseline.aic:+.3f}"
                f" DeltaBIC={result.bic - baseline.bic:+.3f}"
            )
        print(
            f"{result.mode:23s} {result.chi2_area1:9.3f} "
            f"{result.chi2_area2:9.3f} {result.chi2_total:13.3f} "
            f"{result.aic:9.3f} {result.bic:9.3f}{suffix}"
        )
    print("Lower AIC/BIC is preferred; negative deltas favor the added species.")
    if any(result.n_parameters >= result.n_data for result in results):
        print(
            "CAUTION: k >= n. These criteria are descriptive only; they do not "
            "constitute a graphite or SiC detection."
        )


def save_summary(results: list[JointFitResult], output_dir: Path) -> None:
    csv_path = output_dir / "shared_mixture_model_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "model",
                "chi2_area1",
                "chi2_area2",
                "chi2_total",
                "n_data",
                "n_parameters",
                "degrees_of_freedom",
                "reduced_chi2",
                "AIC",
                "BIC",
                "acceptance_fraction",
                "tau_max_steps",
                "chain_ge_50tau",
                "silicate_fraction",
                "corundum_fraction",
                "iron_fraction",
                "graphite_fraction",
                "sic_fraction",
            ]
        )
        for result in results:
            writer.writerow(
                [
                    result.mode,
                    result.chi2_area1,
                    result.chi2_area2,
                    result.chi2_total,
                    result.n_data,
                    result.n_parameters,
                    result.degrees_of_freedom,
                    result.reduced_chi2,
                    result.aic,
                    result.bic,
                    result.acceptance_fraction,
                    result.tau_max,
                    result.converged_50tau,
                    result.composition["silicate"],
                    result.composition["corundum"],
                    result.composition["iron"],
                    result.composition["graphite"],
                    result.composition["sic"],
                ]
            )

    json_path = output_dir / "shared_mixture_fit_parameters.json"
    payload: list[dict[str, object]] = []
    for result in results:
        payload.append(
            {
                "model": result.mode,
                "shared_composition_at_median": result.composition,
                "parameters": {
                    name: {
                        "q16": float(q16),
                        "median": float(median),
                        "q84": float(q84),
                    }
                    for name, q16, median, q84 in zip(
                        result.parameter_names,
                        result.q16,
                        result.median,
                        result.q84,
                    )
                },
                "fit_statistics_at_maximum_likelihood": {
                    "chi2_area1": result.chi2_area1,
                    "chi2_area2": result.chi2_area2,
                    "chi2_total": result.chi2_total,
                    "n_data": result.n_data,
                    "n_parameters": result.n_parameters,
                    "degrees_of_freedom": result.degrees_of_freedom,
                    "AIC": result.aic,
                    "BIC": result.bic,
                },
                "chain": {
                    "acceptance_fraction": result.acceptance_fraction,
                    "tau_max_steps": result.tau_max,
                    "chain_ge_50tau": result.converged_50tau,
                },
            }
        )
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
    print(f"Saved comparison: {csv_path}")
    print(f"Saved parameters: {json_path}")


def make_plot(results: list[JointFitResult], output_dir: Path) -> Path:
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    colors = {
        "baseline": "#222222",
        "graphite": "#1f77b4",
        "graphite_sic": "#b22222",
    }
    for axis, area in zip(axes, ("area1", "area2")):
        reference = results[0]
        if area == "area1":
            wavelength_data = reference.wavelength_area1
            flux_data = reference.flux_area1
            error_data = reference.error_area1
        else:
            wavelength_data = reference.wavelength_area2
            flux_data = reference.flux_area2
            error_data = reference.error_area2
        axis.errorbar(
            wavelength_data,
            flux_data,
            yerr=error_data,
            fmt="o",
            color="black",
            markersize=5,
            label="Data",
            zorder=5,
        )
        for result in results:
            model = result.model_area1 if area == "area1" else result.model_area2
            axis.plot(
                result.wavelength_model,
                model,
                color=colors[result.mode],
                linewidth=2,
                label=f"{base.MODE_LABELS[result.mode]} (joint BIC={result.bic:.1f})",
            )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlim(base.LAM_MIN_MICRON, base.LAM_MAX_MICRON)
        axis.set_ylim(1e-26, 1e-19)
        axis.set_xlabel(r"Wavelength [$\mu$m]")
        axis.set_title("Area 1: independent size distribution" if area == "area1" else "Area 2: independent size distribution")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    axes[0].set_ylabel(r"$F_\nu$ [erg s$^{-1}$ cm$^{-2}$ Hz$^{-1}$]")
    figure.suptitle("Joint MCMC: shared composition, area-specific grain sizes")
    figure.tight_layout()
    path = output_dir / "shared_mixture_fit_comparison.png"
    figure.savefig(path, dpi=220, bbox_inches="tight")
    print(f"Saved plot: {path}")
    return path


# =============================================================================
# COMMAND LINE
# =============================================================================

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/Users/maggi/ηCar "),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "mcmc_shared_mixture_output",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=base.VALID_MODES,
        default=list(base.VALID_MODES),
    )
    parser.add_argument("--walkers", type=int, default=50)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--burn", type=int, default=1000)
    parser.add_argument("--thin", type=int, default=15)
    parser.add_argument("--seed", type=int, default=20260910)
    parser.add_argument("--rho-graphite", type=float, default=2.24)
    parser.add_argument("--rho-sic", type=float, default=3.22)
    parser.add_argument("--rebuild-opacity-cache", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--no-show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    if args.steps <= 1:
        raise ValueError("--steps must exceed 1")
    if not (0 <= args.burn < args.steps):
        raise ValueError("Require 0 <= --burn < --steps")
    if args.thin < 1:
        raise ValueError("--thin must be at least 1")
    if args.rho_graphite <= 0.0 or args.rho_sic <= 0.0:
        raise ValueError("Material densities must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    opacity = base.build_or_load_opacities(
        args.data_dir,
        args.output_dir,
        args.rho_graphite,
        args.rho_sic,
        args.rebuild_opacity_cache,
    )

    results: list[JointFitResult] = []
    for index, mode in enumerate(args.models, start=1):
        results.append(
            run_joint_fit(
                args.data_dir,
                args.output_dir,
                opacity,
                mode,
                args.walkers,
                args.steps,
                args.burn,
                args.thin,
                args.seed + index,
                not args.no_progress,
            )
        )

    print_comparison(results)
    save_summary(results, args.output_dir)
    make_plot(results, args.output_dir)
    if not args.no_show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
