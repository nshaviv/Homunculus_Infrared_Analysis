#!/usr/bin/env python3
"""Depth-resolved foreground heating for the Figure-8 hidden component.

The foreground screen is divided into plane-parallel layers.  The face toward
the 800-K hidden source is heated most strongly; the observer-facing surface is
shielded by the intervening screen.  Temperatures are obtained from local
radiative equilibrium, including reabsorption of the screen's incremental
thermal radiation in a discrete-ordinate approximation.  The emerging
increment is then transferred through all overlying layers toward the observer.

No new spectral parameter is fitted.  Alpha, both 100-micron optical depths,
the 800-K source temperature, Mie opacity, source--screen geometry, and the
unheated alpha-mixed spectrum are inherited from the accepted posterior.  As
in the preceding minimal refit, only the common hidden-source/screen area is
solved draw by draw for exact 100-micron closure.

The alpha baseline already contains ordinary lobe emission, so only the
heating-induced screen increment is added.  Scattering and lateral transfer
are neglected.  The hidden source is treated as a nearly normal incident disk;
its finite solid angle is retained in the heating rate.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np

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
OUTPUT_RESULTS = ROOT / "results" / "figure8_depth_resolved_foreground"
FIGURE_PDF = ROOT / "figures" / "figure8_depth_resolved_foreground.pdf"
FIGURE_PNG = ROOT / "figures" / "figure8_depth_resolved_foreground.png"

ENERGY_WAVELENGTH = np.geomspace(0.3, 1500.0, 220)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--draws",
        type=int,
        default=400,
        help="number of accepted posterior draws; 0 uses all",
    )
    parser.add_argument("--depth-zones", type=int, default=24)
    parser.add_argument("--angles", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261114)
    args = parser.parse_args()
    if args.draws < 0:
        parser.error("--draws must be non-negative")
    if args.depth_zones < 8:
        parser.error("use at least eight depth zones")
    if args.angles < 2:
        parser.error("use at least two angular ordinates")
    return args


def interval(values: np.ndarray) -> dict[str, float]:
    q16, median, q84 = np.percentile(values, [16.0, 50.0, 84.0])
    return {"q16": float(q16), "median": float(median), "q84": float(q84)}


def spectral_interval(values: np.ndarray) -> tuple[np.ndarray, ...]:
    return tuple(np.percentile(values, [16.0, 50.0, 84.0], axis=0))


def log_interpolate(x: np.ndarray, y: np.ndarray, requested: float) -> float:
    return float(np.exp(np.interp(np.log(requested), np.log(x), np.log(y))))


def band_rms_log(
    wavelength: np.ndarray,
    model: np.ndarray,
    observed: np.ndarray,
    minimum: float,
    maximum: float,
) -> float:
    keep = (wavelength >= minimum) & (wavelength <= maximum)
    return float(np.sqrt(np.mean(np.log(model[keep] / observed[keep]) ** 2)))


def integrate_frequency(values: np.ndarray) -> np.ndarray:
    frequency = heating.C_CGS / (ENERGY_WAVELENGTH * 1.0e-4)
    order = np.argsort(frequency)
    return np.trapezoid(np.asarray(values)[..., order], frequency[order], axis=-1)


def opacity_on_energy_grid(core_kappa: np.ndarray) -> np.ndarray:
    """Log-interpolate the Mie opacity and extend only for equilibrium."""
    core_kappa = np.asarray(core_kappa, dtype=float)
    output = np.exp(
        np.interp(
            np.log(ENERGY_WAVELENGTH),
            np.log(heating.CORE_WAVELENGTH),
            np.log(core_kappa),
        )
    )
    output[ENERGY_WAVELENGTH < heating.CORE_WAVELENGTH[0]] = core_kappa[0]
    long = heating.CORE_WAVELENGTH >= 70.0
    slope = float(
        np.polyfit(
            np.log(heating.CORE_WAVELENGTH[long]),
            np.log(core_kappa[long]),
            1,
        )[0]
    )
    beyond = ENERGY_WAVELENGTH > heating.CORE_WAVELENGTH[-1]
    output[beyond] = core_kappa[-1] * (
        ENERGY_WAVELENGTH[beyond] / heating.CORE_WAVELENGTH[-1]
    ) ** slope
    return np.maximum(output, np.finfo(float).tiny)


def diffuse_mean_intensity(
    source_increment: np.ndarray,
    total_tau: np.ndarray,
    angles: int,
) -> np.ndarray:
    """Return incremental J_nu at zone centers by angular quadrature."""
    zones, _ = source_increment.shape
    nodes, weights = np.polynomial.legendre.leggauss(angles)
    mu = 0.5 * (nodes + 1.0)
    weights = 0.5 * weights
    delta_tau = total_tau / zones
    mean = np.zeros_like(source_increment)

    for one_mu, weight in zip(mu, weights, strict=True):
        full_transmission = np.exp(-delta_tau / one_mu)
        half_transmission = np.exp(-0.5 * delta_tau / one_mu)
        forward = np.empty_like(source_increment)
        backward = np.empty_like(source_increment)

        boundary = np.zeros_like(total_tau)
        for zone in range(zones):
            source = source_increment[zone]
            forward[zone] = (
                boundary * half_transmission
                + source * (1.0 - half_transmission)
            )
            boundary = (
                boundary * full_transmission
                + source * (1.0 - full_transmission)
            )

        boundary.fill(0.0)
        for zone in range(zones - 1, -1, -1):
            source = source_increment[zone]
            backward[zone] = (
                boundary * half_transmission
                + source * (1.0 - half_transmission)
            )
            boundary = (
                boundary * full_transmission
                + source * (1.0 - full_transmission)
            )

        mean += 0.5 * weight * (forward + backward)
    return mean


def temperature_profile(
    direct_heating: np.ndarray,
    energy_kappa: np.ndarray,
    tau_foreground: np.ndarray,
    angles: int,
    base_planck: np.ndarray,
    lookup_temperature: np.ndarray,
    lookup_emission: np.ndarray,
    initial_temperature: np.ndarray | None = None,
) -> tuple[np.ndarray, int, float]:
    """Solve local equilibrium from the hidden-facing to observer-facing side."""
    if initial_temperature is None:
        temperature = np.interp(
            direct_heating, lookup_emission, lookup_temperature
        )
    else:
        temperature = np.asarray(initial_temperature, dtype=float).copy()

    maximum_change = np.inf
    iteration = 0
    for iteration in range(1, 181):
        source_increment = (
            heating.planck_nu(
                ENERGY_WAVELENGTH[None, :], temperature[:, None]
            )
            - base_planck[None, :]
        )
        diffuse = diffuse_mean_intensity(
            source_increment, tau_foreground, angles
        )
        diffuse_heating = 4.0 * np.pi * integrate_frequency(
            energy_kappa[None, :] * diffuse
        )
        target = direct_heating + diffuse_heating
        updated = np.interp(target, lookup_emission, lookup_temperature)
        # Ordinary Lambda iteration converges reliably here with mild damping.
        updated = 0.55 * updated + 0.45 * temperature
        maximum_change = float(np.max(np.abs(updated - temperature)))
        temperature = updated
        if maximum_change < 0.03:
            break
    return temperature, iteration, maximum_change


def emergent_increment(
    wavelength: np.ndarray,
    temperature: np.ndarray,
    base_temperature: float,
    total_tau: np.ndarray,
) -> np.ndarray:
    """Formal normal-ray solution through the layered screen toward Earth."""
    delta_tau = total_tau / len(temperature)
    transmission = np.exp(-delta_tau)
    intensity = np.zeros_like(wavelength)
    base_planck = heating.planck_nu(wavelength, base_temperature)
    # Zones are ordered hidden-facing to observer-facing.
    for one_temperature in temperature:
        source_increment = (
            heating.planck_nu(wavelength, float(one_temperature)) - base_planck
        )
        intensity = (
            intensity * transmission
            + source_increment * (1.0 - transmission)
        )
    return intensity


def solve_one_draw(
    sample: np.ndarray,
    wavelength: np.ndarray,
    observed: np.ndarray,
    baseline: np.ndarray,
    accepted_hidden: np.ndarray,
    accepted_area: float,
    accepted_mass: float,
    tau_foreground_100: float,
    depth_zones: int,
    angles: int,
    hidden_temperature_K: float = heating.T_HIDDEN_K,
    tau_hidden_100: float = heating.TAU_HIDDEN_100,
) -> dict[str, np.ndarray | float | int]:
    state = physical.derive_state(sample[:10])
    core_kappa = physical.build_kappas(
        state, heating.CORE_WAVELENGTH, heating.CORE_WAVELENGTH
    )["dense_2_front"]
    energy_kappa = opacity_on_energy_grid(core_kappa)
    kappa_100 = float(core_kappa[-1])
    tau_hidden_energy = tau_hidden_100 * energy_kappa / kappa_100
    tau_foreground_energy = (
        tau_foreground_100 * energy_kappa / kappa_100
    )
    displayed_kappa = physical.build_kappas(
        state, wavelength, wavelength
    )["dense_2_front"]
    displayed_tau = tau_foreground_100 * displayed_kappa / kappa_100

    hidden_radius_cm = heating.AREA2_FRONT_RADIUS_CM * (
        float(state["T_rare_2_front"]) / hidden_temperature_K
    ) ** 2
    separation_cm = heating.AREA2_FRONT_RADIUS_CM - hidden_radius_cm
    base_temperature = float(state["T_dense_2_front"])
    accepted_projected_area_cm2 = (
        accepted_area * (heating.DISTANCE_CM * heating.ARCSEC_RAD) ** 2
    )
    closure_index = int(np.argmin(np.abs(wavelength - 100.0)))

    depth = (np.arange(depth_zones, dtype=float) + 0.5) / depth_zones
    hidden_intensity = heating.planck_nu(
        ENERGY_WAVELENGTH, hidden_temperature_K
    ) * (-np.expm1(-tau_hidden_energy))
    direct_heating_per_sr = integrate_frequency(
        energy_kappa[None, :]
        * hidden_intensity[None, :]
        * np.exp(-depth[:, None] * tau_foreground_energy[None, :])
    )
    base_planck_energy = heating.planck_nu(
        ENERGY_WAVELENGTH, base_temperature
    )
    lookup_temperature = np.linspace(
        base_temperature, hidden_temperature_K, 700
    )
    lookup_emission = 4.0 * np.pi * integrate_frequency(
        energy_kappa[None, :]
        * (
            heating.planck_nu(
                ENERGY_WAVELENGTH[None, :], lookup_temperature[:, None]
            )
            - base_planck_energy[None, :]
        )
    )

    last_profile: np.ndarray | None = None
    last_iterations = 0
    last_change = np.nan

    def evaluate(scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nonlocal last_profile, last_iterations, last_change
        if scale <= 0.0:
            last_profile = np.full(depth_zones, base_temperature)
            return (
                last_profile,
                np.zeros_like(wavelength),
                baseline.copy(),
            )
        projected_area_cm2 = scale * accepted_projected_area_cm2
        solid_angle = heating.circular_solid_angle(
            projected_area_cm2, separation_cm
        )
        profile, iterations, change = temperature_profile(
            solid_angle * direct_heating_per_sr,
            energy_kappa,
            tau_foreground_energy,
            angles,
            base_planck_energy,
            lookup_temperature,
            lookup_emission,
            last_profile,
        )
        intensity_increment = emergent_increment(
            wavelength, profile, base_temperature, displayed_tau
        )
        screen_increment = (
            scale
            * accepted_area
            * heating.ARCSEC2_SR
            * intensity_increment
            / heating.JY_CGS
        )
        total = baseline + scale * accepted_hidden + screen_increment
        last_profile = profile
        last_iterations = iterations
        last_change = change
        return profile, screen_increment, total

    lower = 0.0
    upper = 1.0
    while evaluate(upper)[2][closure_index] < observed[closure_index]:
        upper *= 1.5
        if upper > 100.0:
            raise RuntimeError("Could not bracket 100-micron area closure.")
    for _ in range(12):
        middle = 0.5 * (lower + upper)
        if evaluate(middle)[2][closure_index] < observed[closure_index]:
            lower = middle
        else:
            upper = middle
    scale = 0.5 * (lower + upper)
    # Remove the small residual left by the finite temperature-iteration and
    # bisection tolerances.  The additive 100-micron flux is almost linear in
    # area; recomputing the equilibrium profile keeps the correction physical.
    for _ in range(6):
        profile, screen_increment, total = evaluate(scale)
        residual = total[closure_index] / observed[closure_index] - 1.0
        if abs(residual) < 1.0e-6:
            break
        additive = total[closure_index] - baseline[closure_index]
        required = observed[closure_index] - baseline[closure_index]
        scale *= required / additive
    profile, screen_increment, total = evaluate(scale)
    return {
        "area_scale": scale,
        "area_arcsec2": scale * accepted_area,
        "mass_Msun": scale * accepted_mass,
        "temperature_inner_K": float(profile[0]),
        "temperature_outer_K": float(profile[-1]),
        "temperature_min_K": float(np.min(profile)),
        "temperature_max_K": float(np.max(profile)),
        "lambda_iterations": last_iterations,
        "lambda_maximum_change_K": last_change,
        "hidden": scale * accepted_hidden,
        "screen_increment": screen_increment,
        "total": total,
        "profile": profile,
    }


def main() -> None:
    args = parse_arguments()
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

    available = len(accepted["posterior_index"])
    if args.draws == 0 or args.draws >= available:
        selection = np.arange(available, dtype=int)
    else:
        generator = np.random.default_rng(args.seed)
        selection = np.sort(
            generator.choice(available, size=args.draws, replace=False)
        )

    wavelength = np.asarray(accepted["wavelength_micron"], dtype=float)
    observed = np.asarray(accepted["observed_flux_jy"], dtype=float)
    baseline = np.asarray(accepted["baseline"], dtype=float)[selection]
    accepted_hidden = np.asarray(accepted["hidden"], dtype=float)[selection]
    posterior_index = np.asarray(accepted["posterior_index"], dtype=int)[selection]
    accepted_area = np.asarray(accepted["area_arcsec2"], dtype=float)[selection]
    accepted_mass = np.asarray(accepted["hidden_total_mass"], dtype=float)[selection]
    tau_foreground_100 = np.asarray(
        accepted["tau_foreground_100"], dtype=float
    )[selection]

    number = len(selection)
    area_scale = np.empty(number)
    area = np.empty(number)
    mass = np.empty(number)
    temperature_inner = np.empty(number)
    temperature_outer = np.empty(number)
    temperature_minimum = np.empty(number)
    temperature_maximum = np.empty(number)
    iterations = np.empty(number, dtype=int)
    convergence = np.empty(number)
    hidden_flux = np.empty_like(baseline)
    screen_flux = np.empty_like(baseline)
    total_flux = np.empty_like(baseline)
    profiles = np.empty((number, args.depth_zones))

    for index, sample_index in enumerate(posterior_index):
        result = solve_one_draw(
            all_samples[sample_index],
            wavelength,
            observed,
            baseline[index],
            accepted_hidden[index],
            float(accepted_area[index]),
            float(accepted_mass[index]),
            float(tau_foreground_100[index]),
            args.depth_zones,
            args.angles,
        )
        area_scale[index] = float(result["area_scale"])
        area[index] = float(result["area_arcsec2"])
        mass[index] = float(result["mass_Msun"])
        temperature_inner[index] = float(result["temperature_inner_K"])
        temperature_outer[index] = float(result["temperature_outer_K"])
        temperature_minimum[index] = float(result["temperature_min_K"])
        temperature_maximum[index] = float(result["temperature_max_K"])
        iterations[index] = int(result["lambda_iterations"])
        convergence[index] = float(result["lambda_maximum_change_K"])
        hidden_flux[index] = np.asarray(result["hidden"])
        screen_flux[index] = np.asarray(result["screen_increment"])
        total_flux[index] = np.asarray(result["total"])
        profiles[index] = np.asarray(result["profile"])
        if (index + 1) % 25 == 0 or index + 1 == number:
            print(f"completed {index + 1}/{number} posterior draws", flush=True)

    summaries = {
        "baseline": spectral_interval(baseline),
        "hidden": spectral_interval(hidden_flux),
        "screen": spectral_interval(screen_flux),
        "total": spectral_interval(total_flux),
    }
    median_total = summaries["total"][1]

    with (OUTPUT_RESULTS / "posterior_spectrum_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "wavelength_micron",
                "observed_flux_jy",
                "baseline_q16_jy",
                "baseline_median_jy",
                "baseline_q84_jy",
                "transmitted_hidden_q16_jy",
                "transmitted_hidden_median_jy",
                "transmitted_hidden_q84_jy",
                "layered_screen_increment_q16_jy",
                "layered_screen_increment_median_jy",
                "layered_screen_increment_q84_jy",
                "total_q16_jy",
                "total_median_jy",
                "total_q84_jy",
            ]
        )
        writer.writerows(
            zip(
                wavelength,
                observed,
                *summaries["baseline"],
                *summaries["hidden"],
                *summaries["screen"],
                *summaries["total"],
                strict=True,
            )
        )

    selected_ratios = {}
    for requested in (5.0, 7.0, 8.66, 18.0, 30.0, 40.0, 50.0, 60.0, 100.0):
        selected_ratios[f"{requested:g}_micron"] = log_interpolate(
            wavelength, median_total / observed, requested
        )

    summary = {
        "status": "depth-resolved radiative-equilibrium diagnostic",
        "posterior_draws": int(number),
        "available_posterior_draws": int(available),
        "depth_zones": int(args.depth_zones),
        "positive_angular_ordinates": int(args.angles),
        "area_scale_relative_to_accepted": interval(area_scale),
        "projected_area_arcsec2": interval(area),
        "conditional_hidden_plus_screen_mass_Msun": interval(mass),
        "hidden_facing_temperature_K": interval(temperature_inner),
        "observer_facing_temperature_K": interval(temperature_outer),
        "minimum_temperature_K": interval(temperature_minimum),
        "maximum_temperature_K": interval(temperature_maximum),
        "lambda_iterations": interval(iterations.astype(float)),
        "lambda_maximum_change_K": interval(convergence),
        "median_total_over_observed": selected_ratios,
        "median_spectrum_metrics": {
            "rms_log_5_7": band_rms_log(
                wavelength, median_total, observed, 5.0, 7.0
            ),
            "rms_log_8_50": band_rms_log(
                wavelength, median_total, observed, 8.0, 50.0
            ),
            "rms_log_30_60": band_rms_log(
                wavelength, median_total, observed, 30.0, 60.0
            ),
        },
        "fixed_quantities": [
            "alpha",
            "tau_foreground(100 micron)",
            "tau_hidden(100 micron)",
            "hidden temperature",
            "Mie opacities",
            "source-screen geometry",
            "alpha-weighted lobe mass",
        ],
        "approximations": [
            "plane-parallel screen",
            "hidden disk incident nearly normal to the screen",
            "LTE pure absorption and thermal emission",
            "no scattering",
            "no lateral transfer",
            "ordinary unheated screen emission remains in the alpha baseline",
        ],
    }
    (OUTPUT_RESULTS / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    np.savez_compressed(
        OUTPUT_RESULTS / "posterior_draw_products.npz",
        wavelength_micron=wavelength,
        observed_flux_jy=observed,
        posterior_index=posterior_index,
        baseline_jy=baseline,
        transmitted_hidden_jy=hidden_flux,
        layered_screen_increment_jy=screen_flux,
        total_jy=total_flux,
        area_scale=area_scale,
        area_arcsec2=area,
        hidden_plus_screen_mass_Msun=mass,
        temperature_profiles_K=profiles,
    )

    configure_style()
    figure, axis = plt.subplots(figsize=(7.25, 4.25))
    axis.plot(wavelength, observed, color="black", lw=1.75,
              label="Observed spectrum", zorder=7)
    axis.plot(wavelength, summaries["baseline"][1], color="#2f6473",
              lw=1.35, ls=(0, (5.0, 2.4)), label=r"Fixed $\alpha$ mixture")
    axis.plot(wavelength, summaries["hidden"][1], color="#d17a35",
              lw=1.15, ls=(0, (1.3, 2.0)),
              label="Transmitted hidden component")
    axis.plot(wavelength, summaries["screen"][1], color="#6c4c93",
              lw=1.15, ls=(0, (4.0, 2.0)),
              label="Depth-resolved foreground heating")
    axis.fill_between(wavelength, summaries["total"][0], summaries["total"][2],
                      color="#a33a32", alpha=0.16, lw=0)
    axis.plot(wavelength, median_total, color="#a33a32", lw=1.8,
              label="Total layered-screen model", zorder=6)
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
