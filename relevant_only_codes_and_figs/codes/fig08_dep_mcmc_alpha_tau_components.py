#!/usr/bin/env python3
"""Three-parameter Figure-8 MCMC with a depth-resolved heated foreground.

The fitted vector is

    theta = (alpha, tau_foreground_100, tau_background_100).

The background temperature is fixed at 800 K.  At every likelihood call the
projected area is determined by exact closure at 100 micron.  Foreground
temperatures are not fitted: they follow from the background radiation field
and the plane-parallel layered radiative-equilibrium calculation.

The exact layered transfer is tabulated on a compact three-dimensional grid
in foreground optical depth, background optical depth, and projected area.
The MCMC interpolates that table.  The posterior-median state is then checked
against the non-interpolated layered solver.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import emcee
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq

import build_figure8_depth_resolved_foreground as layered
import build_figure8_geometric_foreground_heating as heating
import scan_figure8_alpha_hidden_tau_gradient as mass_tools
import scan_figure8_alpha_hidden_temperature_gradient as hidden_tools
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
OUTPUT_RESULTS = ROOT / "results" / "figure8_alpha_tau_mcmc"
EMULATOR_FILE = OUTPUT_RESULTS / "layered_transfer_emulator.npz"
FIGURE_PDF = ROOT / "figures" / "figure8_alpha_tau_mcmc_components.pdf"
FIGURE_PNG = ROOT / "figures" / "figure8_alpha_tau_mcmc_components.png"

T_BACKGROUND_K = 800.0
DEPTH_ZONES = 24
ANGLES = 3

# These are interpolation limits and also the explicit uniform prior limits.
TAU_FOREGROUND_AXIS = np.geomspace(0.25, 2.2, 7)
TAU_BACKGROUND_AXIS = np.geomspace(0.18, 1.8, 7)
AREA_AXIS = np.geomspace(0.8, 9.0, 9)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walkers", type=int, default=32)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--burn", type=int, default=1500)
    parser.add_argument("--thin", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--rebuild-emulator", action="store_true")
    args = parser.parse_args()
    if args.walkers < 8 or args.steps <= args.burn or args.thin < 1:
        parser.error("Use at least 8 walkers, steps > burn, and thin >= 1.")
    return args


def load_fixed_inputs() -> dict[str, object]:
    with np.load(INPUT_RESULTS / "accepted_posterior_draw_products.npz") as archive:
        accepted = {name: np.asarray(archive[name]) for name in archive.files}
    with np.load(POSTERIOR_RESULTS / "posterior_samples.npz") as archive:
        samples = np.asarray(archive["samples"], dtype=float)
    posterior_index = int(accepted["representative_posterior_index"])
    retained = np.flatnonzero(
        np.asarray(accepted["posterior_index"], dtype=int) == posterior_index
    )
    if len(retained) != 1:
        raise RuntimeError("Representative posterior draw is not unique.")
    retained_index = int(retained[0])
    sample = samples[posterior_index]
    wavelength = np.asarray(accepted["wavelength_micron"], dtype=float)
    observed = np.asarray(accepted["observed_flux_jy"], dtype=float)
    return {
        "accepted": accepted,
        "sample": sample,
        "state": physical.derive_state(sample[:10]),
        "posterior_index": posterior_index,
        "retained_index": retained_index,
        "wavelength": wavelength,
        "observed": observed,
        "area1": np.asarray(accepted["area1"], dtype=float)[retained_index],
        "area2": np.asarray(accepted["area2"], dtype=float)[retained_index],
    }


def build_emulator(fixed: dict[str, object]) -> None:
    """Tabulate the exact layered foreground heating increment."""
    OUTPUT_RESULTS.mkdir(parents=True, exist_ok=True)
    wavelength = np.asarray(fixed["wavelength"], dtype=float)
    state = fixed["state"]
    core_kappa = physical.build_kappas(
        state, heating.CORE_WAVELENGTH, heating.CORE_WAVELENGTH
    )["dense_2_front"]
    energy_kappa = layered.opacity_on_energy_grid(core_kappa)
    kappa_100 = float(core_kappa[-1])
    displayed_kappa = physical.build_kappas(
        state, wavelength, wavelength
    )["dense_2_front"]
    base_temperature = float(state["T_dense_2_front"])
    hidden_radius_cm = heating.AREA2_FRONT_RADIUS_CM * (
        float(state["T_rare_2_front"]) / T_BACKGROUND_K
    ) ** 2
    separation_cm = heating.AREA2_FRONT_RADIUS_CM - hidden_radius_cm
    base_planck_energy = heating.planck_nu(
        layered.ENERGY_WAVELENGTH, base_temperature
    )
    lookup_temperature = np.linspace(base_temperature, T_BACKGROUND_K, 700)
    lookup_emission = 4.0 * np.pi * layered.integrate_frequency(
        energy_kappa[None, :]
        * (
            heating.planck_nu(
                layered.ENERGY_WAVELENGTH[None, :], lookup_temperature[:, None]
            )
            - base_planck_energy[None, :]
        )
    )
    depth = (np.arange(DEPTH_ZONES, dtype=float) + 0.5) / DEPTH_ZONES
    physical_area_per_arcsec2 = (heating.DISTANCE_CM * heating.ARCSEC_RAD) ** 2

    shape = (
        len(TAU_FOREGROUND_AXIS),
        len(TAU_BACKGROUND_AXIS),
        len(AREA_AXIS),
        len(wavelength),
    )
    screen_flux = np.empty(shape, dtype=float)
    temperature_inner = np.empty(shape[:-1], dtype=float)
    temperature_outer = np.empty(shape[:-1], dtype=float)
    temperature_maximum = np.empty(shape[:-1], dtype=float)

    total_states = np.prod(shape[:-1])
    completed = 0
    for i, tau_foreground_100 in enumerate(TAU_FOREGROUND_AXIS):
        tau_foreground_energy = (
            tau_foreground_100 * energy_kappa / kappa_100
        )
        displayed_tau = tau_foreground_100 * displayed_kappa / kappa_100
        for j, tau_background_100 in enumerate(TAU_BACKGROUND_AXIS):
            tau_background_energy = (
                tau_background_100 * energy_kappa / kappa_100
            )
            background_intensity = heating.planck_nu(
                layered.ENERGY_WAVELENGTH, T_BACKGROUND_K
            ) * (-np.expm1(-tau_background_energy))
            direct_heating_per_sr = layered.integrate_frequency(
                energy_kappa[None, :]
                * background_intensity[None, :]
                * np.exp(
                    -depth[:, None] * tau_foreground_energy[None, :]
                )
            )
            previous_profile = None
            for k, area_arcsec2 in enumerate(AREA_AXIS):
                projected_area_cm2 = area_arcsec2 * physical_area_per_arcsec2
                solid_angle = heating.circular_solid_angle(
                    projected_area_cm2, separation_cm
                )
                profile, _, _ = layered.temperature_profile(
                    solid_angle * direct_heating_per_sr,
                    energy_kappa,
                    tau_foreground_energy,
                    ANGLES,
                    base_planck_energy,
                    lookup_temperature,
                    lookup_emission,
                    previous_profile,
                )
                increment_intensity = layered.emergent_increment(
                    wavelength, profile, base_temperature, displayed_tau
                )
                screen_flux[i, j, k] = (
                    area_arcsec2
                    * heating.ARCSEC2_SR
                    * increment_intensity
                    / heating.JY_CGS
                )
                temperature_inner[i, j, k] = profile[0]
                temperature_outer[i, j, k] = profile[-1]
                temperature_maximum[i, j, k] = np.max(profile)
                previous_profile = profile
                completed += 1
                if completed % 40 == 0 or completed == total_states:
                    print(
                        f"emulator {completed}/{total_states}", flush=True
                    )

    np.savez_compressed(
        EMULATOR_FILE,
        tau_foreground_axis=TAU_FOREGROUND_AXIS,
        tau_background_axis=TAU_BACKGROUND_AXIS,
        area_axis=AREA_AXIS,
        wavelength_micron=wavelength,
        screen_heating_jy=screen_flux,
        temperature_inner_K=temperature_inner,
        temperature_outer_K=temperature_outer,
        temperature_maximum_K=temperature_maximum,
        depth_zones=DEPTH_ZONES,
        angles=ANGLES,
        representative_posterior_index=int(fixed["posterior_index"]),
    )


class Figure8Model:
    def __init__(self, fixed: dict[str, object]) -> None:
        self.fixed = fixed
        self.wavelength = np.asarray(fixed["wavelength"], dtype=float)
        self.observed = np.asarray(fixed["observed"], dtype=float)
        self.area1 = np.asarray(fixed["area1"], dtype=float)
        self.area2 = np.asarray(fixed["area2"], dtype=float)
        self.state = fixed["state"]
        self.kappa = physical.build_kappas(
            self.state, self.wavelength, self.wavelength
        )["dense_2_front"]
        self.kappa_100 = float(
            np.exp(
                np.interp(
                    np.log(100.0), np.log(self.wavelength), np.log(self.kappa)
                )
            )
        )
        self.tau_shape = self.kappa / self.kappa_100
        self.closure_index = int(np.argmin(np.abs(self.wavelength - 100.0)))
        linear_error = np.sqrt((0.05 * self.observed) ** 2 + 3.0**2)
        self.sigma_log10 = np.sqrt(
            np.log1p((linear_error / self.observed) ** 2)
        ) / np.log(10.0)

        with np.load(EMULATOR_FILE) as archive:
            self.tau_foreground_axis = np.asarray(
                archive["tau_foreground_axis"], dtype=float
            )
            self.tau_background_axis = np.asarray(
                archive["tau_background_axis"], dtype=float
            )
            self.area_axis = np.asarray(archive["area_axis"], dtype=float)
            screen = np.asarray(archive["screen_heating_jy"], dtype=float)
            inner = np.asarray(archive["temperature_inner_K"], dtype=float)
            outer = np.asarray(archive["temperature_outer_K"], dtype=float)
            maximum = np.asarray(archive["temperature_maximum_K"], dtype=float)

        axes = (
            np.log(self.tau_foreground_axis),
            np.log(self.tau_background_axis),
            np.log(self.area_axis),
        )
        tiny = np.finfo(float).tiny
        self.screen_interpolator = RegularGridInterpolator(
            axes, np.log(np.maximum(screen, tiny)), bounds_error=True
        )
        self.inner_interpolator = RegularGridInterpolator(
            axes, inner, bounds_error=True
        )
        self.outer_interpolator = RegularGridInterpolator(
            axes, outer, bounds_error=True
        )
        self.maximum_interpolator = RegularGridInterpolator(
            axes, maximum, bounds_error=True
        )

    def baseline(self, alpha: float) -> np.ndarray:
        return alpha * self.area1 + (1.0 - alpha) * self.area2

    def background_components(
        self, area: float, tau_foreground_100: float, tau_background_100: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tau_f = tau_foreground_100 * self.tau_shape
        tau_b = tau_background_100 * self.tau_shape
        intrinsic = (
            area
            * heating.ARCSEC2_SR
            * heating.planck_nu(self.wavelength, T_BACKGROUND_K)
            * (-np.expm1(-tau_b))
            / heating.JY_CGS
        )
        transmitted = intrinsic * np.exp(-tau_f)
        absorbed = intrinsic - transmitted
        return intrinsic, transmitted, absorbed

    def screen_heating(
        self, area: float, tau_foreground_100: float, tau_background_100: float
    ) -> np.ndarray:
        point = np.log([tau_foreground_100, tau_background_100, area])
        return np.exp(
            np.asarray(self.screen_interpolator(point), dtype=float).reshape(-1)
        )

    def temperatures(
        self, area: float, tau_foreground_100: float, tau_background_100: float
    ) -> tuple[float, float, float]:
        point = np.log([tau_foreground_100, tau_background_100, area])
        return (
            float(np.asarray(self.inner_interpolator(point)).reshape(-1)[0]),
            float(np.asarray(self.outer_interpolator(point)).reshape(-1)[0]),
            float(np.asarray(self.maximum_interpolator(point)).reshape(-1)[0]),
        )

    def ordinary_foreground(
        self, area: float, tau_foreground_100: float
    ) -> np.ndarray:
        base_temperature = float(self.state["T_dense_2_front"])
        tau_f = tau_foreground_100 * self.tau_shape
        return (
            area
            * heating.ARCSEC2_SR
            * heating.planck_nu(self.wavelength, base_temperature)
            * (-np.expm1(-tau_f))
            / heating.JY_CGS
        )

    def solve_area(
        self, alpha: float, tau_foreground_100: float, tau_background_100: float
    ) -> float:
        baseline = self.baseline(alpha)
        if baseline[self.closure_index] >= self.observed[self.closure_index]:
            raise ValueError("The baseline already exceeds 100 micron.")

        def residual(area: float) -> float:
            _, transmitted, _ = self.background_components(
                area, tau_foreground_100, tau_background_100
            )
            screen = self.screen_heating(
                area, tau_foreground_100, tau_background_100
            )
            return (
                baseline[self.closure_index]
                + transmitted[self.closure_index]
                + screen[self.closure_index]
                - self.observed[self.closure_index]
            )

        lower = float(self.area_axis[0])
        upper = float(self.area_axis[-1])
        if residual(lower) >= 0.0 or residual(upper) <= 0.0:
            raise ValueError("100-micron closure lies outside emulator area grid.")
        return float(brentq(residual, lower, upper, xtol=1.0e-7, rtol=1.0e-8))

    def evaluate(self, theta: np.ndarray) -> dict[str, np.ndarray | float]:
        alpha, tau_foreground_100, tau_background_100 = map(float, theta)
        area = self.solve_area(alpha, tau_foreground_100, tau_background_100)
        baseline = self.baseline(alpha)
        intrinsic, transmitted, absorbed = self.background_components(
            area, tau_foreground_100, tau_background_100
        )
        heating_increment = self.screen_heating(
            area, tau_foreground_100, tau_background_100
        )
        ordinary = self.ordinary_foreground(area, tau_foreground_100)
        total = baseline + transmitted + heating_increment
        inner, outer, maximum = self.temperatures(
            area, tau_foreground_100, tau_background_100
        )
        return {
            "alpha": alpha,
            "tau_foreground_100": tau_foreground_100,
            "tau_background_100": tau_background_100,
            "area_arcsec2": area,
            "baseline": baseline,
            "background_intrinsic": intrinsic,
            "background_transmitted": transmitted,
            "background_absorbed": absorbed,
            "foreground_ordinary": ordinary,
            "foreground_heating": heating_increment,
            "total": total,
            "temperature_inner_K": inner,
            "temperature_outer_K": outer,
            "temperature_maximum_K": maximum,
        }

    def log_probability(self, theta: np.ndarray) -> float:
        alpha, tau_foreground_100, tau_background_100 = map(float, theta)
        if not 0.0 < alpha < 1.0:
            return -np.inf
        if not self.tau_foreground_axis[0] < tau_foreground_100 < self.tau_foreground_axis[-1]:
            return -np.inf
        if not self.tau_background_axis[0] < tau_background_100 < self.tau_background_axis[-1]:
            return -np.inf
        try:
            total = np.asarray(self.evaluate(theta)["total"], dtype=float)
        except (ValueError, FloatingPointError):
            return -np.inf
        if np.any(~np.isfinite(total)) or np.any(total <= 0.0):
            return -np.inf
        residual = (
            np.log10(total) - np.log10(self.observed)
        ) / self.sigma_log10
        return float(-0.5 * np.sum(residual**2))


def interval(values: np.ndarray) -> dict[str, float]:
    q16, median, q84 = np.percentile(values, [16.0, 50.0, 84.0])
    return {"q16": float(q16), "median": float(median), "q84": float(q84)}


def main() -> None:
    args = parse_arguments()
    OUTPUT_RESULTS.mkdir(parents=True, exist_ok=True)
    fixed = load_fixed_inputs()
    if args.rebuild_emulator or not EMULATOR_FILE.exists():
        build_emulator(fixed)
    model = Figure8Model(fixed)

    rng = np.random.default_rng(args.seed)
    center = np.asarray([0.65, 0.60, 0.70])
    scatter = np.asarray([0.025, 0.08, 0.08])
    walkers = center + rng.normal(size=(args.walkers, 3)) * scatter
    for index in range(args.walkers):
        while not np.isfinite(model.log_probability(walkers[index])):
            walkers[index] = center + rng.normal(size=3) * scatter

    sampler = emcee.EnsembleSampler(args.walkers, 3, model.log_probability)
    sampler.run_mcmc(walkers, args.steps, progress=True)
    chain = sampler.get_chain()
    log_probability = sampler.get_log_prob()
    samples = sampler.get_chain(discard=args.burn, thin=args.thin, flat=True)
    sample_log_probability = sampler.get_log_prob(
        discard=args.burn, thin=args.thin, flat=True
    )

    alpha_interval = interval(samples[:, 0])
    tau_foreground_interval = interval(samples[:, 1])
    tau_background_interval = interval(samples[:, 2])
    theta_median = np.median(samples, axis=0)
    median_model = model.evaluate(theta_median)

    selection = rng.choice(len(samples), size=min(1000, len(samples)), replace=False)
    totals = []
    areas = []
    inner_temperatures = []
    outer_temperatures = []
    maximum_temperatures = []
    for theta in samples[selection]:
        evaluated = model.evaluate(theta)
        totals.append(np.asarray(evaluated["total"], dtype=float))
        areas.append(float(evaluated["area_arcsec2"]))
        inner_temperatures.append(float(evaluated["temperature_inner_K"]))
        outer_temperatures.append(float(evaluated["temperature_outer_K"]))
        maximum_temperatures.append(float(evaluated["temperature_maximum_K"]))
    total_q16, total_median, total_q84 = np.percentile(
        np.asarray(totals), [16.0, 50.0, 84.0], axis=0
    )

    # Non-interpolated validation at the marginal-posterior median vector.
    accepted = fixed["accepted"]
    retained = int(fixed["retained_index"])
    reference_area = float(accepted["area_arcsec2"][retained])
    hidden_reference = hidden_tools.hidden_flux_at_reference_area(
        fixed["state"],
        model.wavelength,
        reference_area,
        float(theta_median[1]),
        T_BACKGROUND_K,
        tau_hidden_100=float(theta_median[2]),
    )
    reference_mass = mass_tools.total_mass_for_reference_area(
        fixed["state"],
        reference_area,
        float(theta_median[2]),
        float(theta_median[1]),
    )
    exact = layered.solve_one_draw(
        np.asarray(fixed["sample"], dtype=float),
        model.wavelength,
        model.observed,
        model.baseline(float(theta_median[0])),
        hidden_reference,
        reference_area,
        reference_mass,
        float(theta_median[1]),
        DEPTH_ZONES,
        ANGLES,
        hidden_temperature_K=T_BACKGROUND_K,
        tau_hidden_100=float(theta_median[2]),
    )
    exact_total = np.asarray(exact["total"], dtype=float)
    interpolated_total = np.asarray(median_model["total"], dtype=float)
    interpolation_error = np.max(
        np.abs(interpolated_total / exact_total - 1.0)
    )

    try:
        autocorrelation_time = sampler.get_autocorr_time(tol=0)
    except emcee.autocorr.AutocorrError as error:
        autocorrelation_time = np.asarray(error.tau, dtype=float)

    summary = {
        "status": "three-parameter depth-resolved Figure-8 MCMC",
        "parameter_vector": [
            "alpha",
            "tau_foreground_100",
            "tau_background_100",
        ],
        "deepseek_results_used": False,
        "priors": {
            "alpha": [0.0, 1.0],
            "tau_foreground_100": [
                float(TAU_FOREGROUND_AXIS[0]),
                float(TAU_FOREGROUND_AXIS[-1]),
            ],
            "tau_background_100": [
                float(TAU_BACKGROUND_AXIS[0]),
                float(TAU_BACKGROUND_AXIS[-1]),
            ],
            "form": "uniform in the three displayed coordinates",
        },
        "fixed": {
            "background_temperature_K": T_BACKGROUND_K,
            "foreground_temperature": "derived depth by depth from radiative equilibrium",
            "emitting_area": "derived by exact 100-micron closure",
            "opacity": "representative posterior dense Area-2 Mie opacity",
            "post_fit_s_correction": False,
        },
        "posterior": {
            "alpha": alpha_interval,
            "tau_foreground_100": tau_foreground_interval,
            "tau_background_100": tau_background_interval,
            "area_arcsec2": interval(np.asarray(areas)),
            "temperature_hidden_facing_K": interval(np.asarray(inner_temperatures)),
            "temperature_observer_facing_K": interval(np.asarray(outer_temperatures)),
            "temperature_maximum_K": interval(np.asarray(maximum_temperatures)),
        },
        "sampling": {
            "walkers": args.walkers,
            "steps": args.steps,
            "burn": args.burn,
            "thin": args.thin,
            "mean_acceptance_fraction": float(
                np.mean(sampler.acceptance_fraction)
            ),
            "autocorrelation_time_steps": autocorrelation_time.tolist(),
        },
        "emulator_validation_at_median": {
            "maximum_fractional_total_flux_error": float(interpolation_error),
            "interpolated_area_arcsec2": float(median_model["area_arcsec2"]),
            "exact_area_arcsec2": float(exact["area_arcsec2"]),
        },
        "likelihood_caveat": (
            "The digitized integrated spectrum is treated pointwise with the "
            "5%-plus-3-Jy uncertainty; neighboring digitized points are not "
            "statistically independent, so posterior widths are conditional."
        ),
    }
    (OUTPUT_RESULTS / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    np.savez_compressed(
        OUTPUT_RESULTS / "chain.npz",
        chain=chain,
        log_probability=log_probability,
        samples=samples,
        sample_log_probability=sample_log_probability,
    )
    np.savez_compressed(
        OUTPUT_RESULTS / "posterior_predictive_components.npz",
        wavelength_micron=model.wavelength,
        observed_flux_jy=model.observed,
        total_q16_jy=total_q16,
        total_median_jy=total_median,
        total_q84_jy=total_q84,
        alpha_mixture_jy=np.asarray(median_model["baseline"]),
        background_intrinsic_jy=np.asarray(median_model["background_intrinsic"]),
        background_transmitted_jy=np.asarray(median_model["background_transmitted"]),
        background_absorbed_jy=np.asarray(median_model["background_absorbed"]),
        foreground_ordinary_jy=np.asarray(median_model["foreground_ordinary"]),
        foreground_heating_jy=np.asarray(median_model["foreground_heating"]),
        total_at_median_jy=interpolated_total,
        exact_total_at_median_jy=exact_total,
    )

    configure_style()
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    wavelength = model.wavelength
    ax.fill_between(wavelength, total_q16, total_q84, color="#a33a32",
                    alpha=0.16, lw=0)
    ax.plot(wavelength, model.observed, color="black", lw=1.9,
            label="Observed", zorder=9)
    ax.plot(wavelength, median_model["baseline"], color="#2f6473", lw=1.35,
            ls=(0, (5, 2.4)), label=r"$\alpha$-mixture baseline")
    ax.plot(wavelength, median_model["background_intrinsic"], color="#d17a35",
            lw=1.05, ls=(0, (1, 1.8)), label="Background before foreground")
    ax.plot(wavelength, median_model["background_transmitted"], color="#b65d24",
            lw=1.25, ls=(0, (4, 2)), label="Transmitted background")
    ax.plot(wavelength, median_model["background_absorbed"], color="#e5a56d",
            lw=1.0, ls=(0, (2, 2)), label="Background absorbed by foreground")
    ax.plot(wavelength, median_model["foreground_ordinary"], color="#8d82a8",
            lw=1.0, ls=(0, (6, 2)), label="Foreground before heating (diagnostic)")
    ax.plot(wavelength, median_model["foreground_heating"], color="#6c4c93",
            lw=1.35, ls=(0, (3, 1.8)), label="Additional foreground heating")
    ax.plot(wavelength, total_median, color="#a33a32", lw=1.9,
            label="Posterior-predictive total", zorder=8)
    ax.set(xscale="log", yscale="log", xlim=(5.0, 100.0),
           ylim=(1.0e1, 1.2e5), xlabel=r"Wavelength, $\lambda$ [$\mu$m]",
           ylabel=r"$F_\nu$ [Jy]")
    ax.xaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,)))
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2.0, 10.0)))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(direction="in", which="both", top=True, right=True)
    ax.legend(frameon=False, fontsize=7.6, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, 1.31), handlelength=2.8, columnspacing=1.0)
    fig.subplots_adjust(left=0.10, right=0.99, bottom=0.12, top=0.73)
    fig.savefig(FIGURE_PDF, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(FIGURE_PNG, dpi=450, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

    print(json.dumps(summary, indent=2))
    print(FIGURE_PNG)


if __name__ == "__main__":
    main()
