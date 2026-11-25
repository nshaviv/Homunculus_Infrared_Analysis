#!/usr/bin/env python3
"""Energy-constrained Figure-8 MCMC with a free hidden temperature.

The fitted vector is

    theta = (alpha, T_background, tau_foreground_100, tau_background_100).

The common projected background/screen area is derived at every likelihood
evaluation by exact closure at 100 micron.  The foreground temperature profile
is then obtained from the same depth-resolved radiative-equilibrium transfer
used by the preceding three-parameter fit.  A conservative hard prior rejects
states for which the luminosity emitted through one face of the hidden slab
exceeds the adopted Eta Car luminosity of 5e6 L_sun.

The one-face luminosity is

    L_one = pi A_proj integral B_nu(T_background)
            [1-exp(-tau_background,nu)] dnu.

It is a lower geometric interpretation for a face-on thermal surface.  The
corresponding two-face slab luminosity is twice this value and is reported,
but the less restrictive one-face quantity defines the hard prior.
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
import mcmc_figure8_alpha_tau_components as previous
import scan_figure8_alpha_hidden_tau_gradient as mass_tools
import scan_figure8_alpha_hidden_temperature_gradient as hidden_tools
import two_phase_ratio_model as physical
from make_calibrated_fit_figures import configure_style


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_RESULTS = ROOT / "results" / "figure8_temperature_energy_constrained"
EMULATOR_FILE = OUTPUT_RESULTS / "layered_transfer_temperature_emulator.npz"
FIGURE_PDF = ROOT / "figures" / "figure8_temperature_energy_constrained.pdf"
FIGURE_PNG = ROOT / "figures" / "figure8_temperature_energy_constrained.png"

DEPTH_ZONES = 24
ANGLES = 3
L_SUN_CGS = 3.828e33
M_SUN_CGS = 1.98847e33
LUMINOSITY_LIMIT_LSUN = 5.0e6

# Interpolation axes and matching uniform-prior boundaries.  T_background must
# exceed the representative Area-2 rare-phase temperature (284.5 K), otherwise
# the beta=0 location would lie outside the foreground shell.
TEMPERATURE_AXIS_K = np.asarray(
    [300.0, 340.0, 390.0, 450.0, 520.0, 600.0, 700.0, 800.0]
)
TAU_FOREGROUND_AXIS = np.geomspace(0.25, 2.2, 7)
TAU_BACKGROUND_AXIS = np.geomspace(0.18, 1.8, 7)
AREA_AXIS = np.geomspace(0.8, 18.0, 10)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walkers", type=int, default=32)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--burn", type=int, default=1200)
    parser.add_argument("--thin", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--rebuild-emulator", action="store_true")
    args = parser.parse_args()
    if args.walkers < 10 or args.steps <= args.burn or args.thin < 1:
        parser.error("Use at least 10 walkers, steps > burn, and thin >= 1.")
    return args


def interval(values: np.ndarray) -> dict[str, float]:
    q16, median, q84 = np.percentile(values, [16.0, 50.0, 84.0])
    return {"q16": float(q16), "median": float(median), "q84": float(q84)}


def log_interpolate(x: np.ndarray, y: np.ndarray, requested: float) -> float:
    return float(
        np.exp(np.interp(np.log(requested), np.log(x), np.log(y)))
    )


def build_emulator(fixed: dict[str, object]) -> None:
    """Tabulate the exact layered heating over T, both taus, and area."""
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
    rare_temperature = float(state["T_rare_2_front"])
    base_planck_energy = heating.planck_nu(
        layered.ENERGY_WAVELENGTH, base_temperature
    )
    depth = (np.arange(DEPTH_ZONES, dtype=float) + 0.5) / DEPTH_ZONES
    physical_area_per_arcsec2 = (
        heating.DISTANCE_CM * heating.ARCSEC_RAD
    ) ** 2

    shape = (
        len(TEMPERATURE_AXIS_K),
        len(TAU_FOREGROUND_AXIS),
        len(TAU_BACKGROUND_AXIS),
        len(AREA_AXIS),
        len(wavelength),
    )
    screen_flux = np.empty(shape, dtype=float)
    temperature_inner = np.empty(shape[:-1], dtype=float)
    temperature_outer = np.empty(shape[:-1], dtype=float)
    temperature_maximum = np.empty(shape[:-1], dtype=float)

    total_states = int(np.prod(shape[:-1]))
    completed = 0
    for t_index, background_temperature in enumerate(TEMPERATURE_AXIS_K):
        hidden_radius_cm = heating.AREA2_FRONT_RADIUS_CM * (
            rare_temperature / background_temperature
        ) ** 2
        separation_cm = heating.AREA2_FRONT_RADIUS_CM - hidden_radius_cm
        if separation_cm <= 0.0:
            raise RuntimeError("Temperature grid places source outside screen.")

        lookup_temperature = np.linspace(
            base_temperature, background_temperature, 700
        )
        lookup_emission = 4.0 * np.pi * layered.integrate_frequency(
            energy_kappa[None, :]
            * (
                heating.planck_nu(
                    layered.ENERGY_WAVELENGTH[None, :],
                    lookup_temperature[:, None],
                )
                - base_planck_energy[None, :]
            )
        )

        for f_index, tau_foreground_100 in enumerate(TAU_FOREGROUND_AXIS):
            tau_foreground_energy = (
                tau_foreground_100 * energy_kappa / kappa_100
            )
            displayed_tau = (
                tau_foreground_100 * displayed_kappa / kappa_100
            )
            for b_index, tau_background_100 in enumerate(TAU_BACKGROUND_AXIS):
                tau_background_energy = (
                    tau_background_100 * energy_kappa / kappa_100
                )
                background_intensity = heating.planck_nu(
                    layered.ENERGY_WAVELENGTH, background_temperature
                ) * (-np.expm1(-tau_background_energy))
                direct_heating_per_sr = layered.integrate_frequency(
                    energy_kappa[None, :]
                    * background_intensity[None, :]
                    * np.exp(
                        -depth[:, None]
                        * tau_foreground_energy[None, :]
                    )
                )
                previous_profile = None
                for a_index, area_arcsec2 in enumerate(AREA_AXIS):
                    projected_area_cm2 = (
                        area_arcsec2 * physical_area_per_arcsec2
                    )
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
                        wavelength,
                        profile,
                        base_temperature,
                        displayed_tau,
                    )
                    screen_flux[
                        t_index, f_index, b_index, a_index
                    ] = (
                        area_arcsec2
                        * heating.ARCSEC2_SR
                        * increment_intensity
                        / heating.JY_CGS
                    )
                    temperature_inner[
                        t_index, f_index, b_index, a_index
                    ] = profile[0]
                    temperature_outer[
                        t_index, f_index, b_index, a_index
                    ] = profile[-1]
                    temperature_maximum[
                        t_index, f_index, b_index, a_index
                    ] = np.max(profile)
                    previous_profile = profile
                    completed += 1
                    if completed % 80 == 0 or completed == total_states:
                        print(
                            f"temperature emulator {completed}/{total_states}",
                            flush=True,
                        )

    np.savez_compressed(
        EMULATOR_FILE,
        temperature_axis_K=TEMPERATURE_AXIS_K,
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


class EnergyConstrainedModel:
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
            physical.build_kappas(
                self.state, np.asarray([100.0]), np.asarray([100.0])
            )["dense_2_front"][0]
        )
        self.tau_shape = self.kappa / self.kappa_100
        self.energy_kappa = layered.opacity_on_energy_grid(
            physical.build_kappas(
                self.state,
                heating.CORE_WAVELENGTH,
                heating.CORE_WAVELENGTH,
            )["dense_2_front"]
        )
        self.energy_tau_shape = self.energy_kappa / self.kappa_100
        self.closure_index = int(
            np.argmin(np.abs(self.wavelength - 100.0))
        )
        linear_error = np.sqrt((0.05 * self.observed) ** 2 + 3.0**2)
        self.sigma_log10 = np.sqrt(
            np.log1p((linear_error / self.observed) ** 2)
        ) / np.log(10.0)
        self.physical_area_per_arcsec2 = (
            heating.DISTANCE_CM * heating.ARCSEC_RAD
        ) ** 2

        with np.load(EMULATOR_FILE) as archive:
            self.temperature_axis = np.asarray(
                archive["temperature_axis_K"], dtype=float
            )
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
            maximum = np.asarray(
                archive["temperature_maximum_K"], dtype=float
            )

        axes = (
            np.log(self.temperature_axis),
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
        self,
        area: float,
        background_temperature: float,
        tau_foreground_100: float,
        tau_background_100: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tau_f = tau_foreground_100 * self.tau_shape
        tau_b = tau_background_100 * self.tau_shape
        intrinsic = (
            area
            * heating.ARCSEC2_SR
            * heating.planck_nu(self.wavelength, background_temperature)
            * (-np.expm1(-tau_b))
            / heating.JY_CGS
        )
        transmitted = intrinsic * np.exp(-tau_f)
        return intrinsic, transmitted, intrinsic - transmitted

    def emulator_point(
        self,
        area: float,
        background_temperature: float,
        tau_foreground_100: float,
        tau_background_100: float,
    ) -> np.ndarray:
        return np.log(
            [
                background_temperature,
                tau_foreground_100,
                tau_background_100,
                area,
            ]
        )

    def screen_heating(
        self,
        area: float,
        background_temperature: float,
        tau_foreground_100: float,
        tau_background_100: float,
    ) -> np.ndarray:
        point = self.emulator_point(
            area,
            background_temperature,
            tau_foreground_100,
            tau_background_100,
        )
        return np.exp(
            np.asarray(self.screen_interpolator(point), dtype=float).reshape(-1)
        )

    def temperatures(
        self,
        area: float,
        background_temperature: float,
        tau_foreground_100: float,
        tau_background_100: float,
    ) -> tuple[float, float, float]:
        point = self.emulator_point(
            area,
            background_temperature,
            tau_foreground_100,
            tau_background_100,
        )
        return (
            float(np.asarray(self.inner_interpolator(point)).reshape(-1)[0]),
            float(np.asarray(self.outer_interpolator(point)).reshape(-1)[0]),
            float(np.asarray(self.maximum_interpolator(point)).reshape(-1)[0]),
        )

    def ordinary_foreground(
        self, area: float, tau_foreground_100: float
    ) -> np.ndarray:
        tau_f = tau_foreground_100 * self.tau_shape
        return (
            area
            * heating.ARCSEC2_SR
            * heating.planck_nu(
                self.wavelength, float(self.state["T_dense_2_front"])
            )
            * (-np.expm1(-tau_f))
            / heating.JY_CGS
        )

    def one_face_luminosity_Lsun(
        self,
        area: float,
        background_temperature: float,
        tau_background_100: float,
    ) -> float:
        intensity = heating.planck_nu(
            layered.ENERGY_WAVELENGTH, background_temperature
        ) * (-np.expm1(-tau_background_100 * self.energy_tau_shape))
        one_face_flux = np.pi * layered.integrate_frequency(intensity)
        return float(
            area
            * self.physical_area_per_arcsec2
            * one_face_flux
            / L_SUN_CGS
        )

    def component_masses_Msun(
        self,
        area: float,
        tau_foreground_100: float,
        tau_background_100: float,
    ) -> tuple[float, float]:
        physical_area = area * self.physical_area_per_arcsec2
        factor = 100.0 * physical_area / (self.kappa_100 * M_SUN_CGS)
        return (
            float(factor * tau_background_100),
            float(factor * tau_foreground_100),
        )

    def solve_area(
        self,
        alpha: float,
        background_temperature: float,
        tau_foreground_100: float,
        tau_background_100: float,
    ) -> float:
        baseline = self.baseline(alpha)
        if baseline[self.closure_index] >= self.observed[self.closure_index]:
            raise ValueError("The baseline already exceeds 100 micron.")

        def residual(area: float) -> float:
            _, transmitted, _ = self.background_components(
                area,
                background_temperature,
                tau_foreground_100,
                tau_background_100,
            )
            screen = self.screen_heating(
                area,
                background_temperature,
                tau_foreground_100,
                tau_background_100,
            )
            return float(
                baseline[self.closure_index]
                + transmitted[self.closure_index]
                + screen[self.closure_index]
                - self.observed[self.closure_index]
            )

        lower = float(self.area_axis[0])
        upper = float(self.area_axis[-1])
        if residual(lower) >= 0.0 or residual(upper) <= 0.0:
            raise ValueError("100-micron closure lies outside emulator grid.")
        return float(brentq(residual, lower, upper, xtol=1.0e-7, rtol=1.0e-8))

    def evaluate(self, theta: np.ndarray) -> dict[str, np.ndarray | float]:
        (
            alpha,
            background_temperature,
            tau_foreground_100,
            tau_background_100,
        ) = map(float, theta)
        area = self.solve_area(
            alpha,
            background_temperature,
            tau_foreground_100,
            tau_background_100,
        )
        baseline = self.baseline(alpha)
        intrinsic, transmitted, absorbed = self.background_components(
            area,
            background_temperature,
            tau_foreground_100,
            tau_background_100,
        )
        heating_increment = self.screen_heating(
            area,
            background_temperature,
            tau_foreground_100,
            tau_background_100,
        )
        ordinary = self.ordinary_foreground(area, tau_foreground_100)
        inner, outer, maximum = self.temperatures(
            area,
            background_temperature,
            tau_foreground_100,
            tau_background_100,
        )
        background_mass, foreground_mass = self.component_masses_Msun(
            area, tau_foreground_100, tau_background_100
        )
        luminosity = self.one_face_luminosity_Lsun(
            area, background_temperature, tau_background_100
        )
        total = baseline + transmitted + heating_increment
        return {
            "alpha": alpha,
            "background_temperature_K": background_temperature,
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
            "one_face_luminosity_Lsun": luminosity,
            "two_face_luminosity_Lsun": 2.0 * luminosity,
            "background_factor100_mass_Msun": background_mass,
            "foreground_factor100_mass_Msun": foreground_mass,
            "combined_factor100_mass_Msun": background_mass + foreground_mass,
        }

    def log_probability(self, theta: np.ndarray) -> float:
        alpha, temperature, tau_foreground, tau_background = map(float, theta)
        if not 0.0 < alpha < 1.0:
            return -np.inf
        if not self.temperature_axis[0] < temperature < self.temperature_axis[-1]:
            return -np.inf
        if not self.tau_foreground_axis[0] < tau_foreground < self.tau_foreground_axis[-1]:
            return -np.inf
        if not self.tau_background_axis[0] < tau_background < self.tau_background_axis[-1]:
            return -np.inf
        try:
            evaluated = self.evaluate(theta)
        except (ValueError, FloatingPointError):
            return -np.inf
        luminosity = float(evaluated["one_face_luminosity_Lsun"])
        if not np.isfinite(luminosity) or luminosity > LUMINOSITY_LIMIT_LSUN:
            return -np.inf
        total = np.asarray(evaluated["total"], dtype=float)
        if np.any(~np.isfinite(total)) or np.any(total <= 0.0):
            return -np.inf
        residual = (
            np.log10(total) - np.log10(self.observed)
        ) / self.sigma_log10
        return float(-0.5 * np.sum(residual**2))


def exact_validation(
    model: EnergyConstrainedModel,
    fixed: dict[str, object],
    theta: np.ndarray,
) -> dict[str, object]:
    alpha, temperature, tau_foreground, tau_background = map(float, theta)
    evaluated = model.evaluate(theta)
    accepted = fixed["accepted"]
    retained = int(fixed["retained_index"])
    reference_area = float(accepted["area_arcsec2"][retained])
    hidden_reference = hidden_tools.hidden_flux_at_reference_area(
        fixed["state"],
        model.wavelength,
        reference_area,
        tau_foreground,
        temperature,
        tau_hidden_100=tau_background,
    )
    reference_mass = mass_tools.total_mass_for_reference_area(
        fixed["state"], reference_area, tau_background, tau_foreground
    )
    exact = layered.solve_one_draw(
        np.asarray(fixed["sample"], dtype=float),
        model.wavelength,
        model.observed,
        model.baseline(alpha),
        hidden_reference,
        reference_area,
        reference_mass,
        tau_foreground,
        DEPTH_ZONES,
        ANGLES,
        hidden_temperature_K=temperature,
        tau_hidden_100=tau_background,
    )
    exact_total = np.asarray(exact["total"], dtype=float)
    interpolated_total = np.asarray(evaluated["total"], dtype=float)
    exact_luminosity = model.one_face_luminosity_Lsun(
        float(exact["area_arcsec2"]), temperature, tau_background
    )
    return {
        "exact": exact,
        "exact_total": exact_total,
        "interpolated_total": interpolated_total,
        "maximum_fractional_total_flux_error": float(
            np.max(np.abs(interpolated_total / exact_total - 1.0))
        ),
        "exact_one_face_luminosity_Lsun": exact_luminosity,
    }


def main() -> None:
    args = parse_arguments()
    OUTPUT_RESULTS.mkdir(parents=True, exist_ok=True)
    fixed = previous.load_fixed_inputs()
    if args.rebuild_emulator or not EMULATOR_FILE.exists():
        build_emulator(fixed)
    model = EnergyConstrainedModel(fixed)

    rng = np.random.default_rng(args.seed)
    center = np.asarray([0.68, 440.0, 0.65, 0.85])
    scatter = np.asarray([0.025, 35.0, 0.08, 0.15])
    walkers = center + rng.normal(size=(args.walkers, 4)) * scatter
    for index in range(args.walkers):
        attempts = 0
        while not np.isfinite(model.log_probability(walkers[index])):
            walkers[index] = center + rng.normal(size=4) * scatter
            attempts += 1
            if attempts > 10000:
                raise RuntimeError("Could not initialize energy-valid walkers.")

    sampler = emcee.EnsembleSampler(args.walkers, 4, model.log_probability)
    sampler.run_mcmc(walkers, args.steps, progress=True)
    chain = sampler.get_chain()
    log_probability = sampler.get_log_prob()
    samples = sampler.get_chain(discard=args.burn, thin=args.thin, flat=True)
    sample_log_probability = sampler.get_log_prob(
        discard=args.burn, thin=args.thin, flat=True
    )

    selection = rng.choice(
        len(samples), size=min(1400, len(samples)), replace=False
    )
    evaluated_draws = [model.evaluate(samples[index]) for index in selection]
    component_names = [
        "baseline",
        "background_intrinsic",
        "background_transmitted",
        "background_absorbed",
        "foreground_ordinary",
        "foreground_heating",
        "total",
    ]
    component_intervals: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for name in component_names:
        values = np.asarray(
            [np.asarray(draw[name], dtype=float) for draw in evaluated_draws]
        )
        component_intervals[name] = tuple(
            np.percentile(values, [16.0, 50.0, 84.0], axis=0)
        )

    derived_names = [
        "area_arcsec2",
        "temperature_inner_K",
        "temperature_outer_K",
        "temperature_maximum_K",
        "one_face_luminosity_Lsun",
        "two_face_luminosity_Lsun",
        "background_factor100_mass_Msun",
        "foreground_factor100_mass_Msun",
        "combined_factor100_mass_Msun",
    ]
    derived = {
        name: np.asarray([float(draw[name]) for draw in evaluated_draws])
        for name in derived_names
    }

    # Validate an actual joint posterior state nearest to the marginal center.
    center_sample = np.median(samples, axis=0)
    scale = np.std(samples, axis=0)
    distance = np.sum(((samples - center_sample) / scale) ** 2, axis=1)
    representative_theta = samples[int(np.argmin(distance))]
    representative = model.evaluate(representative_theta)
    validation = exact_validation(model, fixed, representative_theta)

    try:
        autocorrelation_time = sampler.get_autocorr_time(tol=0)
    except emcee.autocorr.AutocorrError as error:
        autocorrelation_time = np.asarray(error.tau, dtype=float)

    total_median = component_intervals["total"][1]
    selected_ratios = {
        f"{requested:g}_micron": log_interpolate(
            model.wavelength, total_median / model.observed, requested
        )
        for requested in (5.0, 7.0, 8.66, 18.0, 30.0, 40.0, 50.0, 60.0, 100.0)
    }

    hidden_radius = heating.AREA2_FRONT_RADIUS_CM * (
        float(model.state["T_rare_2_front"]) / samples[selection, 1]
    ) ** 2
    equivalent_radius = np.sqrt(
        derived["area_arcsec2"]
        * model.physical_area_per_arcsec2
        / np.pi
    )
    geometry_ratio = equivalent_radius / hidden_radius

    summary = {
        "status": "four-parameter depth-resolved Figure-8 MCMC with energy ceiling",
        "parameter_vector": [
            "alpha",
            "background_temperature_K",
            "tau_foreground_100",
            "tau_background_100",
        ],
        "deepseek_results_used": False,
        "priors": {
            "alpha": [0.0, 1.0],
            "background_temperature_K": [
                float(TEMPERATURE_AXIS_K[0]),
                float(TEMPERATURE_AXIS_K[-1]),
            ],
            "tau_foreground_100": [
                float(TAU_FOREGROUND_AXIS[0]),
                float(TAU_FOREGROUND_AXIS[-1]),
            ],
            "tau_background_100": [
                float(TAU_BACKGROUND_AXIS[0]),
                float(TAU_BACKGROUND_AXIS[-1]),
            ],
            "one_face_luminosity_max_Lsun": LUMINOSITY_LIMIT_LSUN,
            "form": "uniform coordinates plus a hard one-face luminosity ceiling",
        },
        "fixed": {
            "foreground_temperature": "derived depth by depth from radiative equilibrium",
            "emitting_area": "derived by exact 100-micron closure",
            "opacity": "representative posterior dense Area-2 Mie opacity",
            "post_fit_s_correction": False,
        },
        "posterior": {
            "alpha": interval(samples[:, 0]),
            "background_temperature_K": interval(samples[:, 1]),
            "tau_foreground_100": interval(samples[:, 2]),
            "tau_background_100": interval(samples[:, 3]),
            **{name: interval(values) for name, values in derived.items()},
            "hidden_radius_cm": interval(hidden_radius),
            "equivalent_projected_radius_cm": interval(equivalent_radius),
            "projected_radius_over_stellar_distance": interval(geometry_ratio),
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
        "exact_validation_at_joint_posterior_sample": {
            "theta": representative_theta.tolist(),
            "maximum_fractional_total_flux_error": validation[
                "maximum_fractional_total_flux_error"
            ],
            "interpolated_area_arcsec2": float(
                representative["area_arcsec2"]
            ),
            "exact_area_arcsec2": float(
                validation["exact"]["area_arcsec2"]
            ),
            "exact_one_face_luminosity_Lsun": validation[
                "exact_one_face_luminosity_Lsun"
            ],
        },
        "posterior_predictive_median_over_observed": selected_ratios,
        "interpretation": (
            "The one-face ceiling is a necessary energy condition, not a full "
            "two-sided energy budget. A two-face thermal slab emits twice the "
            "reported one-face luminosity."
        ),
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
        OUTPUT_RESULTS / "posterior_derived.npz",
        sample_indices=selection,
        **derived,
        hidden_radius_cm=hidden_radius,
        equivalent_projected_radius_cm=equivalent_radius,
        projected_radius_over_stellar_distance=geometry_ratio,
    )
    np.savez_compressed(
        OUTPUT_RESULTS / "posterior_predictive_components.npz",
        wavelength_micron=model.wavelength,
        observed_flux_jy=model.observed,
        representative_theta=representative_theta,
        exact_total_at_representative_jy=validation["exact_total"],
        interpolated_total_at_representative_jy=validation[
            "interpolated_total"
        ],
        **{
            f"{name}_{quantile}_jy": values[index]
            for name, values in component_intervals.items()
            for index, quantile in enumerate(("q16", "median", "q84"))
        },
    )

    configure_style()
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    wavelength = model.wavelength
    total_q16, total_pp_median, total_q84 = component_intervals["total"]
    ax.fill_between(
        wavelength, total_q16, total_q84, color="#a33a32", alpha=0.16, lw=0
    )
    ax.plot(wavelength, model.observed, color="black", lw=1.9,
            label="Observed", zorder=9)
    styles = {
        "baseline": ("#2f6473", (0, (5, 2.4)), r"$\alpha$-mixture baseline"),
        "background_intrinsic": ("#d17a35", (0, (1, 1.8)), "Background before foreground"),
        "background_transmitted": ("#b65d24", (0, (4, 2)), "Transmitted background"),
        "background_absorbed": ("#e5a56d", (0, (2, 2)), "Background absorbed by foreground"),
        "foreground_ordinary": ("#8d82a8", (0, (6, 2)), "Foreground before heating (diagnostic)"),
        "foreground_heating": ("#6c4c93", (0, (3, 1.8)), "Additional foreground heating"),
    }
    for name, (color, linestyle, label) in styles.items():
        ax.plot(
            wavelength,
            component_intervals[name][1],
            color=color,
            lw=1.15 if name != "foreground_heating" else 1.35,
            ls=linestyle,
            label=label,
        )
    ax.plot(
        wavelength,
        total_pp_median,
        color="#a33a32",
        lw=1.9,
        label="Energy-constrained posterior total",
        zorder=8,
    )
    ax.set(
        xscale="log",
        yscale="log",
        xlim=(5.0, 100.0),
        ylim=(1.0e1, 1.2e5),
        xlabel=r"Wavelength, $\lambda$ [$\mu$m]",
        ylabel=r"$F_\nu$ [Jy]",
    )
    ax.xaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,)))
    ax.xaxis.set_minor_locator(
        LogLocator(base=10.0, subs=np.arange(2.0, 10.0))
    )
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(direction="in", which="both", top=True, right=True)
    ax.legend(
        frameon=False,
        fontsize=7.6,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.31),
        handlelength=2.8,
        columnspacing=1.0,
    )
    fig.subplots_adjust(left=0.10, right=0.99, bottom=0.12, top=0.73)
    fig.savefig(FIGURE_PDF, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(FIGURE_PNG, dpi=450, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

    print(json.dumps(summary, indent=2))
    print(FIGURE_PNG)


if __name__ == "__main__":
    main()
