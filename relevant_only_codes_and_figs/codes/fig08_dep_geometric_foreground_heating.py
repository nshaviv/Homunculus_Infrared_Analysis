#!/usr/bin/env python3
"""Add only the geometrically diluted heating of the Figure-8 foreground.

The accepted Figure-8 posterior construction is not refitted here.  For every
accepted posterior draw this script keeps fixed

* the alpha-mixed lobe spectrum,
* the transmitted 800-K hidden component,
* the fitted foreground optical depth,
* the hidden/source projected area, and
* the published conditional masses.

The only new term is the increase in the foreground source function caused by
absorbing radiation from the hidden component:

    Delta F_nu,fg = Omega_fg [B_nu(T_fg) - B_nu(T_fg,0)]
                    [1 - exp(-tau_nu,fg)].

The foreground temperature is obtained from radiative equilibrium.  Unlike
the rejected full-interception experiment, the hidden radiation field at the
foreground is diluted by the solid angle subtended by the hidden source.  The
source--screen separation follows the existing beta=0 temperature law: the
800-K source radius is anchored to the Area-2 rare-phase temperature and the
Area-2 foreground shell radius.  The accepted hidden-source and covering-
screen projected areas are equal, as in the mass calculation.

The calculation assumes centered circular projected areas, face-on projected
areas, an isothermal foreground slab, isotropic specific intensity, and equal
reradiation through the two slab faces.  It adds only the heating increment;
the unheated foreground emission is already represented by the alpha-mixed
nebular baseline and is not counted twice.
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
OUTPUT_RESULTS = ROOT / "results" / "figure8_geometric_foreground_heating"
FIGURE_PDF = ROOT / "figures" / "figure8_geometric_foreground_heating.pdf"
FIGURE_PNG = ROOT / "figures" / "figure8_geometric_foreground_heating.png"

H_CGS = 6.626e-27
C_CGS = 3.0e10
K_B_CGS = 1.38e-16
JY_CGS = 1.0e-23
PARSEC_CM = 3.0856775814913673e18
DISTANCE_CM = 2300.0 * PARSEC_CM
ARCSEC_RAD = np.pi / (180.0 * 3600.0)
ARCSEC2_SR = ARCSEC_RAD**2

T_HIDDEN_K = 800.0
TAU_HIDDEN_100 = 1.0
AREA2_FRONT_RADIUS_CM = physical.geometry.AREA2_FRONT_RADIUS_CM

# Mie opacities are defined over 2--100 micron.  Radiative equilibrium is
# integrated more broadly by keeping the short-wave opacity fixed at 2 micron
# and extending the measured 70--100 micron logarithmic slope to long waves.
CORE_WAVELENGTH = np.geomspace(2.0, 100.0, 240)
ENERGY_WAVELENGTH = np.geomspace(0.1, 3000.0, 1200)


def planck_nu(wavelength_micron: np.ndarray, temperature_K: float) -> np.ndarray:
    """Planck specific intensity B_nu in cgs per steradian."""
    wavelength_cm = np.asarray(wavelength_micron, dtype=float) * 1.0e-4
    exponent = np.minimum(
        H_CGS * C_CGS / (wavelength_cm * K_B_CGS * temperature_K), 700.0
    )
    b_lambda = (
        2.0
        * H_CGS
        * C_CGS**2
        / wavelength_cm**5
        / np.expm1(exponent)
    )
    return b_lambda * wavelength_cm**2 / C_CGS


def extended_opacity(core_kappa: np.ndarray) -> np.ndarray:
    """Extend one 2--100 micron Mie curve only for energy integration."""
    core_kappa = np.asarray(core_kappa, dtype=float)
    output = np.exp(
        np.interp(
            np.log(ENERGY_WAVELENGTH),
            np.log(CORE_WAVELENGTH),
            np.log(core_kappa),
        )
    )
    output[ENERGY_WAVELENGTH < CORE_WAVELENGTH[0]] = core_kappa[0]
    long = CORE_WAVELENGTH >= 70.0
    slope = float(
        np.polyfit(
            np.log(CORE_WAVELENGTH[long]), np.log(core_kappa[long]), 1
        )[0]
    )
    beyond = ENERGY_WAVELENGTH > CORE_WAVELENGTH[-1]
    output[beyond] = core_kappa[-1] * (
        ENERGY_WAVELENGTH[beyond] / CORE_WAVELENGTH[-1]
    ) ** slope
    return np.maximum(output, np.finfo(float).tiny)


def integrate_over_frequency(values: np.ndarray) -> float:
    frequency = C_CGS / (ENERGY_WAVELENGTH * 1.0e-4)
    order = np.argsort(frequency)
    return float(np.trapezoid(np.asarray(values)[order], frequency[order]))


def circular_solid_angle(projected_area_cm2: float, separation_cm: float) -> float:
    """Solid angle of a centered circular disk seen on its symmetry axis."""
    radius_cm = np.sqrt(projected_area_cm2 / np.pi)
    return float(
        2.0
        * np.pi
        * (
            1.0
            - separation_cm
            / np.sqrt(separation_cm**2 + radius_cm**2)
        )
    )


def solve_heated_temperature(
    base_temperature_K: float,
    hidden_solid_angle_sr: float,
    tau_hidden: np.ndarray,
    tau_foreground: np.ndarray,
) -> tuple[float, float]:
    """Solve two-face slab equilibrium and return T plus absorbed fraction."""
    hidden_intensity = planck_nu(ENERGY_WAVELENGTH, T_HIDDEN_K) * (
        -np.expm1(-tau_hidden)
    )
    foreground_absorptivity = -np.expm1(-tau_foreground)
    absorbed_per_area = hidden_solid_angle_sr * integrate_over_frequency(
        hidden_intensity * foreground_absorptivity
    )
    incident_per_area = hidden_solid_angle_sr * integrate_over_frequency(
        hidden_intensity
    )

    def emitted_increment(temperature_K: float) -> float:
        # pi integral(I_nu dnu) through each of two slab faces.
        return 2.0 * np.pi * integrate_over_frequency(
            (
                planck_nu(ENERGY_WAVELENGTH, temperature_K)
                - planck_nu(ENERGY_WAVELENGTH, base_temperature_K)
            )
            * foreground_absorptivity
        )

    lower = float(base_temperature_K)
    upper = T_HIDDEN_K
    for _ in range(70):
        middle = 0.5 * (lower + upper)
        if emitted_increment(middle) < absorbed_per_area:
            lower = middle
        else:
            upper = middle
    absorbed_fraction = absorbed_per_area / incident_per_area
    return 0.5 * (lower + upper), float(absorbed_fraction)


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

    wavelength = np.asarray(accepted["wavelength_micron"], dtype=float)
    observed = np.asarray(accepted["observed_flux_jy"], dtype=float)
    posterior_index = np.asarray(accepted["posterior_index"], dtype=int)
    old_total = np.asarray(accepted["total"], dtype=float)
    areas_arcsec2 = np.asarray(accepted["area_arcsec2"], dtype=float)
    tau_foreground_100 = np.asarray(
        accepted["tau_foreground_100"], dtype=float
    )

    number = len(posterior_index)
    heated_temperature = np.empty(number)
    foreground_base_temperature = np.empty(number)
    hidden_radius_cm = np.empty(number)
    separation_cm = np.empty(number)
    hidden_solid_angle = np.empty(number)
    intercepted_luminosity_fraction = np.empty(number)
    absorbed_incident_fraction = np.empty(number)
    increment = np.empty_like(old_total)

    for index, sample_index in enumerate(posterior_index):
        theta = all_samples[sample_index, :10]
        state = physical.derive_state(theta)
        foreground_base_temperature[index] = float(
            state["T_dense_2_front"]
        )
        core_kappa = physical.build_kappas(
            state, CORE_WAVELENGTH, CORE_WAVELENGTH
        )["dense_2_front"]
        energy_kappa = extended_opacity(core_kappa)
        kappa_100 = float(core_kappa[-1])
        tau_hidden = TAU_HIDDEN_100 * energy_kappa / kappa_100
        tau_foreground = (
            tau_foreground_100[index] * energy_kappa / kappa_100
        )

        # beta=0 gives T proportional to R^-1/2.  The hidden source is placed
        # using the hot Area-2 rare phase, as in the paper's 800-K argument.
        area2_rare_temperature = float(state["T_rare_2_front"])
        hidden_radius_cm[index] = AREA2_FRONT_RADIUS_CM * (
            area2_rare_temperature / T_HIDDEN_K
        ) ** 2
        separation_cm[index] = (
            AREA2_FRONT_RADIUS_CM - hidden_radius_cm[index]
        )

        projected_area_cm2 = (
            areas_arcsec2[index] * (DISTANCE_CM * ARCSEC_RAD) ** 2
        )
        hidden_solid_angle[index] = circular_solid_angle(
            projected_area_cm2, separation_cm[index]
        )
        # The accepted construction uses the same projected area for the
        # hidden source and the covering foreground screen.
        intercepted_luminosity_fraction[index] = (
            hidden_solid_angle[index] / (4.0 * np.pi)
        )

        (
            heated_temperature[index],
            absorbed_incident_fraction[index],
        ) = solve_heated_temperature(
            float(state["T_dense_2_front"]),
            hidden_solid_angle[index],
            tau_hidden,
            tau_foreground,
        )

        displayed_kappa = physical.build_kappas(
            state, wavelength, wavelength
        )["dense_2_front"]
        displayed_tau_foreground = (
            tau_foreground_100[index]
            * displayed_kappa
            / float(
                physical.build_kappas(state, np.asarray([100.0]), np.asarray([100.0]))[
                    "dense_2_front"
                ][0]
            )
        )
        omega_foreground_earth = areas_arcsec2[index] * ARCSEC2_SR
        increment[index] = (
            omega_foreground_earth
            * (
                planck_nu(wavelength, heated_temperature[index])
                - planck_nu(wavelength, float(state["T_dense_2_front"]))
            )
            * (-np.expm1(-displayed_tau_foreground))
            / JY_CGS
        )

    new_total = old_total + increment
    q16_old, median_old, q84_old = spectral_interval(old_total)
    q16_increment, median_increment, q84_increment = spectral_interval(increment)
    q16_new, median_new, q84_new = spectral_interval(new_total)

    table_path = OUTPUT_RESULTS / "posterior_spectrum_summary.csv"
    with table_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "wavelength_micron",
                "observed_flux_jy",
                "accepted_total_q16_jy",
                "accepted_total_median_jy",
                "accepted_total_q84_jy",
                "foreground_heating_increment_q16_jy",
                "foreground_heating_increment_median_jy",
                "foreground_heating_increment_q84_jy",
                "heated_total_q16_jy",
                "heated_total_median_jy",
                "heated_total_q84_jy",
            ]
        )
        writer.writerows(
            zip(
                wavelength,
                observed,
                q16_old,
                median_old,
                q84_old,
                q16_increment,
                median_increment,
                q84_increment,
                q16_new,
                median_new,
                q84_new,
                strict=True,
            )
        )

    selected_ratios = {}
    for requested in (5.0, 7.0, 8.66, 18.0, 30.0, 40.0, 50.0, 60.0, 100.0):
        selected_ratios[f"{requested:g}_micron"] = {
            "accepted_total_over_observed": log_interpolate(
                wavelength, median_old / observed, requested
            ),
            "heating_increment_over_observed": log_interpolate(
                wavelength, median_increment / observed, requested
            ),
            "heated_total_over_observed": log_interpolate(
                wavelength, median_new / observed, requested
            ),
        }

    summary = {
        "model_status": (
            "accepted Figure-8 posterior held fixed; only geometrically diluted "
            "foreground-heating increment added"
        ),
        "number_of_posterior_draws": int(number),
        "unchanged_accepted_parameters": {
            "alpha": interval(np.asarray(accepted["alpha"], dtype=float)),
            "foreground_tau_100": interval(tau_foreground_100),
            "projected_hidden_and_screen_area_arcsec2": interval(
                areas_arcsec2
            ),
            "added_hidden_plus_screen_total_mass_Msun": interval(
                np.asarray(accepted["hidden_total_mass"], dtype=float)
            ),
            "conditional_alpha_weighted_lobe_mass_Msun": interval(
                np.asarray(accepted["mixed_lobe_mass"], dtype=float)
            ),
        },
        "fixed_hidden_temperature_K": T_HIDDEN_K,
        "fixed_hidden_tau_100": TAU_HIDDEN_100,
        "area2_foreground_radius_cm": AREA2_FRONT_RADIUS_CM,
        "hidden_and_foreground_projected_area_arcsec2": interval(areas_arcsec2),
        "foreground_tau_100": interval(tau_foreground_100),
        "hidden_radius_cm": interval(hidden_radius_cm),
        "source_foreground_separation_cm": interval(separation_cm),
        "hidden_solid_angle_at_foreground_sr": interval(hidden_solid_angle),
        "fraction_of_isotropic_hidden_luminosity_intercepted": interval(
            intercepted_luminosity_fraction
        ),
        "fraction_of_incident_hidden_power_absorbed": interval(
            absorbed_incident_fraction
        ),
        "foreground_base_temperature_K": interval(
            foreground_base_temperature
        ),
        "heated_foreground_temperature_K": interval(heated_temperature),
        "median_spectrum_metrics": {
            "rms_log_5_7_before": band_rms_log(
                wavelength, median_old, observed, 5.0, 7.0
            ),
            "rms_log_5_7_after": band_rms_log(
                wavelength, median_new, observed, 5.0, 7.0
            ),
            "rms_log_8_50_before": band_rms_log(
                wavelength, median_old, observed, 8.0, 50.0
            ),
            "rms_log_8_50_after": band_rms_log(
                wavelength, median_new, observed, 8.0, 50.0
            ),
            "rms_log_30_60_before": band_rms_log(
                wavelength, median_old, observed, 30.0, 60.0
            ),
            "rms_log_30_60_after": band_rms_log(
                wavelength, median_new, observed, 30.0, 60.0
            ),
        },
        "selected_median_flux_ratios": selected_ratios,
        "assumptions": [
            "beta=0 temperature-distance law",
            "800-K source radius anchored to the Area-2 rare-phase temperature",
            "centered circular hidden source and foreground screen",
            "foreground screen projected area equals the accepted hidden area",
            "isothermal foreground slab reradiating through two faces",
            "only Bnu(T_heated)-Bnu(T_base) is added",
            "Mie opacity used from 2 to 100 micron; endpoint/extrapolated tails used only for bolometric equilibrium",
        ],
    }
    (OUTPUT_RESULTS / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    np.savez_compressed(
        OUTPUT_RESULTS / "posterior_draw_products.npz",
        wavelength_micron=wavelength,
        observed_flux_jy=observed,
        accepted_total_jy=old_total,
        foreground_heating_increment_jy=increment,
        heated_total_jy=new_total,
        heated_foreground_temperature_K=heated_temperature,
        foreground_base_temperature_K=foreground_base_temperature,
        source_foreground_separation_cm=separation_cm,
        intercepted_luminosity_fraction=intercepted_luminosity_fraction,
        absorbed_incident_fraction=absorbed_incident_fraction,
    )

    configure_style()
    figure, axis = plt.subplots(figsize=(7.25, 4.25))
    axis.plot(
        wavelength,
        observed,
        color="black",
        lw=1.75,
        label="Observed spectrum",
        zorder=6,
    )
    axis.fill_between(
        wavelength, q16_old, q84_old, color="#2f6473", alpha=0.14, lw=0
    )
    axis.plot(
        wavelength,
        median_old,
        color="#2f6473",
        lw=1.45,
        ls=(0, (5.0, 2.4)),
        label="Accepted mixture + transmitted hidden component",
        zorder=3,
    )
    axis.fill_between(
        wavelength,
        q16_increment,
        q84_increment,
        color="#d17a35",
        alpha=0.14,
        lw=0,
    )
    axis.plot(
        wavelength,
        median_increment,
        color="#d17a35",
        lw=1.25,
        ls=(0, (1.3, 2.0)),
        label="Added foreground heating only",
        zorder=2,
    )
    axis.fill_between(
        wavelength, q16_new, q84_new, color="#a33a32", alpha=0.16, lw=0
    )
    axis.plot(
        wavelength,
        median_new,
        color="#a33a32",
        lw=1.8,
        label="Total including foreground heating",
        zorder=5,
    )
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlim(5.0, 100.0)
    axis.set_xlabel(r"Wavelength, $\lambda$ [$\mu$m]")
    axis.set_ylabel(r"$F_\nu$ [Jy]")
    axis.xaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,)))
    axis.xaxis.set_minor_locator(
        LogLocator(base=10.0, subs=np.arange(2.0, 10.0))
    )
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.tick_params(direction="in", which="both", top=True, right=True)
    axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.23),
        ncol=2,
        frameon=False,
        fontsize=8.0,
        handlelength=2.5,
        columnspacing=1.0,
    )
    figure.subplots_adjust(left=0.105, right=0.99, bottom=0.13, top=0.79)
    figure.savefig(FIGURE_PDF, bbox_inches="tight", pad_inches=0.025)
    figure.savefig(
        FIGURE_PNG, dpi=450, bbox_inches="tight", pad_inches=0.025
    )
    plt.close(figure)

    print(json.dumps(summary, indent=2))
    print(FIGURE_PNG)


if __name__ == "__main__":
    main()
