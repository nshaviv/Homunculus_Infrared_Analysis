#!/usr/bin/env python3
"""Compare full-field and nominal-aperture whole-nebula spectra.

This is an explicitly first-order ISO aperture diagnostic.  It uses the
unrescaled whole-nebula radiative-transfer model from
``build_whole_nebula_products.py`` and applies the nominal, centred ISO-SWS
rectangles at the documented spacecraft orientation.  Above the SWS range,
the model is integrated over the complete map because the ISO-LWS beam is
larger than the Homunculus.

The nominal rectangles are *not* substitutes for the Cal-G 36 extended-source
beam profiles.  No contour, aperture-flux, or observed-spectrum normalization
is applied.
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
from scipy.interpolate import PchipInterpolator

import build_area_flux_per_column_latitude_profiles as one_d
from build_area_flux_per_column_2d_maps import angular_grid
from build_smith_surface_effective_temperature_2d import (
    apertures_in_sky_coordinates,
    read_velocity_curve,
)
import build_universal_fraction_whole_nebula_flux as universal
import build_whole_nebula_products as whole
import two_phase_aligned as physical_model

from project_paths import (
    OBSERVED_DATA_DIR,
    SMITH_GEOMETRY_DIR,
    WHOLE_NEBULA_GEOMETRY,
    WHOLE_NEBULA_RESULTS,
)


SWS_LONG_AXIS_PA_DEG = 49.0
SWS_MIN_WAVELENGTH_MICRON = 2.38
SWS_MAX_WAVELENGTH_MICRON = 45.2
AREA1_COLOR = "#126782"
AREA2_COLOR = "#6f3f8f"


def nominal_sws_dimensions(wavelength_micron: float) -> tuple[float, float] | None:
    """Return (short, long) nominal aperture dimensions in arcseconds."""
    wavelength = float(wavelength_micron)
    if wavelength < SWS_MIN_WAVELENGTH_MICRON:
        return None
    if wavelength < 12.0:
        return 14.0, 20.0
    if wavelength < 27.5:
        return 14.0, 27.0
    if wavelength < 29.0:
        return 20.0, 27.0
    if wavelength <= SWS_MAX_WAVELENGTH_MICRON:
        return 20.0, 33.0
    return None


def nominal_iso_response(
    wavelength_micron: float,
    x_arcsec: np.ndarray,
    y_arcsec: np.ndarray,
) -> tuple[np.ndarray, str]:
    """Return the first-order spatial response on the model grid.

    The SWS long axis is placed at PA=49 degrees.  Consequently its short
    14-arcsec axis lies at PA=139 degrees, close to the Homunculus major axis
    at PA=132 degrees.  The response is a unit top hat inside the nominal
    rectangle.  For wavelengths above 45.2 microns, a unit full-field response
    represents the much larger LWS beam on this finite Homunculus grid.
    """
    dimensions = nominal_sws_dimensions(wavelength_micron)
    if dimensions is None:
        if wavelength_micron > SWS_MAX_WAVELENGTH_MICRON:
            return np.ones_like(x_arcsec, dtype=float), "LWS_full_model_field"
        return np.zeros_like(x_arcsec, dtype=float), "outside_SWS_range"

    short_size, long_size = dimensions
    pa = np.deg2rad(SWS_LONG_AXIS_PA_DEG)
    along_long = -x_arcsec * np.sin(pa) + y_arcsec * np.cos(pa)
    along_short = x_arcsec * np.cos(pa) + y_arcsec * np.sin(pa)
    response = (
        (np.abs(along_long) <= 0.5 * long_size)
        & (np.abs(along_short) <= 0.5 * short_size)
    ).astype(float)
    label = f"SWS_{short_size:g}x{long_size:g}_top_hat"
    return response, label


def transfer_spectra(
    config: dict[str, float | str],
    spatial: dict[str, np.ndarray],
    geometry: dict[str, np.ndarray],
    mass_curve: PchipInterpolator,
    velocity_curve: PchipInterpolator,
    p_size: float,
    q_density_size: float,
    wavelength: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    pixel_area_arcsec2: float,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Evaluate full-field and nominal-ISO spectra with identical transfer."""
    latitude_grid, dense_kappa, rare_kappa = whole.grain_opacity_tables(
        config,
        mass_curve,
        velocity_curve,
        p_size,
        q_density_size,
        wavelength,
    )
    valid = (
        np.isfinite(geometry["front_abs_latitude_deg"])
        & np.isfinite(geometry["back_abs_latitude_deg"])
        & np.isfinite(spatial["sigma_dense_front_los_g_cm2"])
        & np.isfinite(spatial["sigma_dense_back_los_g_cm2"])
    )
    front_latitude = geometry["front_abs_latitude_deg"][valid]
    back_latitude = geometry["back_abs_latitude_deg"][valid]
    sigma_dense_front = spatial["sigma_dense_front_los_g_cm2"][valid]
    sigma_dense_back = spatial["sigma_dense_back_los_g_cm2"][valid]
    sigma_rare_front = spatial["sigma_rare_front_los_g_cm2"][valid]
    sigma_rare_back = spatial["sigma_rare_back_los_g_cm2"][valid]
    temperature_dense_front = spatial["T_dense_front_K"][valid]
    temperature_dense_back = spatial["T_dense_back_K"][valid]
    temperature_rare_front = spatial["T_rare_front_K"][valid]
    temperature_rare_back = spatial["T_rare_back_K"][valid]
    x_valid = xx[valid]
    y_valid = yy[valid]
    fraction = float(config["fraction"])
    pixel_solid_angle = pixel_area_arcsec2 * whole.ARCSEC2_SR

    full_spectrum = np.empty(len(wavelength), dtype=float)
    aperture_spectrum = np.full(len(wavelength), np.nan, dtype=float)
    response_labels: list[str] = []
    for index, one_wavelength in enumerate(wavelength):
        kdf = np.interp(front_latitude, latitude_grid, dense_kappa[:, index])
        kdb = np.interp(back_latitude, latitude_grid, dense_kappa[:, index])
        krf = np.interp(front_latitude, latitude_grid, rare_kappa[:, index])
        krb = np.interp(back_latitude, latitude_grid, rare_kappa[:, index])
        tau_df = kdf * sigma_dense_front
        tau_db = kdb * sigma_dense_back
        tau_rf = krf * sigma_rare_front
        tau_rb = krb * sigma_rare_back
        front_emission = (
            fraction
            * universal.planck_nu(one_wavelength, temperature_dense_front)
            * -np.expm1(-tau_df)
            + (1.0 - fraction)
            * universal.planck_nu(one_wavelength, temperature_rare_front)
            * -np.expm1(-tau_rf)
        )
        front_transmission = fraction * np.exp(-tau_df) + (
            1.0 - fraction
        ) * np.exp(-tau_rf)
        back_emission = (
            fraction
            * universal.planck_nu(one_wavelength, temperature_dense_back)
            * -np.expm1(-tau_db)
            + (1.0 - fraction)
            * universal.planck_nu(one_wavelength, temperature_rare_back)
            * -np.expm1(-tau_rb)
        )
        flux_per_pixel = (
            (front_emission + front_transmission * back_emission)
            * pixel_solid_angle
            / whole.JY_CGS
        )
        full_spectrum[index] = float(np.sum(flux_per_pixel))
        response, response_label = nominal_iso_response(
            one_wavelength, x_valid, y_valid
        )
        response_labels.append(response_label)
        if response_label != "outside_SWS_range":
            aperture_spectrum[index] = float(np.sum(flux_per_pixel * response))
    return full_spectrum, aperture_spectrum, response_labels


def maximum_temperature_field_difference(
    spatial: dict[str, dict[str, np.ndarray]],
) -> dict[str, float]:
    """Verify that Area 1 and Area 2 generate the same tied temperature field."""
    differences: dict[str, float] = {}
    for name in (
        "T_dense_front_K",
        "T_dense_back_K",
        "T_rare_front_K",
        "T_rare_back_K",
    ):
        first = spatial["area1"][name]
        second = spatial["area2"][name]
        valid = np.isfinite(first) & np.isfinite(second) & (first > 0.0)
        differences[name] = float(
            np.max(np.abs(second[valid] / first[valid] - 1.0))
        )
    return differences


def write_csv(path: Path, header: list[str], rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def finite_log_interpolate(
    wavelength: np.ndarray,
    flux: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    """Log-interpolate only over positive finite model samples."""
    keep = np.isfinite(flux) & (flux > 0.0)
    return whole.log_interpolate(wavelength[keep], flux[keep], target)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--beta", type=float, default=0.0)
    parser.add_argument("--latitude-cutoff-deg", type=float, default=10.0)
    parser.add_argument(
        "--parameter-root",
        type=Path,
        default=WHOLE_NEBULA_RESULTS / "parameters",
    )
    parser.add_argument(
        "--parameter-column",
        choices=("posterior_median", "maximum_posterior"),
        default="maximum_posterior",
    )
    parser.add_argument(
        "--geometry-dir", type=Path, default=WHOLE_NEBULA_GEOMETRY
    )
    parser.add_argument(
        "--mass-curve",
        type=Path,
        default=SMITH_GEOMETRY_DIR / "Mass-per-SolidAngle.csv",
    )
    parser.add_argument(
        "--velocity-curve",
        type=Path,
        default=SMITH_GEOMETRY_DIR / "v_vs_theta.csv",
    )
    parser.add_argument(
        "--observed-map",
        type=Path,
        default=OBSERVED_DATA_DIR / "i18_map.npz",
    )
    parser.add_argument(
        "--observed-decisions",
        type=Path,
        default=OBSERVED_DATA_DIR / "i18_map_decisions.json",
    )
    parser.add_argument(
        "--observed-spectrum",
        type=Path,
        default=OBSERVED_DATA_DIR / "homunculus_obs_flux_cgs.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=WHOLE_NEBULA_RESULTS / "iso_nominal_aperture_beta0",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    with np.load(args.observed_map.expanduser().resolve()) as product:
        map_shape = np.asarray(product["i18_map"]).shape
    decisions = json.loads(
        args.observed_decisions.expanduser().resolve().read_text(encoding="utf-8")
    )
    x, y, _, _ = angular_grid(map_shape, decisions)
    xx, yy = np.meshgrid(x, y)
    pixel_area = float(abs(np.median(np.diff(x)) * np.median(np.diff(y))))
    geometry = universal.load_geometry(args.geometry_dir.expanduser().resolve())

    mass_latitude, mass_value = universal.read_named_curve(
        args.mass_curve.expanduser().resolve()
    )
    mass_curve = PchipInterpolator(mass_latitude, mass_value, extrapolate=False)
    velocity_curve = read_velocity_curve(args.velocity_curve.expanduser().resolve())
    apertures = apertures_in_sky_coordinates(velocity_curve)

    parameter_path = (
        args.parameter_root.expanduser().resolve()
        / whole.beta_label(args.beta)
        / "parameter_summary.csv"
    )
    theta = whole.read_parameter_vector(parameter_path, args.parameter_column)
    universal.configure_temperature_beta(args.beta)
    state = physical_model.derive_state(theta)
    configs = {
        name: universal.area_configuration(name, state)
        for name in ("area1", "area2")
    }

    spatial: dict[str, dict[str, np.ndarray]] = {}
    diagnostics: dict[str, dict[str, float]] = {}
    for area, aperture_name in (("area1", "Area 1"), ("area2", "Area 2")):
        raw, diagnostic = universal.build_area_model(
            configs[area],
            geometry,
            apertures[aperture_name],
            x,
            y,
            mass_curve,
            velocity_curve,
            state["p_size"],
            state["q_density_size"],
        )
        spatial[area] = whole.apply_latitude_cutoff(
            configs[area], raw, geometry, args.latitude_cutoff_deg
        )
        diagnostics[area] = diagnostic

    wavelength = np.unique(
        np.r_[np.logspace(np.log10(2.0), np.log10(100.0), 120), 18.0]
    )
    spectra: dict[str, dict[str, np.ndarray | list[str]]] = {}
    for area in ("area1", "area2"):
        full, aperture, labels = transfer_spectra(
            configs[area],
            spatial[area],
            geometry,
            mass_curve,
            velocity_curve,
            state["p_size"],
            state["q_density_size"],
            wavelength,
            xx,
            yy,
            pixel_area,
        )
        spectra[area] = {"full": full, "aperture": aperture, "labels": labels}

    observed_wavelength, observed_flux = whole.read_observed_spectrum(
        args.observed_spectrum.expanduser().resolve()
    )
    comparable = (
        (observed_wavelength >= SWS_MIN_WAVELENGTH_MICRON)
        & (observed_wavelength <= wavelength[-1])
    )
    observed_x = observed_wavelength[comparable]
    observed_y = observed_flux[comparable]
    rows = []
    for observed_wave, observed_value in zip(observed_x, observed_y):
        area1_full = whole.log_interpolate(
            wavelength, np.asarray(spectra["area1"]["full"]), np.asarray([observed_wave])
        )[0]
        area1_aperture = finite_log_interpolate(
            wavelength,
            np.asarray(spectra["area1"]["aperture"]),
            np.asarray([observed_wave]),
        )[0]
        area2_full = whole.log_interpolate(
            wavelength, np.asarray(spectra["area2"]["full"]), np.asarray([observed_wave])
        )[0]
        area2_aperture = finite_log_interpolate(
            wavelength,
            np.asarray(spectra["area2"]["aperture"]),
            np.asarray([observed_wave]),
        )[0]
        rows.append(
            (
                observed_wave,
                observed_value,
                area1_full,
                area1_aperture,
                area1_aperture / observed_value,
                area2_full,
                area2_aperture,
                area2_aperture / observed_value,
            )
        )
    write_csv(
        output / "nominal_iso_spectrum_at_observed_wavelengths.csv",
        [
            "wavelength_micron",
            "observed_iso_flux_jy",
            "area1_full_field_flux_jy",
            "area1_nominal_iso_flux_jy",
            "area1_nominal_iso_over_observed",
            "area2_full_field_flux_jy",
            "area2_nominal_iso_flux_jy",
            "area2_nominal_iso_over_observed",
        ],
        rows,
    )
    write_csv(
        output / "nominal_iso_spectrum.csv",
        [
            "wavelength_micron",
            "area1_full_field_flux_jy",
            "area1_nominal_iso_flux_jy",
            "area2_full_field_flux_jy",
            "area2_nominal_iso_flux_jy",
            "response_label",
        ],
        zip(
            wavelength,
            spectra["area1"]["full"],
            spectra["area1"]["aperture"],
            spectra["area2"]["full"],
            spectra["area2"]["aperture"],
            spectra["area1"]["labels"],
        ),
    )

    figure, axis = plt.subplots(figsize=(9.4, 6.2), constrained_layout=True)
    axis.loglog(observed_wavelength, observed_flux, color="black", lw=2.1, label="Observed ISO spectrum")
    axis.loglog(
        wavelength,
        spectra["area1"]["aperture"],
        color=AREA1_COLOR,
        lw=2.0,
        label="Area 1 anchor; nominal ISO aperture",
    )
    axis.loglog(
        wavelength,
        spectra["area2"]["aperture"],
        color=AREA2_COLOR,
        lw=2.0,
        label="Area 2 anchor; nominal ISO aperture",
    )
    axis.loglog(
        wavelength,
        spectra["area1"]["full"],
        color=AREA1_COLOR,
        lw=1.0,
        ls=":",
        alpha=0.7,
        label="Area 1 full field",
    )
    axis.loglog(
        wavelength,
        spectra["area2"]["full"],
        color=AREA2_COLOR,
        lw=1.0,
        ls=":",
        alpha=0.7,
        label="Area 2 full field",
    )
    axis.axvline(SWS_MAX_WAVELENGTH_MICRON, color="0.55", lw=1.0, ls="--")
    axis.text(
        SWS_MAX_WAVELENGTH_MICRON * 1.03,
        0.04,
        "SWS / LWS",
        rotation=90,
        transform=axis.get_xaxis_transform(),
        color="0.35",
        va="bottom",
    )
    axis.set(
        xlabel=r"Wavelength ($\mu$m)",
        ylabel=r"Flux density $F_\nu$ (Jy)",
        title="Whole-nebula models through the nominal ISO apertures",
        xlim=(2.38, 100.0),
    )
    axis.grid(alpha=0.22, which="both")
    axis.legend(frameon=False, fontsize=9)
    figure.savefig(output / "nominal_iso_aperture_comparison.png", dpi=240)
    figure.savefig(output / "nominal_iso_aperture_comparison.pdf")
    plt.close(figure)

    temperature_difference = maximum_temperature_field_difference(spatial)
    if max(temperature_difference.values()) > 1.0e-12:
        raise RuntimeError(
            "Area 1 and Area 2 no longer generate the same tied temperature field."
        )
    for area in ("area1", "area2"):
        full = np.asarray(spectra[area]["full"], dtype=float)
        aperture = np.asarray(spectra[area]["aperture"], dtype=float)
        finite = np.isfinite(aperture)
        if np.any(aperture[finite] < 0.0) or np.any(
            aperture[finite] > full[finite] * (1.0 + 1.0e-12)
        ):
            raise RuntimeError(f"Invalid nominal-aperture flux for {area}.")
    index18 = int(np.where(wavelength == 18.0)[0][0])
    checkpoints = {}
    for target in (5.0, 8.0, 10.0, 18.0, 25.0, 40.0, 60.0, 100.0):
        checkpoints[f"{target:g}_micron"] = {
            area: {
                "full_field_jy": float(
                    whole.log_interpolate(
                        wavelength,
                        np.asarray(spectra[area]["full"]),
                        np.asarray([target]),
                    )[0]
                ),
                "nominal_iso_jy": float(
                    finite_log_interpolate(
                        wavelength,
                        np.asarray(spectra[area]["aperture"]),
                        np.asarray([target]),
                    )[0]
                ),
            }
            for area in ("area1", "area2")
        }
    summary = {
        "status": "first_order_nominal_aperture_diagnostic",
        "beta": args.beta,
        "temperature_exponent": universal.TEMPERATURE_EXPONENT,
        "temperature_field_max_relative_difference": temperature_difference,
        "post_fit_column_rescaling_applied": False,
        "observed_spectrum_or_contour_normalization_applied": False,
        "sws_long_axis_PA_deg": SWS_LONG_AXIS_PA_DEG,
        "sws_apertures": {
            "2.38_to_12_micron_arcsec": [14.0, 20.0],
            "12_to_27.5_micron_arcsec": [14.0, 27.0],
            "27.5_to_29_micron_arcsec": [20.0, 27.0],
            "29_to_45.2_micron_arcsec": [20.0, 33.0],
        },
        "lws_treatment": "full finite Homunculus model field above 45.2 micron",
        "beam_profile_treatment": (
            "unit top hats inside the nominal SWS rectangles; the official "
            "Cal-G 36 extended-source response grids are not included"
        ),
        "area1_18um_full_field_jy": float(spectra["area1"]["full"][index18]),
        "area1_18um_nominal_sws_jy": float(spectra["area1"]["aperture"][index18]),
        "area2_18um_full_field_jy": float(spectra["area2"]["full"][index18]),
        "area2_18um_nominal_sws_jy": float(spectra["area2"]["aperture"][index18]),
        "checkpoints": checkpoints,
        "area1_diagnostics": diagnostics["area1"],
        "area2_diagnostics": diagnostics["area2"],
        "parameter_source": str(parameter_path),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    print(json.dumps({
        "area1_18um_full_jy": summary["area1_18um_full_field_jy"],
        "area1_18um_nominal_sws_jy": summary["area1_18um_nominal_sws_jy"],
        "area2_18um_full_jy": summary["area2_18um_full_field_jy"],
        "area2_18um_nominal_sws_jy": summary["area2_18um_nominal_sws_jy"],
        "max_temperature_field_relative_difference": max(temperature_difference.values()),
    }, indent=2))


if __name__ == "__main__":
    main()
