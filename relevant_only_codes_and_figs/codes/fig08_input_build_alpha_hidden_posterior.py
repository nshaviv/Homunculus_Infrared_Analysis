#!/usr/bin/env python3
"""Rebuild the alpha-mixed hidden-component spectrum from posterior draws.

The local two-phase posterior is propagated without a MAP curve or a vector
of coordinate-wise marginal medians.  A single posterior-representative draw
defines the fixed Smith-geometry plus nominal-ISO spatial transfer operator.
For every retained posterior draw, the calibrated local spectra are passed
through that fixed operator, alpha is refitted, and the conditional 800 K
hidden-component construction is solved again.

This is a posterior propagation of the local spectral model conditional on a
fixed spatial operator.  It is not a posterior resampling of the Smith shape,
the nominal ISO response, the geometry, the hidden temperature, or
tau_hot(100 micron).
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
from scipy.interpolate import PchipInterpolator

import build_universal_fraction_whole_nebula_flux as universal
import build_whole_nebula_products as whole
import compare_nominal_iso_aperture as iso
import fit_heterogeneous_alpha as alpha_tools
import hidden_component_model as hidden
import two_phase_ratio_global_calibration_model as calibrated
import two_phase_ratio_model as physical
from build_area_flux_per_column_2d_maps import angular_grid
from build_smith_surface_effective_temperature_2d import (
    apertures_in_sky_coordinates,
    read_velocity_curve,
)
from make_calibrated_fit_figures import configure_style
from project_paths import (
    FIGURE_DIR,
    OBSERVED_DATA_DIR,
    SMITH_GEOMETRY_DIR,
    WHOLE_NEBULA_GEOMETRY,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = (
    ROOT
    / "results"
    / "two_phase_ratio_global_calibration_3jy"
    / "exact_lognormal"
)
DEFAULT_OUTPUT = ROOT / "results" / "figure8_alpha_hidden_exact_lognormal"
DEFAULT_PDF = FIGURE_DIR / "figure8_alpha_hidden_spectrum_only_exact_lognormal.pdf"
DEFAULT_PNG = FIGURE_DIR / "figure8_alpha_hidden_spectrum_only_exact_lognormal.png"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--png", type=Path, default=DEFAULT_PNG)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261114)
    parser.add_argument("--temperature-K", type=float, default=800.0)
    parser.add_argument("--tau-hot-100", type=float, default=1.0)
    parser.add_argument("--latitude-cutoff-deg", type=float, default=10.0)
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
        "--observed-map", type=Path, default=OBSERVED_DATA_DIR / "i18_map.npz"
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
        "--geometry", type=Path, default=WHOLE_NEBULA_GEOMETRY
    )
    args = parser.parse_args()
    if args.draws < 100:
        parser.error("Use at least 100 posterior draws.")
    if args.temperature_K <= 0.0 or args.tau_hot_100 <= 0.0:
        parser.error("Hidden temperature and optical depth must be positive.")
    return args


def percentile_triplet(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q16, median, q84 = np.percentile(values, [16.0, 50.0, 84.0], axis=0)
    return q16, median, q84


def read_curve(path: Path) -> tuple[np.ndarray, np.ndarray]:
    return universal.read_named_curve(path.expanduser().resolve())


def selected_posterior_draws(
    results: Path,
    requested: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    with np.load(results / "posterior_samples.npz", allow_pickle=False) as archive:
        all_samples = np.asarray(archive["samples"], dtype=float)
    selection_path = results / "posterior_predictive_draw_selection.npz"
    if selection_path.exists():
        with np.load(selection_path, allow_pickle=False) as archive:
            candidates = np.asarray(archive["posterior_indices"], dtype=int)
    else:
        candidates = np.arange(len(all_samples), dtype=int)
    generator = np.random.default_rng(seed)
    number = min(requested, len(candidates))
    choice = generator.choice(candidates, size=number, replace=False)
    return all_samples[choice], choice


def local_spectra(
    samples: np.ndarray,
    wavelength: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    area1 = np.empty((len(samples), len(wavelength)), dtype=float)
    area2 = np.empty_like(area1)
    dense_kappa_2 = np.empty_like(area1)
    for index, theta in enumerate(samples):
        first, second, _, kappas = calibrated.evaluate_models(
            theta, wavelength, wavelength
        )
        area1[index] = first / whole.JY_CGS
        area2[index] = second / whole.JY_CGS
        dense_kappa_2[index] = kappas["dense_2_front"]
    return area1, area2, dense_kappa_2


def representative_index(area1: np.ndarray, area2: np.ndarray) -> int:
    """Choose a real draw nearest the joint predictive median in log flux."""
    target1 = np.median(np.log(area1), axis=0)
    target2 = np.median(np.log(area2), axis=0)
    residual1 = np.log(area1) - target1
    residual2 = np.log(area2) - target2
    distance = np.mean(residual1**2, axis=1) + np.mean(residual2**2, axis=1)
    return int(np.argmin(distance))


def spatial_operator(
    args: argparse.Namespace,
    representative_theta: np.ndarray,
    wavelength: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Return nominal-ISO/global-to-local ratios for one actual draw."""
    with np.load(args.observed_map.expanduser().resolve()) as product:
        map_shape = np.asarray(product["i18_map"]).shape
    decisions = json.loads(
        args.observed_decisions.expanduser().resolve().read_text(encoding="utf-8")
    )
    x, y, _, _ = angular_grid(map_shape, decisions)
    xx, yy = np.meshgrid(x, y)
    pixel_area = float(abs(np.median(np.diff(x)) * np.median(np.diff(y))))
    geometry = universal.load_geometry(args.geometry.expanduser().resolve())

    mass_latitude, mass_value = read_curve(args.mass_curve)
    mass_curve = PchipInterpolator(mass_latitude, mass_value, extrapolate=False)
    velocity_curve = read_velocity_curve(args.velocity_curve.expanduser().resolve())
    apertures = apertures_in_sky_coordinates(velocity_curve)

    universal.configure_temperature_beta(0.0)
    state = physical.derive_state(representative_theta[:-1])
    configs = {
        name: universal.area_configuration(name, state)
        for name in ("area1", "area2")
    }
    projected: dict[str, np.ndarray] = {}
    diagnostics: dict[str, object] = {}
    for name, aperture_name in (("area1", "Area 1"), ("area2", "Area 2")):
        raw, one_diagnostic = universal.build_area_model(
            configs[name],
            geometry,
            apertures[aperture_name],
            x,
            y,
            mass_curve,
            velocity_curve,
            float(state["p_size"]),
            float(state["q_density_size"]),
        )
        spatial = whole.apply_latitude_cutoff(
            configs[name], raw, geometry, args.latitude_cutoff_deg
        )
        _, nominal, labels = iso.transfer_spectra(
            configs[name],
            spatial,
            geometry,
            mass_curve,
            velocity_curve,
            float(state["p_size"]),
            float(state["q_density_size"]),
            wavelength,
            xx,
            yy,
            pixel_area,
        )
        projected[name] = nominal
        diagnostics[name] = {
            **one_diagnostic,
            "response_labels": sorted(set(labels)),
        }

    local1, local2, _, _ = physical.evaluate_models(
        representative_theta[:-1], wavelength, wavelength
    )
    local1_jy = local1 / whole.JY_CGS
    local2_jy = local2 / whole.JY_CGS
    ratio1 = projected["area1"] / local1_jy
    ratio2 = projected["area2"] / local2_jy
    if not np.all(np.isfinite(ratio1)) or not np.all(np.isfinite(ratio2)):
        raise ValueError("The fixed nominal-ISO operator contains non-finite values.")
    return ratio1, ratio2, diagnostics


def hidden_settings() -> argparse.Namespace:
    return argparse.Namespace(
        closure_micron=100.0,
        foreground_reference_micron=100.0,
        hot_reference_micron=100.0,
        total_to_dust=100.0,
        shortwave_max_micron=50.0,
        foreground_fit_min_micron=5.0,
        foreground_fit_max_micron=7.0,
        log10_tau_slider_min=-2.0,
        log10_tau_slider_max=2.0,
    )


def propagate(
    args: argparse.Namespace,
    samples: np.ndarray,
    posterior_indices: np.ndarray,
    wavelength: np.ndarray,
    observed: np.ndarray,
    area1: np.ndarray,
    area2: np.ndarray,
    kappa: np.ndarray,
) -> dict[str, np.ndarray]:
    settings = hidden_settings()
    mass = calibrated.calculate_mass_arrays(samples)
    mass1 = physical.base.TOTAL_TO_DUST_FACTOR * mass["dust_corrected_1"]
    mass2 = physical.base.TOTAL_TO_DUST_FACTOR * mass["dust_corrected_2_front"]

    accepted: dict[str, list] = {
        "posterior_index": [],
        "alpha": [],
        "area1": [],
        "area2": [],
        "baseline": [],
        "hidden": [],
        "total": [],
        "tau_foreground_100": [],
        "area_arcsec2": [],
        "hidden_total_mass": [],
        "mixed_lobe_mass": [],
        "fit_rms_log": [],
        "fit_max_fractional": [],
    }
    rejected = 0
    for index in range(len(samples)):
        try:
            alpha_result = alpha_tools.fit_alpha(
                wavelength,
                observed,
                wavelength,
                area1[index],
                area2[index],
                5.0,
                45.2,
                5.0,
                50.0,
            )
            alpha = float(alpha_result["alpha_additive_feasible"])
            baseline = alpha_tools.mixture(alpha, area1[index], area2[index])
            result = hidden.fit_foreground_tau(
                settings,
                wavelength,
                observed,
                baseline,
                kappa[index],
                kappa[index],
                args.temperature_K,
                args.tau_hot_100,
            )
        except ValueError:
            rejected += 1
            continue
        accepted["posterior_index"].append(int(posterior_indices[index]))
        accepted["alpha"].append(alpha)
        accepted["area1"].append(area1[index])
        accepted["area2"].append(area2[index])
        accepted["baseline"].append(np.asarray(result["baseline_flux"]))
        accepted["hidden"].append(np.asarray(result["hidden_flux"]))
        accepted["total"].append(np.asarray(result["total_flux"]))
        accepted["tau_foreground_100"].append(
            float(result["tau_foreground_reference"])
        )
        accepted["area_arcsec2"].append(float(result["projected_area_arcsec2"]))
        accepted["hidden_total_mass"].append(
            float(result["combined_total_mass_Msun"])
        )
        accepted["mixed_lobe_mass"].append(
            alpha * mass1[index] + (1.0 - alpha) * mass2[index]
        )
        accepted["fit_rms_log"].append(
            float(result["foreground_fit_rms_log_residual"])
        )
        accepted["fit_max_fractional"].append(
            float(result["foreground_fit_maximum_absolute_fractional_residual"])
        )
    if len(accepted["alpha"]) < 50:
        raise RuntimeError(
            f"Only {len(accepted['alpha'])} posterior draws permit the additive construction."
        )
    output = {name: np.asarray(value) for name, value in accepted.items()}
    output["number_attempted"] = np.asarray(len(samples))
    output["number_rejected"] = np.asarray(rejected)
    return output


def write_spectrum_table(
    path: Path,
    wavelength: np.ndarray,
    observed: np.ndarray,
    draws: dict[str, np.ndarray],
) -> None:
    columns: dict[str, np.ndarray] = {
        "wavelength_micron": wavelength,
        "observed_flux_jy": observed,
    }
    for name in ("area1", "area2", "baseline", "hidden", "total"):
        q16, median, q84 = percentile_triplet(draws[name])
        columns[f"{name}_q16_jy"] = q16
        columns[f"{name}_median_jy"] = median
        columns[f"{name}_q84_jy"] = q84
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(list(columns))
        writer.writerows(zip(*columns.values(), strict=True))


def interval(values: np.ndarray) -> dict[str, float]:
    q16, median, q84 = np.percentile(values, [16.0, 50.0, 84.0])
    return {"q16": float(q16), "median": float(median), "q84": float(q84)}


def make_figure(
    args: argparse.Namespace,
    wavelength: np.ndarray,
    observed: np.ndarray,
    draws: dict[str, np.ndarray],
) -> None:
    summaries = {
        name: percentile_triplet(draws[name])
        for name in ("area1", "area2", "baseline", "hidden", "total")
    }
    configure_style()
    figure, axis = plt.subplots(figsize=(7.25, 4.15))

    axis.plot(wavelength, observed, color="black", lw=1.7, label="Observed spectrum", zorder=7)
    axis.plot(
        wavelength,
        summaries["area1"][1],
        color="0.62",
        lw=0.95,
        ls=(0, (1.2, 1.8)),
        label="Area 1 anchor",
    )
    axis.plot(
        wavelength,
        summaries["area2"][1],
        color="0.48",
        lw=0.95,
        ls=(0, (4.2, 2.2)),
        label="Area 2 anchor",
    )
    for name, color, alpha in (
        ("baseline", "#2f6473", 0.20),
        ("total", "#a33a32", 0.17),
    ):
        q16, median, q84 = summaries[name]
        axis.fill_between(wavelength, q16, q84, color=color, alpha=alpha, lw=0)
        axis.plot(
            wavelength,
            median,
            color=color,
            lw=1.55 if name == "baseline" else 1.8,
            ls=(0, (5.0, 2.4)) if name == "baseline" else "-",
            label=(r"Refitted $\alpha$ mixture" if name == "baseline" else "Mixture + additive component"),
            zorder=5 if name == "total" else 4,
        )
    axis.plot(
        wavelength,
        summaries["hidden"][1],
        color="#d17a35",
        lw=1.2,
        ls=(0, (1.3, 2.0)),
        label="Transmitted additive component",
        zorder=3,
    )
    axis.axvspan(5.0, 7.0, color="0.93", zorder=0)
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlim(5.0, 100.0)
    axis.set_ylabel(r"$F_\nu$ [Jy]")
    axis.set_xlabel(r"Wavelength, $\lambda$ [$\mu$m]")
    axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.22),
        ncol=3,
        frameon=False,
        fontsize=8.1,
        handlelength=2.4,
        columnspacing=1.1,
    )

    axis.xaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,)))
    axis.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2.0, 10.0)))
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.tick_params(direction="in", which="both", top=True, right=True)
    figure.subplots_adjust(left=0.105, right=0.99, bottom=0.13, top=0.80)
    for path in (args.pdf.expanduser().resolve(), args.png.expanduser().resolve()):
        path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.pdf.expanduser().resolve(), bbox_inches="tight", pad_inches=0.025)
    figure.savefig(args.png.expanduser().resolve(), dpi=450, bbox_inches="tight", pad_inches=0.025)
    plt.close(figure)


def main() -> None:
    args = parse_arguments()
    results = args.results_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    wavelength = np.unique(
        np.r_[np.geomspace(5.0, 100.0, 121), 7.0, 18.0, 45.2, 50.0, 100.0]
    )
    observed_wavelength, observed_flux = whole.read_observed_spectrum(
        args.observed_spectrum.expanduser().resolve()
    )
    observed = alpha_tools.positive_log_interpolate(
        observed_wavelength, observed_flux, wavelength
    )

    samples, posterior_indices = selected_posterior_draws(
        results, args.draws, args.seed
    )
    local1, local2, kappa = local_spectra(samples, wavelength)
    representative = representative_index(local1, local2)
    ratio1, ratio2, spatial_diagnostics = spatial_operator(
        args, samples[representative], wavelength
    )
    area1 = local1 * ratio1[None, :]
    area2 = local2 * ratio2[None, :]

    draws = propagate(
        args,
        samples,
        posterior_indices,
        wavelength,
        observed,
        area1,
        area2,
        kappa,
    )
    write_spectrum_table(output / "posterior_spectrum_summary.csv", wavelength, observed, draws)
    np.savez_compressed(
        output / "accepted_posterior_draw_products.npz",
        wavelength_micron=wavelength,
        observed_flux_jy=observed,
        representative_posterior_index=posterior_indices[representative],
        spatial_operator_area1=ratio1,
        spatial_operator_area2=ratio2,
        **draws,
    )

    summary = {
        "posterior_source": str(results),
        "posterior_draws_attempted": int(draws["number_attempted"]),
        "posterior_draws_additive_feasible": int(len(draws["alpha"])),
        "posterior_draws_rejected": int(draws["number_rejected"]),
        "additive_feasible_fraction": float(
            len(draws["alpha"]) / int(draws["number_attempted"])
        ),
        "representative_posterior_index": int(posterior_indices[representative]),
        "representative_selection": (
            "actual posterior draw nearest the joint local posterior-predictive "
            "median in mean squared log flux"
        ),
        "global_calibration_amplitude": interval(samples[:, -1]),
        "alpha_additive_feasible": interval(draws["alpha"]),
        "tau_foreground_100": interval(draws["tau_foreground_100"]),
        "projected_area_arcsec2": interval(draws["area_arcsec2"]),
        "added_hidden_plus_screen_total_mass_Msun": interval(
            draws["hidden_total_mass"]
        ),
        "conditional_alpha_weighted_lobe_mass_Msun": interval(
            draws["mixed_lobe_mass"]
        ),
        "foreground_fit_rms_log_residual": interval(draws["fit_rms_log"]),
        "foreground_fit_maximum_absolute_fractional_residual": interval(
            draws["fit_max_fractional"]
        ),
        "hidden_temperature_K_fixed": args.temperature_K,
        "tau_hot_100_fixed": args.tau_hot_100,
        "temperature_beta": 0.0,
        "post_fit_column_scale_s": 1.0,
        "one_shared_calibration_amplitude_applied_to_both_areas": True,
        "spatial_uncertainty_treatment": (
            "local posterior propagated draw by draw through one fixed, "
            "posterior-representative Smith-geometry plus nominal-ISO operator"
        ),
        "spatial_geometry_or_ISO_response_resampled": False,
        "spatial_diagnostics": spatial_diagnostics,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    make_figure(args, wavelength, observed, draws)
    print(json.dumps(summary, indent=2))
    print(args.pdf.expanduser().resolve())
    print(args.png.expanduser().resolve())


if __name__ == "__main__":
    main()
