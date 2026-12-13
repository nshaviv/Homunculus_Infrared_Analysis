"""Compare the 10%-open finite torus screen with and without the compact knot."""

import argparse
import json

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
import numpy as np

from fit_two_phase_mcmc import JointModel, ShellEmulator
from mcmc_exposed_wall import ExposedWallModel
from show_exposed_wall_mcmc import direct_check
from solve_slab import DISTANCE_PC
from test_veined_wall import HERE, MCMC

FOLDER = HERE / "exposed_wall_mcmc"
PREFIX = "olivine_fit_torus_visible_0.1_finite_screen"
WAVELENGTHS = [5.16422381, 5.97768043, 7., 8.00917841, 10.3, 18., 30., 50., 100., 500.]


def summarize(model, prefix):
    with np.load(FOLDER / f"{prefix}_chain.npz") as archive:
        z = np.vstack((archive["map_z"], archive["predictive_z"]))
    old, _, torus, knot, _ = JointModel.spectra(
        model, model.shell_parameters(z), components=True
    )
    wave = model.wave
    prediction = model.update_spectra(z, old, slice(None))
    whole = prediction[:, 0]
    columns = model.indices[0]
    residuals = np.log(whole[:, columns] / model.data[0])
    short = (wave[columns] >= 5.) & (wave[columns] <= 8.05)
    far = (wave[columns] >= 50.) & (wave[columns] <= 100.)
    torus_luminosity = np.trapezoid(torus[:, 0, ::-1], (2.99792458e14 / wave)[::-1], axis=-1)
    torus_luminosity *= 4*np.pi*(DISTANCE_PC*3.085677581491367e16)**2*1e-26/3.828e26
    log_likelihood, bands = model.likelihood(z)
    q = [.16, .5, .84]
    endpoints = np.argmin(abs(wave[:, None] - np.array(WAVELENGTHS)[[0, 3]]), axis=0)
    short_slope = np.log(whole[:, endpoints[1]]/whole[:, endpoints[0]]) / np.log(
        wave[endpoints[1]]/wave[endpoints[0]]
    )
    return {
        "map_log_likelihood": log_likelihood[0],
        "whole_at_MAP_Jy": np.interp(WAVELENGTHS, wave, whole[0]).tolist(),
        "whole_q16_q50_q84_Jy": [
            np.interp(WAVELENGTHS, wave, curve).tolist()
            for curve in np.quantile(whole[1:], q, axis=0)
        ],
        "whole_at_MAP_5_to_8_um_log_RMS": float(np.sqrt(np.mean(residuals[0, short]**2))),
        "whole_5_to_8_um_Fnu_lambda_slope_q16_q50_q84": np.quantile(short_slope[1:], q).tolist(),
        "whole_at_MAP_50_to_100_um_log_RMS": float(np.sqrt(np.mean(residuals[0, far]**2))),
        "fitted_5_to_8_um_wavelengths": wave[columns][short].tolist(),
        "fitted_50_to_100_um_wavelengths": wave[columns][far].tolist(),
        "knot_7_um_q16_q50_q84_Jy": np.quantile(knot[1:, model.knot_at7], q).tolist(),
        "torus_7_um_q16_q50_q84_Jy": np.quantile(torus[1:, 0, model.knot_at7], q).tolist(),
        "torus_IR_q16_q50_q84_isotropic_equivalent_Lsun": np.quantile(torus_luminosity[1:], q).tolist(),
        "area1_band_medians_Jy_arcsec2": np.median(bands[1:], axis=0).tolist(),
        "area2_4p8_10p3_18_um_medians_Jy_arcsec2": np.interp(
            [4.8, 10.3, 18.], wave, np.median(prediction[1:, 2], axis=0)
        ).tolist(),
    }


def plot(model, with_prefix, no_prefix, output):
    with np.load(FOLDER / f"{with_prefix}_spectra.npz") as a:
        wave, with_knot = a["wavelength_um"], a["quantiles"][:, 0]
    with np.load(FOLDER / f"{no_prefix}_spectra.npz") as a:
        no_knot = a["quantiles"][:, 0]
    iso, morris, *_ = model.observations
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.25), layout="constrained")
    for i, ax in enumerate(axes):
        ax.set(xscale="log", yscale="log",
               xlim=(4.8, 1000) if i == 0 else (4.8, 12),
               ylim=(30, 1.2e5) if i == 0 else (1800, 7e4),
               xlabel="Wavelength (μm)", ylabel="Flux density (Jy)")
        ticks = [5, 10, 25, 50, 100, 250, 500, 1000] if i == 0 else [5, 6, 7, 8, 10, 12]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_axisbelow(True)
        ax.grid(alpha=.24)
        ax.fill_between(wave, no_knot[1], no_knot[3], color="#b5cee3", alpha=.65,
                        label="No knot: central 68%")
        ax.plot(wave, no_knot[2], color="#165989", lw=1.9, label="No knot: median")
        ax.plot(wave, with_knot[2], color="#a54824", ls="--", lw=1.8, label="Free knot: median")
        ax.plot(*iso.T, color=".32", lw=1, label="Legacy ISO")
        if i == 0:
            ax.scatter(*morris[::4].T, s=13, facecolors="white", edgecolors=".2",
                       label="Morris et al. (2017)")
        else:
            columns = model.indices[0]
            short = wave[columns] <= 12
            ax.scatter(wave[columns][short], model.data[0][short], s=22, facecolors="white",
                       edgecolors=".25", zorder=6, label="ISO fit samples")
        ax.legend(loc="lower left" if i == 0 else "upper left", fontsize=8, frameon=False)
    for suffix in ("png", "pdf"):
        fig.savefig(FOLDER / f"{output}.{suffix}", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct-check", action="store_true")
    parser.add_argument("--fit-short-iso", action="store_true")
    args = parser.parse_args()
    with np.load(MCMC / "shell_library.npz") as data:
        emulator = ShellEmulator(data)
    settings = dict(torus_warm_visible_fraction=.1, torus_transmit_covered=True,
                    fit_short_iso=args.fit_short_iso)
    suffix = "_short_iso" if args.fit_short_iso else ""
    with_prefix = f"{PREFIX}{suffix}"
    no_prefix = f"{PREFIX}_no_knot{suffix}"
    output = f"{PREFIX}_knot_comparison{suffix}"
    results = {"whole_wavelengths_um": WAVELENGTHS}
    for include_knot, prefix, label in ((True, with_prefix, "with_knot"), (False, no_prefix, "no_knot")):
        model = ExposedWallModel(emulator, "Olivine glass", False, include_knot=include_knot, **settings)
        results[label] = summarize(model, prefix)
    iso, morris, *_ = model.observations
    results["whole_data_Jy"] = []
    for wavelength in WAVELENGTHS:
        data = iso if wavelength <= 150 else morris
        flux = np.interp(wavelength, *data.T, left=np.nan, right=np.nan)
        results["whole_data_Jy"].append(float(flux) if np.isfinite(flux) else None)
    (FOLDER / f"{output}.json").write_text(json.dumps(results, indent=2)+"\n")
    plot(model, with_prefix, no_prefix, output)
    if args.direct_check:
        for include_knot, prefix in ((True, with_prefix), (False, no_prefix)):
            direct_check(FOLDER, emulator, prefix, include_knot=include_knot, **settings)


if __name__ == "__main__":
    main()
