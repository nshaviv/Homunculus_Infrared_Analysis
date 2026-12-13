"""Render posterior spectra for the Area 1 warm face and check the direct transfer."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
import numpy as np

from extract_homunculus_regions import AREA1_UPPER_LIMIT
from fit_exposed_wall import MIRAC
from fit_two_phase_mcmc import ShellEmulator
from homunculus_shell import SmithShell
from mcmc_exposed_wall import ExposedWallModel
from model_homunculus import PROFILES
from model_two_phase_shell import experiment, observations
from test_veined_wall import HERE, MCMC


def direct_check(folder, emulator, prefix="olivine_fit", torus_warm_visible_fraction=None,
                 torus_mass_max=None, torus_transmit_covered=False, include_knot=True,
                 fit_short_iso=False, torus_warm_max=None):
    model = ExposedWallModel(emulator, "Olivine glass", False, torus_warm_visible_fraction,
                             torus_mass_max, torus_transmit_covered, include_knot, fit_short_iso,
                             torus_warm_max)
    with np.load(folder/f"{prefix}_chain.npz") as archive:
        map_z = archive["map_z"]
        med = np.median(archive["predictive_z"], axis=0)
        distance = np.mean(((archive["predictive_z"]-med)/(model.bounds[:,1]-model.bounds[:,0]))**2, axis=1)
        near_median = archive["predictive_z"][np.argmin(distance)]
    results = {}
    for label, z in (("map", map_z), ("near_median", near_median)):
        selected = model.emulator_columns
        wave = model.wave[selected]
        with redirect_stdout(StringIO()):
            tracer = experiment(SmithShell(PROFILES), wave, (45, 120, 8, 105, 24, 60, 390),
                                z[[2,5,6]], np.exp(z[:2]), MCMC)
            curves, qa = tracer(z[3], z[4])
        shell = curves[None, :, :, 0]
        from_emulator = model.likelihood(z[None])
        direct = model.likelihood(z[None], shell=shell)
        direct_spectra = model.spectra(z[None], selected=selected, shell=shell)
        log_errors = np.log(direct_spectra/model.spectra(z[None], selected=selected))[0]
        results[label] = {
            "delta_log_likelihood": float(direct[0][0]-from_emulator[0][0]),
            "area1_bands_from_direct_Jy_arcsec2": direct[1][0].tolist(),
            "area1_bands_from_emulator_Jy_arcsec2": from_emulator[1][0].tolist(),
            "rms_log_spectral_difference_by_panel": np.sqrt(np.mean(log_errors**2, axis=1)).tolist(),
            "weighted_shell_energy_escape_fraction": qa["weighted_escape_fraction"],
        }
        print(label, results[label], flush=True)
    name = "direct_validation" if prefix == "olivine_fit" else f"{prefix}_direct_validation"
    (folder/f"{name}.json").write_text(json.dumps(results, indent=2)+"\n")


def plot(folder):
    iso, morris, region, _ = observations()
    with np.load(folder/"olivine_fit_spectra.npz") as a:
        wave = a["wavelength_um"]
        q = a["quantiles"]
        bands = a["band_quantiles"]
    with np.load(folder/"reference_fit_spectra.npz") as a:
        reference = a["quantiles"][2]
    with np.load(folder/"olivine_holdout_spectra.npz") as a:
        holdout_bands = a["band_quantiles"][:,2]
    with np.load(MCMC/"fixed_ridge_predictive.npz") as a:
        old = a["percentiles"][2]
    fig, axes = plt.subplots(1, 3, figsize=(13.3, 4.6), layout="constrained")
    for i, ax in enumerate(axes):
        ax.set(xscale="log", yscale="log", xlabel="Wavelength (μm)",
               xlim=(4.6, 1000.) if i == 0 else (4.55, 26.5),
               ylim=(30, 1.25e5) if i == 0 else (.32, 1000),
               ylabel="Flux density (Jy)" if i == 0 else "Mean intensity (Jy arcsec⁻²)")
        ax.xaxis.set_major_locator(FixedLocator([5, 10, 25, 50, 100, 250, 500, 1000] if i == 0
                                                else [5, 7, 9, 12, 18, 25]))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_axisbelow(True)
        ax.grid(alpha=.2)
        ax.fill_between(wave, q[0,i], q[4,i], color="#e2ebf4", label="90% posterior")
        ax.fill_between(wave, q[1,i], q[3,i], color="#a9c8e2", label="68% posterior")
        ax.plot(wave, q[2,i], color="#165989", lw=1.7, label="Exposed olivine; median")
        ax.plot(wave, old[i], color="#68686e", ls=":", lw=1.55, label="Previous model")
        ax.text(.95, .95, ("Whole nebula", "Area 1", "Area 2")[i], ha="right", va="top",
                transform=ax.transAxes, zorder=6)
        if i == 0:
            ax.plot(*iso.T, color=".2", lw=.85, label="Legacy ISO")
            ax.scatter(*morris[::4].T, facecolors="white", edgecolors=".2", s=13, label="Morris et al. 2017")
        else:
            ax.scatter(*region[i-1].T, facecolors="white", edgecolors=".12", s=22,
                       label="Smith et al. 2003", zorder=7)
        if i == 1:
            ax.plot(wave, reference[i], color="#9e512e", ls="--", lw=1.35, label="Exposed reference dust")
            ax.scatter(*AREA1_UPPER_LIMIT, marker="v", s=24, c=".2", zorder=7)
            ax.scatter(MIRAC[1:,0], bands[2,1:], color="#165989", marker="+", s=29, zorder=7,
                       label="Band-averaged median")
            ax.errorbar(10.3, holdout_bands[2],
                        yerr=[[holdout_bands[2]-holdout_bands[1]], [holdout_bands[3]-holdout_bands[2]]],
                        fmt="D", color="#8d3592", mfc="white", ms=4, capsize=2, zorder=8,
                        label="10.3 μm held out")
        ax.legend(loc="lower left" if i == 0 else "lower right", fontsize=7.4,
                   frameon=False, ncol=2 if i == 0 else 1)
    for suffix in ("png","pdf"):
        fig.savefig(folder/f"exposed_wall_posterior.{suffix}", dpi=220)
    plt.close(fig)
    columns, names = [wave], ["wavelength_um"]
    for i, label in enumerate(("whole_Jy","area1_Jy_arcsec2","area2_Jy_arcsec2")):
        columns.extend([*q[:,i], old[i], reference[i]])
        names.extend([f"{label}_{a}" for a in ("q05","q16","q50","q84","q95","previous","reference_exposed")])
    np.savetxt(folder/"posterior_spectra.csv", np.column_stack(columns), delimiter=",",
               header=",".join(names), comments="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE/"exposed_wall_mcmc")
    args = parser.parse_args()
    plot(args.output)
    with np.load(MCMC/"shell_library.npz") as library:
        direct_check(args.output, ShellEmulator(library))


if __name__ == "__main__":
    main()
