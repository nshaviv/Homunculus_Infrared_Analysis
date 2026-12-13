"""Compare the knot-free hot torus fits at 0%, 10%, and 20% exposure."""

import argparse
import json

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
import numpy as np

from fit_two_phase_mcmc import ShellEmulator
from mcmc_exposed_wall import ExposedWallModel
from show_exposed_wall_mcmc import direct_check
from show_finite_torus_screen import FOLDER, WAVELENGTHS, summarize
from test_veined_wall import MCMC

EXPOSURES = (0., .1, .2)
WARM_MAX = 700.
KNOT_CONTROL = "olivine_fit_torus_visible_0.1_finite_screen_short_iso"
COOLER_CONTROL = "olivine_fit_torus_visible_0.1_finite_screen_no_knot_short_iso"
OUTPUT = "hot_torus_exposure_comparison"


def fit_prefix(exposure):
    return f"olivine_fit_torus_visible_{exposure}_finite_screen_no_knot_short_iso_warm_max_{WARM_MAX:g}"


def plot(model):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.45), layout="constrained")
    iso, morris, *_ = model.observations
    for i, ax in enumerate(axes):
        ax.set(xscale="log", yscale="log", xlabel="Wavelength (μm)", ylabel="Flux density (Jy)",
               xlim=(4.8, 1000) if i == 0 else (4.8, 12),
               ylim=(30, 1.2e5) if i == 0 else (2400, 7e4))
        ticks = [5, 10, 25, 50, 100, 250, 500, 1000] if i == 0 else [5, 6, 7, 8, 10, 12]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_axisbelow(True)
        ax.grid(alpha=.22)
        ax.plot(*iso.T, color=".52", lw=1.1, label="Legacy ISO")
        if i == 0:
            ax.scatter(*morris[::4].T, s=13, facecolor="white", edgecolor=".45",
                       label="Morris et al. (2017)")
        else:
            columns = model.indices[0]
            short = model.wave[columns] <= 12
            ax.scatter(model.wave[columns][short], model.data[0][short], s=19, facecolor="white",
                       edgecolor=".25", zorder=6, label="ISO fit samples")
    for fraction, color, style in zip(EXPOSURES, ("#855397", "#14628a", "#ab4c25"), (":", "-", "--")):
        with np.load(FOLDER / f"{fit_prefix(fraction)}_spectra.npz") as data:
            wave, flux = data["wavelength_um"], data["quantiles"][2, 0]
        for ax in axes:
            ax.plot(wave, flux, color=color, ls=style, lw=1.9, label=f"{fraction:.0%} open, no knot")
    with np.load(FOLDER / f"{KNOT_CONTROL}_spectra.npz") as data:
        for ax in axes:
            ax.plot(data["wavelength_um"], data["quantiles"][2, 0], color="#31795c",
                    ls="-.", lw=1.5, label="10% open, free knot (430 K cap)")
    for i, ax in enumerate(axes):
        ax.legend(loc="lower left" if i == 0 else "upper left", fontsize=7.8, frameon=False)
    for extension in ("png", "pdf"):
        fig.savefig(FOLDER / f"{OUTPUT}.{extension}", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct-exposure", type=float, choices=EXPOSURES,
                        help="Also perform direct shell ray traces for this exposure fraction")
    args = parser.parse_args()
    with np.load(MCMC / "shell_library.npz") as data:
        emulator = ShellEmulator(data)
    settings = dict(torus_transmit_covered=True, fit_short_iso=True)
    results = {"whole_wavelengths_um": WAVELENGTHS}
    for fraction in EXPOSURES:
        model = ExposedWallModel(emulator, "Olivine glass", False, fraction, include_knot=False,
                                 torus_warm_max=WARM_MAX, **settings)
        prefix = fit_prefix(fraction)
        row = summarize(model, prefix)
        chain = json.loads((FOLDER / f"{prefix}_summary.json").read_text())
        row["parameter_quantiles"] = chain["parameter_quantiles"]
        row["map"] = chain["map"]
        row["rank_split_rhat_ensemble_means"] = chain["rank_split_rhat_ensemble_means"]
        results[f"{fraction:.0%}_open_no_knot"] = row
    for prefix, include_knot in ((KNOT_CONTROL, True), (COOLER_CONTROL, False)):
        control = ExposedWallModel(emulator, "Olivine glass", False, .1, include_knot=include_knot,
                                   **settings)
        results[prefix] = summarize(control, prefix)
    iso = model.observations[0]
    short_waves = np.array(WAVELENGTHS)[[0, 3]]
    short_data = np.interp(short_waves, *iso.T)
    results["observed_5_to_8_um_Fnu_lambda_slope"] = (
        np.log(short_data[1]/short_data[0])/np.log(short_waves[1]/short_waves[0])
    )
    (FOLDER / f"{OUTPUT}.json").write_text(json.dumps(results, indent=2)+"\n")
    plot(model)
    if args.direct_exposure is not None:
        direct_check(FOLDER, emulator, fit_prefix(args.direct_exposure),
                     torus_warm_visible_fraction=args.direct_exposure, include_knot=False,
                     torus_warm_max=WARM_MAX, **settings)


if __name__ == "__main__":
    main()
