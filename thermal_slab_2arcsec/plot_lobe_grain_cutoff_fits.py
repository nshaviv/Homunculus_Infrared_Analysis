"""Plot the free-cutoff posterior spectra with a matched reference fit."""

import argparse
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
import numpy as np
from scipy.special import softmax

from extract_homunculus_regions import AREA1_UPPER_LIMIT
from fit_exposed_wall import MIRAC
from sample_lobe_grain_cutoffs import LIBRARY, OUTPUT, REFERENCE, PhaseCutoffModel, ShellEmulator


STEM = OUTPUT.with_name("lobe_grain_cutoff_spectral_fits")
FREE = OUTPUT.with_name(f"{OUTPUT.name}_extended").with_suffix(".npz")
WEIGHTED = OUTPUT.with_name(f"{OUTPUT.name}_weights_1_2_2").with_suffix(".npz")
JOINT = WEIGHTED.with_name(f"{WEIGHTED.stem}_major_axis.npz")
QUANTILES = [.16, .5, .84]
BLUE, ORANGE = "#195b82", "#a65331"


def predictions(model, draws):
    spectra, bands = [], []
    for batch in np.array_split(draws, int(np.ceil(len(draws)/128))):
        spectra.append(model.spectra(batch))
        bands.append(model.likelihood(batch)[1])
    return np.quantile(np.concatenate(spectra), QUANTILES, axis=0), np.quantile(
        np.concatenate(bands), QUANTILES, axis=0)


def draw_predictions(model, path, rng):
    with np.load(path) as archive:
        chain = archive["retained_z"]
        flat = chain.reshape(-1, chain.shape[-1])
        draws = flat[rng.choice(len(flat), 3000, replace=False)]
    return predictions(model, draws)


def posterior_predictions(model):
    rng = np.random.default_rng(2170)
    free = draw_predictions(model, FREE, rng)
    with np.load(REFERENCE) as archive:
        fixed = archive["retained_z"][:, ::37, ::3].reshape(-1, 16)
        old_logp = archive["log_probability"][:, ::37, ::3].ravel()
    i = model.cutoff_columns.start
    fixed = np.c_[fixed[:, :i], np.full((len(fixed), 2), np.log(5.)), fixed[:, i:]]
    new_logp = np.concatenate([model.log_posterior(batch)
                              for batch in np.array_split(fixed, int(np.ceil(len(fixed)/128)))])
    weights = softmax(new_logp-old_logp)
    print(f"Fixed-cutoff weight-only effective sample size: {1/(weights @ weights):.0f}")
    control = fixed[rng.choice(len(fixed), 4500, replace=True, p=weights)]
    return free, predictions(model, control)


def plot(model, free, control, stem=STEM, labels=("Separate cutoffs", "Both fixed at 5 μm")):
    iso, morris, _, area2 = model.observations
    fig, axes = plt.subplots(2, 3, figsize=(13, 5.6), sharex="col",
                             gridspec_kw={"height_ratios": [3, 1]}, layout="constrained")
    for i, (ax, residual) in enumerate(axes.T):
        selected = model.indices[i]
        flux = model.data[i]
        wave = model.wave[selected] if i != 1 else MIRAC[1:, 0]
        if i == 1:
            band_free, band_control = free[1][:, 1:], control[1][:, 1:]
        else:
            band_free, band_control = free[0][:, i, selected], control[0][:, i, selected]
        ax.set(xscale="log", yscale="log", xlim=(4.7, 730) if i == 0 else (4.6, 26.5),
               ylim=(35, 1.25e5) if i == 0 else (.65, 750),
               ylabel="Flux density (Jy)" if i == 0 else "Mean intensity (Jy arcsec⁻²)")
        ax.text(.97 if i == 0 else .035, .95, ("Whole nebula", "Smith Area 1", "Smith Area 2")[i],
                transform=ax.transAxes, ha="right" if i == 0 else "left", va="top")
        if i == 0:
            ax.plot(*iso.T, color=".6", lw=.85, label="ISO spectrum")
            ax.plot(*morris.T, color=".6", lw=.85, ls=":", label="Far-IR continuum")
        ax.fill_between(model.wave, free[0][0, i], free[0][2, i], color=BLUE, alpha=.18, lw=0)
        ax.plot(model.wave, free[0][1, i], color=BLUE, label=labels[0])
        ax.plot(model.wave, control[0][1, i], color=ORANGE, ls="--", label=labels[1])
        obs_wave = area2[:, 0] if i == 2 else wave
        ax.scatter(obs_wave, flux, s=16, facecolors="white", edgecolors=".15", lw=.8,
                   label="Fitted data", zorder=4)
        if i == 1:
            ax.scatter(*AREA1_UPPER_LIMIT, marker="v", s=22, color=".2", label="Upper limit", zorder=4)
            ax.scatter(wave, band_free[1], color=BLUE, marker="+", s=25, label="Band-averaged fit")
        if i < 2:
            ax.legend(loc="lower left" if i == 0 else "lower right", fontsize=8,
                      frameon=True, framealpha=.9)
        dy = 100*(band_free/flux-1)
        baseline = 100*(band_control[1]/flux-1)
        residual.axhline(0, color=".5", lw=.85)
        residual.vlines(wave, dy[0], dy[2], color=BLUE, alpha=.65, lw=1.15)
        residual.plot(wave, dy[1], "o", color=BLUE, ms=3.6)
        residual.plot(wave, baseline, "x", color=ORANGE, ms=4.6)
        residual.set(xlabel="Wavelength (μm)", ylabel="Fit − data (%)")
        residual.xaxis.set_major_locator(FixedLocator([5, 10, 25, 50, 100, 250, 500] if i == 0
                                                     else [5, 7, 10, 14, 18, 25]))
        residual.xaxis.set_major_formatter(ScalarFormatter())
        residual.xaxis.set_minor_formatter(NullFormatter())
        for panel in (ax, residual):
            panel.set_axisbelow(True)
            panel.grid(alpha=.18)
    for extension in (".png", ".pdf"):
        fig.savefig(stem.with_suffix(extension), dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--compare-weights", action="store_true",
                            help="Compare the 1/2/2 and 1/1/1 free-cutoff posteriors")
    comparison.add_argument("--compare-major-axis", action="store_true",
                            help="Compare the spatial-plus-spectral and spectral-only 1/2/2 fits")
    args = parser.parse_args()
    with np.load(LIBRARY) as library:
        model = PhaseCutoffModel(ShellEmulator(library))
    if args.compare_weights:
        rng = np.random.default_rng(2170)
        plot(model, draw_predictions(model, WEIGHTED, rng), draw_predictions(model, FREE, rng),
             stem=STEM.with_name(f"{STEM.name}_weights_1_2_2"),
             labels=("Weights 1 / 2 / 2", "Weights 1 / 1 / 1"))
    elif args.compare_major_axis:
        rng = np.random.default_rng(2170)
        plot(model, draw_predictions(model, JOINT, rng), draw_predictions(model, WEIGHTED, rng),
             stem=STEM.with_name("major_axis_18um_joint_fit_spectra"),
             labels=("Spectrum + spatial profile", "Spectrum only"))
    else:
        plot(model, *posterior_predictions(model))
