"""Sample the shared-dust model and plot the two physical lobe masses."""

import argparse
import json

import emcee
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

from fit_two_phase_mcmc import ShellEmulator, sample, split_rhat
from profile_shared_dust_mass import SharedDustModel, OUTPUT
from show_hot_torus_exposure import FOLDER, fit_prefix
from test_veined_wall import MCMC


STEM = FOLDER/"shared_dust_mass_posterior"


def plot(masses, intervals, optimum, stem=STEM, ridge=None):
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 6.3), layout="constrained")
    ridge_ax = axes[0, 1]
    if ridge is None:
        ridge_ax.axis("off")
    else:
        low, median, high = np.quantile(ridge, [.16, .5, .84])
        ridge_ax.axvspan(low, high, color="#d5e7f1")
        ridge_ax.hist(ridge, bins=44, density=True, histtype="step", color="#245a79", lw=1.65)
        ridge_ax.axvline(median, color="#245a79", ls="--", lw=1.)
        ridge_ax.axvline(80., color="#666666", ls=":", label="Fixed-temperature reference")
        ridge_ax.legend(frameon=False, fontsize=8)
        ridge_ax.set(xlabel="Ridge temperature (K)", ylabel="Posterior density", ylim=(0, None))
        ridge_ax.set_axisbelow(True)
        ridge_ax.grid(alpha=.2)
    joint = axes[1, 0]
    labels = [r"$M_1$ (rare phase; $M_\odot$)", r"$M_2$ (dense phase; $M_\odot$)"]
    limits = np.quantile(masses, [.0005, .9995], axis=0)
    limits[0, 0] = 0.
    limits[0, 1] = 0.
    edges = [np.linspace(a, b, 121) for a, b in limits.T]
    hist = np.histogram2d(*masses.T, bins=edges)[0]
    density = gaussian_filter(hist, sigma=1.6)
    descending = np.sort(density.ravel())[::-1]
    enclosed = np.cumsum(descending)/descending.sum()
    levels = [descending[np.searchsorted(enclosed, p)] for p in (.95, .68)]
    centers = [(x[:-1]+x[1:])/2 for x in edges]
    joint.set_axisbelow(True)
    joint.grid(alpha=.2)
    joint.contourf(*centers, density.T, levels=[*levels, density.max()*1.001],
                   colors=("#d5e7f1", "#83b5d0"))
    contours = joint.contour(*centers, density.T, levels=levels, colors="#245a79", linewidths=1.25)
    joint.clabel(contours, fmt=dict(zip(levels, ("95%", "68%"))), fontsize=9)
    joint.scatter(*optimum, color="#923d23", edgecolor="white", lw=.65, zorder=5,
                  marker="D", s=43, label="Best fit")
    joint.legend(loc="upper right", frameon=False)
    joint.set(xlabel=labels[0], ylabel=labels[1])

    for i, ax in enumerate((axes[0, 0], axes[1, 1])):
        q16, median, q84 = intervals[1:4, i]
        ax.axvspan(q16, q84, color="#d5e7f1")
        ax.hist(masses[:, i], bins=edges[i][::3], histtype="step", density=True, color="#245a79", lw=1.65)
        ax.axvline(median, color="#245a79", ls="--", lw=1.)
        ax.axvline(optimum[i], color="#923d23", lw=1.25)
        ax.set(xlabel=labels[i], ylabel="Posterior density", ylim=(0, None))
        ax.set_axisbelow(True)
        ax.grid(alpha=.2)
    for ax, i in ((joint, 0), (axes[0, 0], 0), (axes[1, 1], 1)):
        ax.set_xlim(limits[:, i])
    joint.set_ylim(limits[:, 1])
    for extension in (".png", ".pdf"):
        fig.savefig(stem.with_suffix(extension), dpi=210)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-steps", type=int, default=2400)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=15481)
    parser.add_argument("--free-ridge", action="store_true", help="Sample the torus ridge temperature")
    args = parser.parse_args()
    stem = STEM.with_name(f"{STEM.name}_free_ridge") if args.free_ridge else STEM

    with np.load(MCMC/"shell_library.npz") as data:
        model = SharedDustModel(ShellEmulator(data), free_ridge=args.free_ridge)
    with np.load(FOLDER/f"{fit_prefix(.1)}_chain.npz") as data:
        initial = data["predictive_z"]
    if args.free_ridge:
        index = model.ridge_index
        lower, upper = model.bounds[index]
        warm = initial[:, model.names.index("warm_K")]
        rng = np.random.default_rng(args.seed)
        temperature = rng.uniform(lower, np.minimum(upper, warm))
        initial = np.insert(initial, index, temperature, axis=-1)
    initial = initial[np.isfinite(model.log_posterior(initial))]
    print(f"Pilot: {stem.name}", flush=True)
    pilot, _, _ = sample(model, args.pilot_steps, args.seed, initial)
    pilot = pilot[:, args.pilot_steps//2:].reshape(-1, len(model.names))
    print(f"Production: {stem.name}", flush=True)
    chain, probability, acceptance = sample(model, args.steps, args.seed+7, pilot)
    burn = args.steps//2
    retained = chain[:, burn:]
    physical = model.to_physical(retained)
    masses = physical[..., :2]
    quantities = np.concatenate((masses, masses.sum(axis=-1, keepdims=True)), axis=-1)
    names = ("M1_rare", "M2_dense", "lobe_sum")
    rhat = {name: split_rhat(quantities[..., i].mean(axis=2)) for i, name in enumerate(names)}
    iat = {name: max(float(emcee.autocorr.integrated_time(rep[..., i], tol=0).item())
                     for rep in quantities) for i, name in enumerate(names)}
    values = quantities.reshape(-1, len(names))
    q = [.025, .16, .50, .84, .975]
    intervals = np.quantile(values, q, axis=0)
    if args.free_ridge:
        best_z = retained[np.unravel_index(np.argmax(probability[:, burn:]), retained.shape[:-1])]
        best = dict(zip(model.names, model.to_physical(best_z)))
    else:
        best = json.loads(OUTPUT.read_text())["free"]["parameters"]
    optimum = [best["rare_mass"], best["dense_mass"]]
    summary = dict(quantiles=q, mass_quantiles_Msun=dict(zip(names, intervals.T.tolist())),
                   best_fit_Msun=optimum, retained=len(values), pearson_r=float(np.corrcoef(values[:, :2].T)[0, 1]),
                   ensemble_mean_rank_split_rhat=rhat, maximum_autocorrelation_steps=iat,
                   mean_acceptance=acceptance.mean(axis=1).tolist(), burn=burn, steps=args.steps,
                   pilot_steps=args.pilot_steps, seed=args.seed,
                   fraction_lobe_mass_at_or_below_6=float(np.mean(values[:, 2] <= 6.)))
    extra = {}
    ridge = None
    if args.free_ridge:
        ridge = physical[..., model.ridge_index].ravel()
        extra = dict(retained_z=retained, parameter_names=model.names)
        parameter_quantiles = np.quantile(physical.reshape(-1, len(model.names)), q, axis=0)
        summary.update(
            ridge_prior_K=model.bounds[model.ridge_index].tolist(),
            parameter_quantiles=dict(zip(model.names, parameter_quantiles.T.tolist())),
            best_sample=best,
            best_sample_log_posterior=float(model.log_posterior(best_z)[0]),
            best_sample_log_likelihood=float(model.likelihood(best_z[None])[0][0]),
        )
        for i, name in enumerate(model.names):
            parameter = physical[..., i]
            rhat[name] = split_rhat(parameter.mean(axis=2))
            iat[name] = max(float(emcee.autocorr.integrated_time(rep, tol=0).item()) for rep in parameter)
    stem.with_suffix(".json").write_text(json.dumps(summary, indent=2)+"\n")
    np.savez_compressed(stem.with_suffix(".npz"), masses_Msun=masses, log_probability=probability[:, burn:],
                        torus_mass_Msun=physical[..., model.names.index("torus_mass")],
                        torus_area_arcsec2=physical[..., model.names.index("torus_area")], **extra)
    plot(values[:, :2], intervals, optimum, stem, ridge)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
