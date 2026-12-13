"""Fit an independent latitude mass law to the minor-axis-integrated 18 μm profile."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import os

import emcee
import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.legendre import legvander
from scipy.integrate import trapezoid
from scipy.interpolate import PchipInterpolator, RBFInterpolator
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.stats import qmc

from fit_two_phase_mcmc import split_rhat
from homunculus_shell import SmithShell
from model_homunculus import PROFILES
from plot_lobe_grain_cutoff_fits import JOINT
from plot_weighted_major_axis_18um import observed_profile, synthesize_maps
from sample_lobe_grain_cutoffs import LIBRARY, MCMC, PhaseCutoffModel, ShellEmulator
from train_major_axis_emulator import EDGES, FIT_BINS, PIXEL, project


STEM = MCMC.parent/"exposed_wall_mcmc"/"latitude_mass_x"
LATITUDE = np.linspace(0., np.pi/2, 4097)
BASIS = legvander(2.*np.sin(LATITUDE)-1., 3)[:, 1:]
LIMIT = 2.
PRIOR_SIGMA = .85
FIT_EDGES = EDGES[np.r_[FIT_BINS, False] | np.r_[False, FIT_BINS]]
X = (FIT_EDGES[1:]+FIT_EDGES[:-1])/2.
MESH = (21, 64, 12, 44, 9, 52, 240)


def independent_shell(coefficients):
    shell = SmithShell(PROFILES)
    if coefficients is None:
        return shell
    density = np.exp(BASIS @ coefficients)
    density /= 4.*np.pi*trapezoid(density*np.cos(LATITUDE), LATITUDE)
    shell.mass = PchipInterpolator(LATITUDE, density)
    shell.norm = 1.
    shell.geometry = (*shell.geometry[:2], density)
    np.testing.assert_allclose(4.*np.pi*trapezoid(density*np.cos(LATITUDE), LATITUDE), 1.)
    return shell


@lru_cache(maxsize=1)
def reference():
    with np.load(JOINT) as archive:
        logp = archive["log_probability"]
        index = np.unravel_index(logp.argmax(), logp.shape)
        draw = archive["retained_z"][index][None]
    with np.load(LIBRARY) as archive:
        model = PhaseCutoffModel(ShellEmulator(archive), (1., 2., 2.))
    selected = np.searchsorted(model.wave, [18.])
    native = model.shell_parameters(draw)
    warm, ridge = model.torus_layers(native, selected)
    ext = np.column_stack(model.foreground_extinction(native, selected))
    face = model.face(draw, model.wave[selected], model.opacity[selected])[0, 0]
    area = np.exp(draw[0, model.names.index("torus_area")])
    task = (0, draw[0], np.exp(draw[0, model.cutoff_columns]), face, (warm+ridge)[0, 0], ext,
            area, None, observed_profile()[2])
    return task, index, dict(zip(model.names, model.to_physical(draw)[0]))


def forward(coefficients):
    task, _, _ = reference()
    shell = independent_shell(coefficients)
    lobes, torus, area1, _, _, _, _, escape = synthesize_maps(task, shell, PIXEL, MESH)
    lobes[area1] = (1.-task[1][-3])*lobes[area1]+task[1][-3]*task[3]
    bins = project(lobes+torus)[FIT_BINS]
    if np.any(bins <= 0.) or abs(escape-1.) > .003:
        raise ValueError(f"Invalid transfer result at {coefficients}: {escape}")
    return np.log(bins)


def whiten_matrix(log_error):
    covariance = .15**2*np.exp(-.5*(np.subtract.outer(X, X)/.55)**2)+np.diag(log_error**2)
    return solve_triangular(np.linalg.cholesky(covariance), np.eye(len(X)), lower=True)


def shape_score(log_flux, log_observed, whiten):
    residual = (log_flux-log_observed) @ whiten.T
    constant = whiten.sum(axis=1)
    residual -= ((residual @ constant)/(constant @ constant))[..., None]*constant
    return np.sum(residual**2, axis=-1)


def plot(observed, smith, fitted, coefficients):
    width = np.diff(FIT_EDGES)
    fig, (ax, mass) = plt.subplots(1, 2, figsize=(10, 4.15), layout="constrained")
    ax.stairs(100.*observed/observed.sum()/width, FIT_EDGES, color=".2", label="Smith image")
    flux = np.exp(smith)
    ax.plot(X, 100.*flux/flux.sum()/width, "--", color="#a25231", label="Optimal Solution 1 (best draw)")
    flux = np.exp(fitted)
    q = np.percentile(100.*flux/flux.sum(axis=1, keepdims=True)/width, [16, 50, 84], axis=0)
    ax.fill_between(X, q[0], q[2], color="#236b94", alpha=.18)
    ax.plot(X, q[1], color="#236b94", label="Free latitude mass law")
    ax.set(xlabel="Major-axis offset x (arcsec; southeast positive)",
           ylabel="18 μm flux fraction (% arcsec⁻¹)", xlim=(FIT_EDGES[0], FIT_EDGES[-1]))

    sample_latitude = LATITUDE[::64]
    cos_latitude = np.cos(sample_latitude)
    densities = np.exp(coefficients @ BASIS[::64].T)
    latitude_mass = densities*cos_latitude
    latitude_mass /= trapezoid(latitude_mass, sample_latitude, axis=1)[:, None]
    latitude_mass *= 100.*np.pi/180.
    q = np.percentile(latitude_mass, [16, 50, 84], axis=0)
    shell = independent_shell(None)
    degrees = np.rad2deg(sample_latitude)
    prefactor = 400.*np.pi**2/180.
    mass.plot(degrees, prefactor*shell.mass(sample_latitude)/shell.norm*cos_latitude,
              "--", color="#a25231", label="Smith mass law")
    mass.fill_between(degrees, q[0], q[2], color="#236b94", alpha=.18)
    mass.plot(degrees, q[1], color="#236b94", label="Free latitude mass law")
    mass.set(xlabel="Absolute latitude (degrees)", ylabel="Lobe mass fraction (% degree⁻¹)",
             xlim=(0., 90.))
    for pane in (ax, mass):
        pane.set_ylim(bottom=0.)
        pane.set_axisbelow(True)
        pane.grid(alpha=.22)
        pane.legend(frameon=False, fontsize=8)
    for suffix in (".png", ".pdf"):
        fig.savefig(STEM.with_suffix(suffix), dpi=230)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--train-power", type=int, default=7)
    args = parser.parse_args()
    design = LIMIT*(2.*qmc.Sobol(3, scramble=True, seed=6852).random_base2(args.train_power)-1.)
    train = np.vstack((np.zeros(3), design))
    validate = LIMIT*(2.*qmc.LatinHypercube(3, seed=9693).random(24)-1.)
    checkpoint = STEM.with_suffix(".library.npz")
    if checkpoint.exists():
        with np.load(checkpoint) as archive:
            np.testing.assert_array_equal(archive["train"], train)
            np.testing.assert_array_equal(archive["validate"], validate)
            smith, training, held = archive["smith"], archive["training"], archive["held"]
    else:
        tasks = [None, *train, *validate]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            predictions = []
            for prediction in pool.map(forward, tasks):
                predictions.append(prediction)
                if len(predictions) % 16 == 0 or len(predictions) == len(tasks):
                    print(f"Direct profiles: {len(predictions)}/{len(tasks)}", flush=True)
        smith = predictions[0]
        training = np.asarray(predictions[1:len(train)+1])
        held = np.asarray(predictions[len(train)+1:])
        np.savez_compressed(checkpoint, train=train, validate=validate, smith=smith,
                            training=training, held=held)

    emulator = RBFInterpolator(train, training, kernel="thin_plate_spline")
    rms = np.sqrt(np.mean((emulator(validate)-held)**2, axis=0))
    print(f"Holdout RMS log flux: median {np.median(rms):.4f}, max {rms.max():.4f}", flush=True)
    observed = (observed_profile()[0]*.2).reshape(len(EDGES)-1, -1).sum(axis=1)[FIT_BINS]
    log_observed = np.log(observed)
    whiten = whiten_matrix(rms)

    def log_posterior(p):
        valid = np.all(np.abs(p) <= LIMIT, axis=1)
        result = np.full(len(p), -np.inf)
        if np.any(valid):
            prior = np.sum((p[valid]/PRIOR_SIGMA)**2, axis=1)
            result[valid] = -.5*(shape_score(emulator(p[valid]), log_observed, whiten)+prior)
        return result

    opt = minimize(lambda p: -log_posterior(p[None])[0], np.zeros(3), bounds=[(-LIMIT, LIMIT)]*3,
                   method="L-BFGS-B")
    rng = np.random.default_rng(28640)
    chains = []
    for _ in range(4):
        np.random.seed(int(rng.integers(2**31)))
        initial = np.clip(opt.x+.12*rng.normal(size=(32, 3)), -LIMIT+.001, LIMIT-.001)
        sampler = emcee.EnsembleSampler(32, 3, log_posterior, vectorize=True)
        sampler.run_mcmc(initial, 3800)
        chains.append(sampler.get_chain(discard=800))
    chains = np.asarray(chains)
    flat = chains.reshape(-1, 3)
    sample = flat[rng.choice(len(flat), 3000, replace=False)]
    predicted = emulator(sample)
    # Check interpolation on the posterior itself, including the high-probability solution.
    direct_points = np.vstack((opt.x, sample[rng.choice(len(sample), 12, replace=False)]))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        direct = np.asarray(list(pool.map(forward, direct_points)))
    exact_scores = shape_score(direct, log_observed, whiten)
    emulator_scores = shape_score(emulator(direct_points), log_observed, whiten)
    index, physical = reference()[1:]
    summary = dict(session=os.environ.get("OPENCODE_SESSION_ID"), joint_draw_index=list(map(int, index)),
                   fixed_parameters=physical, direct_training=len(train), direct_holdouts=len(validate),
                   emulator_log_rms_by_bin=rms.tolist(),
                   posterior_direct_score_differences=(exact_scores-emulator_scores).tolist(),
                   coefficients_16_50_84=np.percentile(sample, [16, 50, 84], axis=0).tolist(),
                   rank_split_rhat_ensemble_means=[split_rhat(chains[..., k].mean(axis=2))
                                                   for k in range(3)],
                   smith_shape_score=float(shape_score(smith, log_observed, whiten)),
                   free_shape_score_16_50_84=np.percentile(shape_score(predicted, log_observed, whiten),
                                                         [16, 50, 84]).tolist(),
                   free_direct_MAP_shape_score=float(exact_scores[0]),
                   smith_field_window_Jy=float(np.exp(smith).sum()),
                   free_direct_MAP_field_window_Jy=float(np.exp(direct[0]).sum()))
    STEM.with_suffix(".json").write_text(json.dumps(summary, indent=2)+"\n")
    np.savez_compressed(STEM.with_suffix(".npz"), chain=chains, bin_edges_arcsec=FIT_EDGES,
                        observed_Jy=observed, smith_Jy=np.exp(smith), predictive_Jy=np.exp(predicted),
                        direct_coefficients=direct_points, direct_Jy=np.exp(direct))
    plot(observed, smith, predicted, sample)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
