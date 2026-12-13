"""Conditional corundum MCMC for the nominal completed-profile wall."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
import json
from multiprocessing import get_context
import os
from pathlib import Path

import emcee
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import differential_evolution
from scipy.special import log_ndtr

from sample_model3 import MCMC, add_trial_torus, forward, grain_tables, iron_index, setup
from fit_lobe_corundum import ALUMINA_CAP, corundum_opacity
from fit_smith_24p5 import AREA1_UPPER_LIMIT, INCLINATION, MIRAC, RECENT_MODELS
from fit_two_phase_mcmc import split_rhat
from interpolate_smith_isophotes import interpolate_profile
from summarize_free_mass_energies import ring_closure_moments, summarize


AREA = np.pi * np.cos(INCLINATION) * 2.5**2
NAMES = ("lobe_mass_Msun", "corundum_dust_fraction", "torus_mass_Msun",
         "torus_warm_K", "torus_ridge_K", "torus_visible_fraction")
LOW = np.array([0., 0., np.log(.15), 150., 30., .10])
HIGH = np.array([np.log(36.), ALUMINA_CAP, np.log(40.), 450., 220., 1.])
STEM = RECENT_MODELS / "corundum" / "corundum_nominal_2p5_mcmc"
REFERENCE = RECENT_MODELS / "nominal" / "smith_completed_lobes_torus_3.json"


@lru_cache(maxsize=2)
def grain_opacity(wavelength, cutoff, slope, iron_fraction, optical_tables):
    wave = np.array(wavelength)
    iron, _ = iron_index(wave, MCMC)
    size, weight, opacity = grain_tables(wave, 12, iron, cutoff)
    weight *= size**(4-slope)
    weight /= weight.sum()
    weight = np.r_[(1-iron_fraction)*weight, iron_fraction*weight]
    # The transfer uses one effective grain per host size/composition node.
    # Corundum is in thermal contact with that host, not a separate temperature.
    laboratory = corundum_opacity(wave, optical_tables, np.zeros_like(wave))
    minimum = max(np.loadtxt(optical_tables / name)[:, 0].min()
                  for name in ("cor_Epara_300K.txt", "cor_Esenk_300K.txt"))
    replacement = np.zeros_like(opacity)
    replacement[:, 0] = laboratory
    replacement[:, :, wave < minimum] = opacity[:, :, wave < minimum]
    return weight, opacity, replacement


def dust(wave, latitude, reference, *, abundance, optical_tables):
    weight, host, corundum = grain_opacity(
        tuple(wave), reference["dense_a_max_um"], reference["p"], reference["iron"], optical_tables)
    mixture = host + abundance*(corundum-host)
    return np.ones(len(latitude)), mixture*weight[:, None, None], weight


def evaluate(point, *, structure, options, optical_tables):
    log_mass, abundance = point
    task = (np.r_[structure, log_mass], 128, True, None, True)
    physics = dict(options)
    if abundance:
        physics["latitude_dust"] = partial(dust, abundance=abundance, optical_tables=optical_tables)
    wall = forward(task, **physics)
    screen = forward(task, screen_areas=(np.log(AREA),), **physics)
    return np.r_[wall[:72], screen[0]]


def shape_covariance(data, keep, x, model):
    dx = x[keep, None]-x[None, keep]
    cov = model.profile_sigma**2*np.exp(-.5*(dx/model.shape_correlation_arcsec)**2)
    lower, upper = data["bracket"][:, keep]
    bracket = .5*np.log((upper+data["below"][keep])/lower)
    fill = data["completion_sigma"]*data["added"][keep]/data["flux"][keep]
    cov += np.diag(bracket**2)+np.outer(fill, fill)
    white = np.linalg.solve(np.linalg.cholesky(cov), np.eye(keep.sum()))
    return np.log(data["flux"][keep]), white, white.sum(axis=1)


def objective(model, data):
    waves = (model.wave[model.indices[0]], MIRAC[1:, 0], model.observations[3][:, 0])
    weights = tuple(np.where((w >= 8.) & (w <= 25.), 3., 1.) for w in waves)
    n0, n1, n2 = map(len, model.data)
    spec_slices = (slice(0, n0), slice(n0+1, n0+1+n1), slice(n0+1+n1, n0+1+n1+n2))
    n = len(model.profile_centers)
    short_keep = data[0]["bracket"][0] > 0.
    profiles = [(slice(-2*n, -n), np.ones(n, dtype=bool), data[1]),
                (slice(-n, None), short_keep, data[0])]
    shapes = [(s, keep, *shape_covariance(d, keep, model.profile_centers, model))
              for s, keep, d in profiles]
    limit = AREA1_UPPER_LIMIT[1]

    def score(log_model):
        terms = [np.sum(w*((log_model[:, s]-np.log(o))/sig)**2, axis=1)
                 for s, o, sig, w in zip(spec_slices, model.data, model.sigma, weights)]
        terms[1] -= 2*log_ndtr((limit-np.exp(log_model[:, n0]))/(limit/3))
        for s, keep, obs, white, unit in shapes:
            residual = (log_model[:, s][:, keep]-obs) @ white.T
            residual -= ((residual @ unit)/(unit @ unit))[:, None]*unit
            terms.append(np.sum(residual**2, axis=1))
        return np.column_stack(terms)

    return score, [w[v == 3.].tolist() for w, v in zip(waves, weights)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("optical_tables", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--steps", type=int, default=6000)
    args = parser.parse_args()
    nominal = json.loads(REFERENCE.read_text())["comparisons"][-1]["point"]
    structure = nominal[:7]
    short, long = (interpolate_profile(w, complete=True) for w in (10.3, 24.5))
    options = dict(long_profile=(24.5, long["field"], .61), short_fwhm=.40, smooth_regions=True,
                   short_completion=tuple(map(tuple, short["color_field"])))
    run = partial(evaluate, structure=structure, options=options, optical_tables=args.optical_tables)
    model, reference, *_ = setup()
    assert len(model.data[0])+6+len(model.data[2])+2*len(model.profile_centers) == 72
    score, upweighted = objective(model, (short, long))
    mass = np.linspace(LOW[0], HIGH[0], 17)
    corundum = np.linspace(0., ALUMINA_CAP, 5)
    cache = STEM.with_suffix(".grid.npz")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork")) as pool:
        if cache.exists():
            with np.load(cache) as saved:
                np.testing.assert_array_equal(saved["mass"], mass)
                np.testing.assert_array_equal(saved["corundum"], corundum)
                grid = saved["grid"]
        else:
            jobs = [(m, c) for m in mass for c in corundum]
            results = []
            for result in pool.map(run, jobs):
                results.append(result)
                if len(results) % len(corundum) == 0:
                    print(f"Direct transfer grid: {len(results)}/{len(jobs)}", flush=True)
            grid = np.asarray(results).reshape(len(mass), len(corundum), -1)
            np.savez_compressed(cache, mass=mass, corundum=corundum, grid=grid)
        interp = RegularGridInterpolator((mass, corundum), grid, method="linear")

        def combine(theta, transfer):
            torus = np.column_stack((np.full(len(theta), np.log(AREA)), theta[:, 3:]))
            return add_trial_torus(model, reference, transfer, theta[:, 2], torus=torus, long_wave=24.5)

        def predict(theta):
            return combine(theta, interp(theta[:, :2]))

        def log_probability(theta):
            valid = np.all((theta >= LOW) & (theta <= HIGH), axis=1) & (theta[:, 3] > theta[:, 4])
            result = np.full(len(theta), -np.inf)
            result[valid] = -.5*score(predict(theta[valid])).sum(axis=1)
            return result

        rng = np.random.default_rng(2441)
        best = differential_evolution(lambda x: -log_probability(x[None])[0], list(zip(LOW, HIGH)),
                                      seed=2441).x
        chains, posteriors, acceptance = [], [], []
        burn = args.steps//3
        for i in range(4):
            start = np.clip(best+.06*(HIGH-LOW)*rng.normal(size=(32, len(LOW))), LOW+1e-9, HIGH-1e-9)
            for j in np.flatnonzero(start[:, 3] <= start[:, 4]):
                start[j, 3:5] = best[3:5]
            sampler = emcee.EnsembleSampler(32, len(LOW), log_probability, vectorize=True)
            sampler.random_state = np.random.RandomState(2442+i).get_state()
            sampler.run_mcmc(start, args.steps)
            chains.append(sampler.get_chain(discard=burn))
            posteriors.append(sampler.get_log_prob(discard=burn))
            acceptance.append(float(sampler.acceptance_fraction.mean()))
            print(f"Ensemble {i+1}/4: acceptance {acceptance[-1]:.3f}", flush=True)
        chains, posteriors = np.asarray(chains), np.asarray(posteriors)
        flat = chains.reshape(-1, len(LOW))
        check = np.vstack((best, flat[rng.choice(len(flat), 16, replace=False)]))
        direct = combine(check, np.array(list(pool.map(run, check[:, :2]))))
        approximate = predict(check)
        log_error = approximate-direct
        score_error = score(approximate).sum(axis=1)-score(direct).sum(axis=1)

    physical = chains.copy()
    physical[..., [0, 2]] = np.exp(physical[..., [0, 2]])
    percentiles = (.16, .50, .84)
    rhat = [split_rhat(physical[..., j].mean(axis=2)) for j in range(len(NAMES))]
    tau = np.max([emcee.autocorr.integrated_time(ensemble, tol=0) for ensemble in physical], axis=0)
    sample = physical.reshape(-1, len(LOW))
    weights, moments, _ = ring_closure_moments(True)
    budget = summarize(sample[:, 0], sample[:, 2], np.full(len(sample), AREA),
                       np.exp(structure[5:7]), weights, moments)
    control_bounds = list(zip(LOW, HIGH))
    control_bounds[1] = (0., 0.)
    control = differential_evolution(lambda x: -log_probability(x[None])[0], control_bounds, seed=2441).x
    checked = bool(np.max(abs(score_error)) < 1. and np.max(abs(log_error)) < .05)
    summary = dict(
        session=os.getenv("OPENCODE_SESSION_ID"), structure_reference=REFERENCE.name,
        fixed_wall_structure=structure, torus_semimajor_arcsec=2.5, torus_area_arcsec2=AREA,
        corundum_prescription="equal-mass substitution throughout host wall, thermal contact with host grains; "
                              "reference grain opacity below laboratory coverage; unchanged patch and torus dust",
        score_order=["whole", "Area 1 including censoring", "Area 2", "24.5 profile", "10.3 profile"],
        dataset_multipliers=[1]*5, mid_ir_detection_multiplier=3, upweighted_wavelengths_um=upweighted,
        prior_coordinates=["log mass", "linear fraction", "log mass", "linear K", "linear K", "linear fraction"],
        prior_low=LOW.tolist(), prior_high=HIGH.tolist(),
        seed=2441, steps=args.steps, retained_steps_per_ensemble=args.steps-burn, acceptance=acceptance,
        ensemble_mean_rank_split_rhat=dict(zip(NAMES, rhat)), maximum_autocorrelation_steps=dict(zip(NAMES, tau)),
        retained_steps_over_tau=dict(zip(NAMES, (args.steps-burn)/tau)),
        parameter_quantiles=dict(zip(NAMES, np.quantile(sample, percentiles, axis=0).T.tolist())),
        budget=budget, quantiles=percentiles, maximum_holdout_log_flux_error=float(np.max(abs(log_error))),
        maximum_holdout_score_error=float(np.max(abs(score_error))), passed_direct_check=checked,
        best=best.tolist(), best_exact_scores=score(direct[:1])[0].tolist(),
        no_corundum_interpolated_best_scores=score(predict(control[None]))[0].tolist(),
        best_exact_flux=np.exp(direct[0]).tolist())
    np.savez_compressed(STEM.with_suffix(".npz"), chains=chains, log_probability=posteriors,
                        parameter_names=NAMES, checks=check, direct_log_flux=direct,
                        interpolated_log_flux=approximate)
    STEM.with_suffix(".json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "best_exact_flux"}, indent=2), flush=True)
    if not checked:
        raise RuntimeError("Interpolation check failed; refine the transfer grid before interpreting the chain.")


if __name__ == "__main__":
    main()
