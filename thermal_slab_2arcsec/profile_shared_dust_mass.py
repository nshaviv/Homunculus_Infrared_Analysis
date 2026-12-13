"""Profile the joint fit versus total physical lobe mass with shared dust."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
import json

import numpy as np
from scipy.optimize import minimize

from fit_two_phase_mcmc import ShellEmulator
from homunculus_shell import SmithShell
from mcmc_exposed_wall import ExposedWallModel
from model_homunculus import PROFILES
from model_two_phase_shell import experiment, grain_tables, iron_index
from show_hot_torus_exposure import FOLDER, fit_prefix
from test_veined_wall import MCMC


OUTPUT = FOLDER/"shared_dust_lobe_mass_profile.json"


class SharedDustModel(ExposedWallModel):
    def __init__(self, emulator, free_ridge=False, detection_weights=(1., 1., 1.)):
        super().__init__(emulator, "Reference dust", False, .1, torus_transmit_covered=True,
                         include_knot=False, fit_short_iso=True, torus_warm_max=700.,
                         free_ridge=free_ridge, detection_weights=detection_weights)
        self.opacity_wave = np.unique(np.r_[self.wave, self.band_wave, 10.3])
        iron, _ = iron_index(self.opacity_wave, MCMC)
        _, _, grains = grain_tables(self.opacity_wave, len(self.radii), iron)
        self.absorption = grains[:, 0]
        self.torus_indices = np.searchsorted(self.opacity_wave, self.wave)
        self.at_10 = np.searchsorted(self.opacity_wave, 10.3)

    def mixture(self, z, indices):
        weight = self.weights*self.radii**(4-z[:, 4, None])
        weight /= weight.sum(axis=1, keepdims=True)
        iron = z[:, 3, None]
        return np.concatenate(((1.-iron)*weight, iron*weight), axis=1) @ self.absorption[:, indices]

    def torus_layers(self, z, selected=slice(None), *, visible=None):
        return super().torus_layers(z, selected, self.mixture(z, self.torus_indices[selected]),
                                    visible=visible)

    def face(self, z, wave, opacity):
        indices = np.searchsorted(self.opacity_wave, wave)
        shared = self.mixture(z, np.r_[indices, self.at_10])
        return super().face(z, wave, shared[:, :-1]/shared[:, -1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", nargs="+", help="Validate saved points, e.g. --direct free 5 4")
    parser.add_argument("--standard-resolution", action="store_true",
                        help="Use a smaller direct mesh for the mass comparison")
    args = parser.parse_args()
    with np.load(MCMC/"shell_library.npz") as library:
        model = SharedDustModel(ShellEmulator(library))
    if args.direct:
        validate(model, args.direct, args.standard_resolution)
        return
    with np.load(FOLDER/f"{fit_prefix(.1)}_chain.npz") as chain:
        reference = chain["map_z"]
        draws = chain["predictive_z"]
    lower, upper = model.bounds.T.copy()
    # Optimize log optical depth directly, with its physical box constraints.
    lower[-1], upper[-1] = model.log_tau_bounds
    rare_min, dense_min = np.exp(lower[:2])
    rare_max, dense_max = np.exp(upper[:2])
    rng = np.random.default_rng(960)
    seeds = np.vstack((reference, draws[rng.choice(len(draws), 7, replace=False)]))
    seeds[:, -1] = model.log_tau(seeds)

    def evaluate(z):
        ll, bands = model.likelihood(z[None, :])
        return float(-ll[0]+.5*(z[3]/.075)**2), bands[0]

    results = {}
    warm_start = []
    for mass in (None, 10., 9., 8., 7., 6.5, 6., 5., 4., 3., 2.):
        lo, hi = lower.copy(), upper.copy()
        if mass is not None:
            lo[0], hi[0] = 0., 1.
            lo[2] = max(lo[2], (dense_min-mass)/(dense_min-rare_min))

        def rare_limits(f):
            return max(rare_min, (mass-(1.-f)*dense_max)/f), min(
                rare_max, mass, (mass-(1.-f)*dense_min)/f)

        def encode(seed):
            v = np.clip(seed, lo, hi)
            if mass is not None:
                low, high = rare_limits(v[2])
                v[0] = (np.exp(seed[0])-low)/max(high-low, 1e-12)
            return np.clip(((v-lo)/(hi-lo))[mask], 0., 1.)

        def decode(x, native=True):
            v = lo.copy()
            v[mask] += x*(hi-lo)[mask]
            if mass is not None:
                f = v[2]
                low, high = rare_limits(f)
                rare = low+v[0]*(high-low)
                v[:2] = np.log([rare, (mass-f*rare)/(1.-f)])
            if native:
                v[-1] += model.planck10_offset(v[-2])
            return v

        def objective(x):
            z = decode(x)
            if z[0] > z[1]:
                return 1e5+1e3*(z[0]-z[1])
            return evaluate(z)[0]

        mask = np.ones(len(lo), dtype=bool)
        if mass is not None:
            mask[1] = False
        opt = min((minimize(objective, encode(seed), method="L-BFGS-B",
                            bounds=[(0., 1.)]*mask.sum(), options={"maxiter": 700, "ftol": 5e-10})
                   for seed in [*warm_start, *seeds]), key=lambda result: result.fun)
        z = decode(opt.x)
        warm_start = [decode(opt.x, native=False)]
        parameters = dict(zip(model.names, model.to_physical(z[None, :])[0]))
        objective_value, bands = evaluate(z)
        curves = model.spectra(z[None, :])[0]
        whole, area1, area2 = model.data
        indices = model.indices
        chi2 = [
            np.sum((np.log(curves[0, indices[0]]/whole)/model.sigma[0])**2),
            np.sum((np.log(bands[1:]/area1)/model.sigma[1])**2),
            np.sum((np.log(curves[2, indices[2]]/area2)/model.sigma[2])**2),
        ]
        record = dict(parameters=parameters, score=objective_value, chi2_by_footprint=chi2,
                      area1_bands=bands.tolist(), area2_bands=curves[2, indices[2]].tolist(),
                      whole_bands_Jy=curves[0, indices[0]].tolist(), optimizer_converged=bool(opt.success))
        results["free" if mass is None else f"{mass:g}"] = record
        print(mass, objective_value, chi2, parameters["rare_mass"]+parameters["dense_mass"],
              parameters["torus_mass"], opt.success, flush=True)

    p = model.to_physical(draws)
    results["older_different_dust_posterior_lobe_mass_quantiles"] = np.quantile(
        p[:, :2].sum(axis=1), [.025, .05, .16, .5, .84, .95, .975]).tolist()
    results["whole_wavelength_um"] = model.wave[model.indices[0]].tolist()
    OUTPUT.write_text(json.dumps(results, indent=2)+"\n")


def validate(model, cases, standard_resolution):
    profile = json.loads(OUTPUT.read_text())
    results = {}
    wave = model.wave[model.emulator_columns]
    mesh = (24, 72, 8, 72, 14, 40, 240) if standard_resolution else (45, 120, 8, 105, 24, 60, 390)
    suffix = "_standard" if standard_resolution else ""
    output = OUTPUT.with_name(f"shared_dust_lobe_mass_direct{suffix}.json")
    for label in cases:
        parameters = profile[label]["parameters"]
        z = np.array([parameters[name] for name in model.names])
        z[:2] /= [z[2], 1.-z[2]]
        z[[0, 1, 7, 8, 11, -1]] = np.log(z[[0, 1, 7, 8, 11, -1]])
        z[-1] += model.planck10_offset(z[-2])
        with redirect_stdout(StringIO()):
            tracer = experiment(SmithShell(PROFILES), wave, mesh,
                                z[[2, 5, 6]], np.exp(z[:2]), MCMC)
            curves, qa = tracer(z[3], z[4])
        shell = curves[None, :, :, 0]
        ll, bands = model.likelihood(z[None], shell=shell)
        score = float(-ll[0]+.5*(z[3]/.075)**2)
        predicted = model.spectra(z[None], selected=model.emulator_columns, shell=shell)[0]
        results[label] = dict(score=score, emulator_score=profile[label]["score"],
                              area1_bands=bands[0].tolist(),
                              area2_bands=predicted[2, model.sel_whole_area2[1]].tolist(),
                              whole_bands_Jy=predicted[0, model.sel_whole_area2[0]].tolist(),
                              weighted_shell_energy_escape_fraction=qa["weighted_escape_fraction"])
        indices = np.arange(7, len(z))
        bounds = model.bounds[indices].copy()
        bounds[-1] = model.log_tau_bounds

        def restore(x):
            updated = z.copy()
            updated[indices] = x
            updated[-1] += model.planck10_offset(updated[-2])
            return updated

        def objective(x):
            ll, _ = model.likelihood(restore(x)[None], shell=shell)
            return float(-ll[0]+.5*(z[3]/.075)**2)

        start = z[indices].copy()
        start[-1] = model.log_tau(z)
        optimum = minimize(objective, start, bounds=bounds, method="L-BFGS-B",
                           options={"maxiter": 600, "ftol": 1e-11})
        new = restore(optimum.x)[None]
        _, new_bands = model.likelihood(new, shell=shell)
        new_prediction = model.spectra(new, selected=model.emulator_columns, shell=shell)[0]
        results[label].update(
            score_refit=optimum.fun, parameters_refit=dict(zip(model.names, model.to_physical(new)[0])),
            area1_bands_refit=new_bands[0].tolist(),
            area2_bands_refit=new_prediction[2, model.sel_whole_area2[1]].tolist(),
        )
        output.write_text(json.dumps(results, indent=2)+"\n")
        print(label, score, optimum.fun, flush=True)


if __name__ == "__main__":
    main()
