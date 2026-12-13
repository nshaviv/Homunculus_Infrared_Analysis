"""Joint shell/torus inference with a partly exposed warm face in Smith Area 1."""

import argparse
import json
from pathlib import Path

import emcee
import numpy as np
from scipy.special import log_ndtr

from extract_homunculus_regions import APERTURES, AREA1_UPPER_LIMIT
from fit_exposed_wall import MIRAC
from fit_two_phase_mcmc import JointModel, ShellEmulator, physical, sample, split_rhat
from homunculus_shell import MSUN
from model_homunculus import GAS_TO_DUST, INTENSITY_TO_JY_ARCSEC2, aperture
from solve_slab import AU, C, DISTANCE_PC, H, K, planck
from test_veined_wall import HERE, MCMC, optical_curves


class ExposedWallModel(JointModel):
    log_tau_bounds = np.log([1e-4, .3])

    def __init__(self, emulator, material, withhold_peak, torus_warm_visible_fraction=None,
                 torus_mass_max=None, torus_transmit_covered=False, include_knot=True,
                 fit_short_iso=False, torus_warm_max=None, free_ridge=False,
                 detection_weights=(1., 1., 1.)):
        super().__init__(emulator, MCMC, torus_warm_visible_fraction=torus_warm_visible_fraction,
                         torus_transmit_covered=torus_transmit_covered, fit_short_iso=fit_short_iso,
                         free_ridge=free_ridge)
        self.detection_weights = np.asarray(detection_weights, dtype=float)
        if (self.detection_weights.shape != (3,) or not np.all(np.isfinite(self.detection_weights))
                or np.any(self.detection_weights <= 0)):
            raise ValueError("Supply three positive, finite detection weights.")
        self.point_multipliers = tuple(np.ones_like(data) for data in self.data)
        self.fixed_knot_index = None
        if not include_knot:
            self.fixed_knot_index = self.names.index("knot_area")
            self.bounds = np.delete(self.bounds, self.fixed_knot_index, axis=0)
            self.names = tuple(name for name in self.names if name != "knot_area")
        self.ridge_index = self.names.index("ridge_K") if free_ridge else None
        self.shell_parameter_count = len(self.names)
        # Normalize the thin-limit 10.3 μm brightness to B_nu(250 K). The
        # coordinate translation has unit Jacobian and preserves the log-tau prior.
        temperatures = np.array([175., 340.])
        amplitude_range = self.log_tau_bounds+self.planck10_offset(temperatures)
        self.bounds = np.vstack((self.bounds, (0., .95), temperatures, amplitude_range))
        if torus_mass_max is not None:
            mass_index = self.names.index("torus_mass")
            if not np.isfinite(torus_mass_max) or torus_mass_max <= np.exp(self.bounds[mass_index, 0]):
                raise ValueError("Torus mass ceiling must exceed the lower bound")
            self.bounds[mass_index, 1] = np.log(torus_mass_max)
        if torus_warm_max is not None:
            warm_index = self.names.index("warm_K")
            if not np.isfinite(torus_warm_max) or torus_warm_max <= self.bounds[warm_index, 0]:
                raise ValueError("Warm torus temperature ceiling must exceed the lower bound")
            self.bounds[warm_index, 1] = torus_warm_max
        self.names = (*self.names, "exposed_covering", "exposed_T_K", "exposed_tau10p3")
        self.withhold_peak = withhold_peak
        x, weights = np.polynomial.legendre.leggauss(16)
        bands = MIRAC[:,0,None]+.5*MIRAC[:,1,None]*x
        self.band_weights = weights/bands
        self.band_weights /= self.band_weights.sum(axis=1)[:,None]
        self.band_wave = bands.ravel()
        j = np.clip(np.searchsorted(self.wave, self.band_wave)-1, 0, len(self.wave)-2)
        self.band_weight_hi = np.log(self.band_wave/self.wave[j])/np.log(self.wave[j+1]/self.wave[j])
        self.emulator_columns = np.union1d(self.fit_columns, np.r_[j, j+1])
        self.band_lo = np.searchsorted(self.emulator_columns, j)
        self.band_hi = np.searchsorted(self.emulator_columns, j+1)
        self.sel_whole_area2 = [np.searchsorted(self.emulator_columns, self.indices[i]) for i in (0,2)]
        prior = json.loads((MCMC/"fixed_ridge_summary.json").read_text())["map"]
        opacity = optical_curves(np.r_[self.wave, self.band_wave, 10.3], HERE/"veined_wall_test", prior)[material]
        self.kappa10 = opacity[-1]
        self.opacity = opacity[:len(self.wave)]/self.kappa10
        self.band_opacity = opacity[len(self.wave):-1]/self.kappa10
        poly = APERTURES[0]
        self.patch_area = abs(np.linalg.det(poly[[1,3]]-poly[0]))
        # The whole Area 1 footprint is inside the nominal ISO aperture.
        if not np.all(aperture(self.wave, poly[:,0], poly[:,1])):
            raise ValueError("Area 1 requires wavelength-dependent ISO overlap")

    @staticmethod
    def planck10_offset(temperature):
        scale = H*C*1e4/(10.3*K)
        return np.log(np.expm1(scale/250.))-np.log(np.expm1(scale/temperature))

    def log_tau(self, z):
        return z[..., -1]-self.planck10_offset(z[..., -2])

    def face(self, z, wave, opacity):
        tau = np.exp(self.log_tau(z))[:, None]*opacity
        return (planck(C*1e4/wave, z[:, -2])*(-np.expm1(-tau)))*INTENSITY_TO_JY_ARCSEC2

    def update_spectra(self, z, old, selected):
        updated = old.copy()
        delta = z[:, -3, None]*(self.face(z, self.wave[selected], self.opacity[selected])-old[:, 1])
        updated[:,0] += self.patch_area*delta
        updated[:,1] += delta
        return updated

    def spectra(self, z, selected=slice(None), shell=None):
        old = super().spectra(self.shell_parameters(z), shell=shell, selected=selected)
        return self.update_spectra(z, old, selected)

    def shell_parameters(self, z):
        values = z[..., :self.shell_parameter_count]
        if self.fixed_knot_index is None:
            return values
        return np.insert(values, self.fixed_knot_index, -np.inf, axis=-1)

    def area1_bands(self, z, old):
        weight = self.band_weight_hi
        old_bands = np.exp((1-weight)*np.log(old[:, self.band_lo])+weight*np.log(old[:, self.band_hi]))
        replacement = self.face(z, self.band_wave, self.band_opacity)
        intensity = old_bands+z[:, -3, None]*(replacement-old_bands)
        return np.sum(intensity.reshape(-1, *self.band_weights.shape)*self.band_weights, axis=-1)

    def likelihood(self, z, shell=None):
        selected = self.emulator_columns
        old = super().spectra(self.shell_parameters(z), shell=shell, selected=selected)
        updated = self.update_spectra(z, old, selected)
        score = np.zeros(len(z))
        for i, columns in zip((0,2), self.sel_whole_area2):
            residuals = np.log(updated[:,i,columns]/self.data[i])/self.sigma[i]
            score -= .5*self.detection_weights[i]*np.sum(self.point_multipliers[i]*residuals**2, axis=-1)
        area1 = self.area1_bands(z, old[:,1])
        keep = np.arange(len(self.data[1])) != 1 if self.withhold_peak else slice(None)
        residuals = np.log(area1[:,1:][:,keep]/self.data[1][keep])/self.sigma[1][keep]
        score -= .5*self.detection_weights[1]*np.sum(self.point_multipliers[1][keep]*residuals**2, axis=-1)
        limit = AREA1_UPPER_LIMIT[1]
        score += log_ndtr((limit-area1[:,0])/(limit/3.))
        return score, area1

    def log_posterior(self, z):
        z = np.atleast_2d(z)
        valid = np.all((z >= self.bounds[:,0]) & (z <= self.bounds[:,1]), axis=1) & (z[:,0] < z[:,1])
        if self.ridge_index is not None:
            valid &= z[:, self.ridge_index] < z[:, self.names.index("warm_K")]
        log_tau = self.log_tau(np.clip(z, self.bounds[:,0], self.bounds[:,1]))
        valid &= (log_tau >= self.log_tau_bounds[0]) & (log_tau <= self.log_tau_bounds[1])
        result = np.full(len(z), -np.inf)
        x = z[valid]
        if len(x):
            result[valid] = self.likelihood(x)[0]-.5*(x[:,3]/.075)**2
        return result

    def to_physical(self, z):
        shell = physical(self.shell_parameters(z))
        if self.fixed_knot_index is not None:
            shell = np.delete(shell, self.fixed_knot_index, axis=-1)
        return np.concatenate((shell, z[..., -3:-1], np.exp(self.log_tau(z))[..., None]), axis=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE/"exposed_wall_mcmc")
    parser.add_argument("--material", default="Olivine glass", choices=("Olivine glass", "Reference dust"))
    parser.add_argument("--withhold-peak", action="store_true")
    parser.add_argument("--torus-warm-visible-fraction", type=float,
                        help="Fix the directly visible warm footprint; omit for the original screened torus")
    parser.add_argument("--torus-mass-max", type=float,
                        help="Override the torus mass prior ceiling in solar masses")
    parser.add_argument("--torus-warm-max", type=float,
                        help="Override the warm torus temperature prior ceiling in kelvins")
    parser.add_argument("--torus-transmit-covered", action="store_true",
                        help="Transmit warm light through the covered torus at the ridge optical depth")
    parser.add_argument("--no-knot", action="store_true", help="Fix the compact knot area to zero")
    parser.add_argument("--fit-short-iso", action="store_true",
                        help="Add legacy ISO continuum samples near 5.16, 5.98 and 8.01 micrometers")
    parser.add_argument("--pilot-steps", type=int, default=2800)
    parser.add_argument("--steps", type=int, default=7000)
    parser.add_argument("--seed", type=int, default=15397)
    parser.add_argument("--reuse-pilot", action="store_true",
                        help="Use the existing saved chain to build a new fixed proposal")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(MCMC/"shell_library.npz") as library:
        model = ExposedWallModel(ShellEmulator(library), args.material, args.withhold_peak,
                                 args.torus_warm_visible_fraction, args.torus_mass_max,
                                 args.torus_transmit_covered, not args.no_knot, args.fit_short_iso,
                                 args.torus_warm_max)
    prefix = ("olivine" if args.material == "Olivine glass" else "reference")
    prefix += "_holdout" if args.withhold_peak else "_fit"
    if args.torus_warm_visible_fraction is not None:
        prefix += f"_torus_visible_{args.torus_warm_visible_fraction}"
    if args.torus_mass_max is not None:
        prefix += f"_torus_mass_max_{args.torus_mass_max:g}"
    if args.torus_transmit_covered:
        prefix += "_finite_screen"
    if args.no_knot:
        prefix += "_no_knot"
    if args.fit_short_iso:
        prefix += "_short_iso"
    if args.torus_warm_max is not None:
        prefix += f"_warm_max_{args.torus_warm_max:g}"
    if args.reuse_pilot:
        with np.load(args.output/f"{prefix}_chain.npz") as old:
            pilot = old["chain"][:, int(old["burn"]):].reshape(-1, len(model.names))
            if "brightness_parameterization" not in old:
                pilot[:, -1] += model.planck10_offset(pilot[:, -2])
    else:
        print(f"Pilot: {prefix}", flush=True)
        pilot, _, _ = sample(model, args.pilot_steps, args.seed)
        pilot = pilot[:, args.pilot_steps//2:].reshape(-1, len(model.names))
    print(f"Production: {prefix}", flush=True)
    chain, probability, acceptance = sample(model, args.steps, args.seed+7, pilot)
    burn = args.steps//2
    draws = chain[:,burn:]
    positions = draws.reshape(-1, len(model.names))
    physical_draws = model.to_physical(draws)
    rhat = {n: split_rhat(physical_draws[...,i].mean(axis=2)) for i, n in enumerate(model.names)}
    autocorr = {n: float(max(emcee.autocorr.integrated_time(rep[...,i], tol=0).item()
                             for rep in physical_draws)) for i, n in enumerate(model.names)}
    rng = np.random.default_rng(args.seed+29)
    posterior = positions[rng.choice(len(positions), min(2200, len(positions)), replace=False)]
    map_z = positions[np.argmax(probability[:,burn:])]
    quantiles = [.05,.16,.5,.84,.95]
    spectra = model.spectra(posterior)
    like, bands = model.likelihood(posterior)
    # Save flux intervals at the photometry bands, not just the monochromatic curves.
    physical_sample = model.to_physical(posterior)
    emitting_mass = ((1+GAS_TO_DUST)*(DISTANCE_PC*AU)**2/MSUN)*model.patch_area * (
        physical_sample[:,-3]*physical_sample[:,-1]/model.kappa10)
    likelihood_at_map, map_bands = model.likelihood(map_z[None])
    summary = {
        "material": args.material, "withhold_Area1_10p3": args.withhold_peak,
        "torus_warm_visible_fraction": args.torus_warm_visible_fraction,
        "torus_transmit_covered": args.torus_transmit_covered, "include_knot": not args.no_knot,
        "fit_short_iso": args.fit_short_iso,
        "torus_warm_max_K": float(model.bounds[model.names.index("warm_K"), 1]),
        "torus_mass_max_Msun": float(np.exp(model.bounds[model.names.index("torus_mass"), 1])),
        "quantiles": quantiles, "parameter_quantiles": dict(zip(
            model.names, np.quantile(physical_draws.reshape(-1, len(model.names)), quantiles, axis=0).T.tolist())),
        "warm_patch_mass_Msun_including_gas_quantiles": np.quantile(emitting_mass, quantiles).tolist(),
        "area1_band_centers_um": MIRAC[:,0].tolist(),
        "area1_band_quantiles_Jy_arcsec2": np.quantile(bands, quantiles, axis=0).T.tolist(),
        "area1_10p3_posterior_fraction_above_observed": float(np.mean(bands[:,2] >= model.data[1][1])),
        "area1_upper_limit_posterior_fraction_exceeding": float(np.mean(bands[:,0] > AREA1_UPPER_LIMIT[1])),
        "map": dict(zip(model.names, model.to_physical(map_z).tolist())),
        "map_area1_band_values": map_bands[0].tolist(),
        "map_log_likelihood": float(likelihood_at_map[0]),
        "log_likelihood_quantiles": np.quantile(like, quantiles).tolist(),
        "rank_split_rhat_ensemble_means": rhat, "maximum_IAT_steps_by_parameter": autocorr,
        "mean_acceptance": acceptance.mean(axis=1).tolist(), "steps": args.steps, "burn": burn,
        "pilot_steps": None if args.reuse_pilot else args.pilot_steps,
        "reused_existing_chain_as_pilot": args.reuse_pilot, "seed": args.seed,
    }
    (args.output/f"{prefix}_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    np.savez_compressed(args.output/f"{prefix}_chain.npz", chain=chain, log_probability=probability,
                        burn=burn, map_z=map_z, predictive_z=posterior, names=model.names,
                        brightness_parameterization=True, include_knot=not args.no_knot,
                        torus_transmit_covered=args.torus_transmit_covered, fit_short_iso=args.fit_short_iso,
                        torus_warm_max=model.bounds[model.names.index("warm_K"), 1],
                        torus_warm_visible_fraction=(np.nan if args.torus_warm_visible_fraction is None
                                                     else args.torus_warm_visible_fraction))
    np.savez_compressed(args.output/f"{prefix}_spectra.npz", wavelength_um=model.wave,
                        quantiles=np.quantile(spectra, quantiles, axis=0),
                        band_quantiles=np.quantile(bands, quantiles, axis=0),
                        map_spectrum=model.spectra(map_z[None])[0])


if __name__ == "__main__":
    main()
