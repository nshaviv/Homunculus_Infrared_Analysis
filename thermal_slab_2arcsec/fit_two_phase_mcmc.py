"""Joint posterior for the two-phase shell and a screened central source."""

import argparse
import json
from pathlib import Path

import emcee
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import differential_evolution
from scipy.special import expit, log_ndtr, logit
from scipy.spatial.distance import cdist
from scipy.stats import rankdata, norm

from compare_homunculus_power_laws import interpolate
from estimate_inner_cloud_skin import (
    AREA_PER_ARCSEC2, CASE_B_10000K, freefree_opacity_coefficient, ionizing_photons,
)
from extract_homunculus_regions import APERTURES, AREA1_UPPER_LIMIT
from homunculus_shell import AGE_IN, AGE_OUT, MSUN, YEAR, SmithShell, trace
from model_homunculus import GAS_TO_DUST, INCLINATION, INTENSITY_TO_JY_ARCSEC2, PA, PROFILES
from model_two_phase_shell import grain_tables, iron_index, observations
from solve_slab import AU, C, DISTANCE_PC, L_STAR, T_STAR, distribution_opacity, planck
from train_two_phase_emulator import FIT_WHOLE_WAVE, HIGH, LOW


NAMES = ("rare_mass", "dense_mass", "f_all", "iron", "p", "f1", "f2", "torus_mass",
         "torus_area", "warm_K", "ridge_mass_fraction", "EM_fraction", "knot_area")
BOUNDS = np.array([*zip(LOW, HIGH), (.03, .97), (.03, .97), np.log([.15, 40.]),
                   np.log([.20, 40.]), (110., 430.), (.02, .95), np.log([.001, 1.]),
                   np.log([.001, .55])])
SIGMA_LOG = (.13, .20, .22)
ENCODED_LOGS = (0, 1, 7, 8, 11, 12)


class ShellEmulator:
    """Interpolate logarithmic spectra; reserve independent solves for validation."""

    def __init__(self, library, max_log_length=1.7):
        values = library["log_spectra"]
        self.wave = library["wave"]
        self.fillings = library["regional_fillings"]
        self.input_low = library["input_low"] if "input_low" in library else LOW
        self.input_high = library["input_high"] if "input_high" in library else HIGH
        self.input_columns = library["input_columns"] if "input_columns" in library else np.arange(5)
        n = int(library["n_train"])
        points = (library["points"]-self.input_low)/(self.input_high-self.input_low)
        self.center = values[:n].mean(axis=0)
        self.training = points[:n]
        y = (values[:n]-self.center).reshape(n, -1)
        _, _, modes = np.linalg.svd(y, full_matrices=False)
        n_modes = min(len(modes), 18 if len(self.input_columns) == 5 else 25)
        coefficients = y @ modes[:n_modes].T
        scale = np.maximum(coefficients.std(axis=0), .03)
        # Fit the shared covariance scale by training-only leave-one-out prediction.
        from scipy.optimize import minimize

        def compare(log_scale):
            inverse = cho_solve(cho_factor(self.kernel(self.training, self.training, np.exp(log_scale))
                                          + 2e-6*np.eye(n)), np.eye(n))
            loo = (inverse @ (coefficients/scale))/np.diag(inverse)[:, None]
            return np.mean(loo**2)

        dimensions = len(self.input_columns)
        result = minimize(compare, np.full(dimensions, np.log(.55)), method="L-BFGS-B",
                          bounds=[(-2.5, max_log_length)]*dimensions)
        self.length = np.exp(result.x)
        weights = cho_solve(cho_factor(self.kernel(self.training, self.training, self.length)
                                      + 2e-6*np.eye(n)), coefficients)
        self.weights = weights
        self.modes = modes[:n_modes].reshape(n_modes, *self.center.shape)
        errors = self.log_grid(library["points"][n:])-values[n:]
        self.validation_rmse = np.sqrt(np.mean(errors**2, axis=0))
        self.validation_median = np.median(np.abs(errors), axis=0)
        self.validation_90 = np.quantile(np.abs(errors), .90, axis=0)

    @staticmethod
    def kernel(x, y, length):
        distance = np.sqrt(5.)*cdist(x/length, y/length)
        return (1+distance+distance**2/3)*np.exp(-distance)

    def log_grid(self, points, selected=slice(None)):
        normalized = (points-self.input_low)/(self.input_high-self.input_low)
        coefficients = self.kernel(normalized, self.training, self.length) @ self.weights
        modes = self.modes[:, :, selected]
        return (coefficients @ modes.reshape(len(modes), -1)).reshape(
            len(points), *modes.shape[1:])+self.center[:, selected]

    def shell(self, points, selected=slice(None)):
        logs = self.log_grid(points[:, self.input_columns], selected)
        # Each grid prediction is a completed ray trace at that regional covering.
        output = [logs[:, 0]]
        for i, fractions in enumerate(points[:, 5:7].T):
            j = np.searchsorted(self.fillings, fractions)-1
            weight = (fractions-self.fillings[j])/(self.fillings[j+1]-self.fillings[j])
            k = 1 + i*len(self.fillings)+j
            index = np.arange(len(points))
            output.append((1-weight[:, None])*logs[index, k]+weight[:, None]*logs[index, k+1])
        return np.exp(np.stack(output, axis=1))


def foreground_geometry(smith=None):
    """Projected overlap and shell columns for a centered equatorial ellipse."""
    cap = 40.
    nodes = 240
    spacing = 2*np.sqrt(cap/(np.pi*np.cos(INCLINATION)))/nodes
    axis = (np.arange(nodes)-(nodes-1)/2)*spacing
    east, north = np.meshgrid(axis, axis)
    major = np.cos(PA)*east-np.sin(PA)*north
    minor = np.sin(PA)*east+np.cos(PA)*north
    area = np.pi*np.cos(INCLINATION)*(major**2+(minor/np.cos(INCLINATION))**2)
    mask = area <= cap
    east, north, area = east[mask], north[mask], area[mask]
    if smith is None:
        smith = SmithShell(PROFILES)
    radius = smith.radius/(DISTANCE_PC*AU)
    scale = MSUN/((AGE_OUT-AGE_IN)*YEAR*smith.vmax*smith.radius*(1+GAS_TO_DUST))

    def column(e, n):
        _, result = trace(e/radius, n/radius, INCLINATION, PA, *smith.geometry,
                          np.ones(1), np.zeros(1), np.zeros((2, 2, 1, 1)),
                          np.array([0., 1.]), 42, 112, z_min=0.)
        return result*scale

    dust_column = column(east, north)
    areas = np.geomspace(.15, cap, 150)
    regions = [np.ones(len(east), dtype=bool)]
    aperture_areas = []
    xy = np.column_stack((east, north))
    for polygon in APERTURES:
        sides = polygon[[1, 3]]-polygon[0]
        uv = (xy-polygon[0]) @ np.linalg.inv(sides)
        regions.append(np.all((uv >= 0.) & (uv <= 1.), axis=1))
        aperture_areas.append(abs(np.linalg.det(sides)))
    overlaps = []
    columns = []
    for region in regions:
        overlap = np.zeros(len(areas))
        representative = np.zeros((len(areas), 5))
        for i, a in enumerate(areas):
            present = region & (area <= a)
            overlap[i] = np.sum(present)*spacing**2
            if overlap[i] > 0.:
                representative[i] = np.quantile(dust_column[present], [.1, .3, .5, .7, .9])
        overlaps.append(overlap)
        columns.append(representative)
    overlaps[0] = areas
    angle = np.arange(24)*2*np.pi/24
    r = np.sqrt(.12/np.pi)*np.sqrt((np.arange(4)+.5)/4)
    knot = column((np.sin(PA)+r[:, None]*np.sin(angle)).ravel(),
                  (np.cos(PA)+r[:, None]*np.cos(angle)).ravel())
    return areas, np.asarray(overlaps), np.asarray(columns), aperture_areas, np.quantile(knot, [.1,.3,.5,.7,.9])


class JointModel:
    def __init__(self, emulator, optics_path, free_ridge=False, torus_warm_visible_fraction=None,
                 torus_transmit_covered=False, fit_short_iso=False):
        if torus_warm_visible_fraction is not None and not 0 <= torus_warm_visible_fraction < 1:
            raise ValueError("Visible warm torus fraction must be in [0, 1)")
        self.torus_warm_visible_fraction = torus_warm_visible_fraction
        if torus_transmit_covered and torus_warm_visible_fraction is None:
            raise ValueError("Covered transmission requires a fixed warm torus opening")
        self.torus_transmit_covered = torus_transmit_covered
        self.free_ridge = free_ridge
        self.emulator = emulator
        self.bounds = np.vstack((BOUNDS, [45., 155.])) if free_ridge else BOUNDS
        self.names = (*NAMES, "ridge_K") if free_ridge else NAMES
        self.wave = wave = emulator.wave
        self.nu = C*1e4/wave
        iso, morris, regions, _ = observations()
        self.observations = [iso, morris, *regions]
        bands = FIT_WHOLE_WAVE
        if fit_short_iso:
            additional = wave[np.searchsorted(wave, [5.1, 5.9, 8.0])]
            if np.any((additional < iso[0, 0]) | (additional > iso[-1, 0])):
                raise ValueError("Additional short-wavelength bands must lie within the ISO data")
            bands = np.union1d(bands, additional)
        self.data = [np.r_[interpolate(bands[bands <= 150.], *iso.T),
                          interpolate(bands[bands > 150.], *morris.T)], *[x[:, 1] for x in regions]]
        self.indices = [np.searchsorted(wave, x) for x in
                        (bands, *[np.maximum(r[:,0], 4.8) for r in regions])]
        # Add held-out emulation discrepancies in quadrature with provisional data errors.
        rms = emulator.validation_rmse
        count = len(emulator.fillings)
        self.sigma = [np.hypot(SIGMA_LOG[0], rms[0, self.indices[0]])]
        for i in range(2):
            block = rms[1+i*count:1+(i+1)*count]
            self.sigma.append(np.hypot(SIGMA_LOG[i+1], np.max(block[:, self.indices[i+1]], axis=0)))
        self.at_limit = np.searchsorted(wave, 4.8)
        self.fit_columns = np.unique(np.r_[self.at_limit, *self.indices])
        self.fit_indices = [np.searchsorted(self.fit_columns, idx) for idx in self.indices]
        self.fit_limit = np.searchsorted(self.fit_columns, self.at_limit)
        self.knot_at7 = np.searchsorted(wave, 7.)
        _, _, absorptions, _ = distribution_opacity(wave, 3., 12)
        self.torus_opacity = absorptions.sum(axis=0)
        self.knot = self.brightness(600.)*(-np.expm1(-3*self.torus_opacity/self.torus_opacity[self.knot_at7]))
        iron, _ = iron_index(wave, optics_path)
        self.radii, self.weights, grain = grain_tables(wave, 8, iron)
        self.extinction = grain.sum(axis=1)
        self.geometry = foreground_geometry()
        self.Q_max = ionizing_photons(L_STAR, T_STAR)+ionizing_photons(.25*L_STAR, 30000.)
        self.EM_max = self.Q_max/CASE_B_10000K
        self.gas = self.brightness(1e4)*self.EM_max*freefree_opacity_coefficient(wave, 1e4)/AREA_PER_ARCSEC2

    def brightness(self, temperature, selected=slice(None)):
        return planck(self.nu[selected], temperature)*INTENSITY_TO_JY_ARCSEC2

    def transfer(self, extinction, column, local_mass, fraction):
        rare_ext, dense_ext = extinction if isinstance(extinction, tuple) else (extinction, extinction)
        rare_tau = (rare_ext[:, None, :]*column[:, :, None])*local_mass[:, 0, None, None]
        dense_tau = (dense_ext[:, None, :]*column[:, :, None])*local_mass[:, 1, None, None]
        rare = np.mean(np.exp(-rare_tau), axis=1)
        dense = np.mean(np.exp(-dense_tau), axis=1)
        return fraction[:, None]*rare+(1-fraction[:, None])*dense

    def torus_layers(self, z, selected=slice(None), opacity=None, *, visible=None):
        """Warm and ridge brightnesses averaged over the common torus footprint."""
        torus_area = np.exp(z[:, 8])
        absorption = self.torus_opacity[selected] if opacity is None else opacity
        tau = absorption*np.exp(z[:, 7, None])/(
            torus_area[:, None]*(1+GAS_TO_DUST)*AREA_PER_ARCSEC2/MSUN)
        ridge_tau = tau*z[:, 10, None]
        warm_tau = tau-ridge_tau
        ridge_k = z[:, len(NAMES)] if self.free_ridge else 80.
        warm = self.brightness(z[:, 9], selected)*(-np.expm1(-warm_tau))
        ridge_source = self.brightness(ridge_k, selected)
        if visible is None:
            visible = self.torus_warm_visible_fraction
        elif np.ndim(visible):
            visible = np.asarray(visible)[:,None]
        if visible is None:
            return warm*np.exp(-ridge_tau), ridge_source*(-np.expm1(-ridge_tau))
        # Preserve ridge mass by putting its column on the complementary footprint.
        covered = 1-visible
        covered_tau = ridge_tau/np.maximum(covered,np.finfo(float).tiny)
        transmission = visible
        if self.torus_transmit_covered:
            transmission = visible+covered*np.exp(-covered_tau)
        return transmission*warm, covered*ridge_source*(-np.expm1(-covered_tau))

    def foreground_extinction(self, z, selected):
        alpha, p = z[:, 3], z[:, 4]
        weight = self.weights*self.radii**(4-p[:, None])
        weight /= weight.sum(axis=1)[:, None]
        split = len(self.radii)
        return ((1-alpha[:, None])*(weight @ self.extinction[:split, selected])
                + alpha[:, None]*(weight @ self.extinction[split:, selected]))

    def spectra(self, z, shell=None, components=False, selected=slice(None)):
        if shell is None:
            shell = self.emulator.shell(z, selected)
        local_mass = np.exp(z[:, :2])
        area_grid, overlap, column, aperture_areas, knot_column = self.geometry
        torus_area = np.exp(z[:, 8])
        ext = self.foreground_extinction(z, selected)
        warm, ridge = self.torus_layers(z, selected)
        torus = warm+ridge
        knot = self.knot[selected]*np.exp(z[:, 12, None])*self.transfer(
            ext, np.broadcast_to(knot_column, (len(z), 5)), local_mass, z[:, 2])
        torus_in_aperture = []
        for i, f_index in enumerate((2, 5, 6)):
            typical_columns = np.column_stack([np.interp(torus_area, area_grid, c) for c in column[i].T])
            coverage = np.interp(torus_area, area_grid, overlap[i])
            if i:
                coverage /= aperture_areas[i-1]
            transmission = self.transfer(ext, typical_columns, local_mass, z[:, f_index])
            torus_in_aperture.append(torus*coverage[:, None]*transmission)
        torus_in_aperture = np.stack(torus_in_aperture, axis=1)
        gas = self.gas[selected]*np.exp(z[:, 11, None])
        result = shell+torus_in_aperture
        result[:, 0] += knot+gas
        return (result, shell, torus_in_aperture, knot, gas) if components else result

    def log_likelihood(self, prediction, fit_only=False):
        score = np.zeros(len(prediction))
        indices = self.fit_indices if fit_only else self.indices
        for i, (columns, values, sigma) in enumerate(zip(indices, self.data, self.sigma)):
            score -= .5*np.sum((np.log(prediction[:, i, columns]/values)/sigma)**2, axis=1)
        limit = AREA1_UPPER_LIMIT[1]
        # The reported limit is approximate; treat it as a 3-sigma censoring threshold.
        score += log_ndtr((limit-prediction[:, 1, self.fit_limit if fit_only else self.at_limit])/(limit/3.))
        return score

    def log_posterior(self, z):
        z = np.atleast_2d(z)
        valid = np.all((z >= self.bounds[:, 0]) & (z <= self.bounds[:, 1]), axis=1) & (z[:, 0] < z[:, 1])
        if self.free_ridge:
            valid &= z[:, len(NAMES)] < z[:, 9]
        score = np.full(len(z), -np.inf)
        if np.any(valid):
            x = z[valid]
            predicted = self.spectra(x, selected=self.fit_columns)
            score[valid] = self.log_likelihood(predicted, fit_only=True)-.5*(x[:, 3]/.075)**2
        return score


def physical(z):
    transformed = z.copy()
    transformed[..., ENCODED_LOGS] = np.exp(z[..., ENCODED_LOGS])
    transformed[..., 0] *= z[..., 2]
    transformed[..., 1] *= 1-z[..., 2]
    return transformed


def split_rhat(chains):
    """Rank-normalized split Rhat for independent ensemble-level summaries."""
    chains = np.asarray(chains)
    half = chains.shape[1]//2
    split = np.concatenate((chains[:, :half], chains[:, -half:]), axis=0)
    ranks = norm.ppf((rankdata(split, axis=None).reshape(split.shape)-.375)/(split.size+.25))
    within = np.var(ranks, axis=1, ddof=1).mean()
    between = half*np.var(ranks.mean(axis=1), ddof=1)
    return float(np.sqrt(((half-1)*within+between)/(half*within)))


def independence_move(bounds, pilot):
    """Learn a fixed global proposal from a separate pilot chain."""
    from sklearn.mixture import GaussianMixture

    lower, upper = bounds.T
    width = upper-lower

    def map_point(z):
        return logit(np.clip((z-lower)/width, 1e-12, 1-1e-12))

    density = GaussianMixture(n_components=12, covariance_type="full", reg_covar=.015,
                              random_state=108).fit(map_point(pilot[::max(1, len(pilot)//8000)]))
    cholesky = np.linalg.cholesky(density.covariances_)

    def log_proposal(s):
        jacobian = np.sum(np.logaddexp(0., s)+np.logaddexp(0., -s)-np.log(width), axis=1)
        return density.score_samples(s)+jacobian

    def propose(current, random):
        points = random.choice(len(density.weights_), size=len(current), p=density.weights_)
        draws = density.means_[points]+np.einsum(
            "bij,bj->bi", cholesky[points], random.randn(*current.shape))
        proposal = lower+width*expit(draws)
        return proposal, log_proposal(map_point(current))-log_proposal(draws)

    return emcee.moves.MHMove(propose)


def sample(model, steps, seed, pilot=None):
    rng = np.random.default_rng(seed)

    def minimize(points):
        scores = model.log_posterior(np.atleast_2d(points.T))
        return np.where(np.isfinite(scores), -scores, 1e10)

    if pilot is None:
        optimum = differential_evolution(minimize, model.bounds, seed=seed, popsize=10, maxiter=120,
                                         vectorized=True, updating="deferred", polish=False)
    ndim = len(model.bounds)
    walkers = 64
    ensembles = []
    moves = [(emcee.moves.StretchMove(), .52), (emcee.moves.DEMove(), .24)]
    if pilot is not None:
        moves.append((independence_move(model.bounds, pilot), .24))
    for i in range(3):
        starting = []
        if pilot is None:
            while len(starting) < walkers:
                proposal = optimum.x+rng.normal(size=(walkers, ndim))*(.04+.025*i)*np.ptp(model.bounds, axis=1)
                starting.extend(proposal[np.isfinite(model.log_posterior(proposal))])
        else:
            starting = pilot[rng.choice(len(pilot), walkers, replace=False)]
        sampler = emcee.EnsembleSampler(walkers, ndim, model.log_posterior, vectorize=True,
                                        moves=moves)
        sampler.random_state = np.random.RandomState(seed+i+100).get_state()
        sampler.run_mcmc(np.asarray(starting[:walkers]), steps)
        ensembles.append((sampler.get_chain(), sampler.get_log_prob(), sampler.acceptance_fraction))
        print(f"Ensemble {i+1}: acceptance {sampler.acceptance_fraction.mean():.3f}", flush=True)
    return tuple(np.stack([ensemble[i] for ensemble in ensembles]) for i in range(3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--steps", type=int, default=3600)
    parser.add_argument("--free-ridge", action="store_true")
    parser.add_argument("--seed", type=int, default=8031)
    parser.add_argument("--adapt-from-pilot", action="store_true",
                        help="Use the currently saved chain to learn a fixed independence proposal")
    args = parser.parse_args()
    with np.load(args.directory/"shell_library.npz") as data:
        emulator = ShellEmulator(data)
    model = JointModel(emulator, args.directory, args.free_ridge)
    prefix = "free_ridge" if args.free_ridge else "fixed_ridge"
    pilot = None
    if args.adapt_from_pilot:
        with np.load(args.directory/f"{prefix}_chain.npz") as saved:
            pilot = saved["chain"][:, int(saved["burn"]):].reshape(-1, len(model.names))
    print("Held-out absolute log spectrum errors, median and 90th percentile "
          f"across output coordinates: {np.median(emulator.validation_median):.3f}, "
          f"{np.median(emulator.validation_90):.3f}", flush=True)
    chain, probability, acceptance = sample(model, args.steps, args.seed, pilot)
    burn = args.steps//2
    z = chain[:, burn:]
    logp = probability[:, burn:]
    samples = physical(z)
    rhat = {}
    autocorrelation = {}
    for i, name in enumerate(model.names):
        rhat[name] = split_rhat(samples[..., i].mean(axis=2))
        autocorrelation[name] = float(max(emcee.autocorr.integrated_time(rep[..., i], tol=0).item()
                                         for rep in samples))
    flat = z.reshape(-1, z.shape[-1])
    map_z = flat[np.argmax(logp)]
    rng = np.random.default_rng(args.seed+20)
    predictive_z = flat[rng.choice(len(flat), 1800, replace=False)]
    predictive = model.spectra(predictive_z)
    comp = model.spectra(map_z[None], components=True)
    percentiles = np.quantile(predictive, [.05, .16, .50, .84, .95], axis=0)
    parameter_percentiles = np.quantile(physical(flat), [.05, .16, .50, .84, .95], axis=0).T
    np.savez_compressed(args.directory/f"{prefix}_chain.npz", chain=chain, log_probability=probability,
                        burn=burn, names=model.names, map_z=map_z, predictive_z=predictive_z)
    np.savez_compressed(args.directory/f"{prefix}_predictive.npz", wave=model.wave, percentiles=percentiles,
                        map_total=comp[0][0], map_shell=comp[1][0], map_torus=comp[2][0],
                        map_knot=comp[3][0], map_gas=comp[4][0])
    summary = {
        "parameter_quantiles_05_16_50_84_95": dict(zip(model.names, parameter_percentiles.tolist())),
        "map": dict(zip(model.names, physical(map_z).tolist())), "rank_split_rhat_ensemble_means": rhat,
        "max_autocorrelation_time_by_parameter": autocorrelation,
        "mean_acceptance": acceptance.mean(axis=1).tolist(), "steps": args.steps, "burn": burn,
        "pilot_independence_proposal": args.adapt_from_pilot,
        "Q_cap_per_second": model.Q_max, "EM_cap_cm_minus3": model.EM_max,
        "effective_sigma_log_at_fit_wavelengths": [s.tolist() for s in model.sigma],
        "emulator_validation_log_RMS_median": float(np.median(emulator.validation_rmse)),
        "emulator_validation_log_RMS_max": float(np.max(emulator.validation_rmse)),
        "emulator_kernel_lengths": emulator.length.tolist(),
        "provisional_data_sigma_log": SIGMA_LOG,
    }
    (args.directory/f"{prefix}_summary.json").write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    main()
