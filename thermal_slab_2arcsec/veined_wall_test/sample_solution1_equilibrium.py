"""Refit Solution 1 with an Area 1 dust column in radiative equilibrium."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from functools import lru_cache
from io import StringIO
import json
from multiprocessing import get_context

import numpy as np
from scipy.stats import qmc

from sample_model3 import (DEPTH, DISTANCE_PC, GAS_TO_DUST, INTENSITY_TO_JY_ARCSEC2,
                           L_STAR, MSUN, AGE_IN, AGE_OUT, YEAR, aperture_index, setup, transport)
from fit_major_axis_profile import MajorAxisModel
from fit_two_phase_mcmc import sample, split_rhat
from sample_lobe_grain_cutoffs import LIBRARY, OUTPUT, MCMC, ShellEmulator
from model_two_phase_shell import grain_tables, iron_index
from solve_slab import AU


SHELL_LIBRARY = LIBRARY.parent.with_name("two_phase_cutoffs_fe20_p6")/LIBRARY.name
REFERENCE = OUTPUT.with_name(f"{OUTPUT.name}_weights_1_2_2_major_axis_fe20_p6_patch250")
STEM = OUTPUT.with_name(f"{OUTPUT.name}_weights_1_2_2_major_axis_equilibrium")
INPUT = np.array([0, 1, 2, 3, 4, 13, 14, 17])
TEMPERATURE = 16


@lru_cache(maxsize=2)
def geometry(extra_wave=None):
    archived, _, _, _, _, _, _, _, shell, lat, view, area, *_, regions, _, _, _, _, _, _ = setup()
    wave = np.unique(np.r_[archived.wave, archived.band_wave, 10.3])
    if extra_wave is not None:
        wave = np.union1d(wave,extra_wave)
    heating = np.union1d(wave, np.geomspace(.025, 1000., 180))[::-1]
    selected = len(heating)-1-np.searchsorted(heating[::-1], wave)
    table, _ = iron_index(heating, MCMC)
    x,y,q = regions[1]
    # Area 1 crosses a range of Smith shell latitudes. Use the projected
    # inner face to define the reference normal column for tau(10.3 μm).
    azimuth = np.linspace(0., 2*np.pi, 4096, endpoint=False)
    from model_homunculus import INCLINATION, PA
    axis = np.array([np.sin(INCLINATION)*np.sin(PA), np.sin(INCLINATION)*np.cos(PA)])
    side = np.array([np.cos(PA), -np.sin(PA)])
    signed = np.r_[lat,-lat]
    position = (np.sin(signed[:,None,None])*axis+np.cos(signed[:,None,None])*(
        np.cos(azimuth)[None,:,None]*side+np.sin(azimuth)[None,:,None]*axis/np.tan(INCLINATION)))
    radius,_,column = shell.slabs(lat)
    pos = position*np.tile(radius,2)[:,None,None]/(DISTANCE_PC*AU)
    fraction = (aperture_index(*pos.reshape(-1,2).T).reshape(2,len(lat),len(azimuth)) == 1).mean(axis=(0,2))
    normal_column = np.average(column, weights=area*fraction)
    return shell,lat,view,area,wave,heating,selected,table,normal_column,(x,y,q)


def direct(point, extra_wave=None):
    log_rare, log_dense, fraction, iron, slope, log_cap_rare, log_cap_dense, log_tau = point
    shell,lat,view,area,wave,heating,selected,table,normal_column,(x,y,q) = geometry(extra_wave)
    parts = []
    for cap in np.r_[np.exp([log_cap_rare,log_cap_dense]),5.]:
        size,weight,optics = grain_tables(heating,12,table,cap)
        weight *= size**(4-slope)
        weight /= weight.sum()
        abundance = np.r_[(1-iron)*weight,iron*weight]
        parts.append(optics*abundance[:,None,None])
    parts = np.array(parts)
    ka,ks = parts.sum(axis=1).transpose(1,0,2)
    patch_mass = (1+GAS_TO_DUST)*np.exp(log_tau)/(ka[2,selected[np.searchsorted(wave,10.3)]]*normal_column)
    with redirect_stdout(StringIO()):
        from model_homunculus import solve_models
        _,_,source,_,_,_,qa = solve_models(
            shell,lat,heating,ka,ks,selected,DEPTH,48,np.r_[np.exp(point[:2]),patch_mass],1.,
            view,area,2e-4,parts[:,:,0],secondary_luminosity=.25*L_STAR,
            phase_covering=[fraction,1-fraction,0.])
    np.testing.assert_allclose(qa["mixed_global_escape_fraction_of_lstar"],1.,atol=.003)
    assert qa["max_relative_local_equilibrium_residual"] < 2.1e-8
    radius = shell.radius/(DISTANCE_PC*AU)
    scale = patch_mass*MSUN/((AGE_OUT-AGE_IN)*YEAR*shell.vmax*shell.radius*(1+GAS_TO_DUST))
    patch = transport(x/radius,y/radius,*shell.geometry,np.repeat(source[...,2:],2,axis=-1),
                      (ka+ks)[2,selected],scale,np.zeros(len(x)),.5,1.,96)
    return np.log(INTENSITY_TO_JY_ARCSEC2*(patch*q).sum(axis=0))


class Solution1Patch(MajorAxisModel):
    def __init__(self, shell, patch):
        super().__init__(shell,profile_library=SHELL_LIBRARY.with_name("major_axis_library.npz"))
        self.patch = patch
        self.bounds[-1] = self.log_tau_bounds

    def face(self, z, wave, opacity):
        selected = np.searchsorted(self.patch.wave,wave)
        np.testing.assert_array_equal(self.patch.wave[selected],wave)
        return np.exp(self.patch.log_grid(z[:,INPUT],selected)[:,0])


class Fit:
    def __init__(self, physical):
        self.physical = physical
        self.bounds = np.delete(physical.bounds,TEMPERATURE,axis=0)
        self.names = tuple(name for name in physical.names if name != "exposed_T_K")

    def log_posterior(self, z):
        # At the encoding reference of 250 K, the last coordinate is log tau.
        # The patch spectrum comes from the transfer solve; 250 K is not used as a dust temperature.
        return self.physical.log_posterior(np.insert(z,TEMPERATURE,250.,axis=-1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=9)
    parser.add_argument("--train",type=int,default=240)
    parser.add_argument("--validation",type=int,default=48)
    parser.add_argument("--steps",type=int,default=26000)
    parser.add_argument("--check-only",action="store_true")
    args = parser.parse_args()
    shell,lat,view,area,wave,*_ = geometry()
    with np.load(REFERENCE.with_suffix(".npz")) as archive:
        retained = archive["retained_z"].reshape(-1,18)
    seed = 49170
    rng = np.random.default_rng(seed)
    with np.load(SHELL_LIBRARY) as archive:
        lo,hi = archive["input_low"],archive["input_high"]
        points = archive["points"]
        n_old = int(archive["n_train"])
    tau_lo,tau_hi = np.log([1e-4,.3])
    def design(n, existing, design_seed):
        standard = existing[rng.choice(len(existing),n//2,replace=False)]
        draws = retained[rng.choice(len(retained),n-len(standard),replace=False)][:,INPUT[:-1]]
        unit = qmc.LatinHypercube(1,seed=design_seed).random(n)[:,0]
        tau = tau_lo+(tau_hi-tau_lo)*unit
        # The old fit concentrates above tau≈.04; reserve dense support there.
        tau[len(standard):] = np.log(.03)+(tau_hi-np.log(.03))*unit[len(standard):]
        return np.column_stack((np.vstack((standard,draws)),tau))
    chosen = np.vstack((design(args.train,points[:n_old],561),
                        design(args.validation,points[n_old:],562)))
    if args.check_only:
        checks = np.repeat(chosen[-1:],2,axis=0)
        checks[:,-1] = np.log([.01,.12])
        curves = np.exp(np.array([direct(p) for p in checks]))
        assert np.all(np.isfinite(curves)) and np.max(abs(np.log(curves[1]/curves[0]))) > .05
        print("Solution 1 patch direct checks passed", curves[:,np.searchsorted(wave,10.3)],flush=True)
        return
    library = STEM.with_name(f"{STEM.name}_{args.train}_{args.validation}.library.npz")
    if library.exists():
        with np.load(library) as archive:
            np.testing.assert_array_equal(archive["points"],chosen)
    else:
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context("fork")) as executor:
            log_flux = []
            for flux in executor.map(direct,chosen):
                log_flux.append(flux)
                if len(log_flux)%8 == 0 or len(log_flux) == len(chosen):
                    print(f"Solution 1 equilibrium patch {len(log_flux)}/{len(chosen)}",flush=True)
        np.savez_compressed(library,points=chosen,log_spectra=np.asarray(log_flux)[:,None,:],
                            wave=wave,regional_fillings=[],n_train=args.train,
                            input_low=np.r_[lo,tau_lo],input_high=np.r_[hi,tau_hi],input_columns=INPUT)
    with np.load(library) as a, np.load(SHELL_LIBRARY) as b:
        patch = ShellEmulator(a)
        model = Fit(Solution1Patch(ShellEmulator(b),patch))
    rms = patch.validation_rmse[0,np.searchsorted(wave,model.physical.band_wave)]
    print("Area 1 patch holdout RMS median/max:",np.median(rms),max(rms),flush=True)
    if max(rms) > .15:
        raise RuntimeError("Patch transfer needs a denser library before sampling")
    initial = retained[rng.choice(len(retained),4000,replace=False)].copy()
    initial[:,-1] = model.physical.log_tau(initial)
    initial = np.delete(initial,TEMPERATURE,axis=1)
    initial = np.concatenate([z[np.isfinite(model.log_posterior(z))] for z in np.array_split(initial,40)])
    pilot,_,_ = sample(model,4500,seed,initial)
    chain,lp,acceptance = sample(model,args.steps,seed+1,pilot[:,2250:].reshape(-1,len(model.names)))
    chain,lp = chain[:,args.steps//2:],lp[:,args.steps//2:]
    values = np.delete(model.physical.to_physical(np.insert(chain,TEMPERATURE,250.,axis=-1)),
                       TEMPERATURE,axis=-1)
    q = [.16,.5,.84]
    summary = dict(parameters=model.names, quantiles=q, parameter_quantiles={
        name: np.quantile(values[...,i],q).tolist() for i,name in enumerate(model.names)},
        ensemble_mean_rank_split_rhat={name:split_rhat(values[...,i].mean(axis=2))
                                       for i,name in enumerate(model.names)},
        mean_acceptance=acceptance.mean(axis=1).tolist(), holdout_rms_max=float(max(rms)))
    np.savez_compressed(STEM.with_suffix(".npz"),retained_z=chain, log_probability=lp,physical=values)
    STEM.with_suffix(".json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == "__main__":
    main()
