"""Fixed-wall comparison of Optimal 1 with a compact oval and a dusty annulus."""

import json
import os

import numpy as np
from scipy.optimize import differential_evolution
from scipy.special import log_ndtr

from fit_free_torus_response import trace_task
from fit_two_phase_mcmc import AREA_PER_ARCSEC2, NAMES
from sample_model3 import AREA1_UPPER_LIMIT, GAS_TO_DUST, HERE, MSUN, forward, observed_10_profile, setup
from torus_area_response import LOG_AREA


STEM = HERE/"model3d_equilibrium_free_masses_full_penetration_free_torus"
OUTPUT = HERE/"compact_torus_waist_test.json"
COMPACT_CAP = 15.


def make_model():
    with np.load(STEM.with_suffix(".npz")) as archive:
        best = archive["check_points"][0]
    baseline = json.loads(STEM.with_suffix(".json").read_text())
    model, reference, *_ = setup()
    n_whole = len(model.data[0])
    n_profile = len(model.profile_centers)
    obs = np.log(np.r_[model.data[0],1.,model.data[1],model.data[2]])
    sigma = np.r_[model.sigma[0],1.,model.sigma[1]/np.sqrt(2),model.sigma[2]/np.sqrt(2)]
    use10, obs10, cov10 = observed_10_profile(model)
    rms10 = np.asarray(baseline["holdout_log_rms"])[-n_profile:][use10]
    white10 = np.linalg.solve(np.linalg.cholesky(cov10+np.diag(rms10**2)),np.eye(use10.sum()))
    waves = np.r_[model.indices[0],model.selected18,np.searchsorted(model.wave,10.3)]
    shell = model.shell_parameters(reference)
    opacity = model.mixture(shell,model.torus_indices)[0,waves]
    wall = best[:8]
    base = np.exp(forward((wall,128,True,None,True))[:len(obs)+2*n_profile])
    grid = np.linspace(*LOG_AREA[[0,-1]],81)
    screen_grid = trace_task((wall,128,tuple(grid)))

    def screen(log_area):
        slot = np.searchsorted(grid,log_area).clip(1,len(grid)-1)-1
        fraction = ((log_area-grid[slot])/(grid[slot+1]-grid[slot]))[:,None]
        return screen_grid[slot]+fraction*(screen_grid[slot+1]-screen_grid[slot])

    def insert(brightness, transfer):
        flux = np.zeros((len(brightness),len(base)))
        flux[:,:n_whole] = brightness[:,:n_whole]*transfer[:,:n_whole]
        flux[:,-2*n_profile:] = np.repeat(brightness[:,-2:],n_profile,axis=1)*transfer[:,n_whole:]
        return flux

    def torus(mass, area, warm, ridge, opening, transfer):
        settings = np.repeat(shell,len(mass),axis=0)
        settings[:,[7,8,9,len(NAMES)]] = np.column_stack((np.log(mass),area,warm,ridge))
        layers = model.torus_layers(settings,waves,visible=opening)
        return insert(sum(layers),transfer)

    def predict(params, budget, exact=None, ridge_max=220.):
        total_fraction, torus_fraction, area, width, warm, ridge_fraction, opening, waist_k = params.T
        total = total_fraction*budget
        compact_mass = torus_fraction*total
        waist_mass = total-compact_mass
        outer = np.log(np.exp(area)+width*(55.-np.exp(area)))
        ridge = 30.+ridge_fraction*(np.minimum(ridge_max,warm)-30.)
        inside, outside = (screen(area),screen(outer)) if exact is None else exact
        compact_flux = torus(compact_mass,area,warm,ridge,opening,inside)
        column = waist_mass*MSUN/((1+GAS_TO_DUST)*AREA_PER_ARCSEC2*(np.exp(outer)-np.exp(area)))
        brightness = model.brightness(waist_k,waves)*(-np.expm1(-column[:,None]*opacity))
        waist_flux = insert(brightness,np.maximum(outside-inside,0.))
        return base+compact_flux+waist_flux, compact_flux, waist_flux, (compact_mass,waist_mass,outer,ridge)

    def profiled(log_flux, data, white):
        unit = white.sum(axis=1)
        residual = (log_flux-data)@white.T
        residual -= ((residual@unit)/(unit@unit))[:,None]*unit
        return np.sum(residual**2,axis=1)

    def score(flux):
        log_flux = np.log(flux)
        spec = (log_flux[:,:len(obs)]-obs)/sigma
        spec[:,n_whole] = 0.
        limit = AREA1_UPPER_LIMIT[1]
        spec = np.sum(spec**2,axis=1)-2*log_ndtr((limit-flux[:,n_whole])/(limit/3.))
        shape18 = profiled(log_flux[:,-2*n_profile:-n_profile],np.log(model.profile_observed),model.whiten)
        shape10 = profiled(log_flux[:,-n_profile:][:,use10],obs10,white10)
        return np.column_stack((spec,shape18,shape10))

    mass, area, warm, ridge, opening = best[8:]
    baseline_transfer = trace_task((wall,128,(area,)))
    baseline_flux = base+torus(*np.array([[np.exp(mass),area,warm,ridge,opening]]).T,baseline_transfer)
    baseline_scores = score(baseline_flux)[0]
    np.testing.assert_allclose(baseline_scores,baseline["direct_map_scores"],atol=1e-6,rtol=0)
    result = dict(session=os.getenv("OPENCODE_SESSION_ID"),reference="Optimal 1",fixed_wall=wall.tolist(),
                  lobe_mass_Msun=float(np.exp(wall[7])),compact_area_cap_arcsec2=COMPACT_CAP,
                  optimal_1=dict(torus_mass_Msun=float(np.exp(mass)),area_arcsec2=float(np.exp(area)),
                                 scores=baseline_scores.tolist(),flux=baseline_flux[0].tolist()),trials=[])
    print("Optimal 1",baseline_scores,flush=True)
    return model,predict,score,result


def main():
    _,predict,score,result = make_model()
    wall = np.asarray(result["fixed_wall"])
    baseline_mass = result["optimal_1"]["torus_mass_Msun"]

    # An outer ellipse cannot overlap either spectroscopic aperture. The
    # minimum width keeps the second component distinct from the inner oval.
    bounds = [(0.01,1.),(0.001,0.999),(0.,np.log(COMPACT_CAP)),(.1,1.),
              (150.,450.),(0.,.999),(.1,1.),(40.,150.)]
    for budget in (10.,15.,20.,25.,baseline_mass,40.):
        def objective(params):
            return score(predict(params.T,budget)[0]).sum(axis=1)

        fits = [differential_evolution(objective,bounds,seed=seed,vectorized=True,
                                       updating="deferred",popsize=18,maxiter=400,tol=1e-7,polish=False)
                for seed in (516,840)]
        fit = min(fits,key=lambda trial:trial.fun)
        params = fit.x[None]
        compact_area = params[0,2]
        compact_mass, waist_mass, outer, ridge = predict(params,budget)[3]
        transfer = trace_task((wall,128,(compact_area,outer[0])))
        flux, compact_flux, waist_flux, _ = predict(params,budget,(transfer[:1],transfer[1:]))
        trial = dict(mass_budget_Msun=budget,torus_mass_Msun=float(compact_mass[0]),
                     waist_mass_Msun=float(waist_mass[0]),torus_area_arcsec2=float(np.exp(compact_area)),
                     outer_area_arcsec2=float(np.exp(outer[0])),torus_warm_K=float(params[0,4]),
                     torus_ridge_K=float(ridge[0]),unobscured_fraction=float(params[0,6]),
                     waist_K=float(params[0,7]),scores=score(flux)[0].tolist(),
                     interpolated_objectives=[float(trial.fun) for trial in fits],
                     flux=flux[0].tolist(),compact_flux=compact_flux[0].tolist(),waist_flux=waist_flux[0].tolist())
        result["trials"].append(trial)
        print({k:v for k,v in trial.items() if not k.endswith("flux")},flush=True)
        OUTPUT.write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main()
