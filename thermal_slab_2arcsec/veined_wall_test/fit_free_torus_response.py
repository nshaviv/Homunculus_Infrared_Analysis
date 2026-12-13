"""Build a reusable foreground-transfer emulator for the variable torus footprint."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from scipy.stats import qmc

from sample_model3 import (HERE, ShellEmulator, add_trial_torus, equilibrium_patch_geometry,
                           forward, observed_10_profile)
from torus_area_response import LOG_AREA, area_geometry, area_response, interpolate_area


TORUS_LOW = np.array([LOG_AREA[0],150.,30.,.10])
TORUS_HIGH = np.array([LOG_AREA[-1],450.,220.,1.])


def trace_task(task):
    wall,steps,areas = task
    return forward((wall,steps,True,None,True),screen_areas=areas)


def foreground_features(wall):
    """Describe the near-side screen by its actual column and branch geometry."""
    f,d,log_eta,c1,c2,log_s1,log_s2,log_mass = wall.T
    # These cover the small geometric variation in approximate effective
    # column; independent transfer checks include the actual aperture weights.
    mean_cover = .966*f+.016*c1+.018*c2
    outside = 1-(.016*np.expm1(log_s1)+.018*np.expm1(log_s2))/.966
    log_column = log_mass+np.log(outside)-np.log1p(mean_cover*d*np.expm1(log_eta))
    return np.column_stack((f,d,log_eta,log_column))


def shape_residuals(model,delta):
    """Apply exactly the fitted nuisance amplitudes to the validation residuals."""
    result = delta.copy()
    n = len(model.profile_centers)
    use10,_,cov10 = observed_10_profile(model)
    whiten10 = np.linalg.solve(np.linalg.cholesky(cov10),np.eye(use10.sum()))
    for part,use,whiten in ((result[:,-2*n:-n],slice(None),model.whiten),
                             (result[:,-n:],use10,whiten10)):
        unit = whiten.sum(axis=1)
        offset = ((part[:,use]@whiten.T)@unit)/(unit@unit)
        part -= offset[:,None]
    return result


def free_torus_predictor(model,reference,points,n_train,norm,wall_emulator,workers,steps):
    wall = points[:,:8]
    checkpoint = HERE/"model3_full_penetration_torus_area_response.npz"
    geometry = tuple(LOG_AREA)
    if checkpoint.exists():
        with np.load(checkpoint) as saved:
            np.testing.assert_array_equal(saved["wall"],wall)
            np.testing.assert_array_equal(saved["log_area"],LOG_AREA)
            response = saved["response"]
    else:
        area_geometry(geometry)
        equilibrium_patch_geometry()
        responses = []
        with ProcessPoolExecutor(max_workers=min(workers,6),mp_context=get_context("fork")) as pool:
            for item in pool.map(trace_task,[(x,steps,geometry) for x in wall],chunksize=4):
                responses.append(item)
                if len(responses) % 64 == 0 or len(responses) == len(wall):
                    print(f"Oval foreground transfer {len(responses)}/{len(wall)}",flush=True)
        response = np.asarray(responses)
        np.savez_compressed(checkpoint,wall=wall,log_area=LOG_AREA,response=response)

    # Normalize by the unobscured observable, including the footprint and
    # PSF. Interpolate a root of transmission to resolve deep foregrounds.
    power = .25
    wavelengths = model.wave[model.indices[0]]
    clear = area_response(LOG_AREA,wavelengths,lambda x,y: np.ones((len(x),len(wavelengths)+2)))
    unattenuated = np.maximum(clear,np.exp(LOG_AREA)[:,None]*1e-6)
    scaled = np.clip(response/unattenuated,0.,1.)**power
    shapes = scaled.shape
    inputs = foreground_features(wall)
    emu = ShellEmulator(dict(
        points=inputs,log_spectra=scaled.reshape(len(wall),1,-1),n_train=n_train,
        wave=np.arange(shapes[1]*shapes[2]),regional_fillings=[],
        input_low=inputs[:n_train].min(axis=0),input_high=inputs[:n_train].max(axis=0),
        input_columns=np.arange(inputs.shape[1])),max_log_length=2.5)

    def screen_predict(wall_params, log_area):
        # Evaluate only the two area slices needed for each proposal.
        normalized = (foreground_features(wall_params)-emu.input_low)/(emu.input_high-emu.input_low)
        coeff = emu.kernel(normalized,emu.training,emu.length)@emu.weights
        center = emu.center.reshape(shapes[1:])
        modes = emu.modes.reshape(len(emu.modes),*shapes[1:]).transpose(1,0,2)
        i = np.clip(np.searchsorted(LOG_AREA,log_area)-1,0,len(LOG_AREA)-2)
        f = ((log_area-LOG_AREA[i])/(LOG_AREA[i+1]-LOG_AREA[i]))[:,None]
        s0 = center[i]+np.einsum("ni,nij->nj",coeff,modes[i])
        s1 = center[i+1]+np.einsum("ni,nij->nj",coeff,modes[i+1])
        # Interpolate the physical response (area times mean transmission).
        return ((1-f)*np.clip(s0,0.,1.)**(1./power)*unattenuated[i]
                +f*np.clip(s1,0.,1.)**(1./power)*unattenuated[i+1])

    def predict(x):
        coords = norm(x[:,:9])
        return add_trial_torus(
            model,reference,wall_emulator(coords),x[:,8],torus=x[:,9:],
            response=screen_predict(x[:,:8],x[:,9]))

    # Compare to fresh footprints at off-grid areas for wall holdouts. Use
    # the direct wall emission already saved for these same rows.
    held = points[n_train:]
    torus = qmc.scale(qmc.LatinHypercube(4,seed=622).random(len(held)),TORUS_LOW,TORUS_HIGH)
    torus[:,1] = np.maximum(torus[:,1],torus[:,2]+1.)
    check = np.column_stack((held,torus))
    with np.load(HERE/"model3_full_penetration.library.npz") as saved:
        np.testing.assert_array_equal(saved["points"][n_train:],held)
        wall_direct = saved["outputs"][n_train:]
    # Use a shared off-grid set, avoiding recomputation of projection kernels
    # for every validation row.
    midway = .5*(LOG_AREA[:-1]+LOG_AREA[1:])
    i = np.searchsorted(LOG_AREA,torus[:,0]).clip(1,len(LOG_AREA)-1)-1
    check[:,9] = midway[i]
    midpoint_cache = HERE/"model3_full_penetration_torus_area_holdout.npz"
    if midpoint_cache.exists():
        with np.load(midpoint_cache) as saved:
            np.testing.assert_array_equal(saved["wall"],held[:,:8])
            np.testing.assert_array_equal(saved["log_area"],midway)
            direct_grid = saved["response"]
    else:
        area_geometry(tuple(midway))
        with ProcessPoolExecutor(max_workers=min(workers,6),mp_context=get_context("fork")) as pool:
            direct_grid = np.asarray(list(pool.map(
                trace_task,[(x,steps,tuple(midway)) for x in held[:,:8]],chunksize=4)))
        np.savez_compressed(midpoint_cache,wall=held[:,:8],log_area=midway,response=direct_grid)
    direct = add_trial_torus(model,reference,wall_direct,check[:,8],torus=check[:,9:],
                            response=direct_grid[np.arange(len(i)),i])
    approx = predict(check)
    difference = approx-direct
    rms = np.sqrt(np.mean(shape_residuals(model,difference)**2,axis=0))
    interpolation = interpolate_area(response[n_train:],check[:,9])
    area_only = add_trial_torus(model,reference,wall_direct,check[:,8],torus=check[:,9:],
                                response=interpolation)
    wall_only = add_trial_torus(model,reference,wall_emulator(norm(held)),check[:,8],
                                torus=check[:,9:],response=direct_grid[np.arange(len(i)),i])
    screen_only = add_trial_torus(model,reference,wall_direct,check[:,8],torus=check[:,9:],
                                  response=screen_predict(held[:,:8],check[:,9]))
    print(f"Free-torus off-grid holdout max log RMS after profiling amplitudes: {rms.max():.4f}; "
          f"footprint interpolation alone: {np.sqrt(np.mean((area_only-direct)**2,axis=0)).max():.4f}",
          flush=True)
    for label,result in (("wall",wall_only),("screen",screen_only)):
        delta = result-direct
        i,j = np.unravel_index(np.abs(delta).argmax(),delta.shape)
        print(f"Free-torus {label} only: max log RMS {np.sqrt(np.mean(delta**2,axis=0)).max():.4f}, "
              f"largest residual {delta[i,j]:.3f} in holdout {i}, channel {j}",flush=True)
    n_profile = len(model.profile_centers)
    for wavelength,delta in zip((18.,10.3),np.split((approx-direct)[:,-2*n_profile:],2,axis=1)):
        centered = delta-delta.mean(axis=1,keepdims=True)
        print(f"Free-torus {wavelength:g} μm shape-only holdout max log RMS: "
              f"{np.sqrt(np.mean(centered**2,axis=0)).max():.4f}",flush=True)

    with np.load(HERE/"model3_full_penetration_fresh_short_holdout.npz") as saved:
        independent_wall,independent_output = saved["points"],saved["outputs"]
    independent_torus = qmc.scale(
        qmc.LatinHypercube(4,seed=625).random(len(independent_wall)),TORUS_LOW,TORUS_HIGH)
    independent_torus[:,1] = np.maximum(independent_torus[:,1],independent_torus[:,2]+1.)
    slot = np.searchsorted(LOG_AREA,independent_torus[:,0]).clip(1,len(LOG_AREA)-1)-1
    independent_torus[:,0] = midway[slot]
    independent_cache = HERE/"model3_full_penetration_torus_area_independent.npz"
    if independent_cache.exists():
        with np.load(independent_cache) as saved:
            np.testing.assert_array_equal(saved["wall"],independent_wall)
            independent_response = saved["response"]
    else:
        with ProcessPoolExecutor(max_workers=min(workers,6),mp_context=get_context("fork")) as pool:
            independent_response = np.asarray(list(pool.map(
                trace_task,[(x[:8],steps,tuple(midway)) for x in independent_wall],chunksize=4)))
        np.savez_compressed(independent_cache,wall=independent_wall,response=independent_response)
    independent_direct = add_trial_torus(
        model,reference,independent_output,independent_wall[:,8],torus=independent_torus,
        response=independent_response[np.arange(len(slot)),slot])
    independent_error = predict(np.column_stack((independent_wall,independent_torus)))-independent_direct
    independent_rms = np.sqrt(np.mean(shape_residuals(model,independent_error)**2,axis=0))
    count = len(model.data[0])
    edges = (0,count,count+6,len(independent_rms)-2*n_profile,len(independent_rms)-n_profile,len(independent_rms))
    print(f"Free-torus independent max log RMS after profiling amplitudes: {independent_rms.max():.4f} "
          f"(before: {np.sqrt(np.mean(independent_error**2,axis=0)).max():.4f}); "
          f"by block: {[round(independent_rms[a:b].max(),4) for a,b in zip(edges,edges[1:])]}",flush=True)
    rms = np.maximum(rms,independent_rms)

    def direct_predict(params,base):
        areas = tuple(params[:,9])
        with ProcessPoolExecutor(max_workers=min(workers,4),mp_context=get_context("fork")) as pool:
            area_geometry(areas)
            values = list(pool.map(trace_task,[(x[:8],128,areas) for x in params]))
        response_at_area = np.asarray(values)[np.arange(len(params)),np.arange(len(params))]
        return add_trial_torus(model,reference,base,params[:,8],torus=params[:,9:],
                               response=response_at_area)

    return predict,rms,direct_predict,TORUS_LOW,TORUS_HIGH
