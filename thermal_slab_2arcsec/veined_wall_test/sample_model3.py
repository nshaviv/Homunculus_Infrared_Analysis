"""Conditional equilibrium fit for a continuous wall with denser outer veins."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from functools import lru_cache
from io import StringIO
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys

import emcee
import numpy as np
from numba import njit
from scipy.interpolate import RBFInterpolator
from scipy.optimize import differential_evolution
from scipy.special import log_ndtr
from scipy.spatial import cKDTree
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from extract_homunculus_regions import APERTURES, AREA1_UPPER_LIMIT
from fit_latitude_mass_x import reference
from fit_major_axis_profile import MajorAxisModel
from fit_two_phase_mcmc import JointModel, NAMES, split_rhat
from homunculus_shell import AGE_IN, AGE_OUT, MSUN, YEAR, SmithShell, geometry as cell, interpolate, intervals
from model_homunculus import (GAS_TO_DUST, INCLINATION, INTENSITY_TO_JY_ARCSEC2, PA,
                             PROFILES, aperture, cavity_geometry, sky_grid, solve_models)
from model_two_phase_shell import grain_tables, iron_index
from sample_lobe_grain_cutoffs import LIBRARY, MCMC, ShellEmulator
from solve_slab import AU, DISTANCE_PC, L_STAR
from train_major_axis_emulator import FIT_BINS, PIXEL, geometry, project, smith_10p3_footprint

STEM = HERE/"model3_conditional"
LOW = np.array([0., .05, 0.])
HIGH = np.array([.9, .85, np.log(30.)])
LOG_MASS_LIMITS = np.log([.10,4.])
LOG_GLOBAL_MASS_BOUNDS = np.log([[1.,36.],[.15,40.]])
DEPTH = np.unique(np.r_[np.linspace(0., 1., 71), np.geomspace(1e-6, .03, 22)])


@njit
def transport(east, north, v, dv, mass, source, extinction, scale, f, edge, eta, steps,
              inner_density=1., outer_gap=1., outer_opacity=None, screen=False, latitude_opacity=None):
    """Propagate both coherent branches of each crossing, then average intensities."""
    out = np.zeros((len(east), len(extinction)))
    if screen:
        out[:,:] = 1.
    c = np.cos(INCLINATION)
    t = np.linspace(0., 1., steps+1)
    nodes = np.where(t < .5, .5*(2*t)**2.5, 1.-.5*(2*(1.-t))**2.5)
    for p in range(len(east)):
        a = np.sin(INCLINATION)*(np.sin(PA)*east[p]+np.cos(PA)*north[p])
        b2 = east[p]**2 + north[p]**2
        for left, right in intervals(b2, a, c, v, dv, 112):
            if screen:
                if right <= 0.:
                    continue
                left = max(left,0.)
            gap = out[p].copy()
            vein = gap.copy()
            for step in range(steps):
                dz = (right-left)*(nodes[step+1]-nodes[step])
                z = left+(right-left)*(nodes[step+1]+nodes[step])/2
                r, _, beta, index, speed = cell(z, b2, a, c, v)
                x = min(1., max(0., (r/speed*AGE_OUT-AGE_IN)/(AGE_OUT-AGE_IN)))
                q = min(max(np.searchsorted(DEPTH, x)-1, 0), len(DEPTH)-2)
                h = (x-DEPTH[q])/(DEPTH[q+1]-DEPTH[q])
                u = beta*(2/np.pi)*(source.shape[0]-1)
                i = min(int(u), source.shape[0]-2)
                g = u-i
                dm = scale*dz*interpolate(mass, index)/(speed*r*r)
                outer = x >= edge
                gap_factor = outer_gap if outer else inner_density
                factor = eta if outer else inner_density
                for w in range(len(extinction)):
                    opacity = outer_opacity[w] if outer and outer_opacity is not None else extinction[w]
                    if latitude_opacity is not None:
                        opacity = (1-g)*latitude_opacity[i,w]+g*latitude_opacity[i+1,w]
                    tau = dm*opacity
                    s0 = (1-g)*((1-h)*source[i,q,w,0]+h*source[i,q+1,w,0])
                    s0 += g*((1-h)*source[i+1,q,w,0]+h*source[i+1,q+1,w,0])
                    s1 = (1-g)*((1-h)*source[i,q,w,1]+h*source[i,q+1,w,1])
                    s1 += g*((1-h)*source[i+1,q,w,1]+h*source[i+1,q+1,w,1])
                    gap[w] += (s0-gap[w])*(-np.expm1(-gap_factor*tau))
                    vein[w] += (s1-vein[w])*(-np.expm1(-factor*tau))
            out[p] = (1-f[p])*gap + f[p]*vein
    return out


@lru_cache(maxsize=2)
def setup(extra_wave=None):
    with np.load(LIBRARY) as a:
        model = MajorAxisModel(ShellEmulator(a))
    task, index, physical = reference()
    z = task[1][None]
    cols = model.emulator_columns
    wave = model.wave[cols]
    if extra_wave == "native":
        wave = model.wave
    elif extra_wave is not None:
        wave = np.union1d(wave,extra_wave)
    heating = np.union1d(wave, np.geomspace(.025, 1000., 180))[::-1]
    selected = len(heating)-1-np.searchsorted(heating[::-1], wave)
    j18 = int(np.searchsorted(wave, 18.))
    assert wave[j18] == 18.
    shell = SmithShell(PROFILES)
    lat = np.linspace(0., np.pi/2, 15)
    view, area, _, _ = cavity_geometry(shell, lat, 24, 64)
    iron, _ = iron_index(heating, MCMC)
    # A common opacity isolates density structure within Model 3. The dense
    # reference cutoff is used everywhere in the lobe; compact dust is unchanged.
    sizes, q, opacities = grain_tables(heating, 12, iron, physical["dense_a_max_um"])
    q = q*sizes**(4-physical["p"]); q /= q.sum()
    fe = physical["iron"]
    weights = np.r_[(1-fe)*q, fe*q]
    parts = np.repeat((opacities*weights[:,None,None])[None], 2, axis=0)
    ka, ks = parts.sum(axis=1).transpose(1,0,2)
    (e,n), pixel, _ = sky_grid(shell, 68)
    e,n = e.ravel(), n.ravel()
    regions = [(e,n,aperture(wave,e,n)*pixel**2)]
    a,b = np.polynomial.legendre.leggauss(14)
    u,v = np.meshgrid((a+1)/2,(a+1)/2)
    for poly in APERTURES:
        e,n = (poly[0]+np.c_[u.ravel(),v.ravel()]@(poly[[1,3]]-poly[0])).T
        regions.append((e,n,np.outer(b,b).ravel()[:,None]/4))
    e,n,_,_ = geometry()
    poly = APERTURES[0]
    uv = (np.c_[e,n]-poly[0])@np.linalg.inv(poly[[1,3]]-poly[0])
    mask = np.all((uv >= 0.) & (uv <= 1.), axis=1)
    old = JointModel.spectra(model, model.shell_parameters(z), components=True)
    compact = (old[0][0]-old[1][0])[:,cols]
    fixed_profile = model.profile_components(z)[0,1]
    patch = model.face(z,wave,model.opacity[cols])[0]
    return (model,z,index,physical,wave,heating,selected,j18,shell,lat,view,area,
            weights,parts,ka,ks,regions,e,n,mask,compact,fixed_profile,patch)


def aperture_index(east, north):
    coordinates = np.column_stack((east, north))
    index = np.zeros(len(east), dtype=int)
    for i, polygon in enumerate(APERTURES, 1):
        uv = (coordinates-polygon[0]) @ np.linalg.inv(polygon[[1, 3]]-polygon[0])
        index[np.all((uv >= 0.) & (uv <= 1.), axis=1)] = i
    return index


def regional_influence(east,north):
    """Smooth, compact elliptical weights centered on the Smith apertures."""
    coordinates = np.column_stack((east,north))
    strengths = []
    for polygon in APERTURES:
        uv = (coordinates-polygon.mean(axis=0)) @ np.linalg.inv(polygon[[1,3]]-polygon[0])
        r2 = np.sum((uv/.92)**2,axis=1)
        strength = np.zeros(len(r2))
        inside = r2<1.
        strength[inside] = np.exp(-r2[inside]/(1.-r2[inside]))
        strengths.append(strength)
    local = np.column_stack(strengths)
    local /= np.maximum(local.sum(axis=1,keepdims=True),1.)
    return np.column_stack((1.-local.sum(axis=1),local))


@lru_cache(maxsize=1)
def regional_geometry():
    *_, shell, lat, view, area, weights, parts, ka, ks, regions, e, n, mask, compact, fixed, patch = setup()
    # Integrate the unmodified outer shell mass within the two projected
    # aperture cylinders. The radial coordinate is uniform in ejecta mass.
    s, w = np.polynomial.legendre.leggauss(192)
    phi = np.linspace(0., 2*np.pi, 1024, endpoint=False)
    axis = np.array([np.sin(INCLINATION)*np.sin(PA), np.sin(INCLINATION)*np.cos(PA)])
    side = np.array([np.cos(PA), -np.sin(PA)])
    xy = s[:,None,None]*axis + np.sqrt(1-s[:,None,None]**2)*(
        np.cos(phi)[None,:,None]*side + np.sin(phi)[None,:,None]*axis/np.tan(INCLINATION))
    speed = shell.velocity(np.arcsin(abs(s)))
    angular_weight = w*interpolate_mass_law(shell, s)
    radial, rw = np.polynomial.legendre.leggauss(8)
    radii = AGE_IN+(1+radial)*(AGE_OUT-AGE_IN)/2
    return aperture_index(*regions[0][:2]), aperture_index(e,n), xy, speed, angular_weight, radii, rw


def interpolate_mass_law(shell, sine_latitude):
    return shell.mass(np.arcsin(abs(sine_latitude)))


@lru_cache(maxsize=256)
def regional_weights(penetration,smooth=False):
    _, _, xy, speed, angular_weight, ages, rw = regional_geometry()
    age = AGE_OUT-(AGE_OUT-ages)*penetration
    counts = np.zeros(3)
    for a, weight in zip(age, rw):
        east, north = (xy*speed[:,None,None]*a*YEAR/(DISTANCE_PC*AU)).reshape(-1,2).T
        if smooth:
            strengths = regional_influence(east,north).reshape(*xy.shape[:2],3)
            counts += weight*np.einsum("i,ijk->k",angular_weight,strengths)
            continue
        kinds = aperture_index(east,north).reshape(xy.shape[:2])
        counts += weight*np.bincount(kinds.ravel(), weights=np.broadcast_to(
            angular_weight[:,None], kinds.shape).ravel(), minlength=3)
    return counts/counts.sum()


@lru_cache(maxsize=2)
def ring_regions(smooth=False):
    """Fraction of each folded Smith ring projected into each aperture."""
    _,_,_,_,_,_,_,_,shell,lat,_,_,*_ = setup()
    phi = np.linspace(0, 2*np.pi, 4096, endpoint=False)
    signed_lat = np.r_[lat, -lat]
    axis = np.array([np.sin(INCLINATION)*np.sin(PA), np.sin(INCLINATION)*np.cos(PA)])
    side = np.array([np.cos(PA), -np.sin(PA)])
    pos = (np.sin(signed_lat[:,None,None])*axis + np.cos(signed_lat[:,None,None])*(
        np.cos(phi)[None,:,None]*side + np.sin(phi)[None,:,None]*axis/np.tan(INCLINATION)))
    radius, _, _ = shell.slabs(lat)
    east, north = (pos*np.tile(radius,2)[:,None,None]/(DISTANCE_PC*AU)).reshape(-1,2).T
    if smooth:
        return regional_influence(east,north).reshape(2,len(lat),len(phi),3).mean(axis=(0,2))
    regions = aperture_index(east,north).reshape(2,len(lat),len(phi))
    return np.stack([(regions == i).mean(axis=(0,2)) for i in range(3)],axis=1)


def conserve_regional_mass(local, weights):
    """Set the non-aperture multiplier so the nominal global mass is fixed."""
    local,weights = np.asarray(local),np.asarray(weights)
    rest = 1.-np.sum((local-1.)*weights[1:],axis=-1)/weights[0]
    return np.concatenate((rest[...,None],local),axis=-1)


@lru_cache(maxsize=2)
def equilibrium_patch_geometry(extra_wave=None,smooth=False):
    """Project the Smith mid-wall rings onto the observed Area 1 footprint."""
    m,z,_,p,_,heating,_,_,shell,lat,_,area,*_ = setup(extra_wave)
    _,_,column = shell.slabs(lat)
    covering = z[0,-3]*ring_regions(smooth)[:,1]
    mass_weight = area*column
    iron, _ = iron_index(heating, MCMC)
    size, weight, optics = grain_tables(heating, 12, iron, 5.)
    weight *= size**(4-p["p"])
    weight /= weight.sum()
    weights = np.r_[(1-p["iron"])*weight, p["iron"]*weight]
    parts = optics*weights[:,None,None]
    absorption_10 = np.interp(10.3,heating[::-1],parts[:,0,::-1].sum(axis=0))
    # Set the normal 10.3 μm column at the mass-weighted patch latitude.
    column_reference = np.average(column, weights=area*covering)
    patch_mass = (1+GAS_TO_DUST)*np.exp(m.log_tau(z)[0])/(absorption_10*column_reference)
    return covering, mass_weight, patch_mass, weights, parts


@lru_cache(maxsize=2)
def warm_layer_dust(extra_wave=None):
    _,_,_,p,_,heating,*_ = setup(extra_wave)
    iron, _ = iron_index(heating,MCMC)
    size, weight, opacity = grain_tables(heating,12,iron,p["rare_a_max_um"])
    weight *= size**(4-p["p"])
    weight /= weight.sum()
    return opacity*np.r_[(1-p["iron"])*weight,p["iron"]*weight][:,None,None]


@lru_cache(maxsize=1)
def torus_screen_geometry():
    """Projected fixed torus footprint, sampled on the spatial model grid."""
    _,_,_,p,*_,east,north,_,_,_,_ = setup()
    major = np.cos(PA)*east-np.sin(PA)*north
    minor = np.sin(PA)*east+np.cos(PA)*north
    cos_i = np.cos(INCLINATION)
    torus = np.pi*cos_i*(major**2+(minor/cos_i)**2) <= p["torus_area"]
    if np.any(aperture_index(east[torus],north[torus]) != 0):
        raise ValueError("Fixed torus footprint intersects a fitted Smith aperture")
    return torus,p["torus_area"]/torus.sum()


def redistributed_wall(shell,lat,regional_weight,waist_deg,depletion):
    """Redistribute smooth angular column at fixed mass, using the cavity ring weights."""
    v,dv,mass = shell.geometry
    mesh = np.linspace(0.,np.pi/2,len(mass))
    waist = np.deg2rad(waist_deg)
    shoulder_width = np.deg2rad(25.)
    # Evaluate the same profile on the ray-tracing mesh and in the slab rings.
    deficit = np.cos(.5*np.pi*np.clip(mesh/waist,0.,1.))**2
    shoulder = np.sin(np.pi*np.clip((mesh-waist)/shoulder_width,0.,1.))**2
    weight = mass*np.cos(mesh)*np.interp(mesh,lat,regional_weight)
    amplitude = depletion*np.trapezoid(weight*deficit,mesh)/np.trapezoid(weight*shoulder,mesh)
    factor = 1.-depletion*deficit+amplitude*shoulder
    np.testing.assert_allclose(np.trapezoid(weight*factor,mesh),np.trapezoid(weight,mesh),rtol=1e-12)
    return (v,dv,mass*factor),np.interp(lat,mesh,factor)


def forward(task, *, screen_only=False, screen_areas=None, cavity_only=False, latitude_dust=None,
            latitude_redistribution=None,long_profile=None,short_fwhm=None,map_torus_log_area=None,
            smooth_regions=False,short_completion=None):
    params, steps, *options = task
    equilibrium_patch = bool(options and options[0])
    profile_wave = options[1] if len(options) > 1 else None
    free_lobe = len(options) > 2 and options[2]
    posterior_grid = len(options) > 3 and options[3]
    transfer_wave = "native" if posterior_grid else profile_wave
    if free_lobe:
        free_mass = float(np.exp(params[-1]))
        params = params[:-1]
    fit_mass = len(params) in (6,7)
    log_mass = params[-2:] if fit_mass else np.zeros(2)
    if fit_mass:
        params = params[:-2]
    layered = len(params) in (2,4)
    (m,z,_,p,wave,heating,sel,j,shell,lat,view,area,weights,parts,ka,ks,
     regions,e,n,mask,compact,fixed,patch) = setup(transfer_wave)
    field_long = None
    profile_psf = {}
    short_psf = {} if short_fwhm is None else {"fwhm":short_fwhm}
    short_psf["completion"] = short_completion
    if long_profile is not None:
        wavelength,footprint,fwhm = long_profile
        j = int(np.searchsorted(wave,wavelength))
        if wave[j] != wavelength:
            raise ValueError("Long-profile wavelength must be present in the transfer grid")
        field_long = np.asarray(footprint)
        profile_psf["fwhm"] = fwhm
        profile_psf["completion"] = "mirror" if short_completion is not None else None
    if layered:
        f, gap_depletion = params[:2]
        d, log_eta = .25, 0.
    else:
        f,d,log_eta = params[:3]
    regional = len(params) in (4,5)
    if smooth_regions and not (free_lobe and fit_mass and regional and equilibrium_patch and not layered):
        raise ValueError("Smooth regional weights require the unified regional wall")
    if regional:
        fractions = np.r_[f,params[-2:]]
        region_grid, sky_grid_index, *_ = regional_geometry()
        mean_covering = fractions @ regional_weights(d,smooth_regions)
        whole_covering = fractions[region_grid]
        sky_covering = fractions[sky_grid_index]
    else:
        mean_covering = f
        whole_covering = np.full(len(regions[0][0]),f)
        sky_covering = np.full(len(e),f)
        fractions = np.full(3,f)
    eta = np.exp(log_eta)
    edge = 1-d
    # Total mass weights radial volume with r^2 dr, unlike normal column.
    mass = p["rare_mass"]+p["dense_mass"]
    if free_lobe:
        reference_mass,mass = mass,free_mass
    base = mass/(1+mean_covering*d*(eta-1))
    # Equivalent masses for the reference r^-2 slab columns, not physical masses.
    u_edge = edge*AGE_OUT/(AGE_IN+(AGE_OUT-AGE_IN)*edge)
    boost = 1+(eta-1)*(1-u_edge)
    phase_covering = [1-mean_covering,mean_covering]
    dust_weights = np.repeat(weights[None],2,axis=0)
    if equilibrium_patch:
        patch_covering, mass_weight, patch_mass, patch_weights, patch_parts = equilibrium_patch_geometry(
            transfer_wave,smooth_regions)
        if free_lobe:
            patch_mass *= mass/reference_mass
        patch_fraction = np.average(patch_covering,weights=mass_weight)
        base = (mass-patch_fraction*patch_mass)/((1-patch_fraction)*(1+mean_covering*d*(eta-1)))
        np.testing.assert_allclose(base*(1-patch_fraction)*(1+mean_covering*d*(eta-1))
                                   + patch_fraction*patch_mass,mass)
        parts = np.concatenate((parts,patch_parts[None]))
        ka, ks = parts.sum(axis=1).transpose(1,0,2)
        dust_weights = np.vstack((dust_weights,patch_weights))
        phase_covering = np.c_[(1-patch_covering)*(1-mean_covering),
                               (1-patch_covering)*mean_covering,patch_covering]
        masses = np.array([base,base*boost,patch_mass])
    else:
        masses = np.array([base,base*boost])
    slab_layers = None
    inner_density, outer_gap, cool_opacity = 1., 1., None
    if layered:
        # The gap and rib redistribute only the cool-layer mass. The warm
        # inner layer carries 12% of the mass over 75% of the radial depth.
        inner_density = .12/edge
        outer_gap = .88/d*(1-gap_depletion)
        eta = (.88/d*(1+(1-mean_covering)*gap_depletion/mean_covering)
               if mean_covering > 0 else .88/d)
        if mean_covering == 0:
            outer_gap = eta
        inner_column = inner_density*u_edge
        boost = inner_column+(1-u_edge)*np.array([outer_gap,eta])
        masses[:2] = base*boost
        np.testing.assert_allclose(inner_density*edge+d*((1-mean_covering)*outer_gap+mean_covering*eta),1.)
        warm = warm_layer_dust(transfer_wave)
        cool_opacity = parts[0].sum(axis=(0,1))[sel]
        slab_layers = [(inner_column/boost[i],parts[i,:,0],ks[i]) for i in range(2)]+[None]
        parts = parts.copy()
        parts[:2] = warm
        ka,ks = parts.sum(axis=1).transpose(1,0,2)
        dust_weights = None
    patch_index = 2
    region_scales = np.ones(3)
    if fit_mass:
        areas = ring_regions(smooth_regions).copy()
        areas[:,1] -= patch_covering
        nominal = mass_weight @ areas
        mass_coefficients = (mass-patch_fraction*patch_mass)*nominal/nominal.sum()
        mass_coefficients[1] += patch_fraction*patch_mass
        region_scales = conserve_regional_mass(np.exp(log_mass),mass_coefficients)
        np.testing.assert_allclose(mass_coefficients @ region_scales,mass_coefficients.sum())
        # Maintain the parent model's azimuth-averaged cavity covering. Use
        # each aperture's own density and effective covering in the observer trace.
        phase_covering = np.column_stack(((areas[:,:,None]*[1-mean_covering,mean_covering])
                                          .reshape(len(lat),6),patch_covering))
        patch_index = 6
        branches = np.r_[np.tile([0,1],3),2]
        masses = masses[branches]*np.r_[np.repeat(region_scales,2),region_scales[1]]
        parts,ka,ks = parts[branches],ka[branches],ks[branches]
        if dust_weights is not None:
            dust_weights = dust_weights[branches]
        if slab_layers is not None:
            slab_layers = slab_layers[:2]*3+[None]
    radius = shell.radius/(DISTANCE_PC*AU)
    scale = base*MSUN/((AGE_OUT-AGE_IN)*YEAR*shell.vmax*shell.radius*(1+GAS_TO_DUST))
    wall_geometry = shell.geometry
    column_factors = 1.
    if latitude_redistribution is not None:
        if layered or not fit_mass or not equilibrium_patch:
            raise ValueError("Latitude redistribution requires the unified regional wall")
        wall_geometry,angular_factor = redistributed_wall(
            shell,lat,areas@region_scales,*latitude_redistribution)
        column_factors = np.ones((len(lat),len(masses)))
        column_factors[:,:patch_index] *= angular_factor[:,None]
    ext = (ka+ks)[0,sel]
    patch_ext = (ka+ks)[patch_index,sel] if equilibrium_patch else None
    latitude_opacity = None
    if latitude_dust is not None:
        if layered or not fit_mass or not equilibrium_patch:
            raise ValueError("Latitude-dependent dust requires the unified regional wall")
        change,alternative,alternative_weights = latitude_dust(heating,lat,p)
        mix = change[:,None,None,None,None]
        replacement = parts.copy()
        replacement[:patch_index] = alternative
        # Retain the separate exposed Area 1 patch and the original torus dust.
        parts = parts[None]*(1-mix)+replacement[None]*mix
        ka,ks = parts.sum(axis=2).transpose(2,0,1,3)
        latitude_opacity = (ka+ks)[:,0][:,sel]
        new_weights = dust_weights.copy()
        new_weights[:patch_index] = alternative_weights
        dust_weights = dust_weights[None]*(1-mix[...,0,0])+new_weights[None]*mix[...,0,0]

    def latitude_columns(indices):
        return None if latitude_opacity is None else np.ascontiguousarray(latitude_opacity[:,indices])

    def trace(x,y,s,indices,covering):
        if smooth_regions:
            return INTENSITY_TO_JY_ARCSEC2*trace_smooth(x,y,s,indices)
        distribution = aperture_index(x,y) if fit_mass else np.zeros(len(x),dtype=int)
        result = np.empty((len(x),s.shape[2]))
        for i in range(3 if fit_mass else 1):
            use = distribution == i
            if not np.any(use):
                continue
            result[use] = transport(
                 x[use]/radius,y[use]/radius,*wall_geometry,np.ascontiguousarray(s[...,2*i:2*i+2]),
                ext[indices],scale*region_scales[i],covering[use],edge,eta,steps,inner_density,outer_gap,
                 None if cool_opacity is None else cool_opacity[indices],
                 latitude_opacity=latitude_columns(indices))
        return INTENSITY_TO_JY_ARCSEC2*result
    def traced_patch(x,y,s,indices):
        patch_scale = scale * patch_mass/base*region_scales[1]
        return INTENSITY_TO_JY_ARCSEC2*transport(
            x/radius,y/radius,*shell.geometry,np.repeat(s[...,patch_index:],2,axis=-1),
             patch_ext[indices],patch_scale,np.zeros(len(x)),edge,1.,steps)
    coverages = [whole_covering,*[np.full(len(r[0]),c) for r,c in zip(regions[1:],fractions[1:])]]
    cover = z[0,-3]
    def trace_smooth(x,y,s,indices,screen=False):
        weights = regional_influence(x,y)
        weights = np.column_stack((weights,cover*weights[:,1]))
        weights[:,1] *= (1.-cover)
        combined = np.zeros((len(x),s.shape[2]))
        for i in range(4):
            use = weights[:,i]>0.
            if not use.any():
                continue
            patch_branch = i==3
            local = (scale*patch_mass/base*region_scales[1] if patch_branch else scale*region_scales[i])
            if screen:
                branch_source = s
            elif patch_branch:
                branch_source = np.repeat(s[...,patch_index:],2,axis=-1)
            else:
                branch_source = np.ascontiguousarray(s[...,2*i:2*i+2])
            branch = transport(
                x[use]/radius,y[use]/radius,*(shell.geometry if patch_branch else wall_geometry),
                branch_source,(patch_ext if patch_branch else ext)[indices],local,
                np.full(use.sum(),0. if patch_branch else fractions[i]),edge,1. if patch_branch else eta,
                steps,inner_density,outer_gap,None,screen,
                None if patch_branch else latitude_columns(indices))
            combined[use] += weights[use,i,None]*branch
        return combined

    def foreground(x,y,indices):
        empty = np.zeros((len(lat),len(DEPTH),len(indices),2))
        if smooth_regions:
            return trace_smooth(x,y,empty,indices,screen=True)
        return transport(x/radius,y/radius,*wall_geometry,empty,ext[indices],scale*region_scales[0],
                         np.full(len(x),fractions[0]),edge,eta,steps,inner_density,outer_gap,
                         None if cool_opacity is None else cool_opacity[indices],True,latitude_columns(indices))

    spatial_window = np.repeat(FIT_BINS,4) if posterior_grid else FIT_BINS
    def project_profile(image, field=None, **kwargs):
        return project(image,field,fine=posterior_grid,**kwargs)[spatial_window]

    if free_lobe:
        if screen_areas is not None:
            from torus_area_response import area_response
            spectral_indices = np.arange(len(wave)) if posterior_grid else m.sel_whole_area2[0]
            indices = np.r_[spectral_indices,j,np.searchsorted(wave,10.3)]
            return area_response(screen_areas,wave[indices[:-2]],lambda x,y:foreground(x,y,indices),
                                 fine=posterior_grid,long_profile=long_profile,short_fwhm=short_fwhm,
                                 short_completion=short_completion)
        torus_pixels,pixel_area = torus_screen_geometry()
        a = (np.empty(0,dtype=int) if screen_only else
             np.arange(len(wave)) if posterior_grid else m.sel_whole_area2[0])
        j10 = np.searchsorted(wave,10.3)
        indices = np.r_[a,j,j10]
        transmission = foreground(e[torus_pixels],n[torus_pixels],indices)
        profile_response = []
        for i,field,psf in ((-2,field_long,profile_psf),(-1,smith_10p3_footprint(),short_psf)):
            image = np.zeros_like(e)
            image[torus_pixels] = transmission[:,i]
            # project integrates with grid pixel area, so scale to the
            # continuous fitted area of the projected torus.
            grid_pixel_area = (e[1]-e[0])**2+(n[1]-n[0])**2
            profile_response.append(project_profile(image,field,**psf)*(pixel_area/grid_pixel_area))
        if screen_only:
            return np.asarray(profile_response)
        spec_response = pixel_area*np.sum(
            transmission[:,:-2]*aperture(wave[a],e[torus_pixels],n[torus_pixels]),axis=0)
        compact = np.zeros((3,len(wave)))
        compact[0] = m.gas[a if posterior_grid else m.emulator_columns]*np.exp(z[0,11])
        fixed = 0.
    with redirect_stdout(StringIO()):
        _,_,source,_,_,_,qa = solve_models(
            shell,lat,heating,ka,ks,sel,DEPTH,48,masses,1.,
            view,area,2e-4,parts[...,0,:],dust_weights,
            secondary_luminosity=.25*L_STAR,phase_covering=phase_covering,slab_layers=slab_layers,
            return_cavity=cavity_only,column_factors=column_factors)
    escape = qa["mixed_global_escape_fraction_of_lstar"]
    np.testing.assert_allclose(escape,1.,atol=.003)
    assert qa["max_relative_local_equilibrium_residual"] < 2.1e-8
    if cavity_only:
        return heating,lat,qa["cavity_outgoing_flux"]
    u = DEPTH*AGE_OUT/(AGE_IN+(AGE_OUT-AGE_IN)*DEPTH)
    for i, outer in (enumerate((outer_gap,eta)) if layered else ((1,eta),)):
        column = (inner_density*np.minimum(u,u_edge)+outer*np.maximum(0.,u-u_edge))
        column /= boost[i] if layered else boost
        proxy = AGE_IN*column/(AGE_OUT-(AGE_OUT-AGE_IN)*column)
        for branch in range(i,patch_index,2):
            for a in range(len(lat)):
                for b in range(len(wave)):
                    source[a,:,b,branch] = np.interp(proxy,DEPTH,source[a,:,b,branch])
    if profile_wave is not None:
        j = np.searchsorted(wave,profile_wave)
        section = slice(j,j+1)
        image = trace(e,n,source[:,:,section],section,sky_covering)[:,0]
        image[mask] = (1-cover)*image[mask]+cover*traced_patch(e[mask],n[mask],source[:,:,section],section)[:,0]
        return project(image)[FIT_BINS]+m.torus_profile(m.shell_parameters(z),profile_wave)[0]
    spectra = np.stack([np.sum(trace(x,y,source,slice(None),c)*q,axis=0)
                        for (x,y,q),c in zip(regions,coverages)])+compact
    image = trace(e,n,source[:,:,j:j+1],slice(j,j+1),sky_covering)[:,0]
    if equilibrium_patch:
        if not smooth_regions:
            x,y,q = regions[1]
            replacement = np.sum(traced_patch(x,y,source,slice(None))*q,axis=0)
            delta = cover*(replacement-(spectra[1]-compact[1]))
            spectra[1] += delta
            spectra[0] += m.patch_area*delta
            image[mask] = (1-cover)*image[mask]+cover*traced_patch(
                e[mask],n[mask],source[:,:,j:j+1],slice(j,j+1))[:,0]
        if not posterior_grid:
            original_patch_off = z.copy()
            original_patch_off[0,-3] = 0.
            bands = m.area1_bands(original_patch_off,spectra[1][None])[0]
    else:
        bands = m.area1_bands(z,spectra[1][None])[0]
        delta = cover*(patch-spectra[1]); spectra[0] += m.patch_area*delta
        image[mask] = (1-cover)*image[mask]+cover*patch[j]
    profile = project_profile(image,field_long,**profile_psf)+fixed
    if not posterior_grid:
        a,b = m.sel_whole_area2
        prediction = np.r_[spectra[0,a],bands,spectra[2,b],profile]
    if fit_mass:
        j10 = np.searchsorted(wave,10.3)
        assert wave[j10] == 10.3
        section = slice(j10,j10+1)
        image10 = trace(e,n,source[:,:,section],section,sky_covering)[:,0]
        if not smooth_regions:
            image10[mask] = (1-cover)*image10[mask]+cover*traced_patch(
                e[mask],n[mask],source[:,:,section],section)[:,0]
        if map_torus_log_area is not None:
            from torus_area_response import area_geometry
            te,tn,weights,_ = area_geometry(
                (map_torus_log_area,),False,long_profile,short_fwhm,short_completion)
            indices = np.array([j10,j])
            attenuation = foreground(te,tn,indices)
            distance,pixels = cKDTree(np.column_stack((e,n))).query(np.column_stack((te,tn)))
            np.testing.assert_allclose(distance,0.,atol=1e-12)
            response = np.zeros((2,len(e)))
            response[:,pixels] = attenuation.T*weights[0]/PIXEL**2
            return np.stack((image10,image)),response
        profile10 = project_profile(image10,smith_10p3_footprint(),**short_psf)
        if posterior_grid:
            return spectra,np.stack((profile,profile10)),spec_response,np.asarray(profile_response)
        prediction = np.r_[prediction,profile10
                           +(0. if free_lobe else m.torus_profile(m.shell_parameters(z),10.3)[0])]
    log_prediction = np.log(prediction)
    if free_lobe:
        return np.r_[log_prediction,spec_response,*profile_response]
    return log_prediction


def observed_10_profile(model):
    """Positive contour-derived bins and a shape covariance for Smith Fig. 1(c)."""
    path = HERE/"smith_10p3_major_axis.csv"
    data = np.genfromtxt(path,delimiter=",",names=True)
    np.testing.assert_allclose(data["x_arcsec"],model.profile_centers,atol=1e-12)
    use = data["contour_lower_Jy_per_bin"] > 0
    flux = data["figure_flux_Jy_per_bin"][use]
    # Faint flux anywhere under the lowest published isophote is unresolved.
    # Include its upper bound in the error budget, especially near the field edge.
    upper = data["contour_upper_Jy_per_bin"]+data["subthreshold_flux_upper_Jy_per_bin"]
    point_error = .5*np.log(upper[use]/data["contour_lower_Jy_per_bin"][use])
    coordinate = model.profile_centers[use]
    delta = np.subtract.outer(coordinate,coordinate)
    covariance = model.profile_sigma**2*np.exp(-.5*(delta/model.shape_correlation_arcsec)**2)
    return use, np.log(flux), covariance+np.diag(point_error**2)


def add_trial_torus(model,reference,prediction,log_mass,*,torus=None,response=None,long_wave=18.):
    """Combine wall flux and screened torus coefficients without interpolating torus mass."""
    n_whole = len(model.data[0])
    n_profile = len(model.profile_centers)
    n_data = n_whole+6+len(model.data[2])+2*n_profile
    all_waves = np.r_[model.indices[0],np.searchsorted(model.wave,[long_wave,10.3])]
    shell = np.repeat(model.shell_parameters(reference),len(prediction),axis=0)
    shell[:,7] = log_mass
    visible = None
    if torus is not None:
        area,warm_k,ridge_k,visible = torus.T
        shell[:,8] = area
        shell[:,9] = warm_k
        shell[:,len(NAMES)] = ridge_k
    warm,ridge = model.torus_layers(shell,all_waves,visible=visible)
    brightness = warm+ridge
    base = np.exp(prediction[:,:n_data])
    coeff = np.maximum(prediction[:,n_data:] if response is None else response,0.)
    base[:,:n_whole] += brightness[:,:n_whole]*coeff[:,:n_whole]
    base[:,-2*n_profile:-n_profile] += brightness[:,-2,None]*coeff[:,n_whole:n_whole+n_profile]
    base[:,-n_profile:] += brightness[:,-1,None]*coeff[:,-n_profile:]
    return np.log(base)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--power",type=int,default=6)
    parser.add_argument("--check-only",action="store_true")
    parser.add_argument("--regional",action="store_true",help="Fit independent aperture coverages")
    parser.add_argument("--equilibrium-patch",action="store_true",help="Solve the Area 1 patch in equilibrium")
    parser.add_argument("--layered",action="store_true",help="Fit an equilibrium version of the Model 2 layered wall")
    parser.add_argument("--regional-mass",action="store_true",help="Fit two aperture mass multipliers")
    parser.add_argument("--fit-10-profile",action="store_true",help="Also fit Smith's 10.3 μm shape (models d)")
    parser.add_argument("--free-global-masses",action="store_true",help="Also infer the total lobe and torus masses")
    parser.add_argument("--refine-library",action="store_true",help="Extend the saved free-mass transfer library")
    parser.add_argument("--full-penetration-range",action="store_true",
                        help="Refit Model III with a uniform penetration prior from 0 to 1")
    parser.add_argument("--profiles-only",action="store_true",
                        help="Fit both spatial profiles without the spectral likelihood")
    parser.add_argument("--free-torus-geometry",action="store_true",
                        help="Also fit projected area, temperatures and unobscured fraction")
    args = parser.parse_args()
    if args.free_torus_geometry:
        args.full_penetration_range = True
        if args.profiles_only:
            parser.error("The free-torus fit uses both spectra and profiles")
    if args.profiles_only and not args.full_penetration_range:
        parser.error("--profiles-only requires --full-penetration-range")
    if args.refine_library and not args.free_global_masses:
        parser.error("--refine-library requires --free-global-masses")
    if args.full_penetration_range:
        if args.layered or args.refine_library:
            parser.error("The full penetration range extends the refined Model III library")
        args.fit_10_profile = args.free_global_masses = True
    args.regional_mass |= args.fit_10_profile or args.free_global_masses
    if args.regional_mass:
        args.regional = args.equilibrium_patch = True
    if args.layered:
        args.equilibrium_patch = True
    m,z,index,p,*_=setup()
    low = np.r_[LOW,0.,0.] if args.regional else LOW
    high = np.r_[HIGH,.9,.9] if args.regional else HIGH
    ndim = len(low)
    stem = STEM.with_name("model3b_regional") if args.regional else STEM
    if args.equilibrium_patch:
        equilibrium_patch_geometry()
        stem = stem.with_name(stem.name+"_equilibrium")
    steps = 64
    smooth = np.array([[.25,.25,0.],[.65,.75,0.],[0.,.55,np.log(15.)]])
    benchmark = np.array([.45,.35,np.log(5.)])
    if args.layered:
        # Sample rib fraction rather than gap fraction to avoid divergent
        # column multipliers for vanishingly small finite rib mass fractions.
        low,high = np.array([.10,0.]),np.array([.9,.98])
        ndim = len(low)
        stem = STEM.with_name("model2_layered_equilibrium")
        if args.regional:
            low, high = np.r_[low,.10,.10], np.r_[high,.9,.9]
            ndim = len(low)
            stem = stem.with_name("model2_layered_regional_equilibrium")
        smooth = np.array([[.25,0.],[.65,0.],[.0,.5]])
        benchmark = np.array([.45,.35])
    tests = [(x,steps) for x in [*smooth,benchmark]]+[(benchmark,128)]
    if args.regional:
        regional_geometry()
        tests.extend([(np.r_[benchmark,benchmark[0],benchmark[0]],steps),
                      (np.r_[benchmark,.1,.8],steps),(np.r_[benchmark,.1,.8],128)])
    if args.regional_mass:
        unit = np.r_[benchmark,.1,.8,0.,0.]
        changed = np.r_[benchmark,.1,.8,np.log(.30),np.log(1.8)]
        tests.extend([(unit,steps),(changed,steps),(changed,128)])
        baseline = stem
        stem = stem.with_name("model2c_equilibrium" if args.layered else "model3c_equilibrium")
        low,high = np.r_[low,np.repeat(LOG_MASS_LIMITS[0],2)],np.r_[high,np.repeat(LOG_MASS_LIMITS[1],2)]
        ndim = len(low)
    if args.free_global_masses:
        base_mass = p["rare_mass"]+p["dense_mass"]
        torus_screen_geometry()
        free_checks = [(np.r_[changed,np.log(base_mass)],steps,True,None,True),
                       (np.r_[changed,np.log(base_mass)],128,True,None,True),
                       (np.r_[changed,np.log(4.)],steps,True,None,True)]
        stem = stem.with_name(stem.name+"_free_masses")
        low,high = np.r_[low,LOG_GLOBAL_MASS_BOUNDS[:,0]],np.r_[high,LOG_GLOBAL_MASS_BOUNDS[:,1]]
        ndim = len(low)
    if args.full_penetration_range:
        low[1],high[1] = 0.,1.
        with np.load(STEM.with_name("model3d_equilibrium_free_masses.npz")) as archived:
            old_best = archived["check_points"][0]
        endpoint = np.repeat(old_best[None,:],4,axis=0)
        endpoint[:,1] = [0.,0.,1.,1.]
        endpoint[1,2] = 0.
        endpoint_checks = [(x[:-1],n,True,None,True) for x,n in zip(endpoint,(64,64,64,128))]
    with ProcessPoolExecutor(max_workers=min(args.workers,5),mp_context=get_context("fork")) as pool:
        checks = list(pool.map(forward,[(x,n,args.equilibrium_patch) for x,n in tests]
                              +(free_checks if args.free_global_masses else [])))
        if args.full_penetration_range:
            endpoint_predictions = np.asarray(list(pool.map(forward,endpoint_checks)))
            endpoint_flux = add_trial_torus(m,z,endpoint_predictions,old_best[-1])
            np.testing.assert_allclose(endpoint_flux[0],endpoint_flux[1],atol=2e-6,rtol=0)
            endpoint_error = float(abs(endpoint_flux[2]-endpoint_flux[3]).max())
            np.testing.assert_array_less(endpoint_error,.045)
            print(f"0% limit independent of contrast; 100% 64→128 ray log change {endpoint_error:.4f}",flush=True)
    parent_size = len(checks[0])
    control = np.array([row[:parent_size] for row in checks])
    np.testing.assert_allclose(control[:3],np.broadcast_to(control[0],control[:3].shape),atol=2e-6,rtol=0)
    resolution = float(np.max(abs(control[3]-control[4])))
    if args.regional:
        np.testing.assert_allclose(control[3],control[5],atol=2e-6,rtol=0)
        assert np.max(abs(control[6]-control[5])) > .005
        resolution = max(resolution,float(np.max(abs(control[6]-control[7]))))
        print("Tied-covering limit recovered",flush=True)
    if args.regional_mass:
        np.testing.assert_allclose(control[6],control[8],atol=2e-6,rtol=0)
        assert np.max(abs(control[8]-control[9])) > .02
        resolution = max(resolution,float(np.max(abs(checks[9]-checks[10]))))
        print("Unit-mass limit recovers parent; regional perturbation changes predictions",flush=True)
    if args.free_global_masses:
        checked = add_trial_torus(m,z,np.array(checks[-3:]),z[0,7])
        np.testing.assert_array_less(np.max(abs(checked[0]-checked[1])),.045)
        assert np.max(abs(checked[0]-checked[2])) > .03
        bright = add_trial_torus(m,z,np.array(checks[-3:]),np.log(5.))
        assert np.max(abs(bright-checked)) > .03
        print("Free lobe mass, free torus emission and foreground transfer checked",flush=True)
    print(f"Smooth limits recovered; benchmark max 64→128 step log change {resolution:.4f}",flush=True)
    if resolution > .045:
        raise RuntimeError("Ray-grid convergence gate failed")
    if args.check_only:
        return
    train=qmc.scale(qmc.Sobol(ndim,scramble=True,seed=71).random_base2(args.power),low,high)
    test=qmc.scale(qmc.LatinHypercube(ndim,seed=67).random(28 if args.regional else 20),low,high)
    # Include the exact smooth control and extra points on each prior face.
    rng=np.random.default_rng(774)
    faces=rng.uniform(low,high,(8*ndim,ndim))
    for i in range(ndim):
        faces[8*i:8*i+4,i]=low[i]
        faces[8*i+4:8*i+8,i]=high[i]
    if args.free_global_masses:
        parent = STEM.with_name("model2c_equilibrium" if args.layered else "model3c_equilibrium")
        with np.load(parent.with_suffix(".npz")) as archive:
            parent_chain = archive["chains"]
            old_best = archive["check_points"][0]
        if parent_chain.shape[-1] != ndim-2:
            raise ValueError("The parent chain should differ only by the two global masses.")
        old_chains = parent_chain.reshape(-1,parent_chain.shape[-1])
        near = old_chains[rng.choice(len(old_chains),128,replace=False)].copy()
        near[:,0] += rng.normal(0.,.06,len(near))
        near[:,-2:] += rng.normal(0.,.55,(len(near),2))
        near = np.clip(near,low[:-2],high[:-2])
        lobe_design = rng.uniform(low[-2],high[-2],len(near))
        train=np.vstack((train,faces,np.c_[near,lobe_design,np.full(len(near),z[0,7])],
                         np.r_[old_best,np.log(base_mass),z[0,7]]))
    elif args.regional_mass:
        with np.load(baseline.with_suffix(".npz")) as archive:
            old_chains = archive["chains"].reshape(-1,ndim-2)
            old_best = archive["check_points"][0]
        near = old_chains[rng.choice(len(old_chains),72,replace=False)]
        extra_masses = rng.uniform(low[-2:],high[-2:],(len(near),2))
        train = np.vstack((train,faces,np.column_stack((near,extra_masses)),np.r_[old_best,0.,0.]))
    elif args.layered and args.regional:
        near = rng.uniform(low,high,(48,ndim))
        near[:,0] = rng.uniform(.1,.30,len(near))
        near[:,1] = rng.uniform(.85,.98,len(near))
        near[::3,1] = high[1]
        train = np.vstack((train,faces,near,[.15475,.98,.15475,.15475],np.r_[smooth[0],.25,.25]))
    elif args.regional:
        # Sample the boundary favored by Model 3a, including free aperture values.
        near = rng.uniform(low,high,(48,ndim))
        near[:,1] = rng.uniform(.65,.85,len(near))
        near[:,2] = rng.uniform(np.log(16.),HIGH[2],len(near))
        near[::3,1] = HIGH[1]
        near[::3,2] = HIGH[2]
        anchor = np.array([.37622598,.85,np.log(30.),.37622598,.37622598])
        train = np.vstack((train,faces,near,anchor,np.r_[smooth[0],.25,.25]))
    else:
        train=np.vstack((train,faces,smooth[0]))
    checkpoint=stem.with_name(f"{stem.name}_{args.power}.library.npz")
    previous = None
    fresh_count = 0
    if args.refine_library:
        with np.load(checkpoint) as saved:
            np.testing.assert_array_equal(saved["points"],np.vstack((train,test)))
            previous = saved["outputs"]
        rng_extra = np.random.default_rng(821)
        extra = qmc.scale(qmc.LatinHypercube(ndim,seed=6001).random(192),low,high)
        extra[:,0] = rng_extra.uniform(.35,high[0],len(extra))
        extra[:,-2] = rng_extra.uniform(np.log(10.),high[-2],len(extra))
        extra[:96,-3] = rng_extra.uniform(np.log(1.5),high[-3],96)
        fresh = qmc.scale(qmc.LatinHypercube(ndim,seed=6002).random(24),low,high)
        fresh[:12,-2] = rng_extra.uniform(np.log(10.),high[-2],12)
        fresh_count = len(fresh)
        old_n_train = len(train)
        train,test = np.vstack((train,extra)),np.vstack((test,fresh))
        new_points = np.vstack((extra,fresh))
        checkpoint = checkpoint.with_name(checkpoint.name.replace(".library.npz","_refined.library.npz"))
    if args.full_penetration_range:
        parent_library = STEM.with_name("model3c_equilibrium_free_masses_9_refined.library.npz")
        with np.load(parent_library) as saved:
            previous = saved["outputs"]
            inherited = saved["points"]
        old_n_train = len(inherited)-52
        tail_train = []
        tail_test = []
        for lower,upper,seed in ((0.,.12,607),(0.78,1.,609)):
            tail_low,tail_high = low.copy(),high.copy()
            tail_low[1],tail_high[1] = lower,upper
            block = qmc.scale(qmc.LatinHypercube(ndim,seed=seed).random(128),tail_low,tail_high)
            block[:16,1] = 0. if lower == 0. else 1.
            tail_train.append(block)
            tail_test.append(qmc.scale(qmc.LatinHypercube(ndim,seed=seed+1).random(24),tail_low,tail_high))
        with np.load(STEM.with_name("model3d_equilibrium_free_masses.npz")) as archived:
            chain = archived["chains"].reshape(-1,ndim)
            anchors = archived["check_points"]
        near = chain[np.random.default_rng(668).choice(len(chain),96,replace=False)].copy()
        near[:,1] = np.random.default_rng(669).uniform(.80,1.,len(near))
        near[:16,1] = 1.
        anchors = np.vstack((anchors,np.repeat(anchors[:1],3,axis=0)))
        anchors[-3:,1] = [0.,.95,1.]
        extra = np.vstack((*tail_train,near,anchors))
        fresh = np.vstack(tail_test)
        fresh_count = len(fresh)
        train,test = np.vstack((inherited[:old_n_train],extra)),np.vstack((inherited[old_n_train:],fresh))
        new_points = np.vstack((extra,fresh))
        checkpoint = stem.with_name("model3_full_penetration.library.npz")
        stem = stem.with_name(stem.name+"_full_penetration")
    validate_short_emulator = args.free_global_masses and not args.layered and args.fit_10_profile
    if args.fit_10_profile:
        stem = stem.with_name(stem.name.replace("2c_","2d_").replace("3c_","3d_"))
    if args.profiles_only:
        stem = stem.with_name(stem.name+"_profiles_only")
    if args.free_torus_geometry:
        stem = stem.with_name(stem.name+"_free_torus")
    points=np.vstack((train,test))
    if checkpoint.exists():
        with np.load(checkpoint) as ar:
            np.testing.assert_array_equal(ar["points"],points)
            y=ar["outputs"]
    else:
        outputs=[]
        todo = new_points if previous is not None else points
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context("fork")) as pool:
            tasks = [(x[:-1],steps,True,None,True) if args.free_global_masses else
                     (x,steps,args.equilibrium_patch) for x in todo]
            for v in pool.map(forward,tasks):
                outputs.append(v)
                if len(outputs)%8==0 or len(outputs)==len(todo):
                    print(f"Direct library {len(outputs)}/{len(todo)}",flush=True)
        y=np.array(outputs)
        if previous is not None:
            y = np.vstack((previous[:old_n_train],y[:-fresh_count],previous[old_n_train:],y[-fresh_count:]))
        np.savez_compressed(checkpoint,points=points,outputs=y,control=control)
    count=len(m.data[0]); end=count+6; cut=end+len(m.data[2])
    end18 = cut+len(m.profile_centers)
    wall_low,wall_high = low,high
    norm=lambda x:(x-wall_low)/(wall_high-wall_low)
    if args.regional_mass:
        # The Area 2 spectrum and the inner profile respond on different
        # scales to the two mass multipliers. Learn each block from training
        # only instead of imposing one distance metric on all predictions.
        models = []
        def features(x, local_columns, area2_transform=False):
            if not args.free_global_masses:
                return x
            if not local_columns:
                return x[:,:-1]
            f,d,eta,c1,c2,m1,m2,mass = (wall_low+(wall_high-wall_low)*x)[:,:-1].T
            covering = .966*f+.016*c1+.018*c2
            base = mass-np.log1p(covering*d*np.expm1(eta))
            inner = 1.-d
            u_edge = inner*AGE_OUT/(AGE_IN+(AGE_OUT-AGE_IN)*inner)
            boost = np.log1p(np.expm1(eta)*(1.-u_edge))
            if area2_transform:
                return np.c_[f,d,boost,c1,c2,m1,m2,base]
            return np.c_[f,d,boost,c1,c2,m1+base,m2+base,base]
        end10 = end18+len(m.profile_centers)
        block_edges = (0,count,end,cut,end18,end10)
        if args.free_global_masses:
            block_edges += (end10+count,end10+count+len(m.profile_centers),y.shape[1])
        for left,right in zip(block_edges[:-1],block_edges[1:]):
            local_columns = args.free_global_masses and not args.layered and left in (end,end18)
            area2_transform = args.free_torus_geometry and left == end
            train_input = features(norm(points),local_columns,area2_transform)
            dimensions = train_input.shape[1]
            # The root-flux transform damps the spectral dynamic range.
            transformed = area2_transform or (validate_short_emulator and left == end18)
            root = 5. if args.full_penetration_range else 4.
            shift = y[:len(train),left:right].mean(axis=0) if transformed else None
            target = y[:,left:right]
            if transformed:
                target = np.expm1((target-shift)/root)
            models.append((local_columns,area2_transform,shift,ShellEmulator(dict(
                points=train_input, log_spectra=target[:,None,:], n_train=len(train),
                wave=np.arange(right-left), regional_fillings=[],
                input_low=train_input[:len(train)].min(axis=0),
                input_high=train_input[:len(train)].max(axis=0),
                input_columns=np.arange(dimensions)),max_log_length=2.5)))
        def emulator(x):
            blocks = []
            for local,area2_transform,shift,model in models:
                block = model.log_grid(features(x,local,area2_transform))[:,0]
                if shift is not None:
                    block = shift+root*np.log1p(np.maximum(block,-.999))
                blocks.append(block)
            return np.concatenate(blocks,axis=1)
    else:
        emulator=RBFInterpolator(norm(train),y[:len(train)])
    if args.free_global_masses:
        predicted_validation = emulator(norm(test))
        groups = (slice(None),) if not fresh_count else (slice(None,-fresh_count),slice(-fresh_count,None))
        if args.full_penetration_range:
            groups = (slice(0,28),slice(28,52),slice(52,76),slice(76,100))
        squared = [(add_trial_torus(m,z,predicted_validation,torus)
                    -add_trial_torus(m,z,y[len(train):],torus))**2
                   for torus in (test[:,-1],z[0,7],high[-1])]
        rms = np.maximum.reduce([np.sqrt(np.mean(error[group],axis=0))
                                 for error in squared for group in groups])
        if validate_short_emulator:
            # These points were not used to choose the short-profile transform.
            short_test = qmc.scale(qmc.LatinHypercube(ndim,seed=6003).random(32),low,high)
            short_test[:16,-2] = np.random.default_rng(822).uniform(np.log(10.),high[-2],16)
            short_cache = checkpoint.with_name(checkpoint.name.replace(".library.npz","_short_holdout.npz"))
            if short_cache.exists():
                with np.load(short_cache) as saved:
                    np.testing.assert_array_equal(saved["points"],short_test)
                    short_direct = saved["outputs"]
            else:
                with ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context("fork")) as pool:
                    short_direct = np.array(list(pool.map(
                        forward,[(x[:-1],steps,True,None,True) for x in short_test])))
                np.savez_compressed(short_cache,points=short_test,outputs=short_direct)
            short_approx = emulator(norm(short_test))
            short_rms = np.maximum.reduce([np.sqrt(np.mean((
                add_trial_torus(m,z,short_approx,torus)[:,end18:] -
                add_trial_torus(m,z,short_direct,torus)[:,end18:])**2,axis=0))
                for torus in (short_test[:,-1],z[0,7],high[-1])])
            print(f"Independent 10.3 μm holdout max log RMS {short_rms.max():.4f}",flush=True)
            rms[end18:] = np.maximum(rms[end18:],short_rms)
            if args.full_penetration_range and rms[end18:].max() <= .075:
                # The previous holdout informed the root choice. Check it on
                # a new design before using the new emulator in the likelihood.
                fresh_short = qmc.scale(qmc.LatinHypercube(ndim,seed=6004).random(32),low,high)
                fresh_short[:16,-2] = np.random.default_rng(823).uniform(np.log(10.),high[-2],16)
                fresh_cache = short_cache.with_name("model3_full_penetration_fresh_short_holdout.npz")
                if fresh_cache.exists():
                    with np.load(fresh_cache) as saved:
                        np.testing.assert_array_equal(saved["points"],fresh_short)
                        fresh_direct = saved["outputs"]
                else:
                    with ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context("fork")) as pool:
                        fresh_direct = np.asarray(list(pool.map(
                            forward,[(x[:-1],steps,True,None,True) for x in fresh_short])))
                    np.savez_compressed(fresh_cache,points=fresh_short,outputs=fresh_direct)
                fresh_approx = emulator(norm(fresh_short))
                fresh_rms = np.maximum.reduce([np.sqrt(np.mean((
                    add_trial_torus(m,z,fresh_approx,torus)[:,end18:] -
                    add_trial_torus(m,z,fresh_direct,torus)[:,end18:])**2,axis=0))
                    for torus in (fresh_short[:,-1],z[0,7],high[-1])])
                print(f"Fresh 10.3 μm holdout max log RMS {fresh_rms.max():.4f}",flush=True)
                rms[end18:] = np.maximum(rms[end18:],fresh_rms)
        def predict(x):
            return add_trial_torus(m,z,emulator(norm(x)),x[:,-1])
    else:
        error=emulator(norm(test))-y[len(train):]
        rms=np.sqrt(np.mean(error**2,axis=0))
        def predict(x):
            return emulator(norm(x))
    if args.free_torus_geometry:
        from fit_free_torus_response import free_torus_predictor
        predict,new_rms,direct_predict,torus_low,torus_high = free_torus_predictor(
            m,z,points,len(train),norm,emulator,args.workers,steps)
        rms = np.maximum(rms,new_rms)
        # This independent design previously tested only the 10.3 μm
        # profile. Neither torus emission nor its screen enters Area 2.
        with np.load(short_cache) as saved:
            blind_wall,blind_direct = saved["points"],saved["outputs"]
        blind_error = (emulator(norm(blind_wall))[:,end:cut]-blind_direct[:,end:cut])
        blind_rms = np.sqrt(np.mean(blind_error**2,axis=0))
        rms[end:cut] = np.maximum(rms[end:cut],blind_rms)
        print(f"Independent Area 2 spectrum max log RMS: {blind_rms.max():.4f}",flush=True)
        low,high = np.r_[low,torus_low],np.r_[high,torus_high]
        ndim = len(low)
    observed=np.log(np.r_[m.data[0],1.,m.data[1],m.data[2]])
    sig=np.r_[m.sigma[0],1.,m.sigma[1]/np.sqrt(2),m.sigma[2]/np.sqrt(2)]
    whiten=m.whiten; ones=whiten.sum(axis=1)
    if args.fit_10_profile:
        use10, observed10, cov10 = observed_10_profile(m)
        whiten10 = np.linalg.solve(np.linalg.cholesky(cov10+np.diag(rms[end18:][use10]**2)),
                                   np.eye(use10.sum()))
        ones10 = whiten10.sum(axis=1)

    def profile_score(log_model,log_data,whitening,unit):
        residual = (log_model-log_data)@whitening.T
        residual -= ((residual@unit)/(unit@unit))[...,None]*unit
        return np.sum(residual**2,axis=-1)

    def score(pred,emulation=False):
        r=(pred[...,:cut]-observed)/np.hypot(sig,rms[:cut] if emulation else 0.)
        r[...,count]=0.
        limit=AREA1_UPPER_LIMIT[1]
        spec=np.sum(r**2,axis=-1)-2*log_ndtr((limit-np.exp(pred[...,count]))/(limit/3.))
        shape18 = profile_score(pred[...,cut:end18],np.log(m.profile_observed),whiten,ones)
        if args.fit_10_profile:
            shape10 = profile_score(pred[...,end18:][...,use10],observed10,whiten10,ones10)
            return spec,shape18,shape10
        return spec,shape18
    use=np.arange(len(rms))!=count # censored term checked separately below
    gate=float(max(rms[:end18][use[:end18]]))
    print(f"Holdout max detection/profile log RMS {gate:.4f}; upper-limit log RMS {rms[count]:.4f}",flush=True)
    if args.fit_10_profile:
        print(f"Holdout 10.3 μm profile max log RMS {max(rms[end18:][use10]):.4f}",flush=True)
    if gate>.075 or rms[count]>.12 or (args.fit_10_profile and max(rms[end18:][use10])>.075):
        raise RuntimeError("Holdout interpolation gate failed; increase training design")
    def lp(x):
        ok=np.all((x>=low)&(x<=high),axis=1)
        if args.free_torus_geometry:
            ok &= x[:,-3] > x[:,-2]
        out=np.full(len(x),-np.inf)
        if ok.any():
            terms = score(predict(x[ok]),True)
            out[ok]=-.5*sum(terms[1:] if args.profiles_only else terms)
        return out
    best=differential_evolution(lambda x:-lp(x[None])[0],list(zip(low,high)),seed=75).x
    chains=[]
    iterations = 10000 if args.full_penetration_range else 4000
    for i in range(4):
        start=np.clip(best+.08*(high-low)*rng.normal(size=(32,ndim)),low+1e-6,high-1e-6)
        sampler=emcee.EnsembleSampler(32,ndim,lp,vectorize=True)
        sampler.random_state=np.random.RandomState(566+i).get_state()
        sampler.run_mcmc(start,iterations)
        chains.append(sampler.get_chain(discard=iterations//5))
        if args.full_penetration_range:
            print(f"Ensemble {i+1}/4, mean acceptance {sampler.acceptance_fraction.mean():.3f}",flush=True)
    chains = np.array(chains)
    flat = chains.reshape(-1, ndim)
    subset=flat[rng.choice(len(flat),2048,replace=False)]
    check=np.vstack((best,subset[:8]))
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context("fork")) as pool:
        tasks = [(x[:8],128,True,None,True) if args.free_torus_geometry else
                 (x[:-1],128,True,None,True) if args.free_global_masses else
                 (x,128,args.equilibrium_patch) for x in check]
        direct=np.array(list(pool.map(forward,tasks)))
    if args.free_torus_geometry:
        direct = direct_predict(check,direct)
    elif args.free_global_masses:
        direct = add_trial_torus(m,z,direct,check[:,-1])
    exact=score(direct); approx=score(predict(check))
    predicted=predict(subset)
    summary=dict(session=os.getenv("OPENCODE_SESSION_ID"),reference_draw=list(map(int,index)),
                  reference_scores=[float(-2*m.likelihood(z)[0][0]),float(m.shape_chi2(z)[0])],
                  lobe_mass_Msun=None if args.free_global_masses else p["rare_mass"]+p["dense_mass"],
                  smooth_scores=list(map(float,score(control[0]))) if not args.fit_10_profile else None,
                  parameters=([("rest_rib_covering" if args.regional else "rib_covering"),"gap_column_depletion"]
                              + (["area1_rib_covering","area2_rib_covering"] if args.regional else [])
                              if args.layered else
                              ["rest_covering" if args.regional else "covering","penetration","log_density_contrast"]
                              +(["area1_covering","area2_covering"] if args.regional else [])),
                 prior_bounds=[low.tolist(),high.tolist()],
                 map=best.tolist(),parameter_16_50_84=np.percentile(subset,[16,50,84],axis=0).tolist(),
                 direct_map_scores=[float(x[0]) for x in exact],
                 direct_minus_emulator_scores=(np.array(exact)-np.array(approx)).tolist(),
                 retained_score_16_50_84=np.percentile(np.array(score(predicted)),[16,50,84],axis=1).tolist(),
                 ensemble_mean_rank_split_rhat=[split_rhat(chains[...,i].mean(axis=2)) for i in range(ndim)],
                   holdout_log_rms=rms.tolist(),ray_benchmark_log_difference=resolution)
    if args.full_penetration_range:
        summary["likelihood_terms"] = (["18um_profile","10p3um_profile"] if args.profiles_only else
                                       ["spectra","18um_profile","10p3um_profile"])
        summary["penetration_16_50_84"] = np.percentile(flat[:,1],[16,50,84]).tolist()
        summary["penetration_probability_above"] = {
            str(limit):float(np.mean(flat[:,1]>limit)) for limit in (.85,.90,.95,.99)}
        summary["full_penetration_ray_log_difference"] = endpoint_error
        summary["steps_per_ensemble"] = iterations
    if args.equilibrium_patch:
        summary["patch_equivalent_mass_Msun"] = float(equilibrium_patch_geometry()[2])
    if args.regional:
        summary["outer_zone_mass_weights_at_best"] = regional_weights(.25 if args.layered else best[1]).tolist()
        parent = best[:5] if args.free_torus_geometry else (
            best[:-4] if args.free_global_masses else best[:-2] if args.regional_mass else best)
        coverage = np.r_[parent[0],parent[-2:]]
        summary["outer_zone_mass_weighted_mean_covering_at_best"] = float(
            coverage @ summary["outer_zone_mass_weights_at_best"])
    if args.regional_mass:
        summary["parameters"] += ["log_area1_mass_multiplier","log_area2_mass_multiplier"]
        sl = slice(5,7) if args.free_torus_geometry else (
            slice(-4,-2) if args.free_global_masses else slice(-2,None))
        summary["mass_multiplier_16_50_84"] = np.exp(
            np.percentile(flat[:,sl],[16,50,84],axis=0)).tolist()
        summary["mass_multiplier_at_best"] = np.exp(best[sl]).tolist()
    if args.free_global_masses:
        summary["parameters"] += ["log_lobe_mass_Msun","log_torus_mass_Msun"]
        mass_slice = slice(7,9) if args.free_torus_geometry else slice(-2,None)
        lobe,torus = np.exp(flat[:,mass_slice]).T
        summary["mass_Msun_16_50_84"] = {key:np.quantile(value,[.16,.5,.84]).tolist()
                                        for key,value in (("lobes",lobe),("torus",torus),("total",lobe+torus))}
        summary["mass_Msun_at_best"] = np.exp(best[mass_slice]).tolist()
    if args.free_torus_geometry:
        summary["parameters"] += [
            "log_torus_area_arcsec2","torus_warm_K","torus_ridge_K","torus_unobscured_fraction"]
        physical_torus = flat[:,-4:].copy()
        physical_torus[:,0] = np.exp(physical_torus[:,0])
        summary["torus_area_warm_ridge_open_16_50_84"] = np.percentile(
            physical_torus,[16,50,84],axis=0).tolist()
    if args.fit_10_profile:
        summary["fitted_10p3_profile_bins"] = int(use10.sum())
    stem.with_suffix(".json").write_text(json.dumps(summary,indent=2)+"\n")
    np.savez_compressed(stem.with_suffix(".npz"),chains=chains,model_log_predictions=predicted[:,:end18],
                         model_log_profile10p3=predicted[:,end18:] if args.fit_10_profile else np.empty((0,0)),
                        direct=direct[:,:end18],check_points=check,
                        direct_10p3=direct[:,end18:])
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":
    main()
