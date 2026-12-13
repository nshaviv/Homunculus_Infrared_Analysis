"""Screened responses for a family of concentric projected torus ellipses."""

from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter

from extract_homunculus_regions import APERTURES
from model_homunculus import INCLINATION, PA, aperture
from plot_weighted_major_axis_18um import PSF_FWHM, PROFILE_PA
from train_major_axis_emulator import EDGES, FIT_BINS, PIXEL, geometry, profile_footprint, smith_10p3_footprint


LOG_AREA = np.log(np.geomspace(1.,55.,25))


@lru_cache(maxsize=4)
def area_geometry(log_areas,fine=False,long_profile=None,short_fwhm=None,short_completion=None):
    east,north,inside18,size = geometry()
    inside10,_ = profile_footprint(smith_10p3_footprint(),short_completion)
    fwhm = PSF_FWHM
    if long_profile is not None:
        _,field,fwhm = long_profile
        inside18,_ = profile_footprint(np.asarray(field),"mirror" if short_completion is not None else None)
    ci = np.cos(INCLINATION)
    minor = np.sin(PA)*east+np.cos(PA)*north
    major = np.cos(PA)*east-np.sin(PA)*north
    # Pixel sub-sampling smooths the footprint as the fitted boundary moves.
    offsets = PIXEL*(np.arange(8)+.5)/8-PIXEL/2
    dx,dy = np.meshgrid(offsets,offsets)
    delta = PROFILE_PA-PA
    offset_major = np.sin(delta)*dx.ravel()+np.cos(delta)*dy.ravel()
    offset_minor = np.cos(delta)*dx.ravel()-np.sin(delta)*dy.ravel()
    threshold = np.pi*ci*((major[:,None]+offset_major)**2+
                           ((minor[:,None]+offset_minor)/ci)**2)
    areas = np.exp(log_areas)
    for aperture_corners in APERTURES:
        c,s = np.cos(PA),np.sin(PA)
        vertices = aperture_corners@np.array([[c,s/ci],[-s,c/ci]])
        edge = np.roll(vertices,-1,axis=0)-vertices
        t = np.clip(-np.sum(vertices*edge,axis=1)/np.sum(edge**2,axis=1),0.,1.)
        nearest = min(np.sum((vertices+t[:,None]*edge)**2,axis=1))
        if areas.max() >= np.pi*ci*nearest:
            raise ValueError("The trial torus footprint overlaps a Smith aperture")
    selected = threshold.min(axis=1) <= areas.max()
    coverage = np.mean(threshold[selected][None] <= areas[:,None,None],axis=-1)
    pixel_areas = coverage*(areas/coverage.sum(axis=1))[:,None]
    bin_ids = np.repeat(np.arange(len(FIT_BINS)),size//len(FIT_BINS))
    columns = np.flatnonzero(np.repeat(FIT_BINS,size//len(FIT_BINS)))
    bins = columns if fine else np.flatnonzero(FIT_BINS)
    ids = np.arange(size) if fine else bin_ids
    kernels = []
    for inside,seeing in ((inside18,fwhm),(inside10,PSF_FWHM if short_fwhm is None else short_fwhm)):
        sigma = seeing/(np.sqrt(8*np.log(2))*PIXEL)
        masks = (ids[None,None,:] == bins[:,None,None])
        masks = masks*inside.reshape(size,size)
        adjoint = gaussian_filter(masks.astype(float),sigma=(0,sigma,sigma),mode="constant")
        kernels.append(adjoint.reshape(len(bins),-1)[:,selected])
    return east[selected],north[selected],pixel_areas,np.asarray(kernels)


def area_response(log_areas,wave,trace_screen,*,fine=False,long_profile=None,short_fwhm=None,short_completion=None):
    east,north,weights,kernels = area_geometry(tuple(log_areas),fine,long_profile,short_fwhm,short_completion)
    transmission = trace_screen(east,north)
    spectra = weights @ (transmission[:,:-2]*aperture(wave,east,north))
    profiles = [(weights*transmission[:,i-2])@kernel.T for i,kernel in enumerate(kernels)]
    return np.column_stack((spectra,*profiles))


def interpolate_area(response,log_area):
    """Linear interpolation between direct fractional-pixel footprints."""
    i = np.clip(np.searchsorted(LOG_AREA,log_area)-1,0,len(LOG_AREA)-2)
    weight = ((log_area-LOG_AREA[i])/(LOG_AREA[i+1]-LOG_AREA[i]))[:,None]
    idx = np.arange(len(i))
    return (1.-weight)*response[idx,i]+weight*response[idx,i+1]
