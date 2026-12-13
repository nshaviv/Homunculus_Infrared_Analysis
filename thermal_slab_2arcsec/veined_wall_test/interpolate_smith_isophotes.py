"""Interpolate brightness between the published Smith vector isophotes."""

from itertools import combinations
import json

import numpy as np
from PIL import Image
import pymupdf
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from reconstruct_smith_10um_profile import (
    EDGES, LEVELS as LEVELS10, PA, SOURCE, above_threshold, contours, segments, subpaths,
)


LEVELS24 = np.array([30,60,120,180,220,260,310,370,420,500,600,720,840,960,1100,1250,
                     1350,1450,1600,1750,1900,2050])
CUTS24 = (0,3,13,19,27,32,33,34,37,39,41,44,46,49,51,53,56,60,64,65,66)
FILL_EDGE = 5.


def panel(wave):
    with pymupdf.open(SOURCE) as pdf:
        page = pdf[1]
        paths = page.get_drawings()
        if wave == 10.3:
            rings,_ = contours(page)
            bounds = page.get_image_rects(31)[0]
            cross,axis = segments(paths[135]),segments(paths[107])
            levels = LEVELS10[None,:]
        elif wave == 24.5:
            fragments = [part for i in range(274,306) for part in subpaths(paths[i])
                         if i>274 or len(part)>300]
            rings = [np.concatenate(fragments[a:b]) for a,b in zip(CUTS24,CUTS24[1:])]
            bounds = page.get_image_rects(37)[0]
            cross,axis = segments(paths[311]),segments(paths[260])
            levels = np.array([np.delete(LEVELS24,pair) for pair in combinations(range(4,19),2)])
        else:
            raise ValueError(f"No Smith isophote panel at {wave:g} μm")
    horizontal = cross[(cross[:,0,1]==cross[:,1,1]) & (np.abs(np.diff(cross[:,:,0],axis=1))[:,0]>10)][0]
    vertical = cross[(cross[:,0,0]==cross[:,1,0]) & (np.abs(np.diff(cross[:,:,1],axis=1))[:,0]>5)][0]
    star = np.array([vertical[0,0],horizontal[0,1]])
    top = axis[(axis[:,0,0]==axis[:,1,0]) & np.isclose(axis[:,0,1],bounds.y0,atol=.001)
               & np.isclose(np.diff(axis[:,:,1],axis=1)[:,0],2.838,atol=.003)]
    tick = np.median(np.diff(np.unique(top[:,0,0])))
    np.testing.assert_allclose(tick,21.14,atol=.03)
    return rings,bounds,star,2./tick,levels


def contour_tree(edges,pitch):
    lengths = np.linalg.norm(edges[:,1]-edges[:,0],axis=1)
    pieces = np.ceil(lengths/pitch).astype(int).clip(1)
    indices = np.repeat(np.arange(len(edges)),pieces+1)
    start = np.repeat(np.cumsum(pieces+1)-(pieces+1),pieces+1)
    fraction = (np.arange(len(indices))-start)/pieces[indices]
    points = edges[indices,0]+fraction[:,None]*(edges[indices,1]-edges[indices,0])
    return cKDTree(points)


def fig3_proxy():
    folder = SOURCE.parent/"outputs"
    registration = json.loads((folder/"decisions.json").read_text())["registration"]
    image = np.asarray(Image.open(folder/"fig3_left_rgb_cleaned.png").convert("RGB"),dtype=float)
    with np.load(folder/"i18_map.npz") as saved:
        signal_mask = saved["footprint"]
        annotation = saved["annotation_mask"]
    dy,dx = registration["fig3_arcsec_per_pixel_y"],registration["fig3_arcsec_per_pixel_x"]
    sx,sy = registration["fig3_star_xy"]
    east = -(np.arange(image.shape[1])-sx)*dx
    north = -(np.arange(image.shape[0])-sy)*dy
    background = np.median(image[15:60,15:60,:],axis=(0,1))
    green = np.clip(image[:,:,1]-background[1],0.,None)
    blue = np.clip(image[:,:,2]-background[2],0.,None)
    weight = np.log(10.3/8.8)/np.log(12.5/8.8)
    proxy = np.expm1(weight*np.log1p(green)+(1.-weight)*np.log1p(blue))
    proxy[~signal_mask|annotation] = 0.
    return east,north,proxy


def fill_from_fig3(east,north,brightness,field):
    color_e,color_n,proxy = fig3_proxy()
    axis = np.sin(PA)*east[None,:]+np.cos(PA)*north[:,None]
    u = (east-color_e[0])/(color_e[1]-color_e[0])
    v = (north-color_n[0])/(color_n[1]-color_n[0])
    vv,uu = np.meshgrid(v,u,indexing="ij")
    sampled = map_coordinates(proxy,[vv,uu],order=1,mode="constant")
    overlap = (axis < -2.8)&(axis > -6.0)&(brightness>0.)&(sampled>2.)
    target = np.log(brightness[overlap])
    signal = np.log(sampled[overlap])
    if len(signal)<100:
        raise ValueError("Insufficient Fig. 3a overlap to calibrate the missing lobe")
    fit = least_squares(lambda p:p[0]+p[1]*signal-target,[3.,1.],loss="soft_l1",
                        f_scale=.25,bounds=([-10.,.2],[15.,3.]))
    # The proxy is a display-derived color mixture; allow correlated
    # normalization error of at least a factor of 1.5 on the added tail.
    sigma = max(np.log(1.5),float(np.sqrt(np.mean(fit.fun**2))))
    off = np.sin(PA)*color_e[None,:]+np.cos(PA)*color_n[:,None]
    inside = ((color_e[None,:]>=field[0][0])&(color_e[None,:]<=field[0][1])
             &(color_n[:,None]>=field[1][0])&(color_n[:,None]<=field[1][1]))
    use = (off < -FILL_EDGE)&~inside&(proxy>0.)
    estimate = np.exp(fit.x[0])*proxy[use]**fit.x[1]
    dx,dy = abs(color_e[1]-color_e[0]),abs(color_n[1]-color_n[0])
    added = dx*dy*np.histogram(off[use],EDGES,weights=estimate)[0]
    color_field = ((float(color_e.min()-dx/2),float(color_e.max()+dx/2)),
                   (float(color_n.min()-dy/2),float(color_n.max()+dy/2)))
    return added,sigma,color_field,fit.x.tolist()


def interpolate_profile(wave,samples=884,*,complete=False):
    rings,bounds,star,scale,levels = panel(wave)
    pitch = bounds.width/samples
    x = bounds.x0+(np.arange(samples)+.5)*pitch
    y = bounds.y0+(np.arange(samples)+.5)*bounds.height/samples
    peak = rings[-1].mean(axis=(0,1))
    masks = np.array([above_threshold(ring,x,y,peak) for ring in rings])
    violation = float(np.any(masks[1:] & ~masks[:-1],axis=0).mean())
    if violation>.005:
        raise ValueError(f"Non-nested contour fraction at {wave:g} μm: {violation:.3%}")
    bands = np.sum(np.logical_and.accumulate(masks,axis=0),axis=0)
    east,north = -(x-star[0])*scale,-(y-star[1])*scale
    offset = east[None,:]*np.sin(PA)+north[:,None]*np.cos(PA)
    foot = ((-(bounds.x1-star[0])*scale,-(bounds.x0-star[0])*scale),
            (-(bounds.y1-star[1])*scale,-(bounds.y0-star[1])*scale))
    pixel_area = pitch*bounds.height/samples*scale**2
    group_count = len(rings)
    trees = [contour_tree(r,pitch/4) for r in rings]
    area = np.zeros((group_count+1,len(EDGES)-1))
    flux = np.zeros((len(levels),len(EDGES)-1))
    alternate = np.zeros_like(flux)
    donor = np.zeros_like(flux)
    brightness = np.zeros_like(offset)
    for band in range(group_count+1):
        iy,ix = np.where(bands==band)
        axis = offset[iy,ix]
        keep = axis>=-FILL_EDGE if complete and wave==24.5 else np.ones(len(axis),dtype=bool)
        mirror = axis>FILL_EDGE if complete and wave==24.5 else np.zeros(len(axis),dtype=bool)
        area[band] = pixel_area*(np.histogram(axis[keep],EDGES)[0]+np.histogram(-axis[mirror],EDGES)[0])
        if band==0:
            continue
        if band==group_count:
            flux += levels[:,[-1]]*area[band]
            alternate += levels[:,[-1]]*area[band]
            donor += levels[:,[-1]]*(pixel_area*np.histogram(-axis[mirror],EDGES)[0])
            brightness[iy,ix] = levels[0,-1]
            continue
        points = np.column_stack((x[ix],y[iy]))
        lower = trees[band-1].query(points)[0]
        upper = trees[band].query(points)[0]
        weight = lower/np.maximum(lower+upper,np.finfo(float).eps)
        for i,lev in enumerate(levels):
            log_brightness = np.log(lev[band-1])+weight*np.log(lev[band]/lev[band-1])
            linear_brightness = lev[band-1]+weight*(lev[band]-lev[band-1])
            intensity = np.exp(log_brightness)
            reflected = pixel_area*np.histogram(-axis[mirror],EDGES,weights=intensity[mirror])[0]
            flux[i] += pixel_area*np.histogram(axis[keep],EDGES,weights=intensity[keep])[0]+reflected
            donor[i] += reflected
            alternate[i] += pixel_area*(np.histogram(axis[keep],EDGES,weights=linear_brightness[keep])[0]
                                        +np.histogram(-axis[mirror],EDGES,weights=linear_brightness[mirror])[0])
            if wave==10.3:
                brightness[iy,ix] = intensity
    lower_flux = np.column_stack((np.zeros(len(levels)),levels))@area
    upper_flux = np.column_stack((np.zeros(len(levels)),levels[:,1:],levels[:,-1]))@area
    color_field = None
    calibration = None
    added = np.median(donor,axis=0)
    sigma = np.log(1.5)
    if complete and wave==10.3:
        added,sigma,color_field,calibration = fill_from_fig3(east,north,brightness,foot)
        flux += added
        alternate += added
        lower_flux += added
        upper_flux += added
    return dict(flux=np.median(flux,axis=0),alternatives=np.concatenate((flux,alternate)),
                bracket=np.array([lower_flux.min(axis=0),upper_flux.max(axis=0)]),
                below=area[0]*levels[:,0].max(),field=foot,nesting=violation,added=added,
                completion_sigma=sigma,color_field=color_field,proxy_calibration=calibration)
