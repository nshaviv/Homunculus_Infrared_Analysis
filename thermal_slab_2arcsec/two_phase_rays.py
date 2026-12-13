"""Formal transfer through two unresolved phases of the Smith wall."""

import numpy as np
from numba import njit

from homunculus_shell import AGE_IN, AGE_OUT, geometry, interpolate, intervals


@njit(nogil=True)
def trace_phases(east, north, inclination, pa, v, dv, mass, column_scale,
                 opacity, source, depth_mesh, steps, scan, fraction, grazing_cosine):
    """Return mixed-geometry and all-coherent rays, plus the grazing column weights."""
    waves = opacity.shape[1]
    images = np.zeros((len(east), waves, 2))
    columns = np.zeros((len(east), 2))
    c = np.cos(inclination)
    t = np.linspace(0., 1., steps+1)
    edges = np.where(t < .5, .5*(2*t)**2.5, 1-.5*(2*(1-t))**2.5)
    rare_extinction = opacity[0]*column_scale[0]
    dense_extinction = opacity[1]*column_scale[1]
    mixed_extinction = fraction*rare_extinction + (1-fraction)*dense_extinction
    rare_source_weight = fraction*rare_extinction/mixed_extinction
    work = np.empty((4, waves))
    for p in range(len(east)):
        a = np.sin(inclination)*(np.sin(pa)*east[p]+np.cos(pa)*north[p])
        b2 = east[p]**2+north[p]**2
        for left, right in intervals(b2, a, c, v, dv, scan):
            mid = (left+right)/2
            r, projection, beta, idx, speed = geometry(mid, b2, a, c, v)
            radial = mid/max(r, 1e-20)
            latitudinal = (np.sign(projection)*c-np.sin(beta)*radial)/max(np.cos(beta), 1e-12)
            tilt = interpolate(dv, idx)/speed
            mu = abs(radial-tilt*latitudinal)/np.hypot(1., tilt)
            grazing = mu < grazing_cosine
            for w in range(waves):
                work[0, w] = images[p, w, 1]
                work[1, w] = images[p, w, 1]
                work[2, w] = images[p, w, 0]
                work[3, w] = images[p, w, 0]
            for j in range(steps):
                dz = (right-left)*(edges[j+1]-edges[j])
                z = left+(right-left)*(edges[j+1]+edges[j])/2
                r, _, beta, idx, speed = geometry(z, b2, a, c, v)
                x = min(1., max(0., (r/speed*AGE_OUT-AGE_IN)/(AGE_OUT-AGE_IN)))
                k = min(max(np.searchsorted(depth_mesh, x)-1, 0), len(depth_mesh)-2)
                xf = (x-depth_mesh[k])/(depth_mesh[k+1]-depth_mesh[k])
                l = beta*(2/np.pi)*(source.shape[0]-1)
                i = min(int(l), source.shape[0]-2)
                lf = l-i
                dm = dz*interpolate(mass, idx)/(speed*r*r)
                columns[p, 0] += dm
                if grazing:
                    columns[p, 1] += dm
                for w in range(waves):
                    s0 = (1-lf)*((1-xf)*source[i,k,w,0]+xf*source[i,k+1,w,0]) + lf*(
                        (1-xf)*source[i+1,k,w,0]+xf*source[i+1,k+1,w,0])
                    s1 = (1-lf)*((1-xf)*source[i,k,w,1]+xf*source[i,k+1,w,1]) + lf*(
                        (1-xf)*source[i+1,k,w,1]+xf*source[i+1,k+1,w,1])
                    emit0 = -np.expm1(-dm*rare_extinction[w])
                    emit1 = -np.expm1(-dm*dense_extinction[w])
                    work[0,w] += (s0-work[0,w])*emit0
                    work[1,w] += (s1-work[1,w])*emit1
                    if grazing:
                        mixed = rare_source_weight[w]*s0+(1-rare_source_weight[w])*s1
                        work[2,w] += (mixed-work[2,w])*(-np.expm1(-dm*mixed_extinction[w]))
                    else:
                        work[2,w] += (s0-work[2,w])*emit0
                        work[3,w] += (s1-work[3,w])*emit1
            for w in range(waves):
                images[p,w,1] = fraction*work[0,w]+(1-fraction)*work[1,w]
                images[p,w,0] = work[2,w] if grazing else fraction*work[2,w]+(1-fraction)*work[3,w]
    return images, columns
