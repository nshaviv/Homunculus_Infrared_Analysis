"""Finite-duration Smith shell geometry and formal line-of-sight transfer."""

import numpy as np
from numba import njit
from scipy.integrate import trapezoid
from scipy.interpolate import PchipInterpolator

MSUN = 1.98847e33
YEAR = 31557600.0
AGE_IN = 142.9
AGE_OUT = 162.9
AGE_MID = (AGE_IN + AGE_OUT) / 2


class SmithShell:
    def __init__(self, profiles):
        table = np.genfromtxt(profiles, delimiter=",", names=True)
        latitude = np.deg2rad(table["theta_deg"])
        self.velocity = PchipInterpolator(latitude, table["velocity_kms"] * 1e5)
        self.mass = PchipInterpolator(latitude, table["mass_per_solid_angle_fraction_per_sr"])
        mesh = np.linspace(0, np.pi / 2, 4097)
        self.norm = 4 * np.pi * trapezoid(self.mass(mesh) * np.cos(mesh), mesh)
        self.vmax = float(np.max(self.velocity(mesh)))
        self.radius = self.vmax * AGE_OUT * YEAR
        self.geometry = (self.velocity(mesh) / self.vmax,
                         self.velocity.derivative()(mesh) / self.vmax,
                         self.mass(mesh) / self.norm)

    def slabs(self, latitude):
        """Return mid-radius, incidence cosine, and normal column per solar mass."""
        v = self.velocity(latitude)
        slope = self.velocity.derivative()(latitude) / v
        mu = 1 / np.hypot(1, slope)
        column = MSUN * self.mass(latitude) * mu / (
            self.norm * v**2 * AGE_IN * AGE_OUT * YEAR**2)
        return v * AGE_MID * YEAR, mu, column


@njit
def interpolate(table, index):
    i = min(int(index), len(table) - 2)
    return table[i] + (index - i) * (table[i + 1] - table[i])


@njit
def geometry(z, impact2, axial_offset, axial_direction, v):
    radius = np.sqrt(impact2 + z*z)
    projection = axial_offset + axial_direction*z
    sinlat = min(abs(projection) / max(radius, 1e-30), 1.)
    latitude = np.arcsin(sinlat)
    index = latitude * (2 / np.pi) * (len(v) - 1)
    return radius, projection, latitude, index, interpolate(v, index)


@njit
def age(z, b2, a, c, v):
    r, _, _, _, speed = geometry(z, b2, a, c, v)
    return r / speed


@njit
def age_slope(z, b2, a, c, v, dv):
    r, projection, _, i, speed = geometry(z, b2, a, c, v)
    r = max(r, 1e-30)
    slope = np.sign(projection) * (c*r*r - projection*z) / (
        r*r * np.sqrt(max(r*r - projection*projection, 1e-28)))
    return z / (r*speed) - r * interpolate(dv, i) * slope / speed**2


@njit
def intervals(b2, a, c, v, dv, scan):
    """Partition at extrema and the equator, then bracket both shell surfaces."""
    extent = np.sqrt(max(0., 1.000001 - b2))
    if extent == 0:
        return np.empty((0, 2))
    cuts = [-extent, extent]
    equator = -a / c if c != 0 else extent
    if -extent < equator < extent:
        cuts.append(equator)
    # Include the equator in the stationary-point scan: the derivative can jump.
    scan_edges = np.sort(np.array(cuts))
    for k in range(len(scan_edges) - 1):
        start, stop = scan_edges[k:k+2]
        left = start + 1e-12
        first = age_slope(left, b2, a, c, v, dv)
        for j in range(1, scan + 1):
            right = start + (stop - start) * j / scan - 1e-12
            second = age_slope(right, b2, a, c, v, dv)
            if first * second < 0:
                lo, hi = left, right
                for _ in range(32):
                    mid = (lo + hi) / 2
                    if age_slope(mid, b2, a, c, v, dv) * first > 0:
                        lo = mid
                    else:
                        hi = mid
                cuts.append((lo + hi) / 2)
            left, first = right, second
    splits = np.sort(np.array(cuts))
    for i in range(len(splits) - 1):
        left, right = splits[i:i+2]
        for boundary in (AGE_IN / AGE_OUT, 1.):
            f_left = age(left, b2, a, c, v) - boundary
            if f_left * (age(right, b2, a, c, v) - boundary) < 0:
                lo, hi = left, right
                for _ in range(35):
                    mid = (lo + hi) / 2
                    if (age(mid, b2, a, c, v) - boundary) * f_left > 0:
                        lo = mid
                    else:
                        hi = mid
                cuts.append((lo + hi) / 2)
    edges = np.sort(np.array(cuts))
    spans = np.empty((len(edges) - 1, 2))
    count = 0
    for i in range(len(edges) - 1):
        left, right = edges[i:i+2]
        if right - left > 1e-11 and AGE_IN / AGE_OUT <= age((left + right)/2, b2, a, c, v) <= 1:
            spans[count, 0], spans[count, 1] = left, right
            count += 1
    return spans[:count]


@njit
def cavity_rays(latitude, mu, v, dv, mass, column_scale, n_mu, n_phi):
    """Sample both emitting-ring visibility and first-flight absorption columns."""
    columns = np.zeros((len(latitude), n_mu * n_phi))
    view = np.zeros((len(latitude), len(latitude)))
    for i in range(len(latitude)):
        beta = latitude[i]
        # Local radial and increasing-latitude axes lie in the x-z plane.
        rhat = np.array([np.cos(beta), 0., np.sin(beta)])
        bhat = np.array([-np.sin(beta), 0., np.cos(beta)])
        slope = np.sqrt(max(0., 1 - mu[i]**2))
        # The Smith velocity derivative is nonnegative.
        normal = mu[i]*rhat - slope*bhat
        tangent = slope*rhat + mu[i]*bhat
        radial_fraction = AGE_IN/AGE_OUT * interpolate(v, beta*(2/np.pi)*(len(v)-1))
        position = radial_fraction * rhat
        for j in range(n_mu):
            q = np.sqrt((j + 0.5) / n_mu)
            for k in range(n_phi):
                phi = 2*np.pi*(k + 0.5)/n_phi
                direction = -q*normal + np.sqrt(1-q*q) * (
                    np.cos(phi)*tangent + np.sin(phi)*np.array([0., 1., 0.]))
                launch = np.dot(position, direction)
                b2 = np.dot(position, position) - launch*launch
                c = direction[2]
                a = position[2] - c*launch
                found = False
                for left, right in intervals(b2, a, c, v, dv, 96):
                    if right <= launch + 1e-8:
                        continue
                    if left <= launch + 1e-8:
                        continue
                    if not found:
                        target = geometry(left, b2, a, c, v)[2] * (2/np.pi) * (len(latitude)-1)
                        dest = min(int(target), len(latitude)-2)
                        view[i, dest] += 1 - (target - dest)
                        view[i, dest+1] += target - dest
                        found = True
                    for n in range(32):
                        z = left + (right-left)*(n+0.5)/32
                        r, _, _, index, speed = geometry(z, b2, a, c, v)
                        columns[i, j*n_phi+k] += column_scale*(right-left)/32 * (
                            interpolate(mass, index)/(speed*r*r))
    return columns, view/(n_mu*n_phi)


@njit(nogil=True)
def trace(east, north, inclination, pa, v, dv, mass, column_scale, opacity,
          source, depth_mesh, steps, scan, z_min=-np.inf):
    """Far-to-near formal transfer, with line integration over all shell spans."""
    images = np.zeros((len(east), len(opacity), len(column_scale)))
    columns = np.zeros(len(east))
    direction = np.cos(inclination)
    t = np.linspace(0., 1., steps + 1)
    # Resolve illuminated skins at the boundaries and still sample volume interiors.
    edges = np.where(t < .5, 0.5*(2*t)**2.5, 1 - 0.5*(2*(1-t))**2.5)
    for p in range(len(east)):
        offset = np.sin(inclination) * (np.sin(pa)*east[p] + np.cos(pa)*north[p])
        b2 = east[p]**2 + north[p]**2
        for left, right in intervals(b2, offset, direction, v, dv, scan):
            left = max(z_min, left)
            if right <= left:
                continue
            for j in range(steps):
                dz = (right-left)*(edges[j+1]-edges[j])
                z = left + (right-left)*(edges[j]+edges[j+1])/2
                r, _, beta, idx, speed = geometry(z, b2, offset, direction, v)
                x = min(1., max(0., (r/speed * AGE_OUT - AGE_IN) / (AGE_OUT - AGE_IN)))
                k = min(max(np.searchsorted(depth_mesh, x) - 1, 0), len(depth_mesh) - 2)
                xf = (x - depth_mesh[k])/(depth_mesh[k+1] - depth_mesh[k])
                l = beta*(2/np.pi)*(source.shape[0]-1)
                i = min(int(l), source.shape[0]-2)
                lf = l - i
                dm = dz*interpolate(mass, idx)/(speed*r*r)
                columns[p] += dm
                for w in range(len(opacity)):
                    for m in range(len(column_scale)):
                        tau = opacity[w]*column_scale[m]*dm
                        s0 = (1-xf)*source[i,k,w,m] + xf*source[i,k+1,w,m]
                        s1 = (1-xf)*source[i+1,k,w,m] + xf*source[i+1,k+1,w,m]
                        local = (1-lf)*s0 + lf*s1
                        intensity = images[p,w,m]
                        images[p,w,m] = intensity - (local - intensity)*np.expm1(-tau)
    return images, columns
