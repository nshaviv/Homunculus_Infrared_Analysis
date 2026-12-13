"""Train a shell emulator on 18 μm minor-axis-integrated profiles."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from functools import lru_cache, partial
from io import StringIO
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from homunculus_shell import SmithShell
from model_homunculus import PROFILES
from model_two_phase_shell import experiment
from plot_weighted_major_axis_18um import model_grid, observed_profile, PROFILE_PA, PSF_FWHM
from sample_lobe_grain_cutoffs import LIBRARY, MCMC
from train_two_phase_emulator import CUTOFF_DIMENSION


PROFILE_LIBRARY = LIBRARY.with_name("major_axis_library.npz")
PIXEL = .2
EDGES = np.linspace(-12., 12., 31)
FIT_BINS = np.abs((EDGES[1:]+EDGES[:-1])/2) < 7.2


@lru_cache(maxsize=1)
def geometry():
    _, _, field = observed_profile()
    return model_grid(field, PIXEL)


@lru_cache(maxsize=1)
def smith_10p3_footprint():
    """Published Fig. 1(c) panel bounds, referenced to its stellar cross."""
    scale = 2./21.14
    return np.array([[-64.4753,77.3851],[-77.3844,64.4760]])*scale


def profile_footprint(field=None,completion=None):
    east,north,inside,size = geometry() if field is None else model_grid(field,PIXEL)
    if completion is not None:
        x = east*np.sin(PROFILE_PA)+north*np.cos(PROFILE_PA)
        missing = x < -5.
        if completion == "mirror":
            reflected = inside.reshape(size,size)[:,::-1].ravel()
            inside = np.where(missing,reflected,inside)
        else:
            color_field = np.asarray(completion)
            _,_,color,size = model_grid(color_field,PIXEL)
            inside = inside|(missing&color)
    return inside,size


def project(intensity, field=None, *, fine=False, fwhm=PSF_FWHM, completion=None):
    inside,size = profile_footprint(field,completion)
    sigma = fwhm/(np.sqrt(8*np.log(2))*PIXEL)
    convolved = gaussian_filter(intensity.reshape(size, size), sigma, mode="constant")
    columns = (convolved*inside.reshape(size, size)).sum(axis=0)*PIXEL**2
    return columns if fine else columns.reshape(len(EDGES)-1, -1).sum(axis=1)


def calculate(point, wavelength=18.):
    east, north, _, _ = geometry()
    lo_rare, lo_dense, fraction, iron, slope, lo_cap_rare, lo_cap_dense = point
    with redirect_stdout(StringIO()):
        run = experiment(SmithShell(PROFILES), np.array([wavelength]), CUTOFF_DIMENSION,
                         [fraction, fraction, fraction], np.exp([lo_rare, lo_dense]), MCMC,
                         max_radii=np.exp([lo_cap_rare, lo_cap_dense]))
        maps, qa = run(iron, slope, sky_regions=[(east, north, fraction)])
    field = smith_10p3_footprint() if wavelength == 10.3 else None
    flux = project(maps[0][:, 0],field)[FIT_BINS]
    if abs(qa["weighted_escape_fraction"]-1) > .003 or np.any(flux <= 0):
        raise RuntimeError(f"Invalid spatial training profile for {point}.")
    return np.log(flux)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--shell-library", type=Path, default=LIBRARY)
    parser.add_argument("--reuse", type=Path, help="Reuse profiles for matching shell-library points")
    parser.add_argument("--wavelength",type=float,default=18.)
    parser.add_argument("--train-limit",type=int,help="Use this many of the available training points")
    args = parser.parse_args()
    output = args.shell_library.with_name(PROFILE_LIBRARY.name if args.wavelength==18. else
                                         f"major_axis_{args.wavelength:g}um_smith_field_library.npz")
    if args.reuse and args.wavelength != 18.:
        parser.error("--reuse is supported only for 18 μm")
    with np.load(args.shell_library) as library:
        fields = {key: library[key] for key in ("points", "input_low", "input_high", "input_columns", "n_train")}
        if "n_extension_validation" in library:
            fields["n_extension_validation"] = library["n_extension_validation"]
    if args.train_limit is not None:
        n = int(fields["n_train"])
        if not 1 <= args.train_limit <= n:
            parser.error("--train-limit must be within the available training count")
        subset = np.random.default_rng(331).choice(n,args.train_limit,replace=False)
        fields["points"] = fields["points"][np.r_[np.sort(subset),np.arange(n,len(fields["points"]))]]
        fields["n_train"] = args.train_limit
    points = fields["points"]
    checkpoint = output.with_suffix(".partial.npz")
    values = []
    if checkpoint.exists():
        with np.load(checkpoint) as previous:
            if not np.array_equal(previous["points"], points):
                raise ValueError("Checkpoint does not match the direct-transfer design.")
            values.extend(previous["log_spectra"][:, 0])
    known = {}
    if args.reuse:
        with np.load(args.reuse) as archive:
            known = {tuple(point): flux for point, flux in zip(archive["points"], archive["log_spectra"][:, 0])}
    remaining = points[len(values):]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        new_flux = pool.map(partial(calculate,wavelength=args.wavelength),
                            [point for point in remaining if tuple(point) not in known])
        for point in remaining:
            key = tuple(point)
            flux = known[key] if key in known else next(new_flux)
            values.append(flux)
            if len(values) % 16 == 0 or len(values) == len(points):
                temporary = checkpoint.with_suffix(".tmp.npz")
                np.savez_compressed(temporary, points=points, log_spectra=np.asarray(values)[:, None, :])
                temporary.replace(checkpoint)
                print(f"Direct profiles: {len(values)}/{len(points)}", flush=True)
    np.savez_compressed(output, **fields, log_spectra=np.asarray(values)[:, None, :],
                        wave=((EDGES[1:]+EDGES[:-1])/2)[FIT_BINS], regional_fillings=[],
                        edges_arcsec=EDGES, fit_bins=FIT_BINS, mesh=CUTOFF_DIMENSION)


if __name__ == "__main__":
    main()
