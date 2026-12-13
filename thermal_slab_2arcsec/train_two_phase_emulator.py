"""Build a training and held-out library for joint two-phase shell inference."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from extract_homunculus_regions import SMITH_DATA, SMITH_REGION_FILES
from homunculus_shell import SmithShell
from model_homunculus import PROFILES
from model_two_phase_shell import experiment, iron_index


FIT_WHOLE_WAVE = np.array([7., 8.8, 10.3, 12.5, 18., 24.5, 30., 40., 50., 60., 75.,
                           85., 100., 125., 150., 200., 250., 315., 400., 500., 650.])
REGIONAL_FILLINGS = np.array([0., .1, .25, .5, .75, .9, 1.])
LOW = np.array([np.log(.35), np.log(2.), .06, 0., 1.7])
HIGH = np.array([np.log(12.), np.log(36.), .94, .15, 4.5])
DIMENSION = (15, 48, 4, 44, 9, 30, 180)
CUTOFF_BOUNDS_UM = (1., 40.)
CUTOFF_DIMENSION = (15, 48, 12, 44, 9, 30, 180)


def data_wavelengths():
    region = [np.loadtxt(SMITH_DATA/name, delimiter=",") for name in SMITH_REGION_FILES]
    waves = np.unique(np.r_[FIT_WHOLE_WAVE, 4.8, 1000., np.geomspace(4.8, 1000, 74),
                            *[np.maximum(r[:, 0], 4.8) for r in region]])
    return waves


def calculate(task):
    point, output = task
    log_rare, log_dense, fraction, alpha, p = point[:5]
    varied_cutoffs = len(point) == 7
    max_radii = np.exp(point[5:]) if varied_cutoffs else (5., 5.)
    # Worker output is deliberately limited to one status line per independent solve.
    with redirect_stdout(StringIO()):
        model = experiment(SmithShell(PROFILES), data_wavelengths(),
                           CUTOFF_DIMENSION if varied_cutoffs else DIMENSION,
                           [fraction, .5, .5], np.exp([log_rare, log_dense]), output,
                           max_radii=max_radii)
        result, qa = model(alpha, p, regional_grid=REGIONAL_FILLINGS)
    if abs(qa["weighted_escape_fraction"]-1) > .003 or np.any(result <= 0.):
        raise RuntimeError(f"Invalid emulator input at {point}: {qa}")
    return np.log(result)


def cutoff_design(count, seed, posterior):
    """Cover the full prior and devote half the solves to the existing posterior region."""
    log_min, log_max = np.log(CUTOFF_BOUNDS_UM)
    unit = qmc.LatinHypercube(7, seed=seed).random(2*count)
    draws = qmc.scale(unit, np.r_[LOW, log_min, log_min], np.r_[HIGH, log_max, log_max])
    points = draws[draws[:, 0] < draws[:, 1]][:count]
    if len(points) != count:
        raise RuntimeError("Not enough distinct ordered phase masses")
    rng = np.random.default_rng(seed)
    local = rng.choice(count, count//2, replace=False)
    sample = rng.choice(len(posterior), len(local), replace=False)
    points[local, :5] = posterior[sample]
    points[:, 5:] = np.sort(points[:, 5:], axis=1)
    # Add support along the equality line, including the old (5, 5) control.
    diagonal = rng.choice(count, max(2, count//8), replace=False)
    points[diagonal, 5:] = rng.uniform(log_min, log_max, (len(diagonal), 1))
    points[diagonal[::2], 5:] = np.log(5.)
    return points


def extension_design(count, seed, posterior, low, old_high, high):
    """Sample the new domain, with extra coverage near the previous fit."""
    unit = qmc.LatinHypercube(7, seed=seed).random(2*count)
    points = qmc.scale(unit, low, high)
    points = points[points[:, 0] < points[:, 1]][:count]
    rng = np.random.default_rng(seed)
    local = slice(count//3, None)
    points[local] = posterior[rng.choice(len(posterior), len(points[local]), replace=False)]
    # Cover high iron, steep slopes, and their intersection, bridging the old boundary.
    for offset in range(3):
        rows = slice(offset, count, 3)
        if offset != 1:
            points[rows, 3] = rng.uniform(old_high[3]-.03, high[3], len(points[rows]))
        if offset != 0:
            points[rows, 4] = rng.uniform(old_high[4]-.3, high[4], len(points[rows]))
    points[:, 5:] = np.sort(points[:, 5:], axis=1)
    return points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--train", type=int, default=192)
    parser.add_argument("--validate", type=int, default=32)
    parser.add_argument("--cutoff-reference", type=Path,
                         help="Fixed-cutoff posterior NPZ; enables phase-dependent cutoff training")
    parser.add_argument("--extend-library", type=Path, help="Reuse a trained ordered-cutoff library")
    parser.add_argument("--iron-max", type=float, default=.20)
    parser.add_argument("--slope-max", type=float, default=6.)
    args = parser.parse_args()
    if args.extend_library and not args.cutoff_reference:
        parser.error("--extend-library requires the original joint posterior as --cutoff-reference")
    if args.extend_library and args.extend_library.resolve() == (args.output/"shell_library.npz").resolve():
        parser.error("Write the extension to a separate directory")
    args.output.mkdir(parents=True, exist_ok=True)
    iron_index(np.array([7.]), args.output)
    if args.cutoff_reference:
        with np.load(args.cutoff_reference) as archive:
            retained = archive["retained_z"]
            posterior = retained.reshape(-1, retained.shape[-1])
            posterior = posterior[:, [0, 1, 2, 3, 4, 13, 14]] if args.extend_library else posterior[:, :5]
    if args.extend_library:
        with np.load(args.extend_library) as archive:
            previous_library = {key: archive[key] for key in
                                ("points", "log_spectra", "n_train", "input_low", "input_high")}
        input_low = previous_library["input_low"]
        old_high = previous_library["input_high"]
        input_high = old_high.copy()
        input_high[3:5] = args.iron_max, args.slope_max
        if not (old_high[3] < input_high[3] <= 1. and old_high[4] < input_high[4] < np.inf):
            parser.error("New iron and slope ceilings must extend the old ranges")
    tasks = []
    for count, seed in ((args.train, 1801), (args.validate, 1802)):
        if args.extend_library:
            tasks.extend(extension_design(count, seed, posterior, input_low, old_high, input_high))
            continue
        elif args.cutoff_reference:
            tasks.extend(cutoff_design(count, seed, posterior))
            continue
        draws = qmc.scale(qmc.LatinHypercube(5, seed=seed).random(2*count), LOW, HIGH)
        draws = draws[draws[:, 0] < draws[:, 1]][:count]
        if len(draws) != count:
            raise RuntimeError("Not enough distinct ordered phase masses")
        tasks.extend(draws)
    points = np.asarray(tasks)
    values = []
    checkpoint = args.output/"shell_library_partial.npz"
    if args.cutoff_reference and checkpoint.exists():
        with np.load(checkpoint) as previous:
            if not np.array_equal(points, previous["points"]):
                raise ValueError("The partial library uses a different design.")
            values.extend(previous["log_spectra"])
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for result in executor.map(calculate, [(p, args.output) for p in points[len(values):]]):
            values.append(result)
            if len(values) % 16 == 0 or len(values) == len(points):
                if args.cutoff_reference:
                    temporary = checkpoint.with_name("shell_library_checkpoint.npz")
                    np.savez_compressed(temporary, points=points, log_spectra=np.asarray(values))
                    temporary.replace(checkpoint)
                print(f"Transfer solves: {len(values)}/{len(points)}", flush=True)
    extra = {}
    n_train = args.train
    if args.cutoff_reference:
        low, high = np.log(CUTOFF_BOUNDS_UM)
        extra = dict(input_low=np.r_[LOW, low, low], input_high=np.r_[HIGH, high, high],
                     input_columns=[0, 1, 2, 3, 4, 14, 15], mesh=CUTOFF_DIMENSION)
    if args.extend_library:
        n_old = int(previous_library["n_train"])
        old_points, old_values = previous_library["points"], previous_library["log_spectra"]
        points = np.vstack((old_points[:n_old], points[:n_train], old_points[n_old:], points[n_train:]))
        values = np.concatenate((old_values[:n_old], values[:n_train], old_values[n_old:], values[n_train:]))
        n_train += n_old
        extra.update(input_low=input_low, input_high=input_high, n_extension_validation=args.validate)
    np.savez_compressed(args.output/"shell_library.npz", points=points, log_spectra=np.asarray(values),
                         wave=data_wavelengths(), n_train=n_train, regional_fillings=REGIONAL_FILLINGS,
                         **extra)


if __name__ == "__main__":
    main()
