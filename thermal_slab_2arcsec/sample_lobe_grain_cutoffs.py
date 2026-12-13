"""Fit ordered rare and dense grain cutoffs in the shared-composition model."""

import argparse
import json
from pathlib import Path

import emcee
import numpy as np

from fit_exposed_wall import MIRAC
from fit_two_phase_mcmc import SIGMA_LOG, ShellEmulator, sample, split_rhat
from model_two_phase_shell import grain_tables, iron_index
from profile_shared_dust_mass import SharedDustModel
from show_shared_dust_mass_posterior import STEM
from test_veined_wall import HERE, MCMC
from train_two_phase_emulator import CUTOFF_DIMENSION


LIBRARY = HERE/"two_phase_cutoffs"/"shell_library.npz"
REFERENCE = STEM.with_name(f"{STEM.name}_free_ridge.npz")
OUTPUT = STEM.with_name("lobe_grain_cutoff_posterior")
MID_IR_JOINT = OUTPUT.with_name(f"{OUTPUT.name}_weights_1_2_2_major_axis_midir_x3").with_suffix(".npz")
MID_IR_X10_JOINT = OUTPUT.with_name(f"{OUTPUT.name}_weights_1_2_2_major_axis_midir_x10").with_suffix(".npz")


def emphasize_mid_ir(model, multiplier=3., aperture_targets=(10.,13.)):
    """Upweight 10–30 μm integrated points and the nearest Smith bands."""
    waves = (model.wave[model.indices[0]], MIRAC[1:,0], model.observations[3][:,0])
    selected = [(waves[0] >= 10.) & (waves[0] <= 30.)]
    for wave in waves[1:]:
        indices = np.abs(wave[:, None]-aperture_targets).argmin(axis=0)
        selected.append(np.isin(np.arange(len(wave)), indices))
    for mask, weight in zip(selected, model.point_multipliers):
        weight[:] = np.where(mask,multiplier,1.)
    return {name: wave[mask].tolist() for name, wave, mask in
            zip(("whole", "area1", "area2"), waves, selected)}


class PhaseCutoffModel(SharedDustModel):
    def __init__(self, emulator, detection_weights=(1., 1., 1.), patch_temperature_max=None):
        super().__init__(emulator, free_ridge=True, detection_weights=detection_weights)
        self.bounds[:5] = np.column_stack((emulator.input_low[:5], emulator.input_high[:5]))
        if patch_temperature_max is not None:
            lower = self.bounds[-2, 0]
            if not np.isfinite(patch_temperature_max) or patch_temperature_max <= lower:
                raise ValueError(f"Patch temperature ceiling must be finite and exceed {lower:g} K")
            self.bounds[-2, 1] = patch_temperature_max
            self.bounds[-1] = self.log_tau_bounds+self.planck10_offset(self.bounds[-2])
        at = self.shell_parameter_count
        self.cutoff_columns = slice(at, at+2)
        self.names = (*self.names[:at], "rare_a_max_um", "dense_a_max_um", *self.names[at:])
        cutoff_bounds = np.column_stack((emulator.input_low[-2:], emulator.input_high[-2:]))
        self.bounds = np.vstack((self.bounds[:at], cutoff_bounds, self.bounds[at:]))
        self.shell_parameter_count += 2
        self.cutoff_grid = np.linspace(cutoff_bounds[0, 0], cutoff_bounds[0, 1], 129)
        iron, _ = iron_index(self.wave, MCMC)
        tables = [grain_tables(self.wave, CUTOFF_DIMENSION[2], iron, np.exp(cap))
                  for cap in self.cutoff_grid]
        self.cutoff_radii = np.stack([radii for radii, _, _ in tables])
        self.cutoff_weights = tables[0][1]
        self.cutoff_extinction = np.stack([grains.sum(axis=1) for _, _, grains in tables])

    def foreground_extinction(self, z, selected):
        # The shell coordinates include the restored zero-area knot parameter.
        cutoffs = z[:, self.emulator.input_columns[-2:]]
        grid = self.cutoff_grid
        left = np.clip(np.searchsorted(grid, cutoffs)-1, 0, len(grid)-2)
        fraction = (cutoffs-grid[left])/(grid[left+1]-grid[left])
        iron = z[:, 3, None]
        extinction = self.cutoff_extinction[:, :, selected]
        result = []
        for phase in range(2):
            def opacity_at(indices):
                weight = self.cutoff_weights*self.cutoff_radii[indices]**(4-z[:, 4, None])
                weight /= weight.sum(axis=1, keepdims=True)
                mixture = np.concatenate(((1-iron)*weight, iron*weight), axis=1)
                return np.einsum("ij,ijw->iw", mixture, extinction[indices])

            low = opacity_at(left[:, phase])
            high = opacity_at(left[:, phase]+1)
            result.append(low+fraction[:, phase, None]*(high-low))
        return tuple(result)

    def log_posterior(self, z):
        z = np.atleast_2d(z)
        cutoffs = z[:, self.cutoff_columns]
        valid = cutoffs[:, 0] <= cutoffs[:, 1]
        result = np.full(len(z), -np.inf)
        if np.any(valid):
            result[valid] = super().log_posterior(z[valid])
        return result

    def to_physical(self, z):
        physical = super().to_physical(z)
        physical[..., self.cutoff_columns] = np.exp(physical[..., self.cutoff_columns])
        return physical


def validation_summary(library, emulator, model):
    n = int(library["n_train"])
    errors = emulator.log_grid(library["points"][n:])-library["log_spectra"][n:]
    summary = dict(training=n, validation=len(errors), mesh=library["mesh"].tolist(),
                   validation_log_flux_errors=regional_errors(emulator, model, errors))
    if "n_extension_validation" in library:
        count = int(library["n_extension_validation"])
        summary["extension_validation"] = count
        summary["extension_validation_log_flux_errors"] = regional_errors(emulator, model, errors[-count:])
    return summary


def regional_errors(emulator, model, errors):
    by_footprint = []
    for i, selected in enumerate(model.indices):
        if i == 1:
            selected = np.union1d(selected, model.at_limit)
        count = len(emulator.fillings)
        channels = slice(0, 1) if i == 0 else slice(1+(i-1)*count, 1+i*count)
        rms = np.sqrt(np.mean(errors[:, channels][:, :, selected]**2, axis=0))
        by_footprint.append(dict(rms_median=float(np.median(rms)), rms_max=float(rms.max()),
                                 provisional_data_sigma_log=SIGMA_LOG[i]))
    return dict(zip(("whole", "area1", "area2"), by_footprint))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-steps", type=int, default=4500)
    parser.add_argument("--steps", type=int, default=26000)
    parser.add_argument("--seed", type=int, default=16539)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--proposal-samples", type=Path,
                        help="Use an existing chain to train the proposal; skip the pilot")
    parser.add_argument("--retune-proposal", action="store_true",
                        help="Run a fresh pilot before production, starting from the supplied archive")
    parser.add_argument("--shell-library", type=Path, default=LIBRARY)
    parser.add_argument("--patch-temperature-max", type=float, help="Area 1 warm-patch ceiling in K")
    parser.add_argument("--detection-weights", type=float, nargs=3, default=(1., 1., 1.),
                        metavar=("WHOLE", "AREA1", "AREA2"))
    parser.add_argument("--fit-major-axis", action="store_true", help="Add the 18 μm profile shape")
    parser.add_argument("--profile-log-error", type=float, default=.15)
    emphasis = parser.add_mutually_exclusive_group()
    emphasis.add_argument("--emphasize-mid-ir", action="store_true",
                          help="Triple the likelihood weights in selected mid-infrared bands")
    emphasis.add_argument("--mid-ir-x10", action="store_true",
                          help="Multiply mid-IR weights by ten, including the Smith bands near 9 μm")
    parser.add_argument("--output", type=Path, help="Output basename")
    args = parser.parse_args()
    if args.retune_proposal and not args.proposal_samples:
        parser.error("--retune-proposal requires --proposal-samples")
    if (args.shell_library != LIBRARY or args.patch_temperature_max is not None) and not args.output:
        parser.error("Specify a separate --output when changing the model bounds or library")
    multiplier = 10 if args.mid_ir_x10 else 3 if args.emphasize_mid_ir else 1
    targets = (9.,10.,13.) if args.mid_ir_x10 else (10.,13.)
    if args.output is None:
        weight_tag = "_".join(f"{weight:g}" for weight in args.detection_weights)
        args.output = OUTPUT if weight_tag == "1_1_1" else OUTPUT.with_name(
            f"{OUTPUT.name}_weights_{weight_tag.replace('.', 'p')}")
        if args.fit_major_axis:
            args.output = args.output.with_name(f"{args.output.name}_major_axis")
        if multiplier != 1:
            args.output = args.output.with_name(f"{args.output.name}_midir_x{multiplier}")
    if args.fit_major_axis and (not np.isfinite(args.profile_log_error) or args.profile_log_error <= 0):
        parser.error("--profile-log-error must be positive and finite")

    with np.load(args.shell_library) as library:
        emulator = ShellEmulator(library)
        if args.fit_major_axis:
            from fit_major_axis_profile import MajorAxisModel
            model = MajorAxisModel(emulator, args.detection_weights, args.profile_log_error,
                                   profile_library=args.shell_library.with_name("major_axis_library.npz"),
                                   patch_temperature_max=args.patch_temperature_max)
        else:
            model = PhaseCutoffModel(emulator, detection_weights=args.detection_weights,
                                     patch_temperature_max=args.patch_temperature_max)
        mid_ir_bands = emphasize_mid_ir(model,multiplier,targets) if multiplier != 1 else {}
        validation = validation_summary(library, emulator, model)
        if args.fit_major_axis:
            validation["major_axis_profile"] = model.profile_summary()
    print(json.dumps(validation, indent=2), flush=True)
    if mid_ir_bands:
        print(f"×{multiplier} bands (μm):", json.dumps(mid_ir_bands), flush=True)
    if args.validate_only:
        return

    rng = np.random.default_rng(args.seed)
    lo, hi = model.bounds[model.cutoff_columns][0]
    if args.proposal_samples:
        with np.load(args.proposal_samples) as archive:
            if list(archive["parameter_names"]) != list(model.names):
                raise ValueError("Proposal archive does not match the current parameterization.")
            old = archive["retained_z"].reshape(-1, len(model.names))
        pilot = old[rng.choice(len(old), min(len(old), 8000), replace=False)]
        if args.retune_proposal:
            pilot = pilot[np.isfinite(model.log_posterior(pilot))]
            print("Pilot: retuning for the new bounds", flush=True)
            pilot, _, _ = sample(model, args.pilot_steps, args.seed, pilot)
            pilot = pilot[:, args.pilot_steps//2:].reshape(-1, len(model.names))
    else:
        with np.load(REFERENCE) as archive:
            old = archive["retained_z"]
            old = old.reshape(-1, old.shape[-1])
            seed_draws = old[rng.choice(len(old), 3500, replace=False)]
        cut = np.sort(rng.uniform(lo, hi, (len(seed_draws), 2)), axis=1)
        i = model.cutoff_columns.start
        initial = np.concatenate((seed_draws[:, :i], cut, seed_draws[:, i:]), axis=1)
        initial = initial[np.isfinite(model.log_posterior(initial))]
        print("Pilot: ordered grain cutoffs", flush=True)
        pilot, _, _ = sample(model, args.pilot_steps, args.seed, initial)
        pilot = pilot[:, args.pilot_steps//2:].reshape(-1, len(model.names))
    print("Production: ordered grain cutoffs", flush=True)
    chain, logp, acceptance = sample(model, args.steps, args.seed+7, pilot)
    burn = args.steps//2
    retained, logp = chain[:, burn:], logp[:, burn:]
    physical = model.to_physical(retained)
    masses = physical[..., :2]
    rare, dense = np.moveaxis(physical[..., model.cutoff_columns], -1, 0)
    ratio = dense/rare
    q = [.025, .16, .5, .84, .975]
    derived = dict(lobe_sum=masses.sum(axis=-1), dense_to_rare_cutoff_ratio=ratio)
    quantities = {name: physical[..., j] for j, name in enumerate(model.names)}
    quantities.update(derived)
    best = retained[np.unravel_index(logp.argmax(), logp.shape)]
    summary = dict(
        quantiles=q, retained=logp.size, log_uniform_radius_bounds_um=np.exp([lo, hi]).tolist(),
        parameter_quantiles={name: np.quantile(values, q).tolist() for name, values in quantities.items()},
        best_sample=dict(zip(model.names, model.to_physical(best))),
        best_sample_log_posterior=float(logp.max()),
        posterior_probability_cutoff_ratio_above_2=float(np.mean(ratio > 2.)),
        prior_probability_cutoff_ratio_above_2=float((1-np.log(2.)/(hi-lo))**2),
        ensemble_mean_rank_split_rhat={name: split_rhat(values.mean(axis=2))
                                      for name, values in quantities.items()},
        maximum_autocorrelation_steps={
            name: max(float(emcee.autocorr.integrated_time(ensemble, tol=0).item()) for ensemble in values)
            for name, values in quantities.items()},
        mean_acceptance=acceptance.mean(axis=1).tolist(), seed=args.seed, burn=burn,
        pilot_steps=None if args.proposal_samples and not args.retune_proposal else args.pilot_steps,
        steps=args.steps,
        proposal_archive=None if not args.proposal_samples else str(args.proposal_samples),
        shell_library=str(args.shell_library),
        iron_mass_fraction_bounds=model.bounds[3].tolist(),
        grain_size_slope_bounds=model.bounds[4].tolist(),
        patch_temperature_bounds_K=model.bounds[-2].tolist(),
        detection_weights=dict(zip(("whole", "area1", "area2"), model.detection_weights.tolist())),
        area1_upper_limit_weight=1.,
        detection_weight_multiplier=multiplier,
        upweighted_detection_wavelengths_um=mid_ir_bands,
        tripled_detection_wavelengths_um=mid_ir_bands if multiplier == 3 else {},
        emulator=validation,
    )
    np.savez_compressed(args.output.with_suffix(".npz"), retained_z=retained, log_probability=logp,
                        parameter_names=model.names, masses_Msun=masses,
                        torus_mass_Msun=physical[..., model.names.index("torus_mass")],
                        torus_area_arcsec2=physical[..., model.names.index("torus_area")])
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
