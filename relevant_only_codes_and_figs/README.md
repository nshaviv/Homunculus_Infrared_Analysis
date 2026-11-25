# Relevant only: codes and figures

This folder holds **only the current version** of every paper figure, the
script behind it, the MCMC code, and the manuscript.  Created by Claude
(Anthropic), 2026-11-16, at the user's request.

## Rule (for every agent: Claude, GPT/Codex, others)

Whenever a figure, script, or the manuscript changes:
1. Point its entry in `MANIFEST` inside `sync_relevant.py` at the new source.
2. Run `python3 relevant_only_codes_and_figs/sync_relevant.py`.

The old version is moved to `_superseded/<date>/`.  Never edit files in this
folder by hand; edit the source and sync.

## Codes by paper section (2026-11-25)

Scripts import the modules in `codes/lib/` (original file names); put `codes/lib` on `PYTHONPATH`.
Large data inputs (posterior chains, maps, the STL) stay in `publication_code/` and are not copied here.

| Section | What | Script(s) in `codes/` |
|---|---|---|
| 2.3 Latitude structure, LOS conversion (Fig 2) | projected column per Msun; C_i = K_rad/K_LOS | `fig02_make_column_density_publication_figure.py` (Nir's code), `lib/calculate_los_correction.jl`, `lib/build_smith_two_wall_geometry.jl` |
| 3.1 Single-phase model (Fig 3, Table 1) | MCMC + figure | `mcmc_single_phase_run.py`, `mcmc_single_phase_model.py`, `fig03_fig05_make_calibrated_fit_figures.py` |
| 3.2 Two-phase model (Figs 4-5, Table 2) | joint MCMC with Smith rear wall (46.4 deg) | `goodrun_mcmc_smith_rear_run.py` (wraps `mcmc_two_phase_run.py`), `goodrun_area2_box_geometry.py`, `goodrun_area2_front80_variant.py`, `goodrun_stl_ray.py`, `lib/area2_box_geometry.json`, `lib/calculate_area2_two_wall_los_response.py`, `fig04_make_two_phase_geometry_figure.py`, `fig05_make_two_phase_fit_smith_rear.py` |
| 4 Lobe masses | masses at 160 yr | `goodrun_masses_at_160yr.py` (uses `mcmc_two_phase_ratio_model.calculate_mass_arrays`) |
| 5.1-5.2 Major-axis profile, 2D maps (Figs 6-7) | maps at the median-A draw, alpha from Sec 5.3 | `goodrun_fig06_fig07_build_maps.py`, `fig06_fig07_build_figure2_2d_emission_no_rescaling.py`, `fig06_make_figure6_paper_style.py`, `fig07_make_figure7_paper_style.py` |
| 5.3-5.4 Hidden component (Fig 8, Table 4) | inputs, trapped-radiation emulator, MCMC with L_b + L_lobes <= L*, layered screen heating | `goodrun_driver_fig8_inputs_and_mcmc.py` (fig8_inputs), `fig08_emulator_trapped_radiation.py`, `fig08_mcmc_trapped_radiation.py`, `fig08_mcmc_temperature_energy_constrained.py`, `fig08_dep_*.py`, `fig08_make_figure8_paper_style.py` |
| 5.6 Kinetic energy | lobes <v^2>; hidden v = R_b/160 yr | `sec5_kinetic_energy.py` |
| Manuscript text | hidden-section source and rebuild | `goodrun_hidden_section_2026-11-24.tex`, `goodrun_update_tex_hidden_section.py` |
| Fig 9 | schematic | `fig09_*.py` |

## Current contents (2026-11-23)

| Fig | File here | Script (in `codes/`) | Notes |
|---|---|---|---|
| 1 | `fig01_apertures.png` | none found | image only |
| 2 | `fig02_los_column` | `fig02_make_column_density_publication_figure.py` (Nir's code) | "fireglow" version; pixel-identical to Fig 2 in the 2026-11-10 paper PDF |
| 3 | `fig03_single_phase_fit` | `fig03_fig05_make_calibrated_fit_figures.py` | posterior-predictive, A = 0.366 |
| 4 | `fig04_two_phase_geometry` | `fig04_make_two_phase_geometry_figure.py` | good run: Smith rear at 46.4 deg (2026-11-23) |
| 5 | `fig05_two_phase_fit` | `fig05_make_two_phase_fit_smith_rear.py` | good run (Smith rear, chi2 46.4), A = 1.05 (2026-11-23) |
| 6 | `fig06_major_axis_profile` | `goodrun_fig06_fig07_build_maps.py` (maps), `fig06_make_figure6_paper_style.py` (plot) | good run, median-A draw 35339, no rescaling, T at R_1, alpha = 0.29 (2026-11-24) |
| 7 | `fig07_2d_maps_alpha_mixture` | `goodrun_fig06_fig07_build_maps.py` (maps), `fig07_make_figure7_paper_style.py` (plot) | good run, alpha = 0.29 (2026-11-24) |
| 8 | `fig08_hidden_component` | `goodrun_driver_fig8_inputs_and_mcmc.py` (inputs), `fig08_mcmc_trapped_radiation.py` (MCMC), `fig08_make_figure8_paper_style.py` (plot) | trapped-radiation placement R_b = (L*/2 pi sigma T^4)^1/2 = 1.36", L_b + L_lobes <= L*; alpha 0.29, T_b 396 K, area 5.64 arcsec2, M_b 6.30, M_f 2.21 Msun, chi2 541 (2026-11-25) |
| 9 | `fig09_model_schematic` | `fig09_glass.py` (shell, hidden cap, foreground), `fig09_glass3d.py` (rays: Area 1 tangent at 60 deg, Area 2 front wall at 80 deg; camera), `fig09_glass_oblique.py` (render), `fig09_compose_oblique.py` (3D lines, aperture squares, labels), `fig09_model3d.py` | oblique 3D illustration, 2026-11-22 |
| 9 alternate | `fig09_model_schematic_intuitive` | `fig09_intuitive_shell_cutaway.py` | exact HST-derived outline and aperture registration plus an explicitly non-metric LOS cutaway; Area 1 one shell path/no cavity, Area 2 rear wall/cavity/front wall, 2026-11-22 |

MCMC: `mcmc_two_phase_*` (ratio of densities + amplitude A, 5% + 3 Jy,
results `publication_code/results/two_phase_ratio_global_calibration_3jy/exact_lognormal`),
`mcmc_single_phase_*` (results `.../single_phase_global_calibration_3jy/primary`).

The codes here are reference copies.  They import other modules, so run them
from `publication_code/src/`.  `manuscript/Homunculus_Mass_from_IR_current.tex`
points at the fixed figure names in `figures/`.

R_eff temperature-anchor runs (2026-11-17) are diagnostics only: `publication_code/results/claude_reff/` (README there).
