#!/usr/bin/env python3
"""Keep relevant_only_codes_and_figs/ equal to the CURRENT paper inputs.

Created by Claude (Anthropic), 2026-11-16, at the user's request.

How to use (any agent, every time a figure, script or the manuscript changes):
  1. Edit MANIFEST below: point the entry at the new source file.
  2. Run:  python3 relevant_only_codes_and_figs/sync_relevant.py
Each entry is copied to a FIXED name, so a new version simply replaces the
old one.  Anything in the folder that is no longer in MANIFEST is moved
("knocked out") to _superseded/<date>/, never silently kept.
The manuscript copy here has its \\includegraphics paths rewritten to the
fixed figure names, so this folder + figures/ compiles on its own.
"""
from __future__ import annotations

import datetime as dt
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SRC = "publication_code/src/"
# R_eff anchor work (diagnostic only, not current figures): publication_code/results/claude_reff/
FIG = "publication_code/figures/"
GR = "publication_code/results/claude_reff/good_run/"  # adopted good run (Smith rear), 2026-11-23

# destination (inside this folder)  ->  source (relative to the repo root)
MANIFEST = {
    # ---------------- manuscript ----------------
    "manuscript/Homunculus_Mass_from_IR_current.tex": "Homunculus_Mass_from_IR_final_2026-11-24_mac_draft.tex",
    # ---------------- figures (fixed names) ----------------
    "figures/fig01_apertures.png": "output/paper_revision/figures/color_areas_1,2.png",
    "figures/fig02_los_column.png": "output/paper_revision/figures/homunculus_column_per_unit_mass_fireglow.png",
    "figures/fig02_los_column.pdf": "output/paper_revision/figures/homunculus_column_per_unit_mass_fireglow.pdf",
    "figures/fig03_single_phase_fit.pdf": FIG + "single_phase_joint_fit_calibrated_pp_bw.pdf",
    "figures/fig03_single_phase_fit.png": FIG + "single_phase_joint_fit_calibrated_pp_bw.png",
    "figures/fig04_two_phase_geometry.pdf": GR + "figures/two_phase_transfer_geometry.pdf",
    "figures/fig04_two_phase_geometry.png": GR + "figures/two_phase_transfer_geometry.png",
    "figures/fig05_two_phase_fit.pdf": GR + "figures/two_phase_joint_fit_ratio_calibrated_pp_bw.pdf",
    "figures/fig05_two_phase_fit.png": GR + "figures/two_phase_joint_fit_ratio_calibrated_pp_bw.png",
    "figures/fig06_major_axis_profile.pdf": GR + "figures/residual_flux_major_axis_profile_no_rescaling_paper.pdf",
    "figures/fig06_major_axis_profile.png": GR + "figures/residual_flux_major_axis_profile_no_rescaling_paper.png",
    "figures/fig07_2d_maps_alpha_mixture.pdf": GR + "figures/residual_flux_2d_comparison_alpha_mixture_no_rescaling_paper.pdf",
    "figures/fig07_2d_maps_alpha_mixture.png": GR + "figures/residual_flux_2d_comparison_alpha_mixture_no_rescaling_paper.png",
    "figures/fig08_hidden_component.pdf": GR + "figures/figure8_temperature_energy_constrained_twoface_paper.pdf",
    "figures/fig08_hidden_component.png": GR + "figures/figure8_temperature_energy_constrained_twoface_paper.png",
    "figures/fig09_model_schematic.pdf": FIG + "homunculus_model_schematic.pdf",
    "figures/fig09_model_schematic.png": FIG + "homunculus_model_schematic.png",
    "figures/fig09_model_schematic_intuitive.pdf": FIG + "homunculus_model_schematic_intuitive.pdf",
    "figures/fig09_model_schematic_intuitive.png": FIG + "homunculus_model_schematic_intuitive.png",
    # ---------------- codes (reference copies; run them from their source path) ----------------
    "codes/fig02_make_column_density_publication_figure.py": "make_column_density_publication_figure.py",  # Nir's code, kept by Alona's choice (2026-11-25)
    "codes/fig03_fig05_make_calibrated_fit_figures.py": SRC + "make_calibrated_fit_figures.py",
    "codes/fig04_make_two_phase_geometry_figure.py": GR + "make_fig4_smith_rear.py",
    "codes/fig05_make_two_phase_fit_smith_rear.py": GR + "make_fig5_smith_rear.py",
    "codes/fig06_make_figure6.py": SRC + "make_figure6_medianA.py",
    "codes/fig06_make_figure6_paper_style.py": GR + "make_figure6_paper_trapped.py",
    "codes/fig09_glass.py": "publication_code/results/claude_reff/schematic/glass.py",
    "codes/fig09_glass3d.py": "publication_code/results/claude_reff/schematic/glass3d.py",
    "codes/fig09_glass_oblique.py": "publication_code/results/claude_reff/schematic/glass_oblique.py",
    "codes/fig09_compose_oblique.py": "publication_code/results/claude_reff/schematic/compose_oblique.py",
    "codes/fig09_model3d.py": "publication_code/results/claude_reff/schematic/model3d.py",
    "codes/fig09_intuitive_shell_cutaway.py": "publication_code/results/claude_reff/schematic/figure9_intuitive_shell_cutaway.py",
    "codes/sec5_kinetic_energy.py": GR + "sec5_kinetic_energy.py",
    # ---------------- imported modules and geometry inputs (codes/lib keeps original file names) ----------------
    "codes/lib/calculate_area2_two_wall_los_response.py": "calculate_area2_two_wall_los_response.py",
    "codes/lib/claude_reff_analysis.py": "publication_code/results/claude_reff/claude_reff_analysis.py",
    "codes/lib/build_area_flux_per_column_2d_maps.py": "publication_code/src/build_area_flux_per_column_2d_maps.py",
    "codes/lib/build_area_flux_per_column_latitude_profiles.py": "publication_code/src/build_area_flux_per_column_latitude_profiles.py",
    "codes/lib/build_front_effective_temperature_2d.py": "publication_code/src/build_front_effective_temperature_2d.py",
    "codes/lib/build_parallel_major_axis_slices_and_total_spectrum.py": "publication_code/src/build_parallel_major_axis_slices_and_total_spectrum.py",
    "codes/lib/build_smith_surface_effective_temperature_2d.py": "publication_code/src/build_smith_surface_effective_temperature_2d.py",
    "codes/lib/build_universal_fraction_whole_nebula_flux.py": "publication_code/src/build_universal_fraction_whole_nebula_flux.py",
    "codes/lib/build_whole_nebula_products.py": "publication_code/src/build_whole_nebula_products.py",
    "codes/lib/calculate_single_phase_mass.py": "publication_code/src/calculate_single_phase_mass.py",
    "codes/lib/compare_nominal_iso_aperture.py": "publication_code/src/compare_nominal_iso_aperture.py",
    "codes/lib/fit_heterogeneous_alpha.py": "publication_code/src/fit_heterogeneous_alpha.py",
    "codes/lib/hidden_component_model.py": "publication_code/src/hidden_component_model.py",
    "codes/lib/project_paths.py": "publication_code/src/project_paths.py",
    "codes/lib/run_two_phase_ratio_validation.py": "publication_code/src/run_two_phase_ratio_validation.py",
    "codes/lib/scan_figure8_alpha_hidden_tau_gradient.py": "publication_code/src/scan_figure8_alpha_hidden_tau_gradient.py",
    "codes/lib/scan_figure8_alpha_hidden_temperature_gradient.py": "publication_code/src/scan_figure8_alpha_hidden_temperature_gradient.py",
    "codes/lib/single_phase_fit.py": "publication_code/src/single_phase_fit.py",
    "codes/lib/temperature_scaling.py": "publication_code/src/temperature_scaling.py",
    "codes/lib/two_phase_aligned.py": "publication_code/src/two_phase_aligned.py",
    "codes/lib/two_phase_base.py": "publication_code/src/two_phase_base.py",
    "codes/lib/two_phase_fit.py": "publication_code/src/two_phase_fit.py",
    "codes/lib/two_phase_geometry.py": "publication_code/src/two_phase_geometry.py",
    "codes/lib/build_smith_two_wall_geometry.jl": "build_smith_two_wall_geometry.jl",
    "codes/lib/calculate_los_correction.jl": "homunculus-los-gui/tools/calculate_los_correction.jl",
    "codes/lib/area2_box_geometry.json": "publication_code/results/claude_reff/smith_rear/area2_box_geometry.json",
    "codes/lib/thick_shell.py": "publication_code/results/claude_reff/thick_shell/thick_shell.py",
    "codes/fig07_make_figure7.py": SRC + "make_figure7_alpha_mixture.py",
    "codes/fig07_make_figure7_paper_style.py": GR + "make_figure7_paper_trapped.py",
    "codes/fig08_make_figure8_paper_style.py": GR + "make_figure8_paper_trapped.py",
    "codes/fig08_mcmc_trapped_radiation.py": GR + "run_fig8_trapped.py",
    "codes/fig08_emulator_trapped_radiation.py": GR + "fig8_trapped/build_emulator_trapped.py",
    "codes/goodrun_update_tex_hidden_section.py": GR + "update_tex_hidden.py",
    "codes/goodrun_hidden_section_2026-11-24.tex": GR + "hidden_section_2026-11-24.tex",
    # ---------------- good run (Smith rear) drivers ----------------
    "codes/goodrun_driver_fig8_inputs_and_mcmc.py": GR + "good_run.py",
    "codes/goodrun_fig06_fig07_build_maps.py": GR + "build_maps.py",
    "codes/goodrun_mcmc_smith_rear_run.py": "publication_code/results/claude_reff/smith_rear/run_sensitivity.py",
    "codes/goodrun_area2_box_geometry.py": "publication_code/results/claude_reff/smith_rear/area2_box_geometry.py",
    "codes/goodrun_area2_front80_variant.py": "publication_code/results/claude_reff/smith_rear/add_front80_variant.py",
    "codes/goodrun_stl_ray.py": "publication_code/results/claude_reff/smith_rear/stl_ray.py",
    "codes/goodrun_masses_at_160yr.py": "publication_code/results/claude_reff/age160/masses_at_160yr.py",
    "codes/fig06_fig07_build_figure2_2d_emission_no_rescaling.py": SRC + "build_figure2_2d_emission_no_rescaling.py",
    "codes/fig06_fig07_extract_figure2_no_rescaling_from_medianA.py": SRC + "extract_figure2_no_rescaling_from_medianA.py",
    "codes/fig08_continue_twoface_energy_constrained.py": SRC + "continue_figure8_twoface_energy_constrained.py",
    "codes/fig08_mcmc_temperature_energy_constrained.py": SRC + "mcmc_figure8_temperature_energy_constrained.py",
    "codes/fig08_input_build_alpha_hidden_posterior.py": SRC + "build_figure8_alpha_hidden_posterior.py",
    "codes/fig08_dep_depth_resolved_foreground.py": SRC + "build_figure8_depth_resolved_foreground.py",
    "codes/fig08_dep_geometric_foreground_heating.py": SRC + "build_figure8_geometric_foreground_heating.py",
    "codes/fig08_dep_mcmc_alpha_tau_components.py": SRC + "mcmc_figure8_alpha_tau_components.py",
    "codes/mcmc_single_phase_run.py": SRC + "run_single_phase_global_calibration.py",
    "codes/mcmc_single_phase_model.py": SRC + "single_phase_global_calibration_model.py",
    "codes/mcmc_two_phase_run.py": SRC + "run_two_phase_ratio_global_calibration.py",
    "codes/mcmc_two_phase_calibration_model.py": SRC + "two_phase_ratio_global_calibration_model.py",
    "codes/mcmc_two_phase_ratio_model.py": SRC + "two_phase_ratio_model.py",
}

# manuscript \includegraphics source name -> fixed name in figures/
TEX_FIGURES = {
    # Current fixed names.  These mappings add the ../ prefix required when
    # the synchronized manuscript is stored in manuscript/.
    "figures/fig01_apertures.png": "figures/fig01_apertures.png",
    "figures/fig02_los_column.png": "figures/fig02_los_column.png",
    "figures/fig03_single_phase_fit.pdf": "figures/fig03_single_phase_fit.pdf",
    "figures/fig04_two_phase_geometry.pdf": "figures/fig04_two_phase_geometry.pdf",
    "figures/fig05_two_phase_fit.pdf": "figures/fig05_two_phase_fit.pdf",
    "figures/fig06_major_axis_profile.pdf": "figures/fig06_major_axis_profile.pdf",
    "figures/fig07_2d_maps_alpha_mixture.pdf": "figures/fig07_2d_maps_alpha_mixture.pdf",
    "figures/fig08_hidden_component.pdf": "figures/fig08_hidden_component.pdf",
    "figures/fig09_model_schematic.pdf": "figures/fig09_model_schematic.pdf",
    "figures/fig09_model_schematic_intuitive.pdf": "figures/fig09_model_schematic_intuitive.pdf",
    "figures/color_areas_1,2.png": "figures/fig01_apertures.png",
    "figures/single_phase_joint_fit_calibrated_pp_bw.pdf": "figures/fig03_single_phase_fit.pdf",
    "figures/two_phase_transfer_geometry.pdf": "figures/fig04_two_phase_geometry.pdf",
    "figures/two_phase_joint_fit_ratio_calibrated_pp_bw.pdf": "figures/fig05_two_phase_fit.pdf",
    "figures/residual_flux_major_axis_profile_no_rescaling.pdf": "figures/fig06_major_axis_profile.pdf",
    "figures/residual_flux_2d_comparison_alpha_mixture_no_rescaling.pdf": "figures/fig07_2d_maps_alpha_mixture.pdf",
    "figures/figure8_temperature_energy_constrained_twoface.pdf": "figures/fig08_hidden_component.pdf",
    "figures/residual_flux_major_axis_profile_no_rescaling_reff0824.pdf": "figures/fig06_major_axis_profile.pdf",
    "figures/residual_flux_2d_comparison_alpha_mixture_no_rescaling_reff0824.pdf": "figures/fig07_2d_maps_alpha_mixture.pdf",
    "figures/figure8_temperature_energy_constrained_twoface_reff0824.pdf": "figures/fig08_hidden_component.pdf",
    "figures/los.png": "figures/fig02_los_column.png",
}
TEX_DEST = "manuscript/Homunculus_Mass_from_IR_current.tex"


def content(dest: str, source: Path) -> bytes:
    data = source.read_bytes()
    if dest != TEX_DEST:
        return data
    text = data.decode("utf-8")
    for a, b in TEX_FIGURES.items():
        text = text.replace("{" + a + "}", "{../" + b + "}")
    return text.encode("utf-8")

KEEP = {"sync_relevant.py", "README.md"}


def main() -> None:
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M")
    missing = []
    for dest, src in MANIFEST.items():
        source = REPO / src
        target = HERE / dest
        if not source.exists():
            missing.append(src)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        new = content(dest, source)
        if target.exists() and target.read_bytes() == new:
            continue
        if target.exists():  # knock the old version out
            old = HERE / "_superseded" / stamp / dest
            old.parent.mkdir(parents=True, exist_ok=True)
            target.rename(old)
        target.write_bytes(new)
        shutil.copystat(source, target)
        print("updated", dest, "<-", src)
    # knock out anything no longer listed
    for path in sorted(HERE.rglob("*")):
        rel = path.relative_to(HERE).as_posix()
        if path.is_dir() or rel.startswith("_superseded/") or rel in KEEP or rel in MANIFEST:
            continue
        old = HERE / "_superseded" / stamp / rel
        old.parent.mkdir(parents=True, exist_ok=True)
        path.rename(old)
        print("knocked out", rel)
    if missing:
        print("MISSING sources:", *missing, sep="\n  ")


if __name__ == "__main__":
    main()
