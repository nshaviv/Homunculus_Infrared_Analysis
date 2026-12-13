# Two recent Homunculus models

| Model | Technical description | Results |
|---|---|---|
| Nominal unified wall with a ±3″ torus | [Model assumptions, equations and algorithms](nominal/nominal_unified_wall_model.md) | [Manuscript](nominal/homunculus_mass_history.pdf) · [Spectra](nominal/smith_interpolated_fit_spectra.pdf) · [Major-axis profiles](nominal/smith_interpolated_fit_profiles.pdf) · [Maps](nominal/smith_interpolated_fit_maps.pdf) |
| Archived corundum wall refit | [Model assumptions, equations and algorithms](corundum/archived_corundum_wall_model.md) | [Aperture spectra](corundum/lobe_corundum_fit_all_apertures.pdf) · [Major-axis profiles](corundum/lobe_corundum_spatial.pdf) · [Maps](corundum/lobe_corundum_spatial_maps.pdf) |

The **conditional ±2.5″ corundum MCMC** extends the nominal model and is grouped with the corundum results: [spectra](corundum/corundum_nominal_2p5_mcmc_spectra.pdf) · [profiles](corundum/corundum_nominal_2p5_mcmc_profiles.pdf) · [fit summary](corundum/corundum_nominal_2p5_mcmc.json) · [chains](corundum/corundum_nominal_2p5_mcmc.npz).

Rebuild the manuscript with `latexmk -pdf homunculus_mass_history.tex` from `nominal/` using AASTeX 6.3.1. Shared transfer code stays in `thermal_slab_2arcsec/`, with commands in the technical descriptions. Rerunning the transfer and sampling requires the earlier workspace model libraries and reference chains, plus the laboratory optical tables.
