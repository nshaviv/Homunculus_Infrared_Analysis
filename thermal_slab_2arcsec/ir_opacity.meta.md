# Figure metadata

- New Mie opacity evaluation, December 2, 2026; no slab temperature or radiation-field solve. Run `OPENBLAS_NUM_THREADS=1 python3 thermal_slab_2arcsec/plot_ir_opacity.py` from the workspace root. Dependencies and the underlying optical-constant table are documented in [`thermal_slab.meta.md`](thermal_slab.meta.md); the optical-input SHA-256 is in [`summary.json`](summary.json).
- Homogeneous spherical astronomical silicate grains, solid density 3.2 g cm⁻³. Each panel averages per-grain mass opacities over a distribution uniform in dust mass per logarithmic radius, using 11 log-spaced radii. Extinction is the sum of the separately calculated absorption and scattering, checked at all wavelengths.
- Numerical data: [`ir_opacity.csv`](ir_opacity.csv). Wavelength in μm, opacities in cm² per gram of dust; no gas-to-dust conversion or column-density scaling. The wavelength grid spans the tabulated IR range from 2 to 1,000 μm and includes exact samples at 9.7, 18, 40, 100, and 200 μm.
- OpenCode session: `ses_dc88dd39bffet6A69aPKabJsTk`.
