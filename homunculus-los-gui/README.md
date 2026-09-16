# Homunculus Figure 2 LOS aperture GUI

Open `index.html` in a browser. The page is self-contained within this folder and does not need an internet connection or a local server.

## What it shows

- Base image: Figure 2's all-crossing, finite-duration (20 yr) column-density model. It retains the complete angular distribution and has no 10 degree equatorial cutoff.
- Overlay: the Smith et al. (2003) Figure 2d contour morphology, with spectral apertures 1 and 2 from the report.
- Live calculation: area-mean and shell-only line-of-sight column density inside each transformed aperture.
- Mass scaling: the source numerical grid is normalized to 1 solar mass, and every displayed density scales linearly with the entered shell mass.

The starting transform was obtained by matching the outer observed contour to the model silhouette. It is a morphology-based registration, not an astrometric WCS solution. Moving, rotating, or scaling the overlay immediately recomputes the aperture values.

## Initial 1-solar-mass result

| Region | Model coverage | Area-mean Sigma_LOS (g cm^-2) | Shell median (g cm^-2) | Shell 16th-84th percentile (g cm^-2) |
|---|---:|---:|---:|---:|
| 1 | 87.7% | 1.944e-2 | 1.964e-2 | 1.418e-2 to 3.158e-2 |
| 2 | 100.0% | 8.415e-3 | 8.378e-3 | 8.180e-3 to 8.705e-3 |

The area mean includes model-zero pixels inside the aperture. The shell-only statistics exclude those pixels. Region 1 partly crosses the modeled rim, so this distinction matters there.

The aperture-specific geometric amplification, received-mass correction cases, and aperture-to-total factors are derived in `LOS-CORRECTION-CALCULATION.md`; the machine-readable results are in `los-correction-by-region.csv`.

The numerical grid already implements

```text
Sigma_LOS = sum_k Sigma_surface,k / |n-hat_k dot ell-hat|.
```

Here `k` runs over every front/rear shell intersection. Therefore the GUI values are the summed LOS-corrected columns; no second inclination factor should be applied. For a mass `M` in solar masses,

```text
Sigma_LOS(M) = M * Sigma_LOS(1 solar mass).
```

## Rebuilding the local assets

The copied model image, transparent contour overlay, quantized numerical grid, and initial statistics can be regenerated with:

```sh
python3 tools/build_assets.py "/path/to/homunculus-IR-smith"
```

The 16-bit logarithmic encoding changes non-zero grid values by less than 0.00003 dex and keeps the GUI usable when opened directly from the filesystem.
