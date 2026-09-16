# LOS correction for spectral regions 1 and 2

## Model and definition

These numbers use the Figure 2 finite-duration model, including all front and rear shell crossings, normalized to a total shell mass of 1 solar mass. The aperture positions are the default outer-contour registration in the GUI.

For each shell intersection `k`,

```text
Sigma_LOS,k = Sigma_surface,k / |n-hat_k dot ell-hat|.
```

For an aperture containing several pixels and crossings, the appropriate single mass-weighted amplification is

```text
C_LOS = sum(Sigma_LOS) / sum(Sigma_surface).
```

The multiplier that converts a LOS-amplified, face-on estimate back to the summed surface column is

```text
f_face-on = 1 / C_LOS.
```

The common pixel area is omitted in `C_LOS` because it cancels.

## Region 1

```text
mean Sigma_LOS                  = 0.0194410187 g cm^-2
mean summed Sigma_surface       = 0.00519715644 g cm^-2

C_LOS,1 = 0.0194410187 / 0.00519715644
        = 3.740703

f_face-on,1 = 1 / 3.740703
            = 0.267329
```

Thus, if `M_received,1` is a LOS-amplified mass calculated using an unprojected/face-on area assumption,

```text
M_corrected,1 = 0.267329 * M_received,1.
```

## Region 2

```text
mean Sigma_LOS                  = 0.00841465009 g cm^-2
mean summed Sigma_surface       = 0.00698013549 g cm^-2

C_LOS,2 = 0.00841465009 / 0.00698013549
        = 1.205514

f_face-on,2 = 1 / 1.205514
            = 0.829522
```

Thus, under the same face-on-area assumption,

```text
M_corrected,2 = 0.829522 * M_received,2.
```

Region 1 has the larger correction because it lies on the limb, where the surface normal is more nearly perpendicular to the line of sight.

## Important projected-area cancellation

If a received mass was already calculated by integrating the observed LOS column over the projected sky area, it must not be divided by `C_LOS` again:

```text
dA_projected = |n-hat dot ell-hat| dA_surface

Sigma_LOS dA_projected
= [Sigma_surface / |n-hat dot ell-hat|]
  [|n-hat dot ell-hat| dA_surface]
= Sigma_surface dA_surface
= dM.
```

Therefore:

- Column interpreted using a face-on/unprojected area: multiply the received mass by `0.267329` for region 1 or `0.829522` for region 2.
- Mass obtained from `integral Sigma_LOS dA_projected`: no extra LOS correction; the multiplier is `1`.

## Aperture-to-total-shell scaling

For the 1-solar-mass model, the projected aperture integrals are

```text
Region 1: integral Sigma_LOS dA_projected = 0.0154768 solar masses
Region 2: integral Sigma_LOS dA_projected = 0.0175777 solar masses
```

These are 1.54768% and 1.75777% of the normalized shell mass. If a measured aperture mass is meant to estimate the total shell mass under the same angular distribution, the separate aperture-to-total extrapolations are

```text
M_total from region 1 = M_aperture,1 / 0.0154768
                      = 64.6128 * M_aperture,1

M_total from region 2 = M_aperture,2 / 0.0175777
                      = 56.8901 * M_aperture,2.
```

This aperture-to-total scaling is not the same as the geometric LOS correction.

## Numerical validation

`tools/calculate_los_correction.jl` independently rerasterizes all 101 launch-time layers while accumulating both surface and LOS columns. Its regenerated Figure 2 LOS grid agrees with the supplied grid to a maximum error of `7.72e-14` relative to the grid maximum.
