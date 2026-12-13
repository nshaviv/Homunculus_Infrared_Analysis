# The archived Homunculus corundum model: a differential lobe-wall refit

The old equilibrium fit is too bright through much of the reprocessed 18–26 μm ISO spectrum. The corundum experiment tests how much of the discrepancy can be reduced by changing the distribution of cool column and how much further improvement comes from replacing a small fraction of the cool dust with Al₂O₃. The calculation behind [the all-aperture spectra](../veined_wall_test/lobe_corundum_fit_all_apertures.pdf) retains an archived two-phase fit and adds the difference between two ordered wall-transfer calculations. The no-corundum control permits the same changes in column distribution and wall temperatures. It is the appropriate comparison for the contribution of the mineral.

## 1. What is fixed and what is fitted

| Quantity | Treatment in this calculation |
|---|---|
| Shell geometry | Smith latitude-dependent shell and velocities at 2.3 kpc, inclination 41° and model PA 130°. Keep the reference radial bounds (approximately 143–163 yr in the adopted shell coordinate), angular mass law, and gas-to-dust ratio 100. |
| Reference shell | Freeze the two-phase archived MAP: rare and dense phase masses 1.438 and 9.106 \(M_\odot\), giving 10.543 \(M_\odot\) together. Rare filling fractions are 0.739 for the integrated shell, 0.292 for Area 1 and 0.898 for Area 2. The silicate–iron grain law has radii 0.1–5 μm, slope \(p=4.496\) and iron mass fraction 0.1499. |
| Reference torus | Freeze mass 7.987 \(M_\odot\), projected area 3.832 arcsec², warm source temperature 414.4 K, ridge temperature 80 K, ridge mass fraction 0.216, and warm uncovered fraction 0.10. The older fit admitted a warm temperature up to 700 K. The 700 K ceiling is not a fitted temperature here. No separate hot knot. |
| Reference Area 1 face and gas | Freeze the exposed olivine-glass face at covering 0.760, temperature 214.6 K, and normal absorption optical depth 0.057 at 10.3 μm. Retain the \(10^4\) K free–free spectrum and inherited dimensionless emission-measure fraction 0.768. |
| Differential wall geometry | Set the inner layer to 75% of radial thickness and 12% of the shell mass. Put the rest of the mass in the cool outer layer. Keep the smooth subtraction template at 183.65 K (inner) and 145.74 K (outer), from the preceding reference-dust calibration. |
| Parameters of the correction | Fit the projected gap fraction \(g\) from 0 to 0.8, its cool-column multiplier \(r_g\) from 0 to 1, the warm temperature \(T_w\) from 175 to 310 K and the cool reference-dust temperature \(T_c\) from 110 to 160 K. The complementary vein multiplier follows from column conservation. |
| Composition | Fit corundum mass fraction \(f\) in the *cool dust* from 0 to 0.012 in the main case, and fit its source temperature from 90 to 175 K. In the no-corundum control \(f=0\) and the unused temperature is held at 120 K. A separate sensitivity run sets the cap to 0.20. |

The inherited MAP was selected in a different fit. Its masses and temperatures are inputs to the present experiment. No new posterior over these quantities is calculated here. The separate `--placement` option refits the torus and is outside the scope of this document.

## 2. The inherited spectrum

In the two-phase baseline, the field seen by the lobes comes from Eta Car A+B and from diffuse radiation returned by the cavity. The baseline uses grain-dependent radiative equilibrium and a library of two-phase shell spectra. Each physical phase mass is divided by its corresponding global filling fraction to obtain the smooth-equivalent mass that sets that phase's column. The same size and iron law is used in both phases. The phase ray tracer treats nongrazing crossings as coherent branches and mixes opacity and emissivity for grazing crossings. The distinct rare fractions for the two Smith apertures enter the predicted aperture means.

The torus has a warm emitter over the footprint and an 80 K absorbing and emitting ridge over the covered 90%. If \(\tau_r\) is its optical depth on that covered area, the warm term is multiplied by \(0.10+0.90e^{-\tau_r}\). The ridge emits \(0.90B_\nu(80\,{\rm K})(1-e^{-\tau_r})\). The optical depths come from the absorption opacity and the corresponding mass divided by its physical footprint and by 101. The baseline averages the torus transmission through the foreground using the rare and dense columns for its area; these attenuation factors are frozen in the spectral refit. The olivine face replaces a fixed fraction of the baseline Area 1 wall signal and contributes to the integrated spectrum. The free–free term is additive.

These fixed spectra are evaluated at the saved MAP and interpolated to the wavelength grid of the differential calculation. The baseline Area 1 calculation uses 16 Gauss–Legendre nodes per MIRAC band with normalized \(d\lambda/\lambda\) weights, and log interpolation of the wall intensity between native wavelengths. The correction below does not recompute the baseline equilibrium, blend its temperature with the new source temperatures, or enforce a new global radiative energy balance.

## 3. Constructing the differential wall

### 3.1 Ordered columns and redistribution

The transfer calculation uses a smooth Smith reference shell with density proportional to \(g_\beta/[v(\beta)r^2]\), where \(g_\beta\) denotes the latitude mass law. The code locates each ray's shell crossings, splits them into inner and outer segments, and stores the dust columns from far to near. The inner density multiplier relative to the unmodified shell is \(0.12/0.75\); the outer multiplier is \(0.88/0.25\) before any gap and vein scaling. These multipliers refer to mass per radial depth. The dust columns along each ray also include the shell density variation and the gas-to-dust conversion.

For fraction \(g\) of unresolved rays the cool column is multiplied by \(r_g\), and for the remaining rays by

$$
r_v=\frac{1-gr_g}{1-g},\qquad gr_g+(1-g)r_v=1.
$$

Thus the mean cool column is conserved on every modeled sightline. The classification as gap or vein is coherent through the near and far crossings on a subpixel ray. The intensities are averaged after transfer, since \(e^{-\tau}\) is nonlinear in column. The fit changes no mass in the warm layer and does not impose separate mass multipliers for Areas 1 and 2.

### 3.2 Corundum opacity and thermal sources

The main calculation uses the 300 K ordinary and extraordinary optical-constant tables of Zeidler et al. (2013). Interpolate the real and imaginary refractive indices in wavelength, form the dielectric function \(\epsilon=(n+ik)^2\) on each axis, and compute the orientation-averaged Rayleigh absorption opacity for spheres of density 3.98 g cm⁻³:

$$
\kappa_{\rm cor}(\lambda)=\frac{6\pi}{\rho_{\rm cor}\lambda}
\left[\frac23\,{\rm Im}\frac{\epsilon_o-1}{\epsilon_o+2}
+\frac13\,{\rm Im}\frac{\epsilon_e-1}{\epsilon_e+2}\right].
$$

Use \(\lambda\) in cm to obtain cm² per gram of corundum. Below the laboratory wavelength coverage (about 6.67 μm) use the reference opacity. The 300 K label refers to the laboratory constants; the fitted source temperature is independent of it. The empirical-shape sensitivity test divides the corundum component plotted by Morris et al. (2017) by \(B_\nu(120\,{\rm K})\), interpolates it, scales its 19–22 μm integrated opacity to match the laboratory value, and blends linearly back to the laboratory curve over 18.3–19.0 and 24.9–25.6 μm. That component was selected using the same observational spectrum and is not an independent test.

In the cool layer, remove an equal dust mass of the reference mixture when adding corundum. The resulting absorption opacity and source function are

$$
\kappa_{\rm mix}=(1-f)\kappa_{\rm ref}+f\kappa_{\rm cor},\qquad
S_{\nu,c}=
\frac{(1-f)\kappa_{\rm ref} B_\nu(T_c)
+f\kappa_{\rm cor} B_\nu(T_{\rm cor})}{\kappa_{\rm mix}} .
$$

The warm material is unchanged and uses \(B_\nu(T_w)\). The correction is absorption-only. The corundum mass is \(M_{\rm cor}=0.88\,f M_{\rm L}/101\). The 1.2% ceiling is an illustrative aluminum budget at gas-to-dust ratio 100, rather than an independent measurement of the Homunculus composition.

### 3.3 From transfer to aperture spectra

At a fixed wavelength the emergent brightness is linear in the two source functions. For each ordered segment set \(a=1-e^{-\Delta\tau}\). Attenuate both incoming source coefficients by \(1-a\), and add \(a\) to the coefficient of the emitting layer. Sum the resulting coefficients with the flux quadrature in the whole nebula or the normalized quadrature in each Smith aperture. The whole-nebula weights include the wavelength-dependent ISO aperture and pixel solid angle; the regional weights give Jy arcsec⁻² after intensity conversion. Empty rays contribute zero.

The code precomputes these coefficients at outer-depth multipliers 0, 1 and 74 logarithmically spaced values from 0.001 to the opacity-dependent grid maximum, using at least 5 as that maximum. It interpolates the coefficients at \(r_g\kappa_{\rm mix}/\kappa_{\rm ref}\) and \(r_v\kappa_{\rm mix}/\kappa_{\rm ref}\) separately at each wavelength. It averages the two outputs with weights \(g\) and \(1-g\) and evaluates them with the fitted warm and cool source functions. It subtracts the smooth template evaluated with multiplier 1, no corundum and the fixed calibration temperatures. If \(\Delta F_0,\Delta I_1,\Delta I_2\) are these raw changes and \(c_1\) is the exposed-face covering, the changes applied to the baseline are

$$
\Delta F_0-c_1 A_1\Delta I_1,\qquad (1-c_1)\Delta I_1,\qquad \Delta I_2 .
$$

The subtraction in the integrated flux keeps the exposed face fixed. The code applies the Area 1 change to its MIRAC bands using eight Gauss–Legendre nodes per top-hat band with normalized \(d\lambda/\lambda\) weights. The zero-change test recovers the original spectrum at native wavelengths to relative tolerance \(2\times10^{-10}\). This test verifies the additive bookkeeping. It does not imply that the corrected spectrum is the integral of a unique physical map.

## 4. Data and optimization

In the integrated 18–26 μm interval use the reprocessed Morris et al. (2017) ISO spectrum represented in 0.1 μm bins. The model integrates \(F_\nu(\lambda)\) across the bin edges by trapezoidal accumulation and divides by the bin width. If the interval contains \(N\) binned samples, assign each a log error \(0.05\sqrt{N/10}\). This sets the total nominal weight to that of ten independent points with 5% errors. The bins are actually correlated; the weight does not furnish a calibrated significance test. Outside that interval, use the archived integrated bands, including the 11 and 15 μm points, with their saved error model. The two Smith aperture spectra remain in the objective. The 4.8 μm Area 1 band contributes a one-sided likelihood with threshold 3.2 Jy arcsec⁻².

The archived score is one half of the sum of squared log residuals divided by their adopted variances, minus \(\ln\Phi[(U-I_{4.8})/(U/3)]\). Predictions with nonpositive flux or band intensity are penalized. The holdout optimization omits integrated ISO bins centered in 21–23 μm; the regional data are unchanged. The results file evaluates every case against *all* the data, including those withheld bins. These scores cannot be compared numerically with the nominal ±3″ joint scores, which use different spectral data and weights and include two spatial profiles.

Differential evolution uses seed 706, tolerance \(2\times10^{-5}\) and up to 320 iterations. The optimization uses a 95-by-95 whole-nebula raster, 12-by-12 aperture quadrature and 180 steps per ray span. Evaluate the same fitted point on a 180-by-180 raster, 22-by-22 aperture quadrature and 360 ray steps. The archive records the maximum fractional change in integrated 18–26 μm flux across these resolutions. No profile or map enters this optimization.

## 5. Reconstructing the distribution along the major axis

The aperture spectra alone give no unique brightness field within or between the apertures. For the spatial comparison, ray-trace the archived equilibrium wall using the *global* filling fraction, then normalize its integrated wall flux at each of the two wavelengths to the corresponding archived component. Apply the ordered differential correction pixel by pixel. Project the inherited torus as a fractional-pixel ellipse and attenuate it through the front shell using the archived two-phase opacity and global covering; normalize it to the inherited attenuated torus flux at each wavelength. The reconstruction does not distribute the local Area 1 face or free–free emission in the image. Free–free flux is restored for the integrated spectral check only. Dashed polygons show where the observations were averaged; the aperture means are not assigned to pixels.

Convolve the reconstructed maps on a 0.20″ grid at 0.40″ and 0.61″ FWHM for 10.3 and 24.5 μm. Apply the same completed observational footprints as for the nominal calculation, integrate across the minor axis, and sum into 0.8″ bins spanning −7.2″ to +7.2″ (PA 132°, southeast positive). The 10.3 μm Smith profile uses a calibrated Fig. 3a color proxy for missing pixels at \(x<-5″\); the 24.5 μm profile reflects the strips from \(x>+5″\). Divide each profile by its in-window flux and by bin width for display. The central fraction is the sum of the two bins covering \(|x|<0.8″\) divided by the in-window flux. Model component sums close under convolution and rebinning. Integrated agreement with the archived spectrum does not remove the limitation of subtracting a smooth transfer template from a different baseline: the resulting field can have negative pixels.

From the project root, with the project Python environment:

```sh
python3 -B thermal_slab_2arcsec/fit_lobe_corundum.py /path/to/optical_tables
python3 -B thermal_slab_2arcsec/veined_wall_test/plot_corundum_profiles.py /path/to/optical_tables
```

The inputs include the archived knot-free 10%-open MAP chain, the shell library, `lobe_vein_redistribution.json`, `iso_22um_feature.csv`, and the [Jena optical tables](https://www2.astro.uni-jena.de/Laboratory/OCDB/aloxides.html) `cor_Epara_300K.txt` and `cor_Esenk_300K.txt`. The spatial calculation also reads the completed nominal fit for the profile footprint and comparison curve. The resulting `lobe_corundum_fit.json` stores fitted coordinates, full aperture predictions, continuum checks and refinement diagnostics. The `lobe_corundum_spatial.csv` and `.json` store strip fluxes, central fractions and signed-image diagnostics. Source references: [Smith et al. (2003)](https://doi.org/10.1086/346278), [Smith (2006)](https://doi.org/10.1086/503766), [Morris et al. (2017)](https://doi.org/10.3847/1538-4357/aa71b3), and Zeidler et al. (2013, A&A, 553, A81). The archived fits were not rerun for this note.

## 6. Results

| Case | Score on all data | RMS 18–26 μm (kJy) | RMS 21–23 μm (kJy) | \(g\) | \(T_c\) (K) | Cool-dust corundum (%) |
|---|---:|---:|---:|---:|---:|---:|
| Inherited MAP | 130.14 | 16.13 | 18.35 | — | — | — |
| No corundum | 35.09 | 4.24 | 3.13 | 0.625 | 151.8 | 0 |
| Laboratory corundum | 34.04 | 4.18 | 3.09 | 0.515 | 147.1 | 1.20 |
| Relaxed cap | 34.00 | 4.23 | 3.05 | 0.516 | 147.1 | 1.49 |
| Empirical opacity shape | 33.65 | 3.98 | 3.19 | 0.440 | 144.9 | 1.20 |
| No corundum, holdout | 35.68 | 4.49 | 4.18 | 0.575 | 150.3 | 0 |
| Laboratory corundum, holdout | 34.59 | 4.45 | 4.08 | 0.440 | 145.7 | 1.20 |
| Empirical opacity shape, holdout | 34.18 | 4.34 | 4.14 | 0.439 | 145.7 | 1.20 |

The gap column lands at or near zero and the warm temperature at or near 175 K in all seven refits. The main laboratory case reaches the 1.2% abundance ceiling and the 175 K upper bound on the corundum source temperature. Its corundum mass is \(1.10\times10^{-3}\,M_\odot\); the relaxed-cap case gives \(1.37\times10^{-3}\,M_\odot\). The shell and torus masses remain 10.543 and 7.987 \(M_\odot\) throughout. This experiment did not fit a kinematic age or calculate a new kinetic-energy budget.

For the laboratory case, the whole-nebula predictions at 18 and 24.5 μm are 62.77 and 61.04 kJy. Its predicted Area 1 4.8 μm intensity is about 0.67 Jy arcsec⁻². Refining the spectral calculation changes the 18–26 μm integrated model by at most about 0.14% for this case. The large improvement from the inherited MAP already occurs in the no-corundum control. At fixed modeling framework the laboratory opacity reduces the full-data score from 35.09 to 34.04 and the 21–23 μm RMS from 3.13 to 3.09 kJy. Those differences do not establish a corundum detection.

| Fraction of in-window flux in the two central bins | 10.3 μm | 24.5 μm |
|---|---:|---:|
| Smith reconstruction | 32.5% | 27.2% |
| Current nominal ±3″ model | 36.8% | 34.7% |
| Archived MAP projection | 20.9% | 21.5% |
| No-corundum projection | 21.8% | 23.0% |
| Laboratory-corundum projection | 22.0% | 23.2% |

The laboratory projection peaks in the \(x=+0.4″\) bin at 10.3 μm, with a shoulder at \(x=-1.2″\). At 24.5 μm the two central bins are nearly equal, with broader wings than in the nominal model. The no-corundum curve nearly overlaps the laboratory curve at both wavelengths. For the laboratory case, projected integrated flux with the free–free term restored differs from the archived spectrum by about −0.04% at 10.3 μm and +0.49% at 24.5 μm. Before beam convolution the negative pixels amount to about 1.4% of the positive flux at 24.5 μm. The comparison therefore tests the large-scale profile of the archived prescription; it does not validate detailed brightness near the limb or inside the spectroscopic apertures. See the [major-axis profiles](../veined_wall_test/lobe_corundum_spatial.pdf) and [maps with dashed aperture outlines](../veined_wall_test/lobe_corundum_spatial_maps.pdf).
