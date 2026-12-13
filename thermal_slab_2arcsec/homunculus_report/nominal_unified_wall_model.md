# The nominal Homunculus model: unified lobe wall and a ±3″ torus

The integrated infrared spectrum constrains the amount of cool emitting dust, but does not locate it. The two Smith apertures sample the wall away from the adopted torus, and the 10.3 and 24.5 μm major-axis profiles constrain the concentration of emission toward the waist. This model fits those data jointly. The adopted torus has an equatorial semimajor axis of 3″; a second calculation allows its area to vary and tests how strongly the inferred mass partition depends on that choice.

## 1. Fixed inputs and fitted quantities

| Quantity | Treatment in the adopted fit |
|---|---|
| Shape and velocity | Smith (2006) latitude-dependent shape, velocity and mass law; north and south share the reference law. Distance 2.3 kpc; inclination 41° to the line of sight; model position angle 130°. The shells span approximately 143–163 yr in the reference radial coordinate. |
| Gas and dust | Gas-to-dust mass ratio 100; reported masses include gas and dust. Spherical astronomical silicate and metallic iron; inherited size slope about 4.5 and iron mass fraction about 0.15. Grain radii start at 0.1 μm and extend to about 1.2 μm in both lobe wall phases. The Area 1 patch has a 5 μm upper cutoff. |
| Stellar irradiation | Co-located blackbodies: A at 18,000 K and \(5\times10^6\,L_\odot\), B at 30,000 K and \(1.25\times10^6\,L_\odot\). No wind or torus attenuation of the adopted stellar beam. |
| Lobe wall | Fit global mass \(M_{\rm L}=1\)–\(36\,M_\odot\), penetration \(d=0\)–1, density contrast \(\eta=1\)–30, three separate vein covering fractions \(f_0,f_1,f_2=0\)–0.9, and local mass multipliers \(s_1,s_2=0.10\)–4. The surrounding multiplier \(s_0\) is solved by mass conservation. |
| Area 1 exposed patch | Reference covering and reference normal 10.3 μm optical depth inherited. The patch follows the smooth Area 1 weight, replaces some of the host wall, and shares the cavity solution. Its column scales with \(M_{\rm L}\) and \(s_1\). Its temperature is solved for each grain, size and depth. |
| Torus | Ellipse with semiaxes \(3″\) and \(3″\cos41^\circ\); projected area about 21.3 arcsec². Ridge holds 0.77 of the torus mass. Fit \(M_{\rm T}=0.15\)–\(40\,M_\odot\), \(T_w=150\)–450 K, \(T_r=30\)–220 K with \(T_w>T_r\), and visible warm fraction \(f_w=0.10\)–1. The free-size calculation adds projected area from 1 to 55 arcsec². |
| Other emission and nuisance quantities | Fixed optically thin free–free spectrum at \(10^4\) K with inherited emission-measure fraction 0.803, in the integrated spectrum only. No separate hot knot. The two profile log amplitudes are minimized out separately. |

The reference draw supplies \(p=4.4992\), iron mass fraction 0.14995, common wall upper radius 1.20135 μm, ridge fraction 0.76627, patch covering 0.80979 and patch reference optical depth 0.15354. The archived reference face temperature is not used as a fitted or fixed patch temperature in the unified wall.

## 2. Density, columns and mass closure

Let \(\beta\) be absolute latitude, \(v(\beta)\) the adopted velocity, and \(g(\beta)\) the reference mass weighting with \(4\pi\int_0^{\pi/2}g(\beta)\cos\beta\,d\beta=1\). The shell boundaries are \(v(\beta)t_{\rm in}\) and \(v(\beta)t_{\rm out}\). For a reference gas-plus-dust normalization \(\mathcal M\), uniform mass per ejection age gives

$$
\rho_d=\frac{\mathcal M g}{101\,v(t_{\rm out}-t_{\rm in})r^2},\qquad
\Sigma_d=\frac{\mu_\star\mathcal M g}{101\,v^2t_{\rm in}t_{\rm out}},\qquad
\mu_\star=\left[1+\left(d\ln v/d\beta\right)^2\right]^{-1/2}.
$$

The factor 101 converts the total mass to dust mass. The normal column is the radial column multiplied by the incidence cosine \(\mu_\star\). We use a plane-parallel slab at the mid-wall radius for the thermal calculation and the finite shell for the observer rays.

Dense veins extend inward through fraction \(d\) of the radial thickness from the outside. The density in that part of a vein is \(\eta\) times the background density. The enhancement in actual mass for a mixture with mean covering \(\bar f\) is \(1+\bar f d(\eta-1)\). The enhancement in the normal column of a *single dense branch* differs because the integral of density along a ray does not include the volume factor \(r^2\). If \(e=1-d\) is the inner edge of the enhancement and \(u(e)=e t_{\rm out}/[t_{\rm in}+e(t_{\rm out}-t_{\rm in})]\) its unmodified column coordinate, the dense branch has column enhancement \(1+(\eta-1)[1-u(e)]\). Both phases use the same mass opacity.

To obtain \(\bar f\), the code integrates the reference mass in the penetrated zone using 192 Gauss–Legendre nodes in signed sine latitude, 1024 azimuths, and eight radial nodes. It takes the corresponding weighted mean of \(f_0,f_1,f_2\). For radiative closure it also projects each mid-wall ring at 4096 azimuths per hemisphere. The ring uses \(\bar f\) within each host region and includes the patch as a separate column. Observer rays use the distinct regional covering fractions.

For a sky coordinate relative to an aperture center, let \(u,v\) be its coordinates in units of the two aperture side vectors. Each aperture contributes an influence \(b_i=\exp[-R_i^2/(1-R_i^2)]\) for \(R_i^2=(u^2+v^2)/0.92^2<1\), and zero outside. The code divides the two influences by \(\max(1,b_1+b_2)\) and assigns the remainder to the surrounding wall. The Area 1 weight divides into host and patch contributions using the inherited patch covering. The observer combines the *emergent intensities* of these branches. The rectangular windows are used to compute aperture averages; they do not impose jumps in the wall or foreground.

The patch column is normalized using its reference absorption optical depth and the normal column of its host, averaged over patch-bearing rings. In the mass calculation, the area-times-column-weighted patch removes host area. The non-patch normalization is set so that host mass plus patch mass equals \(M_{\rm L}\) before regional scaling. The code assigns the patch mass to Area 1. If \(w_i\) are the resulting reference fractions (including the patch), the final rescaling satisfies

$$
s_0=\frac{1-w_1s_1-w_2s_2}{w_0},\qquad
\sum_i w_i s_i=1 .
$$

The reference weights for the penetration calculation and the host-plus-patch weights for the mass rescaling serve different purposes.

## 3. Thermal equilibrium and observer transfer

For material density \(\rho_{\rm gr}\), grain radius \(a\) and spherical Mie efficiency \(Q_\nu\), the absorption or scattering opacity is \(3Q_\nu/(4\rho_{\rm gr}a)\). For \(dn/da\propto a^{-p}\) the mass weight per unit \(\ln a\) is proportional to \(a^{4-p}\). The calculation uses 12 size quadrature nodes per material and normalizes the material-by-size weights to unit dust mass. The frequency integrations include 180 logarithmically spaced wavelength samples from 0.025 to 1000 μm plus the requested transfer wavelengths. The stellar flux entering a slab is the sum of the two normalized blackbody spectra:

$$
F_{\nu,\star}=
\frac{\mu_\star}{4\pi r_{\rm mid}^2}
\sum_{s=A,B}L_s\,\frac{\pi B_\nu(T_s)}{\sigma_{\rm SB}T_s^4},\qquad
J_{\nu,\star}^{\rm dir}=\frac{F_{\nu,\star}}{4\pi\mu_\star}e^{-\tau_\nu/\mu_\star}.
$$

Here \(\tau_\nu=\int\kappa_{\nu,\rm ext}\,dm\) and \(m\) is normal dust mass column measured from the illuminated face. The diffuse field uses two streams at cosines \(\pm1\), with isotropic elastic scattering. The source function and temperature equation are

$$
S_\nu=\frac{\sum_k w_k\kappa_{\nu,\rm abs,k}B_\nu(T_k)
+\kappa_{\nu,\rm sca}J_\nu}{\kappa_{\nu,\rm ext}},\qquad
4\pi\int\kappa_{\nu,\rm abs,k}[J_\nu-B_\nu(T_k)]\,d\nu=0 .
$$

The outer boundary has zero incident diffuse intensity. At the inner boundary, the returning flux is a view-matrix sum over emitting rings, with column covering included before redistribution. The nominal implementation uses 15 latitudes between the equator and pole and view-factor angular sampling of 24 by 64. The view matrix is balanced for reciprocity and conservation. At fixed boundary illumination the slab solver integrates direct attenuation across each cell, sweeps the transfer operators, and uses a damped Newton update for the grain temperatures. The derivative propagates changes in emission through the transfer operator to the other cells. The cavity illumination is then updated. The code uses a cavity tolerance of \(2\times10^{-4}\) in units of the binary luminosity and checks that the escaping lobe luminosity is within 0.003 of the adopted luminosity and the maximum local fractional equilibrium residual is below \(2.1\times10^{-8}\). These are numerical checks. There is no torus energy-balance constraint, grain collisional heating, or stochastic grain heating.

The observer calculation locates the finite shell crossings, orders them from far to near, and maps slab source functions from column coordinate back to radial depth. It applies

$$
I_{\rm out}=I_{\rm in}e^{-\Delta\tau}+S_\nu(1-e^{-\Delta\tau})
$$

to each step. Background and dense branches are averaged after propagation through a crossing. The smooth regional mixtures are also used for attenuation of a source in the equatorial plane; only the near-side crossing contributes to the foreground screen. The adopted evaluation uses 128 ray steps, a 68-by-68 whole-nebula integration raster, and 14-by-14 Gauss–Legendre quadrature in each Smith aperture.

The torus uses absorption optical depths. If \(A_{\rm phys}\) is the projected physical area and \(q_r=0.77\), the warm layer has dust column \((1-q_r)M_{\rm T}/(101A_{\rm phys})\). The ridge column is \(q_rM_{\rm T}/[101A_{\rm phys}(1-f_w)]\) on the covered part; at full exposure its contribution is set by the covered-area limit. The footprint-averaged source is

$$
I_{\nu,\rm T}=B_\nu(T_w)(1-e^{-\tau_w})[f_w+(1-f_w)e^{-\tau_r}]
+(1-f_w)B_\nu(T_r)(1-e^{-\tau_r}).
$$

Each pixel receives the ellipse's fractional coverage times the local foreground transmission and this brightness. Coverage is estimated with an 8-by-8 subpixel grid and rescaled to the specified continuous ellipse area. The spectral response sums those weights times the local transmission and wavelength-dependent aperture throughput. For the profile response the code convolves each masked strip with the beam and projects it against the screened footprint; this gives the same strip integral as first convolving the image and then applying the mask. The two Smith apertures receive no direct torus contribution in the adopted geometry. The fitted torus source temperatures need not equal equilibrium temperatures under the radiation field used for the lobes.

## 4. Data reduction and objective function

The fit uses 24 integrated points out to 650 μm. The legacy ISO continuum through 150 μm is attributed to a digitization of Smith et al. (2003); its original extraction and calibration history have not been independently verified. The longer-wavelength points use the ISO/LWS and Herschel/SPIRE continuum from Morris et al. (2017). The 18 μm point remains in the spectrum. For Area 1, average the top-hat MIRAC bands using \(d\lambda/\lambda\); the five detected bands are 8.8, 10.3, 12.5, 18 and 24.5 μm. The 4.8 μm intensity is censored at 3.2 Jy arcsec⁻². Area 2 uses six detections evaluated near their tabulated wavelengths.

The profile reconstruction uses vector contours from Smith et al. (2003), Figures 1c and 1f. Between adjacent contours, interpolate the logarithm of intensity in the image plane, weighting each log level by distance to the other contour. Within the highest contour use its published level. Include possible emission below the lowest contour in the uncertainty. At 24.5 μm use the median across admissible monotonic assignments of the ambiguous intermediate levels; their span enters the brightness bracket. The reconstruction uses 884 samples per axis and checks the result at 442 samples.

Set \(x\) along PA 132°, positive to the southeast. Beyond \(x=-5″\), fill only missing 10.3 μm pixels with a proxy: register the cleaned Fig. 3a image, combine the 8.8 and 12.5 μm channels in log space, and calibrate against the overlapping 10.3 μm isophote reconstruction. The composite has no 10.3 μm channel. For 24.5 μm, reflect the \(x>+5″\) strips to \(x<-5″\); retain the observed part in the bin that straddles −5″. Neither completion independently measures the missing tail. Convolve the models on a 0.20″ grid by Gaussian beams with FWHM 0.40″ and 0.61″, then apply the matched completed footprints and integrate across the minor axis. The fit uses 18 bins of width 0.8″ from −7.2″ to +7.2″. Displayed maps can show the full model before applying the footprints.

For the three spectra, the score is a sum of squared log residuals with nominal errors 0.13, 0.20 and 0.22 and detection weights 1:2:2. Add \(-2\ln\Phi[(U-I)/(U/3)]\) for Area 1 at 4.8 μm, without a regional weight multiplier. For a profile, put \(\delta=\ln F_{\rm model}-\ln F_{\rm obs}\). The covariance and profiled score are

$$
C_{ij}=0.15^2e^{-(x_i-x_j)^2/[2(0.55″)^2]}+
\delta_{ij}\,b_i^2+h_i h_j,\quad
\hat a=\frac{\mathbf{1}^{T}C^{-1}\delta}{\mathbf{1}^{T}C^{-1}\mathbf{1}},\quad
Q=(\delta-\hat a\mathbf 1)^TC^{-1}(\delta-\hat a\mathbf 1).
$$

Here \(b_i=\tfrac12\ln[(F_{{\rm upper},i}+F_{{\rm below},i})/F_{{\rm lower},i}]\) and \(h_i\) is the fractional filled flux times its adopted log-amplitude error. That error is \(\ln1.5\) at both wavelengths in the saved fit. The fit retains 10.3 μm bins with a positive lower bracket and evaluates \(Q\) by Cholesky whitening. It neglects covariance between profile and spectral data. For plotting, flux per bin is divided by the in-window total and bin width; that display normalization is distinct from minimizing the covariance-weighted log amplitude.

## 5. Search, verification and reproduction

The code takes the best wall and 24 random walls from a previous chain, includes available comparison seeds, and traces the wall and torus screen for each candidate. The torus source parameters are searched by vectorized differential evolution (seed 245, 180 iterations maximum, tolerance \(10^{-6}\), no polishing). The free-area search interpolates in log area between response-grid nodes; the reported point is evaluated with a direct footprint. The fixed-area search uses a single area. Around the best wall at each stage the code tests individual positive and negative offsets of 7% and then 3.5% of the corresponding parameter ranges, clipping to the bounds. There are 48 directly evaluated walls in the saved fixed-size run and 47 in the free-size run. This is a local best-point search, not a posterior for the corrected data.

For kinetic energy, form each region's Smith velocity moment \(J_i=M_{\rm L}^{-1}\int_i v^2\,dM\) for the reference weighting, including the patch. The fitted lobe energy is \(M_{\rm L}\sum_i s_iJ_i/2\). For a ballistic ring, use \(R=D\sqrt{A_{\rm tor}/(\pi\cos i)}\) with angular area converted to radians squared, \(v_{\rm rim}=R/(184\,{\rm yr})\), and \(E_{\rm T}=M_{\rm T}v_{\rm rim}^2/2\). In a uniform surface-density disk with \(v\propto R\), the area-weighted mean squared speed is \(v_{\rm rim}^2/2\), so the disk energy is half the ring value. The infrared fit does not measure this expansion speed or age.

From the project root, using the project's Python environment and archived inputs:

```sh
python3 -B thermal_slab_2arcsec/veined_wall_test/fit_smith_24p5.py --complete-lobes
python3 -B thermal_slab_2arcsec/veined_wall_test/fit_smith_24p5.py --complete-lobes --torus-semimajor 3
python3 -B thermal_slab_2arcsec/homunculus_report/render_smith_interpolated_fit.py
```

The saved calculations are `smith_completed_lobes{,_torus_3}.json` in `../veined_wall_test`. The point vector is ordered as \(f_0,d,\ln\eta,f_1,f_2,\ln s_1,\ln s_2,\ln M_{\rm L},\ln M_{\rm T},\ln A_{\rm tor},T_w,T_r,f_w\). The `flux`, `wall` and `torus` arrays list 24 integrated samples, six Area 1 bands (including the censored prediction), six Area 2 samples, 18 bins at 24.5 μm and 18 bins at 10.3 μm. The integrated `wall` array includes the fixed free–free term. The profile and map wall component includes the exposed patch but no free–free flux. The renderer checks that the six beam-convolved component maps, after the corresponding footprints are applied, integrate back to their profiles at relative tolerance \(10^{-9}\) and absolute tolerance \(10^{-8}\) Jy. Neither the fits nor the manuscript were rerun for this note.

Sources: [Smith et al. (2003)](https://doi.org/10.1086/346278) for isophotes and regional data; [Smith et al. (2002)](https://doi.org/10.1086/339897) for the infrared bands; [Smith (2006)](https://doi.org/10.1086/503766) for shell geometry and velocities; [Morris et al. (2017)](https://doi.org/10.3847/1538-4357/aa71b3) for the reprocessed continuum. The [manuscript](homunculus_mass_history.pdf) gives the optical-constant references and scientific context.

## 6. Results

| Quantity | Adopted ±3″ torus | Free-area check |
|---|---:|---:|
| Projected area (arcsec²) | 21.3 | 54.8 |
| Lobe mass (\(M_\odot\)) | 1.094 | 1.000 |
| Torus mass (\(M_\odot\)) | 23.869 | 28.584 |
| Total mass (\(M_\odot\)) | 24.964 | 29.584 |
| Warm/ridge source temperatures (K) | 297.1 / 133.5 | 259.1 / 93.4 |
| Warm visible fraction | 0.10 | 0.10 |
| Spectral / 24.5 μm / 10.3 μm scores | 157.18 / 25.67 / 31.97 | 163.44 / 9.79 / 19.42 |
| Score sum | 214.82 | 192.65 |
| Lobe / torus ring / combined ring energy (\(10^{49}\) erg) | 0.261 / 0.750 / 1.011 | 0.239 / 2.307 / 2.546 |
| Combined energy with uniform disk (\(10^{49}\) erg) | 0.636 | 1.393 |
| Lobe rms speed / assumed rim speed (km s⁻¹) | 490.2 / 177.8 | 490.2 / 284.9 |

At the adopted point, \(d=1\), \(\eta=30\), \(f_0=0\), \(f_1=0.9\), \(f_2=0\), \(s_1\simeq0.373\), and \(s_2=4\). Several coordinates reach search bounds. The listed digits identify saved calculations rather than physical precision. The free fit lies close to the upper area bound and at the lower lobe-mass bound. The adopted point gives integrated flux densities of 76.16 kJy at 18 μm and 62.09 kJy at 24.5 μm. Its Area 1 4.8 μm prediction is 1.87 Jy arcsec⁻². The torus supplies about 23% and 55% of the modeled flux in the fitted profile window at 10.3 and 24.5 μm, respectively.

| Fraction of in-window flux in the two central bins | 10.3 μm | 24.5 μm |
|---|---:|---:|
| Smith reconstruction | 32.5% | 27.2% |
| Adopted fit | 36.8% | 34.7% |
| Free-area fit | 33.5% | 26.4% |

The free-area fit improves the spatial scores at the expense of the spectrum. The high torus mass is conditional on the opacity, geometry and assignment of cool flux; no uncertainty interval is implied by the one-point budget. An equatorial outflow followed by polar acceleration is compatible with that ordering of masses, but the infrared fit does not establish the ejection sequence. See the [spectra](smith_interpolated_fit_spectra.pdf), [profiles](smith_interpolated_fit_profiles.pdf) and [component maps](smith_interpolated_fit_maps.pdf).
