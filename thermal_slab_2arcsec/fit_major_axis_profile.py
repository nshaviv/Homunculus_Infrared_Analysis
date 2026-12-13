"""Shape likelihood for the 18 μm profile, on top of the broadband likelihood."""

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtr

from extract_homunculus_regions import APERTURES
from model_homunculus import INCLINATION, PA
from plot_weighted_major_axis_18um import EDGES as OBS_EDGES, PROFILE_PA, PSF_FWHM, observed_profile
from sample_lobe_grain_cutoffs import PhaseCutoffModel, ShellEmulator
from train_major_axis_emulator import PROFILE_LIBRARY, EDGES, FIT_BINS, geometry, project


class MajorAxisModel(PhaseCutoffModel):
    def __init__(self, emulator, detection_weights=(1., 2., 2.), shape_sigma=.15,
                 profile_library=PROFILE_LIBRARY, patch_temperature_max=None):
        super().__init__(emulator, detection_weights=detection_weights,
                         patch_temperature_max=patch_temperature_max)
        self.extension_profile_validation = {}
        with np.load(profile_library) as library:
            self.profile_emulator = ShellEmulator(library)
            self.profile_validation_count = len(library["points"])-int(library["n_train"])
            if "n_extension_validation" in library:
                count = int(library["n_extension_validation"])
                errors = (self.profile_emulator.log_grid(library["points"][-count:])
                          - library["log_spectra"][-count:])
                rms = np.sqrt(np.mean(errors[:, 0]**2, axis=0))
                self.extension_profile_validation = dict(
                    extension_validation=count, extension_rms_median=float(np.median(rms)),
                    extension_rms_max=float(np.max(rms)))
        if not (np.array_equal(self.profile_emulator.input_low, emulator.input_low)
                and np.array_equal(self.profile_emulator.input_high, emulator.input_high)):
            raise ValueError("The spectral and spatial libraries must use matching parameter bounds")
        self.profile_centers = ((EDGES[1:]+EDGES[:-1])/2)[FIT_BINS]
        use = np.nonzero(FIT_BINS)[0]
        self.profile_edges = EDGES[use[0]:use[-1]+2]
        observed = observed_profile()[0]*np.diff(OBS_EDGES)
        self.profile_observed = observed.reshape(len(EDGES)-1, -1).sum(axis=1)[FIT_BINS]
        self.profile_sigma = shape_sigma
        self.selected18 = np.array([np.searchsorted(self.wave, 18.)])
        if self.wave[self.selected18[0]] != 18.:
            raise ValueError("The input spectrum has no exact 18 μm channel.")

        east, north, _, _ = geometry()
        coords = np.column_stack((east, north))
        area_kernels = []
        for polygon in APERTURES:
            sides = polygon[[1, 3]]-polygon[0]
            uv = (coords-polygon[0]) @ np.linalg.inv(sides)
            footprint = np.all((uv >= 0.) & (uv <= 1.), axis=1)
            area_kernels.append(project(footprint.astype(float))[FIT_BINS])
        self.area_kernels = np.asarray(area_kernels)

        distance = np.subtract.outer(self.profile_centers, self.profile_centers)
        self.shape_correlation_arcsec = .55
        empirical = shape_sigma**2*np.exp(-.5*(distance/self.shape_correlation_arcsec)**2)
        err = self.profile_emulator.validation_rmse[0]
        cov = empirical+np.diag(err**2)
        self.whiten = solve_triangular(np.linalg.cholesky(cov), np.eye(len(cov)), lower=True)
        self.whiten_ones = self.whiten.sum(axis=1)

        theta = np.pi*np.arange(1, 33)/33
        self.disk_nodes = np.cos(theta)
        self.disk_weights = 2*np.sin(theta)**2/33
        dpa = PROFILE_PA-PA
        cosine = np.cos(INCLINATION)
        self.projected_radius_per_sqrt_area = (
            np.hypot(np.sin(dpa), cosine*np.cos(dpa))/np.sqrt(np.pi*cosine))
        self.psf_sigma = PSF_FWHM/np.sqrt(8*np.log(2))

    def profile_components(self, z):
        shell = self.shell_parameters(z)
        profile_inputs = shell[:, self.profile_emulator.input_columns]
        base = np.exp(self.profile_emulator.log_grid(profile_inputs)[:, 0])
        # Resolve the integrated flux change from regional covering and the warm
        # patch; distribute each correction uniformly within its observed aperture.
        local = self.emulator.shell(shell, self.selected18)[:, 1:, 0]
        global_cover = shell.copy()
        global_cover[:, 5:7] = shell[:, 2, None]
        previous = self.emulator.shell(global_cover, self.selected18)[:, 1:, 0]
        face = self.face(z, self.wave[self.selected18], self.opacity[self.selected18])[:, 0]
        diff = local-previous
        diff[:, 0] += z[:, -3]*(face-local[:, 0])
        lobes = base+diff @ self.area_kernels
        return np.stack((lobes, self.torus_profile(shell, 18.)), axis=1)

    def torus_profile(self, shell, wavelength, *, edges=None):
        """Projected and smoothed torus profile at a monochromatic wavelength."""
        area = np.exp(shell[:, 8])
        area_grid, _, columns, _, _ = self.geometry
        column = np.column_stack([np.interp(area, area_grid, c) for c in columns[0].T])
        right = int(np.searchsorted(self.wave, wavelength))
        if right < len(self.wave) and self.wave[right] == wavelength:
            selected = np.array([right])
        elif 0 < right < len(self.wave):
            selected = np.array([right-1,right])
        else:
            raise ValueError("Wavelength is outside the torus opacity grid.")
        extinct = self.foreground_extinction(shell, selected)
        transmission = self.transfer(extinct, column, np.exp(shell[:, :2]), shell[:, 2])
        warm, ridge = self.torus_layers(shell, selected)
        flux = (warm+ridge)*transmission*area[:,None]
        if len(selected) == 2:
            wave = self.wave[selected]
            weight = np.log(wavelength/wave[0])/np.log(wave[1]/wave[0])
            flux = flux[:,0]*(flux[:,1]/flux[:,0])**weight
        else:
            flux = flux[:,0]

        rim = self.projected_radius_per_sqrt_area*np.sqrt(area)
        locations = rim[:, None]*self.disk_nodes[None, :]
        if edges is None:
            edges = self.profile_edges
        cdf = ndtr((edges[None, :, None]-locations[:, None, :])/self.psf_sigma)
        return np.diff(cdf, axis=1) @ self.disk_weights*flux[:, None]

    def shape_chi2(self, z):
        total = self.profile_components(z).sum(axis=1)
        valid = np.all(total > 0, axis=1)
        chi2 = np.full(len(z), np.inf)
        residual = np.log(total[valid]/self.profile_observed)
        white = residual @ self.whiten.T
        scale = (white @ self.whiten_ones)/(self.whiten_ones @ self.whiten_ones)
        chi2[valid] = np.sum((white-scale[:, None]*self.whiten_ones)**2, axis=1)
        return chi2

    def log_posterior(self, z):
        z = np.atleast_2d(z)
        lp = super().log_posterior(z)
        valid = np.isfinite(lp)
        if np.any(valid):
            lp[valid] -= .5*self.shape_chi2(z[valid])
        return lp

    def profile_summary(self):
        rms = self.profile_emulator.validation_rmse[0]
        return dict(profile_bins=len(self.profile_observed), bin_edges_arcsec=self.profile_edges.tolist(),
                    shape_log_error=self.profile_sigma,
                    correlation_length_arcsec=self.shape_correlation_arcsec,
                    normalization="marginalized flat in log scale", profile_validation=self.profile_validation_count,
                    profile_emulator_rms_median=float(np.median(rms)),
                    profile_emulator_rms_max=float(np.max(rms)), **self.extension_profile_validation)
