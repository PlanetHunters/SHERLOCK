"""Detection statistics: the weighted window SNR, the template residuals and radius, the
red-noise factor, the SDE spectrum, the phase refinement and the single-event check.
"""
import logging
import sys
import numpy as np
from sherlockpipe.exomoon.constants import R_earth_to_R_sun


class SearchStatistics:
    """Detection statistics: the weighted window SNR, the template residuals and radius, the
    red-noise factor, the SDE spectrum, the phase refinement and the single-event check.
    """

    MAX_RESIDUAL = sys.maxsize
    SPECTRUM_KERNEL = 31
    SINGLE_EVENT_SNR_FRACTION = 0.5

    @classmethod
    def weighted_mean(cls, flux, flux_err=None):
        """Return the inverse-variance weighted mean (the plain mean without usable errors)."""
        weights = cls.point_weights(flux_err, len(flux))
        return float(np.sum(weights * flux) / np.sum(weights))


    def measure_red_noise(self, time, flux, exclusion, bin_width, flux_err=None):
        """Return the red-noise factor beta on the moon-window time scale (audit item H11).

        The search SNR divides the depth by the point scatter over sqrt(N), which assumes
        independent points. Following Pont, Zucker & Queloz (2006), the data away from every
        planet epoch (by more than exclusion, so neither the planet nor a searched moon is
        there) are binned at the moon transit duration, and beta is the scatter of the
        differences between adjacent bins, over sqrt(2), divided by the white-noise expectation
        sigma / sqrt(n). Adjacent differences ignore variability slower than two windows, which
        the comparison of the moon window with its surroundings also cancels.

        With flux errors the bins are inverse-variance weighted means, each difference is divided
        by its own expected noise sqrt(1 / W_k + 1 / W_k+1) for bin weights W, and the white-noise
        scale is sqrt(mean(w (f - mean)^2)), as in `box_snr`; a bin is full when it holds at least
        half the median bin weight. Bins of different cadences then compare on one scale. With
        equal errors and equal bin counts this is the unweighted beta.

        Parameters
        ----------
        time, flux : numpy.ndarray
            Light curve, normalised to one.
        exclusion : float
            Half-width in days excluded around each planet epoch.
        bin_width : float
            Bin width in days, the moon transit duration.

        flux_err : numpy.ndarray, optional
            Flux errors; the bins are then weighted (see above).

        Returns
        -------
        float or None
            beta, or None when fewer than 10 pairs of adjacent bins are available.
        """
        order = np.argsort(time)
        weighted = self.usable_errors(flux_err, len(time))
        time, flux = np.asarray(time, dtype=float)[order], np.asarray(flux, dtype=float)[order]
        weights = 1 / np.asarray(flux_err, dtype=float)[order] ** 2 if weighted else np.ones(len(time))
        epochs = self.planet_t0 + self.planet_period * np.arange(
            np.floor((time[0] - self.planet_t0) / self.planet_period) - 1,
            np.ceil((time[-1] - self.planet_t0) / self.planet_period) + 2)
        nearest = np.min(np.abs(time[:, None] - epochs[None, :]), axis=1) if len(time) else np.array([])
        keep = (nearest >= exclusion) & np.isfinite(flux)
        time, flux, weights = time[keep], flux[keep], weights[keep]
        if len(time) < 20 or not bin_width > 0:
            return None
        index = np.floor((time - time[0]) / bin_width).astype(int)
        bins, start, counts = np.unique(index, return_index=True, return_counts=True)
        if weighted:
            bin_weights = np.add.reduceat(weights, start)
            means = np.add.reduceat(weights * flux, start) / bin_weights
            full = (counts >= 2) & (bin_weights >= 0.5 * np.median(bin_weights))
            adjacent = full[:-1] & full[1:] & (np.diff(bins) == 1)
            if np.count_nonzero(adjacent) < 10:
                return None
            expected = np.sqrt(1 / bin_weights[:-1] + 1 / bin_weights[1:])
            mean = np.sum(weights * flux) / np.sum(weights)
            scale = np.sqrt(np.mean(weights * (flux - mean) ** 2))
            if not scale > 0:
                return None
            return float(np.std((np.diff(means) / expected)[adjacent]) / scale)
        sums = np.add.reduceat(flux, start)
        full = counts >= max(2, 0.5 * np.median(counts))
        means = sums / counts
        adjacent = full[:-1] & full[1:] & (np.diff(bins) == 1)
        if np.count_nonzero(adjacent) < 10:
            return None
        binned_scatter = np.std(np.diff(means)[adjacent]) / np.sqrt(2)
        sigma = np.std(flux)
        if not sigma > 0:
            return None
        white = sigma / np.sqrt(np.mean(counts[full]))
        return float(binned_scatter / white)

    def set_red_noise_factor(self, before_trim):
        """Measure beta (see `measure_red_noise`) on the light curve before trimming and set red_noise_factor.

        The data within the widest moon window of every epoch are excluded. beta below one is
        set to one, so the SNR is never raised. Without enough data the factor stays one.
        """
        max_period = self.max_moon_period(np.max(self.planet_mass_grid))
        window = self.search_input(max_period, 0.0, self.planet_mass, max_period, self.planet_impact_param)
        time, flux, flux_err = before_trim.time, before_trim.flux, before_trim.flux_err
        if self.detrend_window is not None:
            time, flux, flux_err = self.detrend(time, flux, flux_err)
        self.red_noise_measured = self.measure_red_noise(time, flux, window.half_moon_max_orbit_transit_duration,
                                                         window.moon_transit_duration, flux_err)
        if getattr(self, "keep_report_data", False):
            # The data and scales of the measurement, for the red-noise figure of the vetting report.
            self.report_red_noise = {"time": np.asarray(time), "flux": np.asarray(flux),
                                     "flux_err": None if flux_err is None else np.asarray(flux_err),
                                     "exclusion": float(window.half_moon_max_orbit_transit_duration),
                                     "bin_width": float(window.moon_transit_duration)}
        if self.red_noise_measured is None:
            self.red_noise_factor = 1.0
            logging.warning("Red-noise factor not measured: too little data away from the transits; the SNR "
                            "assumes white noise")
        else:
            self.red_noise_factor = max(1.0, self.red_noise_measured)
            logging.info("Red-noise factor beta = %.2f on the %.2f h moon-window scale (measured %.2f); the SNR "
                         "is divided by it", self.red_noise_factor, window.moon_transit_duration * 24,
                         self.red_noise_measured)

