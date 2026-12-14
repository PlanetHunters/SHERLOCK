"""ExoMoonLeastSquares, the EMLS exomoon search: setup, the planet stage, the moving-moon search (`moving`), its
diagnostics, the false-alarm assessment (`nulls`) and the figures, built from the stage mixins of this package.
"""
import copy
import logging
import os
import time
import batman
import numpy as np
from scipy import stats
from sherlockpipe.exomoon import plots as exomoon_plots
from sherlockpipe.exomoon.moving import MovingMoonSearch
from sherlockpipe.exomoon.constants import AU_TO_RSUN, M_earth_to_M_sun, R_earth_to_R_sun
from sherlockpipe.exomoon.detrending import Detrending
from sherlockpipe.exomoon.exposure import ExposureHandling
from sherlockpipe.exomoon.injection import MoonInjection
from sherlockpipe.exomoon.nulls import FAP_UPPER_PERCENTILE, NullDistribution
from sherlockpipe.exomoon.orbits import MoonOrbits
from sherlockpipe.exomoon.planet import PlanetModel
from sherlockpipe.exomoon.statistics import SearchStatistics
from sherlockpipe.exomoon.tides import TIDAL_SURVIVAL_AGE_GYR, TIDAL_SURVIVAL_K2_Q_FACTOR, max_surviving_moon_radius




# exposure_time has no default: the caller must say how the points were taken (see ExoMoonLeastSquares).
EXPOSURE_TIME_REQUIRED = object()
# Below this share of the SNR carried by the moon dip alone (the rest by the planet wobble), the vetting flags the signal
# as a pattern of planet shifts rather than a moon dip.
MOON_DIP_FRACTION_WARN = 0.5


class WarningCollector(logging.Handler):
    """Keep the warnings logged during a run for the vetting report (at most MAX_MESSAGES)."""

    MAX_MESSAGES = 200

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.messages = []

    def emit(self, record):
        try:
            if len(self.messages) < self.MAX_MESSAGES:
                self.messages.append(record.getMessage())
        except Exception:
            pass


class ExoMoonLeastSquares(MoonOrbits, ExposureHandling, PlanetModel, SearchStatistics, Detrending, MoonInjection,
                          NullDistribution, MovingMoonSearch):
    """Performs exomoon least-squares search and fitting."""

    # A b^2 correction beyond this is outside the first-order range of the impact column (b changes by 0.1 at 0.5).
    MAX_LINEAR_IMPACT_SQUARED_CORRECTION = 0.1

    def __init__(self, object_dir, cpus, star_mass, star_radius, ab, planet_radius, planet_radius_err,
                 planet_mass, planet_period,
                 planet_t0, planet_duration, planet_semimajor_axis, planet_inc, planet_inc_err, planet_ecc,
                 planet_ecc_err, planet_arg_periastron, planet_impact_param, min_radius, max_radius, t0s, time, flux,
                 flux_err, max_moon_density, min_cadences_per_t0: int = 20,
                  subtract_mode: str = "subtract", mask_duration_factor: float = None,
                  skip_fold_fit: bool = False, fit_rp_per_transit: bool = True,
                  min_transit_completeness: float = 0.5,
                  max_subtraction_rms_ratio: float = 3.0, exposure_time=EXPOSURE_TIME_REQUIRED,
                  ttv_prior_width="auto", planet_t0_err=None, planet_period_err=None, null_runs=0,
                  fap_threshold=0.01, null_seed=0, detrend_window=None, duration_from_fit=True,
                 detrend_mask='auto', fix_impact_param=False, retrograde=True, null_stop_fap=0.1, null_clear_fap=1e-3,
                 scramble_runs=0, scramble_trigger_fap=0.1, ttv_prior_from_data=True, moon_windows_follow_ttv=True,
                 fold_start_from_input_duration=True, follow_large_ttv=True, exclude_epochs=None,
                 moving_phases=16, moving_adaptive_phases=True, moving_max_phases=128, moving_sense=(1,),
                 moving_timing=True, moving_retro_min_speed=0.05, moving_device="cpu",
                 figures=True):
        """Initialize the exomoon least-squares search.

        Parameters
        ----------
        object_dir : str
            Directory for output files.
        cpus : int
            Number of CPU cores to use.
        star_mass : float
            Stellar mass in solar masses.
        star_radius : float
            Stellar radius in solar radii.
        ab : list
            Limb darkening coefficients [u1, u2].
        planet_radius : float
            Planet radius in Earth radii.
        planet_radius_err : float
            Planet radius uncertainty in Earth radii.
        planet_mass : float
            Planet mass in Earth masses.
        planet_period : float
            Planet orbital period in days.
        planet_t0 : float
            Planet transit epoch in BJD.
        planet_duration : float
            Planet transit duration in days.
        planet_semimajor_axis : float
            Planet semimajor axis in AU.
        planet_inc : float
            Planet orbital inclination in degrees.
        planet_inc_err : float
            Planet inclination uncertainty in degrees.
        planet_ecc : float
            Planet orbital eccentricity.
        planet_ecc_err : float
            Planet eccentricity uncertainty.
        planet_arg_periastron : float
            Planet argument of periastron in degrees.
        planet_impact_param : float
            Planet impact parameter.
        min_radius : float
            Minimum moon radius to search in Earth radii.
        max_radius : float
            Maximum moon radius to search in Earth radii.
        t0s : array_like
            Barycentric transit times.
        time : array_like
            Time array in days.
        flux : array_like
            Normalized flux array.
        flux_err : array_like
            Flux uncertainty array.
        max_moon_density : float
            Maximum moon density in g/cm^3.
        min_cadences_per_t0 : bool, optional
            Minimum cadences required per transit, default 20.
        subtract_mode : str, optional
            Planet subtraction mode: 'subtract' (remove model) or 'mask'
            (cut in-transit points). Default 'subtract'.
        mask_duration_factor : float, optional
            In mask mode, the mask half-width in units of T14 / 2. Default None: 1.1 T14 / 2
            plus one cadence (see `mask_half_width`).
        max_subtraction_rms_ratio : float, optional
            In-transit to out-of-transit residual RMS ratio above which an epoch is
            flagged in epochs_flagged_rms. It is kept, because a moon dip inside the
            transit also raises the ratio. Default 3.0.
        exposure_time : float, "auto" or None, required
            Exposure time of each data point in days, which must be given (no default): the
            planet model, its fits, the moving-moon search (the moon dip averaged over it) and the planet
            injected in the null curves are all averaged over it, and a wrong exposure leaves a
            planet residual at ingress and egress that the moon searches can fit and the null
            curves cannot reproduce (simulated PLATO curves injected with Pandora's default
            supersampling_factor = 1 are instantaneous although spaced by 600 s; with "auto"
            their planet residual gave fake moons at false-alarm probability ~0). "auto": the
            median spacing between consecutive points, right for mission data whose exposure
            spans the cadence (Kepler, TESS). None: an instantaneous model, right for curves
            evaluated at their time stamps; it warns when the points are spaced by more than
            SUBEXPOSURE_DAYS. A number: that exposure in days.
        ttv_prior_width : float, "auto" or None, optional
            Timing variation in days allowed around the linear ephemeris, on top of the
            ephemeris uncertainty at each epoch, in the Gaussian prior on the per-epoch t0.
            Default "auto": the largest planet TTV that a searched moon can cause (see
            `max_moon_ttv`). None fits t0 without a prior.
        ttv_prior_from_data : bool, optional
            Default True: the t0 prior is centred on a timing model (none, linear or linear plus
            a sinusoid) of the mid-times measured without a prior, and widened by their scatter
            beyond the timing precision, so timing variations that no searched moon causes are
            followed (see `observed_timing_prior`); ttv_prior_width is then a floor of the
            width. False centres it on the linear ephemeris with ttv_prior_width and the
            ephemeris uncertainty only.
        moon_windows_follow_ttv : bool, optional
            Default True: with a fitted timing model (linear or sinusoid), the planet-subtracted
            epochs are shifted by minus the model before the moon stage, so the moon windows follow
            a barycentre that another planet moves (see `move_to_barycentre_frame`). False keeps the
            moon windows on the linear ephemeris.
        planet_t0_err, planet_period_err : float, optional
            1-sigma uncertainties in days of planet_t0 and planet_period, such as those of a
            transit fit. They set the ephemeris uncertainty in the t0 prior. When either is
            missing, it is measured from the timing precision of the other transits (see
            `ephemeris_sigmas`).
        null_runs : int, optional
            Number of searches on pseudo-epochs, windows of the same light curve away from the
            planet transits with the fitted planet injected, that form the null distribution of
            the detection SNR (audit item H10, see `run_nulls`). Default 0, no false-alarm
            probability.
        fap_threshold : float, optional
            False-alarm probability below which the best hypothesis counts as a detection,
            default 0.01. The detection uses the FAP_UPPER_PERCENTILE percentile of the Gumbel
            probability over bootstrap resamples of the nulls (see `false_alarm_upper`).
        null_seed : int, optional
            Seed of the pseudo-epoch offsets, default 0.
        null_stop_fap : float or None, optional
            Stop the null searches once the false-alarm probability is certain to end above this
            value, default 0.1 (see `run_nulls`). It must be above fap_threshold. None runs all
            null_runs searches.
        null_clear_fap : float or None, optional
            Stop the null searches, and the scrambled ones, once the signal is clear: after at least
            20 of them, none reaches the observed SNR and the upper false-alarm probability is below
            this value, default 1e-3 (see `null_is_clear`). It must be below fap_threshold. None runs
            all of them.
        scramble_runs : int, optional
            Number of searches on the real epochs with the moon phases permuted between epochs
            (see `run_scrambled_nulls`), which vet a promising hypothesis against the real
            planet residuals. Default 0, none. They set scramble_fap and scramble_passed and do
            not change detected.
        scramble_trigger_fap : float or None, optional
            Run the scrambled nulls only when the pseudo-epoch false-alarm probability is below
            this value, default 0.1. None runs them whenever scramble_runs > 0, also without
            pseudo-epoch nulls.
        detrend_window : float, optional
            Biweight window in days. When given, the light curve is taken as undetrended and
            `run` detrends it with every moon window masked (audit item A1), after any injected
            moon is added (audit item A2). Default None: the curve is already detrended.
        detrend_mask : str, optional
            What the detrending keeps out of the biweight (see `detrend`): 'moon_window' masks the
            widest searched moon window of every epoch, 'planet' only the planet transit, and 'none'
            masks nothing and divides the planet model out before the biweight. 'auto' (default)
            picks 'planet' when the moon window is more than AUTO_PLANET_MASK_RATIO times the
            biweight window, and 'moon_window' otherwise (see `resolved_detrend_mask`).
        duration_from_fit : bool, optional
            True (default) when planet_duration and planet_impact_param come from a transit fit,
            such as a catalog: their speed across the star sets the moon offsets. False for a
            search duration, such as a TLS one: the offsets use 2 pi a / P with e and w until the
            fold fit, then its T14 and b.
        retrograde : bool, optional
            True (default) extends the moon period grid to the widest stable retrograde orbit,
            0.93 r_H against 0.49 r_H prograde (Domingos et al. 2006). The moon model only uses the
            sky-plane x of the moon, -a_m cos(alpha + s 2 pi t / P) from the planet, which for a retrograde
            moon (s = -1) at alpha is that of a prograde one at -alpha (`moving_senses`), so the phase grid
            already holds the retrograde moons;
            only their wider stable region needs the longer periods, and the best hypothesis beyond the
            prograde limit is reported as retrograde (`allowed_senses`). False keeps the prograde limit.
        fold_start_from_input_duration : bool, optional
            True (default) starts the fold fit from the input (measured) T14 and impact parameter,
            with the a/R* and inclination that give them, so the T14 bound of the fit (half to twice
            the start) is centred on the measured duration. False starts from the T14 of the input
            a/R* and inclination, which on Kepler-896 b, Kepler-841 b and Kepler-1495 b differs from
            the measured T14 by a factor 2-4 and left the fit at its T14 bound with b = 0; only to
            reproduce the frozen paper version.
        follow_large_ttv : bool, optional
            True (default) lets the planet stage follow a timing variation of hours, such as a
            240-min TTV from another planet: the sinusoid periods of the timing model reach twice the
            planet period even when epochs are missing (`fit_timing_model`), the timing model moves the
            t0 prior centres and the pre-pass offsets by up to T14 instead of T14 / 4, the free
            mid-time of each epoch is searched around the pre-pass offset (`measure_epoch_times`), and
            the timing pre-pass is repeated on its own offsets until they settle
            (`measure_epoch_offsets`), so the fold that sets the planet shape is not smeared. False
            keeps the behaviour of tag emls-paper-v4, only to reproduce it.
        exclude_epochs : iterable of float, optional
            Mid-times (days, the time system of `time`) of planet transits the user leaves out, for
            example one truncated by a data edge (Kepler-460 c at 245.94 d, whose egress is missing).
            Each is matched to the nearest input epoch, which must lie within half a planet period;
            that epoch and every point closer to it than to any other input epoch are removed before
            any stage, so the search, the nulls and the detrending never see them. None (default)
            keeps every epoch.
        moving_phases : int, optional
            Phases per period of the moving-moon grid, which also sets its period step. Default 16.
        moving_adaptive_phases : bool, optional
            Raise the phases of each moving-grid period (powers of 2) until one phase step moves the moon by at most
            a quarter of the transit duration, 2 pi tau / N <= T14 / 4 (default True); False: moving_phases for all.
        moving_max_phases : int, optional
            Largest phase count of the adaptive grid (default 128).
        moving_sense : tuple of int, optional
            Orbital senses of the moving-moon grid, +1 prograde and -1 retrograde (default (1,)). The projected model
            cannot tell them apart: the offset -tau cos(alpha + s (phase + omega dt)) of sense -1 at phase alpha is that
            of sense +1 at -alpha, which the symmetric phase grid holds, so a second sense repeats every hypothesis
            (gains equal to 1e-13, 2026-12-08) at twice the cost. The periods run to the retrograde stability limit
            either way; the sense of a moon found is not measured.
        moving_timing : bool, optional
            Check whether the moon found predicts the measured planet timing
            (`moving_timing_check`) and join that check with the photometric false-alarm probability
            (`combined_false_alarm`: the better of the two, times 2), which decides the detection (default True).
            The photometry alone chooses the moon, so a timing variation from another planet cannot make one.
        figures : bool, optional
            Draw the figures and write the vetting report (default True). False is the fast mode for campaigns
            (injection-recovery, many targets): `run` then draws no figure (search overview, SNR map, hypotheses,
            null distribution, the per-epoch planet figures, ttvs and its periodogram) and writes no report,
            whatever its plot and report arguments; every computed value stays the same.
        moving_device : str, optional
            Where the moving-moon scan runs: 'cpu' (default, the compiled kernel), 'gpu' (numba-cuda on a CUDA GPU,
            `moving_gpu`; the CPU kernel when none is usable, with a warning) or 'auto' (the GPU when usable). The
            results agree up to rounding. With the GPU the periods are scanned in one call and the null and
            scrambled searches run in this process (a forked worker cannot use its parent's CUDA context); run
            several targets at once to use the CPUs.
        moving_retro_min_speed : float, optional
            With both senses, the retrograde sense is searched only at periods where the moon's own sky velocity
            during the transit, v_m / v_p = 2 pi tau / P, reaches this value (default 0.05; 0 searches it at every
            period). Below it the two senses give the same model.
        """
        self.object_dir = object_dir
        self.cpus = cpus
        self.star_mass = star_mass
        self.star_radius = star_radius
        self.ab = ab
        self.planet_radius = planet_radius
        if not np.isfinite(planet_radius_err):
            planet_radius_err = 0.1 * planet_radius
            logging.warning("Planet radius error is not finite, using 10%% of the radius: %.3f R_earth",
                            planet_radius_err)
        self.planet_radius_err = planet_radius_err
        self.planet_mass = planet_mass
        self.planet_period = planet_period
        self.planet_t0 = planet_t0
        self.planet_duration = planet_duration
        self.planet_semimajor_axis = planet_semimajor_axis
        self.planet_inc = planet_inc
        self.planet_inc_err = planet_inc_err
        self.planet_ecc = planet_ecc
        self.planet_ecc_err = planet_ecc_err
        self.planet_arg_periastron = planet_arg_periastron
        self.planet_impact_param = planet_impact_param
        # The input (catalog) transit fit sets the planet speed across the star for the moon offsets.
        self.catalog_planet_duration = planet_duration
        self.catalog_impact_param = planet_impact_param
        self.duration_from_fit = bool(duration_from_fit)
        self._speed_logged = False
        # User-excluded epochs go first, so every later stage (and the error scaling) sees the kept data only.
        t0s, time, flux, flux_err = self.drop_excluded_epochs(exclude_epochs, t0s, time, flux, flux_err)
        self.time = time
        self.flux = flux
        self.flux_err = flux_err
        self.max_moon_density = max_moon_density
        self.min_cadences_per_t0 = min_cadences_per_t0
        self.subtract_mode = subtract_mode
        self.mask_duration_factor = mask_duration_factor
        self.skip_fold_fit = skip_fold_fit
        # Keep the input impact parameter in the fold fit instead of fitting it.
        self.fix_impact_param = bool(fix_impact_param)
        self.search_retrograde = bool(retrograde)
        self.moving_phases = int(moving_phases)
        self.moving_adaptive_phases = bool(moving_adaptive_phases)
        if int(moving_max_phases) < 1:
            raise ValueError(f"moving_max_phases must be at least 1, got {moving_max_phases}")
        self.moving_max_phases = int(moving_max_phases)
        self.moving_sense = tuple(int(sense) for sense in moving_sense)
        self.moving_retro_min_speed = float(moving_retro_min_speed or 0.0)
        self.figures = bool(figures)
        self.stage_plots = self.figures  # the planet-stage figures (ttvs, periodogram); nulls set it False too
        if moving_device not in ("cpu", "gpu", "auto"):
            raise ValueError(f"moving_device must be 'cpu', 'gpu' or 'auto', got {moving_device!r}")
        self.moving_device = moving_device
        if not self.moving_sense or any(sense not in (1, -1) for sense in self.moving_sense):
            raise ValueError(f"moving_sense must hold +1 and/or -1, got {moving_sense}")
        self.moving_timing_enabled = bool(moving_timing)
        self.moving_timing = None
        self.fap_combined = None
        self.moving_result = None
        self.detection_statistic = None
        self.moving_fit = None
        self.moving_snr_spectrum = None
        self.moving_last_spectrum = None
        self.moving_prep_for_report = None
        self.max_snr = None
        self.recovered_period = self.recovered_alpha = None
        self.recovered_t0s = []
        self.injected_t0s = None
        self.follow_large_ttv = bool(follow_large_ttv)
        self.recovered_sense = self.injection_sense_match = None
        self.fit_rp_per_transit = fit_rp_per_transit
        self.min_transit_completeness = min_transit_completeness
        self.max_subtraction_rms_ratio = max_subtraction_rms_ratio
        if exposure_time is EXPOSURE_TIME_REQUIRED:
            raise ValueError("exposure_time must be given: 'auto' (the median point spacing, for mission data whose "
                             "exposure spans the cadence, e.g. Kepler or TESS), None (an instantaneous model, for "
                             "curves evaluated at their time stamps, e.g. simulations injected with Pandora's default "
                             "supersampling_factor = 1) or the exposure in days")
        self.setup_point_exposures(exposure_time, time)
        if not (ttv_prior_width is None or ttv_prior_width == "auto"
                or (isinstance(ttv_prior_width, (int, float)) and np.isfinite(ttv_prior_width) and ttv_prior_width > 0)):
            raise ValueError(f"ttv_prior_width must be a positive number of days, 'auto' or None, got "
                             f"{ttv_prior_width}")
        self.ttv_prior_width = ttv_prior_width
        self.ttv_prior_width_used = None
        self.ttv_prior_from_data = bool(ttv_prior_from_data)
        self.ttv_measured = self.ttv_precisions = self.ttv_model = self.ttv_excess_used = None
        self.ttv_prior_centres = self.ttv_prior_sigmas = None
        self.moon_windows_follow_ttv = bool(moon_windows_follow_ttv)
        self.epoch_offsets = None
        self.prepass_timing = None
        self.barycentre_shifts = None
        for name, value in (("planet_t0_err", planet_t0_err), ("planet_period_err", planet_period_err)):
            if value is not None and not (np.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be a non-negative number of days or None, got {value}")
        self.planet_t0_err = planet_t0_err
        self.planet_period_err = planet_period_err
        self.ephemeris_source = None
        if not (isinstance(null_runs, (int, np.integer)) and null_runs >= 0):
            raise ValueError(f"null_runs must be a non-negative integer, got {null_runs}")
        if not (np.isfinite(fap_threshold) and 0 < fap_threshold < 1):
            raise ValueError(f"fap_threshold must be between 0 and 1, got {fap_threshold}")
        if detrend_window is not None and not (np.isfinite(detrend_window) and detrend_window > 0):
            raise ValueError(f"detrend_window must be a positive number of days or None, got {detrend_window}")
        self.detrend_window = detrend_window
        if detrend_mask not in ExoMoonLeastSquares.DETREND_MASKS:
            raise ValueError(f"detrend_mask must be one of {ExoMoonLeastSquares.DETREND_MASKS}, got {detrend_mask}")
        self.detrend_mask = detrend_mask
        self._detrend_mask_logged = False
        self.null_runs = int(null_runs)
        self.fap_threshold = float(fap_threshold)
        if null_stop_fap is not None and not (np.isfinite(null_stop_fap) and self.fap_threshold < null_stop_fap < 1):
            raise ValueError(f"null_stop_fap must be None or between fap_threshold ({self.fap_threshold}) and 1, "
                             f"got {null_stop_fap}")
        self.null_stop_fap = None if null_stop_fap is None else float(null_stop_fap)
        if null_clear_fap is not None and not (np.isfinite(null_clear_fap) and 0 < null_clear_fap < self.fap_threshold):
            raise ValueError(f"null_clear_fap must be None or between 0 and fap_threshold ({self.fap_threshold}), "
                             f"got {null_clear_fap}")
        self.null_clear_fap = None if null_clear_fap is None else float(null_clear_fap)
        self.null_stopped_early = None
        self.null_stopped_clear = None
        self.scramble_stopped_clear = None
        if int(scramble_runs) < 0:
            raise ValueError(f"scramble_runs must be zero or positive, got {scramble_runs}")
        self.scramble_runs = int(scramble_runs)
        self.scramble_trigger_fap = None if scramble_trigger_fap is None else float(scramble_trigger_fap)
        self.moving_prep = None
        self.scramble_snrs = None
        self.scramble_stopped_early = None
        self.scramble_fap = None
        self.scramble_fap_empirical = None
        self.scramble_fap_upper = None
        self.scramble_passed = None
        self.null_seed = null_seed
        self.null_snrs = None
        self.null_independent_offsets = None
        self.fap = None
        self.fap_empirical = None
        self.fap_upper = None
        self.fap_extrapolated = None
        self.null_fit_rejected = None
        self.detected = None
        self.epoch_stats = None
        self.loo_snr_min = None
        self.single_event = None
        self.recovered = None
        self.recovered_alias = None
        self.injection_alias_k = None
        self.injection_alias_mirror = None
        self.planet_rp_over_rstar = None
        self.fold_realigned = False
        self.model_validity = None
        self.planet_overlap_fraction = None
        self.planet_overlap_mean = None
        self.best_tau = None
        self.period_constrained = None
        self.planet_shape_check = None
        self.planet_shape_check_inputs = None
        self.planet_shape_correction_large = None
        self.mask_mode_survival = None
        self.aliases = None
        self.red_noise_factor = 1.0
        self.red_noise_measured = None
        self.fold_fit_status = None
        self.planet_a_over_rstar = None
        self.absorbed_fraction = None
        self.planet_epoch_depths = None
        self.epoch_depth_comparison = None
        self.planet_shape_corrections = None
        self.fold_start_from_input_duration = bool(fold_start_from_input_duration)
        self.epochs_dropped_fit = []
        self.epochs_flagged_rms = []
        self.epochs_flagged_rp = []
        self.epochs_dropped_coverage = []
        # Vetting report (see `sherlockpipe.exomoon.report`): the input epochs, and whether the stages keep the
        # data of their figures for it. Keeping them never changes a computed value.
        self.input_t0s = [float(t0) for t0 in t0s]
        self.keep_report_data = False
        self.report_path = None
        self.bary_t0s = []
        for i, bary_t0 in enumerate(t0s):
            mask = np.abs(time - bary_t0) < self.planet_duration * 2
            if not self.is_skip_t0(time[mask]):
                self.bary_t0s.append(bary_t0)
        self.min_radius = min_radius
        self.max_radius = max_radius
        self.best_snr_radius = np.nan
        self.best_snr_radius_above_range = False
        self.best_snr_radius_below_range = False
        self.best_snr_radius_err = float("nan")
        self.best_snr_radius_upper = float("nan")
        self.moon_dip_snr = None
        self.moon_dip_fraction = None
        # Tidal survival (Barnes & O'Brien 2002, generous margin of `tides`): a warning, not a cut. The
        # retrograde bound (their Eq. 12, a captured moon migrating inwards) applies when retrograde
        # moons are searched.
        self.max_surviving_moon_radius = max_surviving_moon_radius(star_mass, planet_mass, planet_radius,
                                                                   planet_period, planet_ecc)
        self.max_surviving_moon_radius_retrograde = max_surviving_moon_radius(star_mass, planet_mass, planet_radius,
                                                                              planet_period, planet_ecc,
                                                                              retrograde=True)
        self.best_snr_radius_above_tidal_survival = False
        self.best_snr_radius_above_tidal_survival_retrograde = False
        if self.max_surviving_moon_radius < max_radius:
            retrograde_note = (f"; retrograde (captured, inward-migrating) moons above "
                               f"{self.max_surviving_moon_radius_retrograde:.2f} R_earth"
                               if self.search_retrograde else "")
            logging.info("Prograde moons above %.2f R_earth%s are unlikely to survive tidal migration (Barnes & O'Brien "
                         "2002 with a generous margin: %.0f Gyr, k2/Q x %.1f); they are still searched",
                         self.max_surviving_moon_radius, retrograde_note, TIDAL_SURVIVAL_AGE_GYR,
                         TIDAL_SURVIVAL_K2_Q_FACTOR)
        self.planet_mass_grid = [planet_mass]

    def moving_spectrum_figure_data(self, injected_period=None):
        """The moving-moon spectrum for `plots.search_overview_figure`, or None without the moving search."""
        if self.moving_snr_spectrum is None or self.moving_result is None:
            return None
        periods, snr = self.moving_snr_spectrum
        best = float(self.moving_result["period"])
        aliases = [alias for _, alias in exomoon_plots.alias_periods(
            injected_period if injected_period is not None else best, self.planet_period, periods[0], periods[-1])]
        return {"periods": periods, "snr": snr, "period": best, "snr_best": float(self.moving_result["snr"]),
                "aliases": aliases}

    def write_figures(self, inject_params=None):
        """Write the figures of the search to the object directory (see `sherlockpipe.exomoon.plots`).

        search_overview.png: the moving-moon SNR spectrum, the detection statistic, with the selected period, its
        aliases and the SNR at the false-alarm threshold.
        hypothesis_1.png: the data of every epoch stacked at its moon mid-time, with the moving-moon model.
        null_distribution.png: the null SNRs, their Gumbel fit and the observed SNR, with null runs.
        planet_epoch_depths.png: the per-epoch planet depth against the share of the moon in each epoch.
        epochs/T0_<t0>.png: each planet transit after the planet model and its fitted corrections, with the
        moving-moon model (moon and planet wobble).
        """
        fit, prep = self.moving_fit, self.moving_prep
        injected_period = inject_params['moon_period'] if inject_params is not None else None
        snr_threshold = None
        if self.null_snrs is not None and len(self.null_snrs) > 2:
            nulls = np.asarray([value for value in self.null_snrs if np.isfinite(value)], dtype=float)
            snr_threshold = float(stats.gumbel_r.isf(self.fap_threshold, *stats.gumbel_r.fit(nulls)))
        if self.moving_snr_spectrum is not None and fit is not None:
            periods, snr = self.moving_snr_spectrum
            exomoon_plots.search_overview_figure(
                os.path.join(self.object_dir, "search_overview.png"), periods, snr, fit["period"], fit["snr"],
                snr_threshold=snr_threshold, fap_threshold=self.fap_threshold, injected_period=injected_period,
                aliases=exomoon_plots.alias_periods(injected_period if injected_period is not None else fit["period"],
                                                    self.planet_period, periods[0], periods[-1]))
        if self.fap is not None and self.null_snrs:
            exomoon_plots.null_distribution_figure(
                os.path.join(self.object_dir, "null_distribution.png"), self.null_snrs, self.detection_statistic,
                self.fap, self.fap_upper, self.fap_empirical, self.fap_threshold, self.detected,
                self.fap_extrapolated)
        if fit is None or prep is None:
            return
        time, epoch_of, dt = prep["time"], prep["epoch_of"], prep["dt"]
        # Data after the planet, its corrections and the planet shift of the wobble, and the moon model alone. When the
        # moon dip carries less than MOON_DIP_FRACTION_WARN of the SNR, the planet corrections refitted with that moon
        # in place leave room for a dip the data do not demand; the points are then drawn after the planet corrections
        # fitted freely without the moon, so that a dip the planet takes does not show as a moon.
        shown = self.moving_shown_moon(prep, fit)
        free_planet = self.moving_dip_carries_little(fit)
        model = 1 + fit["moon_flux"]
        t0_column, weights = prep["t0_column"], prep["weights"]
        moon_t0s = [epoch["moon_t0"] for epoch in fit["epochs"]]
        stacked = [(time[epoch_of == e] - moon_t0, shown[epoch_of == e], model[epoch_of == e])
                   for e, moon_t0 in enumerate(moon_t0s) if moon_t0 is not None]
        moon_duration = 2 * self.search_input(fit["period"], 0.0, self.planet_mass, fit["period"],
                                              self.planet_impact_param).half_moon_transit_duration
        if stacked:
            x = np.concatenate([part[0] for part in stacked])
            exomoon_plots.hypothesis_figure(
                os.path.join(self.object_dir, "hypothesis_1.png"),
                f"Selected moon: P = {fit['period']:.3f} d, alpha = {fit['alpha']:.2f} rad\n"
                f"SNR {fit['snr']:.2f}, radius {fit['radius']:.2f} R_earth, depth {fit['k2'] * 1e6:.0f} ppm",
                x, np.concatenate([part[1] for part in stacked]), np.zeros(0), np.zeros(0),
                np.concatenate([part[2] for part in stacked]), moon_duration, len(stacked))
        injected = getattr(self, "injected_t0s", None) is not None \
            and getattr(self, "injected_flux_moon_pandora", None) is not None
        epoch_dir = os.path.join(self.object_dir, "epochs")
        os.makedirs(epoch_dir, exist_ok=True)
        for e, entry in enumerate(fit["epochs"]):
            points = epoch_of == e
            if np.sum(points) < 3:
                continue
            t0 = entry["t0"]
            heading = (f"Planet transit at {t0:.3f} d, moon P = {fit['period']:.3f} d, alpha = {fit['alpha']:.2f} rad, "
                       f"radius {fit['radius']:.2f} R_earth")
            column_norm = float(np.sum(weights[points] * t0_column[points] ** 2))
            if fit["q"] > 0 and column_norm > 0:
                # planet mid-time change of the wobble, F(t; t0 + shift) ~ F + dF/dt0 shift, least squares per epoch
                shift = float(np.sum(weights[points] * t0_column[points] * fit["wobble_flux"][points])) / column_norm
                heading += f", planet shifted {shift * 1440:+.1f} min by the moon" + ("" if free_planet else " (removed)")
            if free_planet:
                heading += "\npoints: planet fitted without the moon (the dip carries no signal)"
            injected_window = None
            if injected:
                heading += (f"\nInjected P = {self.injected_moon_period:.3f} d, "
                            f"alpha = {self.injected_moon_alpha:.2f} rad")
                injected_window = np.abs(self.inject_flux_time - t0) < np.max(np.abs(dt[points]))
            exomoon_plots.epoch_figure(
                os.path.join(epoch_dir, f"T0_{t0:.3f}.png"), t0, self.planet_duration, time[points], shown[points],
                time[points], model[points], entry["moon_t0"], heading,
                injected_time=self.inject_flux_time[injected_window] if injected else None,
                injected_flux=np.asarray(self.injected_flux_moon_pandora)[injected_window] if injected else None,
                injected_t0=self.injected_t0s[e] if injected and e < len(self.injected_t0s) else None,
                timing_tolerance=moon_duration / 2 if injected else None)
        self.epoch_depth_comparison = self.moving_epoch_depths(prep, fit)
        comparison = self.epoch_depth_comparison
        if comparison is not None and len(comparison["t0"]) > 2:
            exomoon_plots.epoch_depth_figure(
                os.path.join(self.object_dir, "planet_epoch_depths.png"), comparison["t0"],
                np.asarray(comparison["depth_ppm"]) / 1e6, np.asarray(comparison["moon_share_ppm"]) / 1e6,
                np.asarray(comparison["error_ppm"]) / 1e6, fit["period"], fit["alpha"],
                overlaps=comparison["moon_possibly_over_planet"])

    def moving_epoch_depths(self, prep, fit):
        """Per epoch, the planet depth measured without a moon and the share of it the moon model holds.

        The planet corrections fitted with the moon except the depths are applied; then in each epoch a constant and
        the epoch's depth column are fitted to the data, and to the moon model alone. Their changes between epochs
        should agree if the moon explains the depth changes. Epochs where the moon passes within a planet radius plus
        a moon radius of the planet on the sky could have the moon over the planet disk (its dip hidden), which
        depends on the unknown moon inclination: they are marked, not modelled. dict or None."""
        if fit is None or prep is None:
            return None
        n_s = prep["shared"].shape[1]
        coefficients = prep["normal_inverse"] @ (prep["design"].T @ (
            prep["weights"] * (prep["residual"] - fit["moon_flux"] - fit["wobble_flux"])))
        shared_only = prep["shared"] @ coefficients[:n_s]
        flux = prep["residual"] - shared_only
        column = prep["local"][:, 0]
        rp = self.null_planet_params().rp
        rm = np.sqrt(max(fit["k2"], 0.0))
        chord = 2 * np.sqrt(max((1 + rp) ** 2 - prep["impact"] ** 2, 1e-6))
        overlap_time = (rp + rm) / chord * self.planet_duration
        out = {"t0": [], "depth_ppm": [], "moon_share_ppm": [], "error_ppm": [], "moon_possibly_over_planet": []}
        for e, entry in enumerate(fit["epochs"]):
            points = prep["epoch_of"] == e
            col = column[points]
            if np.sum(col != 0) < 3 or np.sum(col == 0) < 3:
                continue
            design = np.column_stack([np.ones(len(col)), col])
            solution = np.linalg.lstsq(design, flux[points], rcond=None)[0]
            share = np.linalg.lstsq(design, fit["moon_flux"][points], rcond=None)[0][1]
            residual = flux[points] - design @ solution
            noise = np.std(residual) * np.sqrt(len(col) / max(len(col) - 2, 1))
            # In flux at the transit centre: the column's dip there (its most negative value) times the coefficient.
            centre = float(np.min(col))
            out["t0"].append(entry["t0"])
            out["depth_ppm"].append(float(-solution[1] * centre * 1e6))
            out["moon_share_ppm"].append(float(-share * centre * 1e6))
            out["error_ppm"].append(float(noise * np.sqrt(np.linalg.inv(design.T @ design)[1, 1]) * abs(centre) * 1e6))
            out["moon_possibly_over_planet"].append(bool(entry["moon_t0"] is not None
                                                         and abs(entry["moon_t0"] - entry["t0"]) < overlap_time))
        return out

    def allowed_senses(self, moon_period):
        """Return the orbit senses a moon period allows: 'prograde or retrograde', or 'retrograde' beyond the prograde limit.

        The transit times and durations of a circular coplanar moon do not tell its sense (a retrograde moon
        at alpha moves as a prograde one at -alpha, see `moving_senses`): only the stable limits of Domingos et al.
        (2006) do, and between the prograde and the retrograde limit only a retrograde moon is stable.
        """
        mass = self.planet_mass * M_earth_to_M_sun
        prograde_limit = self.au_to_period(mass, self.max_moon_semimajor_axis(
            self.star_mass, mass, self.planet_semimajor_axis, self.planet_ecc, retrograde=False))
        return "retrograde" if moon_period > prograde_limit else "prograde or retrograde"

    def alias_family(self, period_grid, snr_spectrum, best_period):
        """Return the sampling and mirror aliases of the selected period with their SNR (audit item H9).

        With one look per planet orbit, the moon phase at epoch n is alpha + 2 pi n P_p / P, so
        every P' with 1 / P' = 1 / P + k / P_p gives the same phases, and every P' with
        1 / P' = k / P_p - 1 / P the same phases negated, which alpha' = pi - alpha turns into the
        same positions (find_period_alias). They differ only through the orbit size and the
        timing offsets; in close-in geometry the data barely prefer one of them. Each alias inside
        the grid (alias_frequencies) is listed with the best SNR over alpha at the nearest grid
        period and its SNR below the selected one, highest SNR first.

        Returns
        -------
        list of dict
            {"k", "mirror", "period", "grid_period", "snr", "snr_below_best"} per alias, the
            selected period (k = 0, not mirror) included.
        """
        period_grid = np.asarray(period_grid, dtype=float)
        snr_spectrum = np.asarray(snr_spectrum, dtype=float)
        best_index = int(np.argmin(np.abs(np.log(period_grid / best_period))))
        best_snr = snr_spectrum[best_index]
        family = []
        for mirror in (False, True):
            for k, frequency in ExoMoonLeastSquares.alias_frequencies(best_period, self.planet_period, mirror):
                period = 1 / frequency
                if not period_grid[0] <= period <= period_grid[-1]:
                    continue
                index = int(np.argmin(np.abs(np.log(period_grid / period))))
                snr = snr_spectrum[index]
                family.append({"k": k, "mirror": mirror, "period": float(period),
                               "grid_period": float(period_grid[index]),
                               "snr": float(snr) if np.isfinite(snr) else None,
                               "snr_below_best": float(best_snr - snr) if np.isfinite(snr) and np.isfinite(best_snr)
                               else None})
        family.sort(key=lambda alias: -np.inf if alias["snr"] is None else -alias["snr"])
        return family

    def take_injected_time(self):
        """After an injection that moved the planet (planet_ttv), use the shifted, sorted times."""
        if getattr(self, "injected_time", None) is not None:
            self.time = self.injected_time
            self.flux_err = self.injected_flux_err

    # Report attributes that each run sets again (see `run`).
    REPORT_ATTRIBUTES = ("report_fold", "report_planet_epochs", "report_moving", "report_state",
                         "report_input_curve", "report_warnings", "report_red_noise", "report_ttv_periodogram")

    def drop_excluded_epochs(self, exclude_epochs, t0s, time, flux, flux_err):
        """Remove the user-excluded planet epochs and the points nearest to them (see `exclude_epochs`).

        Returns
        -------
        tuple
            (t0s, time, flux, flux_err) without the excluded epochs and their points.
        """
        self.excluded_epochs = []
        if exclude_epochs is None or len(list(exclude_epochs)) == 0:
            return t0s, time, flux, flux_err
        t0s = [float(t0) for t0 in t0s]
        epochs = np.asarray(t0s)
        drop = set()
        for value in exclude_epochs:
            index = int(np.argmin(np.abs(epochs - float(value))))
            if abs(epochs[index] - float(value)) > self.planet_period / 2:
                raise ValueError(f"exclude_epochs: no planet epoch within half a period of {value}")
            drop.add(index)
        time = np.asarray(time)
        nearest = np.argmin(np.abs(time[:, None] - epochs[None, :]), axis=1)
        keep = ~np.isin(nearest, sorted(drop))
        self.excluded_epochs = [float(epochs[i]) for i in sorted(drop)]
        logging.info("Excluded by the user: %d planet epoch(s) at %s d and their %d points", len(drop),
                     ", ".join(f"{t0:.4f}" for t0 in self.excluded_epochs), int(np.sum(~keep)))
        return ([t0 for i, t0 in enumerate(t0s) if i not in drop], time[keep], np.asarray(flux)[keep],
                None if flux_err is None else np.asarray(flux_err)[keep])

    def run(self, plot=False, inject_params=None, null_snrs=None, report=None):
        """Run the full exomoon search over the parameter grid, then write the vetting report.

        The search is `search_run`; the parameters are the same, plus report.

        report : bool or None, optional
            Write the vetting report ``emls_report.pdf`` into object_dir at the end (see
            `sherlockpipe.exomoon.report`). Default None: with the figures, that is when plot is True.
            The report is an output only: the stages keep references to the data of their figures, no
            computed value changes, and a failure inside the report is logged and never stops the run.
        """
        if not getattr(self, "figures", True):
            plot, report = False, False  # fast mode: no figure, no report (see figures)
        report = bool(plot) if report is None else bool(report)
        for name in ExoMoonLeastSquares.REPORT_ATTRIBUTES:
            setattr(self, name, None)
        self.report_path = None
        self.keep_report_data = report
        collector = WarningCollector() if report else None
        if collector is not None:
            logging.getLogger().addHandler(collector)
        try:
            self.search_run(plot=plot, inject_params=inject_params, null_snrs=null_snrs)
        finally:
            if collector is not None:
                logging.getLogger().removeHandler(collector)
            self.keep_report_data = False
        if report:
            self.report_warnings = collector.messages
            self.report_path = self.write_report()

    def write_report(self, path=None):
        """Write the vetting report and never raise: a problem in the report must not stop a search.

        report.py is imported here, inside the guard, so even an import error is only logged.

        Returns
        -------
        str or None
            The path of the PDF, or None when it could not be written.
        """
        try:
            from sherlockpipe.exomoon.report import write_report
            return write_report(self, path)
        except (Exception, SystemExit):  # some libraries exit instead of raising; KeyboardInterrupt goes through
            try:
                logging.exception("The EMLS report could not be written")
            except Exception:
                pass
            return None

    def search_run(self, plot=False, inject_params=None, null_snrs=None):
        """Run the full exomoon search over the parameter grid.

        Parameters
        ----------
        plot : bool, optional
            If True, generate diagnostic plots, default False.
        inject_params : dict or None, optional
            If a dict with keys 'moon_radius', 'moon_period', 'initial_alpha',
            'moon_mass', injects a moon signal into the flux before the grid
            search to test injection-recovery; with 'planet_ttv': True the real planet
            transits are also moved by the moon's TTV (see `inject_moon`). Default None (no
            injection).
        null_snrs : array_like, optional
            Null SNR maxima to use instead of running null_runs searches, for example from an
            earlier run on the same light curve, as injection campaigns do.
        """
        self.require_usable_epochs()
        planet_mass_grid = self.planet_mass_grid
        self.inject_flux_time = self.time.copy()  # save full time before trimming
        before_trim = copy.copy(self)  # the whole light curve, without an injected moon, for the nulls
        if self.detrend_window is not None:
            # A2: the moon is injected into the undetrended curve, so recovery includes the detrending loss.
            if inject_params is not None:
                self.flux = self.inject_moon(self.time, self.flux, self.flux_err, self.bary_t0s,
                                             self.planet_semimajor_axis, self.planet_ecc, inject_params['moon_radius'],
                                             inject_params['moon_period'], inject_params['moon_mass'],
                                             initial_alpha=inject_params['initial_alpha'], inject_planet=False,
                                             inject_moon=True, retrograde=inject_params.get('retrograde', False),
                                             planet_ttv=inject_params.get('planet_ttv', False),
                                             barycentre_ttv=inject_params.get('barycentre_ttv'))
                self.take_injected_time()
                logging.info("Injected moon before detrending: P=%.4f d, R=%.2f R_e, alpha=%.4f rad, %s",
                             inject_params['moon_period'], inject_params['moon_radius'], inject_params['initial_alpha'],
                             "retrograde" if inject_params.get('retrograde', False) else "prograde")
                self.inject_flux_time = self.time.copy()
            self.measure_epoch_offsets(self.time, self.flux, self.flux_err)
            self.time, self.flux, self.flux_err = self.detrend(self.time, self.flux, self.flux_err)
            if inject_params is not None:
                order = np.argsort(self.inject_flux_time)
                self.inject_flux_time = self.inject_flux_time[order]
                self.injected_flux_moon_pandora = np.asarray(self.injected_flux_moon_pandora)[order]
            scheme = self.resolved_detrend_mask()
            masked = self.moon_window_half_width() if scheme == 'moon_window' \
                else self.PLANET_MASK_HALF_WIDTH * self.planet_duration if scheme == 'planet' else 0.0
            logging.info("Detrended with a %.2f d biweight, masking +-%.2f d around every epoch (%s mask)",
                         self.detrend_window, masked, scheme)
        else:
            self.measure_epoch_offsets(self.time, self.flux, self.flux_err)
        self.time, self.flux, self.flux_err = self.remove_non_transit_flux(self.time, self.flux, self.flux_err, self.bary_t0s, np.max(planet_mass_grid))
        rms = np.std(self.flux)
        if inject_params is not None and self.detrend_window is None:
            self.flux = self.inject_moon(self.time, self.flux, self.flux_err, self.bary_t0s, self.planet_semimajor_axis,
                                         self.planet_ecc, inject_params['moon_radius'], inject_params['moon_period'],
                                         inject_params['moon_mass'], initial_alpha=inject_params['initial_alpha'],
                                         inject_planet=False, inject_moon=True,
                                         retrograde=inject_params.get('retrograde', False),
                                         planet_ttv=inject_params.get('planet_ttv', False),
                                         barycentre_ttv=inject_params.get('barycentre_ttv'))
            self.take_injected_time()
            logging.info("Injected moon: P=%.4f d, R=%.2f R_e, alpha=%.4f rad",
                         inject_params['moon_period'], inject_params['moon_radius'], inject_params['initial_alpha'])
            self.inject_flux_time = self.time.copy()
        before_planet_fit = copy.copy(self)
        if self.keep_report_data:
            # The whole input curve, for the data gaps and flux steps of the report.
            self.report_input_curve = (np.array(before_trim.time, dtype=float), np.array(before_trim.flux, dtype=float))
        self.time, self.flux, self.flux_err = self.subtract_planet_transit(self.time, self.flux, self.flux_err,
                                                                           mode=self.subtract_mode, plot=plot)
        self.check_model_validity()
        self.set_red_noise_factor(before_trim)
        if self.planet_shape_check_inputs is not None:
            self.planet_shape_check = self.check_planet_shape(*self.planet_shape_check_inputs,
                                                              noise_factor=self.red_noise_factor)
        # The moving-moon search on the detrended curve before the planet subtraction, with the fitted planet (see
        # `MovingMoonSearch`); its prepared curve is kept for the scrambled-phase nulls.
        self.moving_prep = self.moving_prepare(before_planet_fit.time, before_planet_fit.flux,
                                               before_planet_fit.flux_err)
        self.moving_result = self.moving_scan(self.moving_prep)
        self.moving_snr_spectrum = self.moving_last_spectrum
        self.moving_timing = self.moving_timing_check(self.moving_result) if self.moving_timing_enabled else None
        self.detection_statistic = float(self.moving_result["snr"]) if self.moving_result is not None \
            and np.isfinite(self.moving_result["snr"]) else float("nan")
        self.max_snr = self.detection_statistic
        self.moving_fit = self.moving_fit_best(self.moving_prep, self.moving_result)
        self.apply_moving_fit(before_planet_fit)
        pending_recovery = self.assess_injection(inject_params) if inject_params is not None else None
        if null_snrs is not None:
            self.null_snrs = [float(value) for value in null_snrs]
        elif self.null_runs > 0:
            self.null_snrs = self.run_nulls(before_trim, self.detection_statistic)
        self.assess_false_alarm(self.detection_statistic)
        period = self.recovered_period if self.recovered_period is not None else float("nan")
        alpha = self.recovered_alpha if self.recovered_alpha is not None else float("nan")
        if self.fap is None:
            logging.info("No false-alarm probability: SNR %.2f at P=%.4f d, alpha=%.3f rad is a search statistic "
                         "without a calibrated significance%s", self.detection_statistic, period, alpha,
                         "" if self.null_runs or null_snrs is not None else " (no null runs requested)")
        else:
            logging.info("SNR %.2f at P=%.4f d, alpha=%.3f rad: false-alarm probability %.2g (Gumbel fit to %d "
                         "nulls; %d%% bootstrap upper value %.2g; empirical %.2g), %s at the %.2g threshold%s",
                         self.detection_statistic, period, alpha, self.fap, len(self.null_snrs),
                         FAP_UPPER_PERCENTILE, self.fap_upper, self.fap_empirical,
                         "detected" if self.detected else "not detected", self.fap_threshold,
                         "; below 1/(N+1), so extrapolated past the largest null: confirm with more null runs "
                         "(--null_runs 1000 measures 0.01 directly)" if self.fap_extrapolated else "")
            if self.fap_combined is not None and self.fap_combined != self.fap_upper:
                logging.info("With the planet-timing check (p = %.3g): combined false-alarm probability %.2g (the "
                             "better of the photometric value and Fisher's combination, times 2), %s",
                             self.moving_timing["p"], self.fap_combined,
                             "detected" if self.detected else "not detected")
            if self.null_fit_rejected:
                logging.warning("An Anderson-Darling test rejects the Gumbel fit to the %d null SNRs at 5 %%, so "
                                "the extrapolated false-alarm probability is less reliable", len(self.null_snrs))
        if self.scramble_runs > 0 and np.isfinite(self.detection_statistic) and (
                self.scramble_trigger_fap is None or (self.fap is not None and self.fap < self.scramble_trigger_fap)):
            self.scramble_snrs = self.run_scrambled_nulls(self.detection_statistic)
            self.assess_scrambled_false_alarm(self.detection_statistic)
            if self.scramble_fap is not None:
                logging.log(logging.INFO if self.scramble_passed else logging.WARNING,
                            "Scrambled-phase nulls: false-alarm probability %.2g (%d%% bootstrap upper value %.2g; "
                            "empirical %.2g over %d runs; the verdict is the empirical rank) -> %s. They keep the "
                            "real planet residuals, so a signal they reproduce does not need a moon%s",
                            self.scramble_fap, FAP_UPPER_PERCENTILE, self.scramble_fap_upper,
                            self.scramble_fap_empirical, len(self.scramble_snrs),
                            {True: "passes", False: "fails"}.get(self.scramble_passed, "undecided (too few runs)"),
                            "" if self.period_constrained is not False else "; the period is not constrained "
                            "(audit item G17), where even a real moon tends to fail")
        elif self.scramble_runs > 0:
            logging.info("Scrambled-phase nulls not run: false-alarm probability %s is not below the trigger %s",
                         None if self.fap is None else f"{self.fap:.2g}", self.scramble_trigger_fap)
        if inject_params is not None:
            self.finish_injection(pending_recovery)
        try:
            if getattr(self, "figures", True):
                self.write_figures(inject_params)
        except Exception as e:
            logging.warning("Could not write the EMLS figures: %s", e)
        if self.keep_report_data:
            half_moon = None
            if self.recovered_period is not None:
                half_moon = float(self.search_input(self.recovered_period, 0.0, self.planet_mass,
                                                    self.recovered_period,
                                                    self.planet_impact_param).half_moon_transit_duration)
            self.report_state = {"injected": inject_params, "recovered_sense": self.recovered_sense,
                                 "half_moon_duration": half_moon,
                                 "moving_spectrum": self.moving_spectrum_figure_data(
                                     inject_params['moon_period'] if inject_params is not None else None)}
            self.report_moving = self.moving_report_data()
        self.moving_prep = None  # large; the scrambled nulls are done

    def moving_report_data(self):
        """The prepared points and the fitted moving model for the vetting report, or None: per point its time,
        epoch, the data after the planet model, its fitted corrections and its shift by the wobble (shown), the moon
        model alone (model), and planet_part = the planet model with its corrections and the wobble shift minus 1, so
        shown + planet_part is the data and 1 + planet_part + (model - 1) the full model. The wobble goes with the
        planet: it moves the planet mid-time, and drawn on the moon panels it would show as a dip and a bump at the
        planet ingress and egress."""
        prep, fit = self.moving_prep, self.moving_fit
        if prep is None or fit is None:
            return None
        return {"time": np.asarray(prep["time"], float), "epoch_of": np.asarray(prep["epoch_of"]),
                "centres": np.asarray(prep["epochs"], float),
                "shown": 1 + prep["residual"] - fit["planet_correction_flux"] - fit["wobble_flux"],
                "shown_moon": self.moving_shown_moon(prep, fit),
                "moon_dip_free_planet": self.moving_dip_carries_little(fit),
                "model": 1 + fit["moon_flux"],
                "planet_part": prep["planet_model"] - 1 + fit["planet_correction_flux"] + fit["wobble_flux"],
                "period": fit["period"], "snr": fit["snr"], "radius": fit["radius"], "k2": fit["k2"]}

    @staticmethod
    def moving_dip_carries_little(fit):
        """True when the moon dip alone carries less than MOON_DIP_FRACTION_WARN of the SNR (the wobble the rest)."""
        share = fit.get("dip_fraction")
        return share is not None and share < MOON_DIP_FRACTION_WARN

    def moving_shown_moon(self, prep, fit):
        """The points drawn under the moon model: after the planet, its corrections and the wobble, or, when the dip
        carries little of the SNR, after the planet corrections fitted freely without the moon. Refitted with the moon
        in place, the corrections leave room for a dip the data do not demand, which would then look like a moon."""
        if self.moving_dip_carries_little(fit):
            return 1 + prep["residual"] - prep["design"] @ (prep["normal_inverse"] @ prep["right"])
        return 1 + prep["residual"] - fit["planet_correction_flux"] - fit["wobble_flux"]

    def apply_moving_fit(self, before_planet_fit):
        """Set the reported quantities of the selected moving-moon hypothesis from `moving_fit_best`.

        recovered_period, recovered_alpha, recovered_sense, recovered_t0s (the moon mid-time of each epoch where the
        moon crosses the star, None elsewhere), best_snr_radius and its range flags, best_tau and period_constrained,
        planet_epoch_depths and planet_shape_corrections, epoch_stats, loo_snr_min, single_event,
        planet_overlap_fraction (the share of the moon signal within the planet transit), aliases (from the moving
        spectrum) and absorbed_fraction."""
        fit = self.moving_fit
        if fit is None:
            self.recovered_period = self.recovered_alpha = self.recovered_sense = None
            self.recovered_t0s = []
            self.best_snr_radius = float("nan")
            return
        self.recovered_period, self.recovered_alpha = fit["period"], fit["alpha"]
        self.recovered_sense = self.allowed_senses(fit["period"])
        self.recovered_t0s = [epoch["moon_t0"] for epoch in fit["epochs"]]
        # The reported radius is the measured one (H15): the moon amplitude without its bounds.
        radius = fit["radius_measured"]
        self.best_snr_radius = radius
        # Its 1-sigma error, or, when the measured depth is not positive (no moon dip), the 2-sigma upper limit.
        self.best_snr_radius_err = fit.get("radius_measured_err", float("nan"))
        self.best_snr_radius_upper = fit.get("radius_upper_2sigma", float("nan"))
        self.moon_dip_snr, self.moon_dip_fraction = fit.get("dip_snr"), fit.get("dip_fraction")
        if self.moon_dip_fraction is not None and self.moon_dip_fraction < MOON_DIP_FRACTION_WARN:
            logging.warning("The moon dip alone carries %.0f%% of the SNR (SNR %.2f): the planet wobble carries the "
                            "rest, a pattern of planet shifts rather than a dip in the data", 100 * self.moon_dip_fraction,
                            self.moon_dip_snr)
        self.best_snr_radius_above_range = bool(radius > self.max_radius)
        self.best_snr_radius_below_range = bool(0 < radius < self.min_radius)
        if self.best_snr_radius_below_range:
            logging.warning("Best moon radius %.2f R_earth is below the searched range (min %.2f R_earth): the dip is "
                            "shallower than the smallest moon searched for", radius, self.min_radius)
        self.best_snr_radius_above_tidal_survival = bool(radius > self.max_surviving_moon_radius)
        self.best_snr_radius_above_tidal_survival_retrograde = bool(radius > self.max_surviving_moon_radius_retrograde)
        margin = f"Barnes & O'Brien 2002, {TIDAL_SURVIVAL_AGE_GYR:.0f} Gyr, k2/Q x {TIDAL_SURVIVAL_K2_Q_FACTOR:.1f}"
        if self.best_snr_radius_above_tidal_survival and (not self.search_retrograde or
                                                          self.best_snr_radius_above_tidal_survival_retrograde):
            logging.warning("Best moon radius %.2f R_earth is above the largest moon that survives tidal migration, "
                            "%.2f R_earth prograde%s even with a generous margin (%s): such a moon is unlikely, though "
                            "the bound is an order-of-magnitude estimate", radius, self.max_surviving_moon_radius,
                            f" and {self.max_surviving_moon_radius_retrograde:.2f} R_earth retrograde"
                            if self.search_retrograde else "", margin)
        elif self.best_snr_radius_above_tidal_survival:
            logging.warning("Best moon radius %.2f R_earth is above the largest prograde moon that survives tidal "
                            "migration, %.2f R_earth with a generous margin (%s), but below the retrograde bound "
                            "%.2f R_earth: it is plausible as a captured retrograde moon, whose orbit sense EMLS "
                            "cannot tell", radius, self.max_surviving_moon_radius, margin,
                            self.max_surviving_moon_radius_retrograde)
        if self.best_snr_radius_above_range:
            logging.warning("Best moon radius %.2f R_earth is above the searched range (max %.2f R_earth): the dip is "
                            "deeper than any moon searched for, for example a planet residual or a stellar companion",
                            radius, self.max_radius)
        self.best_tau = fit["tau"]
        self.period_constrained = bool(self.best_tau >= self.planet_duration / 4)
        self.planet_epoch_depths = [{"t0": epoch["t0"], "depth_ppm": epoch["planet_depth_correction_ppm"]}
                                    for epoch in fit["epochs"]]
        self.planet_shape_corrections = dict(fit["planet"]["shared"])
        impact_squared = self.planet_shape_corrections.get("impact_squared", 0.0)
        self.planet_shape_correction_large = bool(abs(impact_squared) > self.MAX_LINEAR_IMPACT_SQUARED_CORRECTION)
        if self.planet_shape_correction_large:
            logging.warning("Planet b^2 corrected by %+.3f with the best moon, beyond the %.2f first-order range of "
                            "its column: the subtracted planet geometry differs much from the data", impact_squared,
                            self.MAX_LINEAR_IMPACT_SQUARED_CORRECTION)
        self.epoch_stats = [{"t0": epoch["t0"], "moon_t0": epoch["moon_t0"], "depth": epoch["moon_depth_ppm"],
                             "snr": epoch["snr"], "loo_snr": epoch["loo_snr"],
                             "in_transit_fraction": epoch["in_transit_fraction"]} for epoch in fit["epochs"]]
        self.loo_snr_min = fit["loo_snr_min"]
        self.single_event = fit["single_event"]
        if self.single_event:
            logging.warning("Single-event flag: leaving one transit out drops the SNR from %.2f to %s, so one epoch "
                            "carries the signal; see epoch_stats", fit["snr"],
                            "nothing" if self.loo_snr_min is None else f"{self.loo_snr_min:.2f}")
        self.planet_overlap_fraction = fit["in_transit_fraction"]
        periods, snr = self.moving_snr_spectrum if self.moving_snr_spectrum is not None else (None, None)
        self.aliases = self.alias_family(periods, snr, fit["period"]) if periods is not None else []
        close = [alias for alias in self.aliases if (alias["k"] != 0 or alias["mirror"])
                 and alias["snr_below_best"] is not None and alias["snr_below_best"] < 1]
        if close:
            logging.info("Period aliases within 1 SNR of the best (P=%.4f d): %s; the period is not identified "
                         "among them (audit item H9)", fit["period"],
                         ", ".join(f"{'mirror ' if alias['mirror'] else ''}k={alias['k']} P={alias['period']:.4f} d "
                                   f"SNR {alias['snr']:.2f}" for alias in close[:5]))
        self.absorbed_fraction = self.moving_absorbed_fraction(before_planet_fit, self.moving_prep, fit)
        logging.info("Selected moon: P=%.4f d, alpha=%.3f rad, %s, R=%.2f R_earth ((R_m/R_*)^2 %.2e), q=%.3g, tau=%.3f d, "
                     "%.0f %% of its signal within the planet transit; planet corrections %s", fit["period"],
                     fit["alpha"], self.recovered_sense, fit["radius"], fit["k2"], fit["q"], fit["tau"],
                     100 * (fit["in_transit_fraction"] or 0.0),
                     ", ".join(f"{name} {value:+.4g}" for name, value in self.planet_shape_corrections.items()))

    def assess_injection(self, inject_params):
        """Compare the selected hypothesis with the injected moon (before the false-alarm probability is known);
        return (timing_match, period_match, alias_match) for `finish_injection`."""
        has_injected = getattr(self, "injected_flux_moon_pandora", None) is not None
        inj_t0s = []
        if has_injected:
            reach = self.moving_prep["dt"].max() if self.moving_prep is not None else 2 * self.planet_duration
            for t0 in self.moving_centres():
                mask_w = np.abs(self.inject_flux_time - t0) < reach
                inj_flux = np.asarray(self.injected_flux_moon_pandora)[mask_w]
                inj_t0s.append(self.inject_flux_time[mask_w][np.argmin(inj_flux)] if np.any(inj_flux < 1.0) else None)
        self.injected_t0s = inj_t0s if any(t0 is not None for t0 in inj_t0s) else None
        self.injection_period_error = self.injection_timing_error = None
        self.injection_alias_k = self.injection_alias_mirror = self.injection_sense_match = None
        if self.recovered_period is None:
            return None, False, False
        best_period, best_alpha = self.recovered_period, self.recovered_alpha
        period_err = abs(best_period - inject_params['moon_period']) / inject_params['moon_period']
        period_match, alias_match, alias_k, alias_period, min_alias_err, alias_mirror = \
            ExoMoonLeastSquares.classify_recovered_period(inject_params['moon_period'], self.planet_period, best_period)
        self.injection_alias_k, self.injection_alias_mirror = alias_k, alias_mirror
        injected_sense = "retrograde" if inject_params.get('retrograde', False) else "prograde"
        self.injection_sense_match = injected_sense in self.recovered_sense.split(" or ")
        logging.info("INJECTION RECOVERY (SNR): injected P=%.4f d, alpha=%.4f rad -> recovered P=%.4f d, alpha=%.4f "
                     "rad (delta_P=%.2f%%)", inject_params['moon_period'], inject_params['initial_alpha'],
                     best_period, best_alpha, period_err * 100)
        if alias_k is not None and (alias_k != 0 or alias_mirror):
            logging.info("  Best alias match: %s k=%d, P_alias=%.4f d (delta=%.2f%%)",
                         "mirror" if alias_mirror else "sampling", alias_k, alias_period, min_alias_err * 100)
        self.injection_period_error = float(period_err)
        timing_match = None
        if self.injected_t0s:
            diffs = [abs(rec - inj) for rec, inj in zip(self.recovered_t0s, self.injected_t0s)
                     if inj is not None and rec is not None]
            if diffs:
                self.injection_timing_error = float(np.median(diffs))
                tolerance = self.search_input(best_period, 0.0, self.planet_mass, best_period,
                                              self.planet_impact_param).half_moon_transit_duration
                timing_match = bool(self.injection_timing_error < tolerance)
        return timing_match, period_match, alias_match

    def finish_injection(self, pending):
        """recovered and recovered_alias once detected is known (needs a detection, the moon times within half a
        moon transit and the period, or a sampling alias with matching times)."""
        timing_match, period_match, alias_match = pending
        if self.detected is None:
            self.recovered = self.recovered_alias = None
            logging.info("Injection recovery undetermined: recovery needs a false-alarm probability (null runs)")
            return
        times_ok = timing_match if timing_match is not None else True
        self.recovered = bool(self.detected and times_ok and period_match)
        self.recovered_alias = bool(self.detected and times_ok and not period_match and alias_match)
        logging.info("Injection recovery: detected=%s, moon times %s (median error %s d), period match=%s, alias=%s "
                     "(nearest alias k=%s) -> recovered=%s", self.detected,
                     "match" if timing_match else ("not checked" if timing_match is None else "differ"),
                     None if self.injection_timing_error is None else round(self.injection_timing_error, 4),
                     period_match, alias_match, self.injection_alias_k, self.recovered)
