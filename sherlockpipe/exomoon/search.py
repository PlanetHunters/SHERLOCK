"""ExoMoonLeastSquares, the EMLS exomoon search: setup, grid search over moon hypotheses, selection,
false-alarm assessment and figures, built from the stage mixins of this package.
"""
import copy
import logging
import os
import time
from multiprocessing import Pool
import batman
from tqdm import tqdm
import numpy as np
from scipy import stats
from sherlockpipe.exomoon import plots as exomoon_plots
from sherlockpipe.exomoon.approximate import ApproximateGrid
from sherlockpipe.exomoon.moving import MovingMoonSearch
from sherlockpipe.exomoon.constants import AU_TO_RSUN, M_earth_to_M_sun, R_earth_to_R_sun
from sherlockpipe.exomoon.detrending import Detrending
from sherlockpipe.exomoon.exposure import ExposureHandling
from sherlockpipe.exomoon.injection import MoonInjection
from sherlockpipe.exomoon.joint_fit import JointPlanetFit
from sherlockpipe.exomoon.nulls import FAP_UPPER_PERCENTILE, NullDistribution
from sherlockpipe.exomoon.orbits import MoonOrbits
from sherlockpipe.exomoon.planet import PlanetModel
from sherlockpipe.exomoon.stacking import MoonStacking
from sherlockpipe.exomoon.statistics import SearchStatistics
from sherlockpipe.exomoon.templates import MoonTemplates
from sherlockpipe.exomoon.tides import TIDAL_SURVIVAL_AGE_GYR, TIDAL_SURVIVAL_K2_Q_FACTOR, max_surviving_moon_radius


_WORKER_SEARCH = None


# exposure_time has no default: the caller must say how the points were taken (see ExoMoonLeastSquares).
EXPOSURE_TIME_REQUIRED = object()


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


def _set_worker_search(emls):
    """Pool initializer: keep the searching EMLS object in the worker process."""
    global _WORKER_SEARCH
    _WORKER_SEARCH = emls


class _GridCell:
    """A grid cell `moving_template_grid` does not evaluate: only the period and phase the result loop reads."""
    __slots__ = ("moon_period", "moon_alpha")

    def __init__(self, moon_period, moon_alpha):
        self.moon_period = moon_period
        self.moon_alpha = moon_alpha


def _worker_search(search_input):
    """Score one hypothesis with the worker's EMLS object (see `ExoMoonLeastSquares.grid_search`).

    The search scores come with the physical bounds its planet corrections were held at (see
    `JointPlanetFit.solve_planet_normal`), which the workers cannot keep on the shared object.
    """
    scores = _WORKER_SEARCH.search(search_input)
    return tuple(scores) + (tuple(getattr(_WORKER_SEARCH, "last_planet_bounds_active", ())),)


class ExoMoonLeastSquares(MoonOrbits, ExposureHandling, PlanetModel, JointPlanetFit, MoonStacking, SearchStatistics, MoonTemplates, Detrending, MoonInjection, NullDistribution, ApproximateGrid, MovingMoonSearch):
    """Performs exomoon least-squares search and fitting."""

    # Hypothesis figures written: the selected one and the next SNR peaks at other periods.
    HYPOTHESIS_FIGURES = 3

    def __init__(self, object_dir, cpus, star_mass, star_radius, ab, planet_radius, planet_radius_err,
                 planet_mass, planet_period,
                 planet_t0, planet_duration, planet_semimajor_axis, planet_inc, planet_inc_err, planet_ecc,
                 planet_ecc_err, planet_arg_periastron, planet_impact_param, min_radius, max_radius, t0s, time, flux,
                 flux_err, max_moon_density, period_grid_size=10000, radius_grid_size=10,
                 min_cadences_per_t0: bool = 20, min_orbit_window: float = 0,
                  subtract_mode: str = "subtract", mask_duration_factor: float = None,
                  skip_fold_fit: bool = False, fit_rp_per_transit: bool = True,
                  min_transit_completeness: float = 0.5,
                  max_subtraction_rms_ratio: float = 3.0, exposure_time=EXPOSURE_TIME_REQUIRED,
                  ttv_prior_width="auto", planet_t0_err=None, planet_period_err=None, null_runs=0,
                  fap_threshold=0.01, null_seed=0, detrend_window=None, duration_from_fit=True,
                 detrend_mask='auto', fix_impact_param=False, retrograde=True, null_stop_fap=0.1, null_clear_fap=1e-3,
                 scramble_runs=0, scramble_trigger_fap=0.1, ttv_prior_from_data=True, moon_windows_follow_ttv=True,
                 physical_planet_bounds=True, fold_start_from_input_duration=True, moon_motion=True,
                 free_fit_inflation=True, adaptive_grid=True, grid_tolerance=0.25,
                 follow_large_ttv=True, exclude_epochs=None, approximate_nulls=True, approximate_search=False,
                 approximate_exact=50, moving_moon=False, moving_phases=16, moving_rank_bin=0.0,
                 moving_exact_periods=300, moving_epoch_planet=True, moving_epoch_t0=False,
                 moving_adaptive_phases=True, moving_max_phases=128, moving_sense=(1,), moving_timing=True,
                 moving_timing_draws=4000, moving_timing_candidates=1, moving_joint_timing=False,
                 moving_retro_min_speed=0.05, moving_planet_frame="measured", null_templates=False, moving_device="cpu", figures=True,
                 ttv_quadratic=False, templates=None):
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
        period_grid_size : int, optional
            Number of grid points for period search, default 10000, which captured at least 0.96
            of moons with tau >= T at their true period in the audit fixtures (audit item G19;
            2000 gave 0.90-0.93).
        radius_grid_size : int, optional
            Number of grid points for radius search, default 10.
        min_cadences_per_t0 : bool, optional
            Minimum cadences required per transit, default 20.
        min_orbit_window : float, optional
            Minimum moon orbit transit duration as multiple of planet
            transit duration. Periods with smaller orbit transit duration
            are excluded from the search grid. Default 0 (no constraint).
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
            planet model, its fits, the moon templates, the moving-moon search and the planet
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
            sky-plane x of the moon, -a_m cos(alpha + 2 pi t / P) from the planet, which is the same for
            a retrograde moon at (P, alpha) and a prograde one at (P, alpha + pi), also with moon_motion
            (the moon moving during the offset), so the phase grid already holds the retrograde moons;
            only their wider stable region needs the longer periods, and the best hypothesis beyond the
            prograde limit is reported as retrograde (`allowed_senses`). False keeps the prograde limit.
        physical_planet_bounds : bool, optional
            True (default) keeps the planet depth and shape corrections fitted with every moon
            hypothesis in the physical region (limb darkening of Kipping 2013, an impact parameter
            with a transit, no negative depth; see `JointPlanetFit.planet_constraints`), in the
            grid, the selection, the nulls and the injections alike. False leaves them unbounded,
            only to reproduce the frozen paper version (tag emls-paper-v1).
        fold_start_from_input_duration : bool, optional
            True (default) starts the fold fit from the input (measured) T14 and impact parameter,
            with the a/R* and inclination that give them, so the T14 bound of the fit (half to twice
            the start) is centred on the measured duration. False starts from the T14 of the input
            a/R* and inclination, which on Kepler-896 b, Kepler-841 b and Kepler-1495 b differs from
            the measured T14 by a factor 2-4 and left the fit at its T14 bound with b = 0; only to
            reproduce the frozen paper version.
        moon_motion : bool, optional
            True (default) lets the moon keep moving during the planet-moon offset: the moon of epoch
            e crosses the stellar centre line at Delta_e = tau cos(phi_e + 2 pi Delta_e / P), the
            implicit offset of `MoonOrbits.moon_crossing_offsets`, instead of the frozen tau cos(phi_e),
            and its window and template follow the contact times of its own projected speed (audit
            items G3, G4). False keeps the frozen offsets and one moon duration, only to reproduce
            the frozen paper version (tag emls-paper-v2).
        free_fit_inflation : bool, optional
            True (default) widens the moon-depth uncertainty by the free joint fit also when a
            physical bound holds a planet correction (see `JointPlanetFit.solve_planet_normal`), so a moon
            window on the planet transit cannot take the planet depth when the bound sets it to
            zero. False keeps the constrained-covariance inflation of tags emls-paper-v2/v3, only to
            reproduce them.
        adaptive_grid : bool, optional
            True (default) sets the moon period and phase grid from the physical scenario of the target
            (`MoonOrbits.adaptive_moon_grid`): each neighbouring hypothesis moves the moon by at most
            grid_tolerance of its transit duration in the worst epoch, and period_grid_size is not used.
            False keeps the fixed grid of tag emls-paper-v4: period_grid_size log-spaced periods x 25 phases.
        grid_tolerance : float, optional
            Largest moon shift, as a fraction of the moon transit duration, that the nearest point of
            the adaptive grid may leave, default 0.25.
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
        approximate_nulls : bool, optional
            Score the null and scrambled searches with `approximate_grid_search`: every hypothesis
            is ranked by the approximate joint fit (`approximate_snrs`) and only the
            approximate_exact best ranked, plus the phases of the best period, are scored exactly.
            Their maximum SNR is that of the exact grid whenever its best hypothesis is among them.
            Default True; False scores every hypothesis exactly (the full nulls).
        approximate_search : bool, optional
            Use `approximate_grid_search` in the real search too. The selected hypothesis and its SNR
            are exact; the spectra hold the scaled approximate SNR and no residual gain outside the
            exactly scored cells. Default False (every hypothesis scored exactly).
        moving_moon : bool, optional
            Also run the moving-moon search (`MovingMoonSearch`: the moon followed through each transit with the
            planet wobble, on the curve before the planet subtraction); the detection statistic is then the
            moving-moon SNR, in the observed search and in every null search. Default False (experimental).
        moving_phases : int, optional
            Phases per period of the moving-moon grid, which also sets its period step. Default 16.
        moving_rank_bin : float, optional
            Bin width in days of the curve that ranks the moving-moon periods (default 0: every period scored exactly;
            e.g. 10 / 1440 once validated). Used only when binning removes a third of the points.
        moving_exact_periods : int, optional
            Periods (all phases) scored exactly after the binned ranking. Default 300.
        moving_epoch_planet : bool, optional
            Moving-moon search with the planet of each epoch at its fitted mid-time and its own depth and mid-time
            correction (default True); False: one planet for all epochs at the linear ephemeris (first candidate,
            which took planet timing variations as a moon).
        moving_epoch_t0 : bool, optional
            With moving_epoch_planet, also a free mid-time correction per epoch (default False: one mid-time
            correction shared by all epochs; a free one per epoch absorbs a moon dip near the planet limb and halved
            the moon SNR of heavy or wide moons in the Kepler injections).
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
            With moving_moon, check whether the moon found predicts the measured planet timing
            (`moving_timing_check`) and join that check with the photometric false-alarm probability
            (`combined_false_alarm`: the better of the two, times 2), which decides the detection (default True).
            The photometry alone chooses the moon, so a timing variation from another planet cannot make one.
        moving_timing_draws : int, optional
            Random hypotheses that calibrate the planet-timing check (default 4000).
        moving_timing_candidates : int, optional
            Photometric hypotheses (distinct period peaks, strongest first) the timing check may choose among
            (default 1: the best only). With more, the best keeps half of the weight of the timing probability and
            the others share the rest (`moving_timing_check`).
        moving_joint_timing : bool, optional
            Experimental (default False): the moving search scores each hypothesis by its photometric gain plus the
            gain of its barycentre wobble on the measured planet mid-times (`moving_timing_gain`, amplitude bounded by
            the mass its dip allows), and the nulls inject the planet at the measured mid-times, so the statistic is
            calibrated against the real planet timing variations.
        ttv_quadratic : bool, optional
            Experimental (default False): the timing model of the planet stage may also be a linear correction plus
            a curvature (from 5 measured epochs), for a companion's timing variation seen over a fraction of its
            period (`fit_timing_model`).
        moving_planet_frame : str, optional
            Where the moving search puts the planet of each epoch: "measured" (default), its fitted mid-time, which
            already holds any barycentre wobble of a moon; or "model" (experimental, 2026-12-07), the timing model of
            the planet stage (none, linear or linear + sinusoid by BIC), so a smooth variation from another body is
            followed while the per-epoch departures, where a moon's wobble lives, are left to the wobble column tied
            to the moon phase. The nulls are not adapted to "model" yet: calibrate it with moonless curves.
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
        null_templates : bool, optional
            With moving_moon, also run the template search inside every null and scrambled search (default False):
            the statistic calibrated is the moving SNR, so the template SNR of each null is only an extra record
            (null_parts, scramble_parts, NaN when not run). Without moving_moon the template search always runs.
        templates : bool or None, optional
            Score the whole template grid in the real search. Default None: False with moving_moon (the method of
            2026-12-08), True without it. With moving_moon the detection
            statistic is the moving SNR, and the template grid only gives diagnostics (template SNR, its spectrum
            and aliases, the planet corrections, radius and moon times of its best hypothesis), yet it is the
            slowest step of the real search on long, finely sampled light curves, on the CPU even with the moving
            scan on the GPU. False scores the template model only at the grid period nearest the moving-moon
            result, at its phases (`moving_template_grid`): the diagnostics then describe the moving hypothesis,
            the template SNR spectrum is NaN elsewhere, and the detection, the nulls and the false-alarm
            probabilities are unchanged. True scores the whole grid for its spectrum and aliases. False requires
            moving_moon. Without a moving result the whole grid is scored.
        moving_retro_min_speed : float, optional
            With both senses, the retrograde sense is searched only at periods where the moon's own sky velocity
            during the transit, v_m / v_p = 2 pi tau / P, reaches this value (default 0.05; 0 searches it at every
            period). Below it the two senses give the same model.
        approximate_exact : int, optional
            Number of best ranked hypotheses scored exactly by the approximate grid, default 50.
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
        self.min_orbit_window = min_orbit_window
        self.subtract_mode = subtract_mode
        self.mask_duration_factor = mask_duration_factor
        self.skip_fold_fit = skip_fold_fit
        # Keep the input impact parameter in the fold fit instead of fitting it.
        self.fix_impact_param = bool(fix_impact_param)
        self.search_retrograde = bool(retrograde)
        self.moon_motion = bool(moon_motion)
        self.free_fit_inflation = bool(free_fit_inflation)
        self.adaptive_grid = bool(adaptive_grid)
        if not grid_tolerance > 0:
            raise ValueError(f"grid_tolerance must be positive, got {grid_tolerance}")
        self.grid_tolerance = float(grid_tolerance)
        # Approximate grid (`approximate_grid_search`): rank every hypothesis with the approximate joint fit and
        # score exactly only the approximate_exact best ranked (and the phases of the best period). Default for the
        # null and scrambled searches; approximate_nulls False gives the exact nulls of every hypothesis.
        # approximate_search does the same in the real search (default off: every hypothesis scored exactly).
        self.approximate_nulls = bool(approximate_nulls)
        self.approximate_search = bool(approximate_search)
        if int(approximate_exact) < 1:
            raise ValueError(f"approximate_exact must be at least 1, got {approximate_exact}")
        self.approximate_exact = int(approximate_exact)
        self.moving_moon = bool(moving_moon)
        self.moving_phases = int(moving_phases)
        self.moving_rank_bin = float(moving_rank_bin or 0.0)
        self.moving_exact_periods = int(moving_exact_periods)
        self.moving_epoch_planet = bool(moving_epoch_planet)
        self.moving_epoch_t0 = bool(moving_epoch_t0)
        self.moving_adaptive_phases = bool(moving_adaptive_phases)
        if int(moving_max_phases) < 1:
            raise ValueError(f"moving_max_phases must be at least 1, got {moving_max_phases}")
        self.moving_max_phases = int(moving_max_phases)
        self.moving_sense = tuple(int(sense) for sense in moving_sense)
        self.moving_retro_min_speed = float(moving_retro_min_speed or 0.0)
        self.null_templates = bool(null_templates)
        self.templates = (not moving_moon) if templates is None else bool(templates)
        if not self.templates and not moving_moon:
            raise ValueError("templates=False needs moving_moon=True: without the moving search the template grid "
                             "gives the detection statistic")
        self.figures = bool(figures)
        self.stage_plots = self.figures  # the planet-stage figures (ttvs, periodogram); nulls set it False too
        if moving_device not in ("cpu", "gpu", "auto"):
            raise ValueError(f"moving_device must be 'cpu', 'gpu' or 'auto', got {moving_device!r}")
        self.moving_device = moving_device
        if not self.moving_sense or any(sense not in (1, -1) for sense in self.moving_sense):
            raise ValueError(f"moving_sense must hold +1 and/or -1, got {moving_sense}")
        self.moving_timing_enabled = bool(moving_timing)
        if int(moving_timing_draws) < 100:
            raise ValueError(f"moving_timing_draws must be at least 100, got {moving_timing_draws}")
        self.moving_timing_draws = int(moving_timing_draws)
        if int(moving_timing_candidates) < 1:
            raise ValueError(f"moving_timing_candidates must be at least 1, got {moving_timing_candidates}")
        self.moving_timing_candidates = int(moving_timing_candidates)
        self.moving_joint_timing = bool(moving_joint_timing)
        if moving_planet_frame not in ("measured", "model"):
            raise ValueError(f"moving_planet_frame must be 'measured' or 'model', got {moving_planet_frame!r}")
        self.moving_planet_frame = moving_planet_frame
        self.ttv_quadratic = bool(ttv_quadratic)
        self.moving_timing = None
        self.fap_combined = None
        self.moving_result = None
        self.detection_statistic = None
        self.null_parts = None
        self.approximate_info = None
        # Set by `grid_search`: which (alpha, period) cells were evaluated (None: all) and the grid summary.
        self.grid_evaluated = None
        self.grid_info = None
        self.template_grid_skipped = False  # True when templates=False scored only the moving period
        self.follow_large_ttv = bool(follow_large_ttv)
        self.moon_crossings = self.moon_window_centres = self.moon_duration_scales = None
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
        self.moon_phase_map = None
        self.moving_prep = None
        self.scramble_snrs = None
        self.scramble_parts = None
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
        self.sde = None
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
        # Derivative of the subtracted planet model with respect to its depth, at each kept epoch,
        # and the depth correction the search measures with it at the best moon (see `search`).
        self.planet_depth_column = None
        self.planet_depth_correction = None
        self.last_planet_depth_correction = None
        # Per-epoch derivative of the subtracted planet model with respect to its mid-time, and the
        # epoch each point belongs to (-1 away from the transits). The search fits one mid-time
        # shift per epoch with them (see `planet_fit`); fit_planet_t0 turns that off.
        self.planet_t0_column = None
        self.planet_epoch_index = None
        self.fit_planet_t0 = True
        self.last_planet_fit = None
        self.planet_t0_shifts = None
        # Derivatives of the subtracted planet model with respect to its squared impact parameter and
        # its two limb darkening coefficients, at every epoch. Like the depth, each is one correction
        # shared by all epochs, fitted with each moon; fit_planet_shape turns them off.
        self.planet_shape_columns = None
        # One planet depth correction per epoch instead of one shared by all, fitted with each moon
        # like the mid-times: real transits change depth from epoch to epoch by more than the noise
        # (spots, dilution), which the pseudo-epoch nulls do not have. fit_planet_epoch_depth turns
        # it off.
        self.fit_planet_epoch_depth = True
        self.planet_epoch_depths = None
        self.epoch_depth_comparison = None
        # Impact parameter the shape columns are taken at.
        self.planet_shape_impact = None
        self.fit_planet_shape = True
        self.planet_shape_corrections = None
        # Physical region of the planet corrections (see `planet_correction_bounds`), set with the
        # derivative columns; whether the best hypothesis holds a correction at its bound, and which.
        self.physical_planet_bounds = bool(physical_planet_bounds)
        self.fold_start_from_input_duration = bool(fold_start_from_input_duration)
        self.planet_bounds = None
        self.last_planet_bounds_active = ()
        self.planet_shape_at_bound = None
        self.planet_shape_bounds_active = None
        self.planet_bounds_hypotheses = None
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
        if period_grid_size < ExoMoonLeastSquares.SPECTRUM_KERNEL:
            raise ValueError(f"period_grid_size must be at least {ExoMoonLeastSquares.SPECTRUM_KERNEL}, "
                             f"got {period_grid_size}")
        self.period_grid_size = period_grid_size
        self.radius_grid_size = radius_grid_size
        self.planet_mass_grid = [planet_mass]

    def search(self, search_input, return_lc=False):
        """Search for a moon signal for a given set of input parameters.

        Parameters
        ----------
        search_input : SearchInput
            Search input parameters.
        return_lc : bool, optional
            If True, return light curve data in addition to residuals,
            default False.

        Returns
        -------
        tuple
            (residual, baseline_residual, radius, model_snr,
            template_unusable) if return_lc is False, or (residual,
            baseline_residual, radius, model_snr, it_time, it_flux, oot_time,
            oot_flux, residual_model) if return_lc is True.
            template_unusable is True when a dip was seen but no template
            had depth at the observed times.
        """
        column = self.search_planet_depth_column()
        split = self.split_scenarios(search_input, self.time, self.flux, self.flux_err, self.bary_t0s, extra=column)
        self.last_planet_bounds_active = ()
        if split is not None and column is not None:
            self.last_planet_bounds_active = tuple(split[9].get("bounds_active", ()))
        if split is None:
            no_data = np.array([])
            scores = (ExoMoonLeastSquares.MAX_RESIDUAL, ExoMoonLeastSquares.MAX_RESIDUAL, self.min_radius, np.nan)
            return scores + (no_data, no_data, no_data, no_data, no_data) if return_lc else scores + (False,)
        scenario_time, it_time, it_flux, it_flux_err, oot_time, oot_flux, oot_flux_err = split[:7]
        if len(it_flux) == 0 or len(oot_flux) < 2:
            # No in-window or out-of-window data: the depth and the noise are undefined.
            no_data = np.array([])
            scores = (ExoMoonLeastSquares.MAX_RESIDUAL, ExoMoonLeastSquares.MAX_RESIDUAL, self.min_radius, np.nan)
            return scores + (it_time, it_flux, oot_time, oot_flux, no_data) if return_lc else scores + (False,)
        # Depth is measured against the surrounding out-of-window level, so a normalisation offset
        # or the upper-only outlier clipping does not count as signal. With the planet depth column,
        # one planet depth correction shared by all epochs is fitted with it (see planet_depth_fit).
        inflation = 1.0
        if column is not None:
            self.last_planet_depth_correction, inflation, self.last_planet_fit = split[7], split[8], split[9]
        depth = ExoMoonLeastSquares.weighted_mean(oot_flux, oot_flux_err) - \
            ExoMoonLeastSquares.weighted_mean(it_flux, it_flux_err)
        t0_flux_mean_value = 1 - depth
        if len(self.models) == 0:
            residual_baseline = np.sum(((it_flux - 1) / it_flux_err) ** 2)
            residual_calculation = residual_baseline
            residual_radius = 0.0
            residual_model = np.ones_like(it_flux)
            template_unusable = True
        else:
            residual_calculation, residual_baseline, residual_radius, residual_model, template_unusable = (
                self.calculate_residuals(it_time, it_flux, it_flux_err, oot_time, oot_flux, oot_flux_err,
                                         t0_flux_mean_value, len(scenario_time), self.models, self.min_radius,
                                         self.max_radius, self.star_radius, self.radius_grid_size))
        if inflation > 1 and residual_calculation < residual_baseline:
            # The moon amplitude fitted with the planet corrections varies inflation times more than
            # a plain difference of means, and its chi-squared gain inflation^2 times more, so the
            # gain is divided by inflation^2, as the SNR is divided by inflation: on noise the
            # residual spectrum then keeps the spread it has without the corrections.
            residual_calculation = residual_baseline - (residual_baseline - residual_calculation) / inflation ** 2
        #oot_noise = np.std(oot_flux)
        #oot_noise = np.sqrt(np.std(oot_flux) * (np.sqrt(np.sum(oot_flux_err ** 2) / len(oot_flux_err))))
        model_snr = ExoMoonLeastSquares.box_snr(it_flux, oot_flux, it_flux_err, oot_flux_err) / inflation \
            / self.red_noise_factor
        if return_lc:
            return residual_calculation, residual_baseline, residual_radius, model_snr, it_time, it_flux, oot_time, oot_flux, residual_model
        else:
            return residual_calculation, residual_baseline, residual_radius, model_snr, template_unusable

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

    def write_figures(self, period_grid, alpha_grid, snr_matrix, snr_spectrum, residual_spectrum, sde_residuals,
                      sde_snr, best_period, best_alpha, best_snr, best_input, recovered_t0s, injected_t0s=None,
                      inject_params=None):
        """Write the figures of the search to the object directory (see `sherlockpipe.exomoon.plots`).

        search_overview.png: the SNR spectrum and the diagnostic spectra over the moon period grid.
        snr_map.png: the SNR over the moon period and initial phase grid.
        hypothesis_<n>.png: the stacked light curve of the selected hypothesis (1) and of the next
        SNR peaks at other periods.
        null_distribution.png: the null SNRs, their Gumbel fit and the selected SNR, with null runs.
        planet_epoch_depths.png: the per-epoch planet depth changes against the share of the moon.
        epochs/T0_<t0>.png: each planet transit after the planet subtraction, with the moon.
        """
        injected_period = inject_params['moon_period'] if inject_params is not None else None
        snr_threshold = None
        if self.null_snrs is not None and len(self.null_snrs) > 2:
            nulls = np.asarray([value for value in self.null_snrs if np.isfinite(value)], dtype=float)
            snr_threshold = float(stats.gumbel_r.isf(self.fap_threshold, *stats.gumbel_r.fit(nulls)))
        exomoon_plots.search_overview_figure(
            os.path.join(self.object_dir, "search_overview.png"), period_grid, snr_spectrum, residual_spectrum,
            sde_snr, sde_residuals, best_period, best_snr, snr_threshold=snr_threshold,
            fap_threshold=self.fap_threshold, injected_period=injected_period,
            aliases=exomoon_plots.alias_periods(injected_period if injected_period is not None else best_period,
                                                self.planet_period, period_grid[0], period_grid[-1]),
            sde_selected=self.sde, sde_peak=self.max_sde, moving=self.moving_spectrum_figure_data(injected_period))
        exomoon_plots.grid_map_figure(
            os.path.join(self.object_dir, "snr_map.png"), period_grid, alpha_grid, snr_matrix, "SNR",
            "SNR over the moon period and initial phase grid", best=(best_period, best_alpha),
            injected=(injected_period, inject_params['initial_alpha']) if inject_params is not None else None)
        moon_duration = 2 * best_input.half_moon_transit_duration
        hypotheses = [(best_period, best_alpha)]
        for index in exomoon_plots.spectrum_peaks(snr_spectrum, period_grid, self.HYPOTHESIS_FIGURES,
                                                  exclude=[best_period]):
            best_alpha_index = int(np.nanargmax(np.nan_to_num(snr_matrix[:, index], nan=-np.inf)))
            hypotheses.append((period_grid[index], alpha_grid[best_alpha_index]))
        for rank, (period, alpha) in enumerate(hypotheses[:self.HYPOTHESIS_FIGURES], start=1):
            search_input = self.search_input(period, alpha, self.planet_mass, period_grid[-1],
                                             self.planet_impact_param)
            _, _, radius, snr, it_time, it_flux, oot_time, oot_flux, model = self.search(search_input, return_lc=True)
            if len(model) == 0:
                continue
            label = "Selected hypothesis" if rank == 1 else f"SNR peak {rank}"
            if getattr(self, "keep_report_data", False):
                stacks = getattr(self, "report_stacks", None) or []
                self.report_stacks = stacks + [{"rank": rank, "period": float(period), "alpha": float(alpha),
                                                "snr": float(snr), "radius": float(radius),
                                                "it_time": np.asarray(it_time), "it_flux": np.asarray(it_flux),
                                                "oot_time": np.asarray(oot_time), "oot_flux": np.asarray(oot_flux),
                                                "model": np.asarray(model)}]
            exomoon_plots.hypothesis_figure(
                os.path.join(self.object_dir, f"hypothesis_{rank}.png"),
                exomoon_plots.hypothesis_heading(label, period, alpha, snr, radius, np.mean(oot_flux) - np.mean(it_flux)),
                it_time, it_flux, oot_time, oot_flux, model, moon_duration, len(self.bary_t0s))
        if self.fap is not None and self.null_snrs:
            exomoon_plots.null_distribution_figure(
                os.path.join(self.object_dir, "null_distribution.png"), self.null_snrs,
                self.detection_statistic if self.detection_statistic is not None else best_snr, self.fap,
                self.fap_upper, self.fap_empirical, self.fap_threshold, self.detected, self.fap_extrapolated)
        # The epoch figures show the points with the planet corrections fitted with the selected moon.
        self.last_planet_depth_correction = None
        self.last_planet_fit = None
        _, _, radius, _, _, _, _, _, _ = self.search(best_input, return_lc=True)
        columns = self.search_planet_depth_column()
        planet_fit = self.last_planet_fit if columns is not None else None
        shown_flux = self.flux - ExoMoonLeastSquares.planet_correction(planet_fit, columns) \
            if planet_fit is not None else self.flux
        half_orbit = best_input.half_moon_max_orbit_transit_duration
        half_moon = best_input.half_moon_transit_duration
        moon_params = batman.TransitParams()
        moon_params.per = self.planet_period
        moon_params.rp = max(radius, self.min_radius) * R_earth_to_R_sun / self.star_radius
        moon_params.a = self.transit_semimajor_axis() / self.star_radius
        moon_params.inc = self.planet_inc
        moon_params.ecc = self.planet_ecc
        moon_params.w = 0
        moon_params.u = self.ab
        moon_params.limb_dark = "quadratic"
        injected = injected_t0s is not None and hasattr(self, 'injected_flux_moon_pandora')
        epoch_dir = os.path.join(self.object_dir, "epochs")
        os.makedirs(epoch_dir, exist_ok=True)
        moon_flux = np.ones(len(self.time))
        if getattr(self, "keep_report_data", False):
            self.report_moon = {"shown_flux": np.array(shown_flux, dtype=float), "radius": float(radius),
                                "moon_params": copy.copy(moon_params), "planet_fit": planet_fit}
        # The window shows the moon orbit and at least the planet transit with as much baseline on
        # each side; a narrow moon orbit window can hold fewer points than the search minimum.
        half_window = max(half_orbit, 1.5 * self.planet_duration)
        for i, t0 in enumerate(self.bary_t0s):
            window = np.abs(self.time - t0) < half_window
            if np.sum(window) < 3:
                continue
            moon_params.t0 = recovered_t0s[i]
            model_time = self.time[window]
            if self.moon_motion and self.moon_duration_scales is not None:
                # The moon transit centred on its window and stretched by its duration scale.
                moon_params.t0 = recovered_t0s[i] + self.moon_window_centres[i] - self.moon_crossings[i]
                model_time = moon_params.t0 + (model_time - moon_params.t0) / self.moon_duration_scales[i]
            local_model = ExoMoonLeastSquares.transit_model(moon_params, model_time, self.exposure_at(self.time[window])) \
                .light_curve(moon_params)
            moon_flux[window] = local_model
            heading = (f"Planet transit at {t0:.3f} d, moon P = {best_period:.3f} d, alpha = {best_alpha:.2f} rad, "
                       f"radius {radius:.2f} R_earth")
            if injected:
                heading += (f"\nInjected P = {self.injected_moon_period:.3f} d, "
                            f"alpha = {self.injected_moon_alpha:.2f} rad")
            injected_window = np.abs(self.inject_flux_time - t0) < half_window if injected else None
            exomoon_plots.epoch_figure(
                os.path.join(epoch_dir, f"T0_{t0:.3f}.png"), t0, self.planet_duration, self.time[window],
                shown_flux[window], self.time[window], local_model, recovered_t0s[i], heading,
                injected_time=self.inject_flux_time[injected_window] if injected else None,
                injected_flux=self.injected_flux_moon_pandora[injected_window] if injected else None,
                injected_t0=injected_t0s[i] if injected else None, timing_tolerance=half_moon if injected else None)
        if planet_fit is not None and planet_fit["epoch_depths"]:
            # Each epoch's depth is measured without a moon: the planet corrections except the depth
            # are applied, then a local constant and the epoch's depth column are fitted. The moon
            # share is the same fit on the moon model alone. Their constant parts are the planet
            # depth, so the test is whether their changes between epochs agree.
            no_depth_fit = dict(planet_fit, epoch_depths={}, depth=0.0)
            flux = self.flux - ExoMoonLeastSquares.planet_correction(no_depth_fit, columns)
            depths, moon_share, errors, epoch_t0s, overlaps = [], [], [], [], []
            # With the coplanar orbit of the template, a moon within a planet radius plus a moon radius
            # of the planet on the sky could be over the planet disk, where its dip would be hidden.
            # Whether it is depends on the moon orbit inclination, which is not known: a few degrees
            # move it above or below the disk. Those epochs are marked and left out of the comparison,
            # not modelled. The sky speed is the planet's.
            rp = self.null_planet_params().rp
            rm = max(radius, self.min_radius) * R_earth_to_R_sun / self.star_radius
            chord = 2 * np.sqrt(max((1 + rp) ** 2 - self.planet_impact_param ** 2, 1e-6))
            overlap_time = (rp + rm) / chord * self.planet_duration
            for index in sorted(planet_fit["epoch_depths"]):
                if index >= len(self.bary_t0s):
                    continue
                window = np.abs(self.time - self.bary_t0s[index]) < half_window
                column = np.where(columns[:, 2] == index, columns[:, 0], 0.0)[window]
                if np.sum(column != 0) < 3 or np.sum(column == 0) < 3:
                    continue
                design = np.column_stack([np.ones(len(column)), column])
                (_, depth), _, _, _ = np.linalg.lstsq(design, flux[window] - 1, rcond=None)
                (_, share), _, _, _ = np.linalg.lstsq(design, moon_flux[window] - 1, rcond=None)
                residual = flux[window] - 1 - design @ np.linalg.lstsq(design, flux[window] - 1, rcond=None)[0]
                noise = np.std(residual) * np.sqrt(len(column) / max(len(column) - 2, 1))
                errors.append(noise * np.sqrt(np.linalg.inv(design.T @ design)[1, 1]))
                epoch_t0s.append(self.bary_t0s[index])
                overlaps.append(bool(abs(recovered_t0s[index] - self.bary_t0s[index]) < overlap_time))
                depths.append(depth)
                moon_share.append(share)
            self.epoch_depth_comparison = {"t0": [float(t0) for t0 in epoch_t0s],
                                           "depth_ppm": [float(value * 1e6) for value in depths],
                                           "moon_share_ppm": [float(value * 1e6) for value in moon_share],
                                           "error_ppm": [float(value * 1e6) for value in errors],
                                           "moon_possibly_over_planet": overlaps}
            if len(depths) > 2:
                exomoon_plots.epoch_depth_figure(os.path.join(self.object_dir, "planet_epoch_depths.png"),
                                                 epoch_t0s, depths, moon_share, errors, best_period, best_alpha,
                                                 overlaps=overlaps)

    def select_best(self, period_grid, alpha_grid, snr_matrix):
        """Select the hypothesis that every reported statistic describes (audit items H7 and H8).

        The SNR is the detection statistic. The best grid point is taken, and its phase is refined
        with a parabola over alpha when the refined phase scores a higher SNR in `search`. The same
        selection scores the nulls, so the SNR and its false-alarm probability are comparable.

        Returns
        -------
        tuple or None
            (period index, period, alpha, SNR), or None when no hypothesis has an SNR.
        """
        finite = np.where(np.isfinite(snr_matrix), snr_matrix, -np.inf)
        if not np.any(np.isfinite(snr_matrix)):
            return None
        # Adaptive grid: only the evaluated cells are hypotheses, and the parabola goes through the
        # evaluated phases of the selected period (`grid_search`).
        evaluated = self.grid_evaluated if self.grid_evaluated is not None \
            and self.grid_evaluated.shape == np.shape(snr_matrix) else None
        if evaluated is not None:
            finite = np.where(evaluated, finite, -np.inf)
        alpha_index, period_index = np.unravel_index(np.argmax(finite), finite.shape)
        period, alpha = float(period_grid[period_index]), float(alpha_grid[alpha_index])
        snr = float(snr_matrix[alpha_index, period_index])
        try:
            if evaluated is None:
                refined = float(ExoMoonLeastSquares.refine_alpha(alpha_grid, -finite)[period_index][0])
            else:
                rows = np.flatnonzero(evaluated[:, period_index])
                refined = float(ExoMoonLeastSquares.refine_alpha(
                    np.asarray(alpha_grid)[rows], -finite[rows, period_index][:, None])[0][0]) \
                    if len(rows) >= 3 else np.nan
        except Exception:
            refined = np.nan
        if np.isfinite(refined) and refined != alpha:
            refined_snr = self.search(self.search_input(period, refined, self.planet_mass, period_grid[-1],
                                                        self.planet_impact_param))[3]
            if np.isfinite(refined_snr) and refined_snr > snr:
                alpha, snr = refined, float(refined_snr)
        return int(period_index), period, alpha, snr

    def allowed_senses(self, moon_period):
        """Return the orbit senses a moon period allows: 'prograde or retrograde', or 'retrograde' beyond the prograde limit.

        The transit times and durations of a circular coplanar moon do not tell its sense, with or
        without moon_motion (see `moon_crossing_offsets`): only the stable limits of Domingos et al.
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

    def grid_search(self, progress=True):
        """Score every moon hypothesis of the grid.

        Parameters
        ----------
        progress : bool, optional
            Show a progress bar, default True.

        Returns
        -------
        tuple
            (period_grid, alpha_grid, search_inputs, all_residuals), with the alpha index varying
            fastest in search_inputs and all_residuals. With adaptive_grid a period evaluates only
            a subset of alpha_grid (`adaptive_moon_grid`): the cells between two evaluated phases
            repeat the evaluated hypothesis and its scores before them, so the (alpha, period)
            matrices stay rectangular and their maxima are evaluated hypotheses; grid_evaluated
            marks the evaluated cells (None when all are).
        """
        period_grid, alpha_grid, search_inputs, phase_counts = self.grid_hypotheses()
        return self.evaluate_hypotheses(period_grid, alpha_grid, search_inputs, phase_counts, progress)

    def evaluate_hypotheses(self, period_grid, alpha_grid, search_inputs, phase_counts, progress=True):
        """Score the hypotheses of `grid_hypotheses` exactly, in parallel; return as `grid_search`."""
        # Each worker gets this object once (see `_set_worker_search`): passing the bound method
        # sent a copy of it, about 20 MB on a 1-minute Kepler curve, with every chunk of 100.
        with Pool(processes=self.cpus, maxtasksperchild=500, initializer=_set_worker_search,
                  initargs=(self,)) as pool:
            all_residuals = list(
                tqdm(pool.imap(_worker_search, search_inputs, chunksize=100),
                     total=len(search_inputs), disable=not progress)
            )
        self.grid_evaluated = None
        if phase_counts is not None:
            search_inputs, all_residuals, self.grid_evaluated = self.fill_phase_subsets(
                len(alpha_grid), phase_counts, search_inputs, all_residuals)
        return period_grid, alpha_grid, search_inputs, all_residuals

    def grid_hypotheses(self, build_inputs=True):
        """Build the hypotheses `grid_search` evaluates, without evaluating them.

        With build_inputs False the grid only (period_grid, alpha_grid and phase_counts) is built and
        search_inputs is empty, as `moving_template_grid` needs.

        Returns
        -------
        tuple
            (period_grid, alpha_grid, search_inputs, phase_counts): search_inputs in evaluation
            order (period by period, its phases in order), phase_counts the phases evaluated at each
            period of the adaptive grid (None for the fixed grid, where every period takes them all).
        """
        planet_mass_grid = self.planet_mass_grid
        search_inputs = []
        if len(self.models) == 0:
            logging.warning("No moon radius produced a transit template, using a flat fallback template")
            self.models = [(self.min_radius, np.array([-1.0, 1.0]), np.array([0.9999, 0.9999]))]
        alpha_grid_size = 25
        alpha_grid = np.linspace(0, np.pi * 2 - np.pi * 2 / 25, alpha_grid_size)
        #alpha_grid = [0.0]
        impact_params_grid = [self.planet_impact_param]
        for planet_mass in planet_mass_grid:
            # CITE Édouard Roche (1849, Académie des Sciences de Montpellier). 2.44 is the fluid-body coefficient.
            # planet_volume_m3 = (4/3) * np.pi * ((LcbuilderHelper.convert_from_to(self.planet_radius, u.R_earth, u.m)) ** 3)
            # planet_mass_kg = LcbuilderHelper.convert_from_to(self.planet_mass, u.M_earth, u.kg)
            # planet_density = planet_mass_kg / planet_volume_m3
            # roche_lobe = 2.44 * self.planet_radius * (planet_density / self.max_moon_density) ** (1/3)
            min_period = ExoMoonLeastSquares.compute_min_moon_period(self.max_moon_density, planet_mass,
                                                                     self.planet_radius, self.max_radius)
            if self.min_orbit_window > 0:
                widest = self.max_moon_period(planet_mass)
                moon_transit = self.search_input(widest, 0.0, planet_mass, widest,
                                                 self.planet_impact_param).moon_transit_duration
                a_moon_rsun = (self.planet_duration * self.min_orbit_window - moon_transit) / 2 * self.planet_speed()
                p_min_win = 0.0 if a_moon_rsun <= 0 else ExoMoonLeastSquares.au_to_period(
                    planet_mass * M_earth_to_M_sun, a_moon_rsun / AU_TO_RSUN)
                min_period = max(min_period, p_min_win)
            # O3: the minimum is no longer only the Roche limit.
            logging.info("Minimum moon period: %s d (largest of Roche limit, planet contact%s)", min_period,
                         " and orbit window" if self.min_orbit_window > 0 else "")
            max_period = self.max_moon_period(planet_mass)
            a_max = self.max_moon_semimajor_axis(self.star_mass, planet_mass * M_earth_to_M_sun,
                                                 self.planet_semimajor_axis, self.planet_ecc,
                                                 retrograde=self.search_retrograde)
            hill = self.compute_hill_radius(self.star_mass, planet_mass * M_earth_to_M_sun, self.planet_semimajor_axis)
            logging.info("Outer moon limit: a = %.3f r_H (Domingos et al. 2006, %s, e_p = %.2f), P = %.4f d",
                         a_max / hill, "retrograde" if self.search_retrograde else "prograde", self.planet_ecc,
                         max_period)
            phase_counts = None
            if self.adaptive_grid:
                period_grid, alpha_grid, phase_counts = self.adaptive_grid_for(min_period, max_period, planet_mass)
            else:
                period_grid = self.compute_moon_period_grid(min_period, max_period, samples=self.period_grid_size,
                                                            mode="log")
            #period_grid = [2.5, 50]
            for impact_param in (impact_params_grid if build_inputs else []):
                for index, moon_period in enumerate(period_grid):
                    alphas = alpha_grid if phase_counts is None else \
                        alpha_grid[::len(alpha_grid) // phase_counts[index]]
                    search_inputs.extend(self.search_inputs(moon_period, alphas, planet_mass, max_period,
                                                            impact_param))
        return period_grid, alpha_grid, search_inputs, phase_counts

    def moving_template_grid(self):
        """Score the template model only at the moving-moon period (templates=False); return as `grid_search`.

        The grid is the one `grid_search` would score (`grid_hypotheses` without its inputs), so the period
        range, the longest period the nulls take and the figures stay the same. Only the column of the grid
        period nearest moving_result["period"] is evaluated, at the phases the grid holds there; every other
        cell is a placeholder with no SNR (no data, as for a hypothesis without points), marked as not
        evaluated in grid_evaluated, so `select_best` picks within the evaluated column and the scores the
        template diagnostics report (planet corrections, radius, moon times) describe the moving hypothesis.

        Returns
        -------
        tuple
            (period_grid, alpha_grid, search_inputs, all_residuals) with the alpha index varying fastest.
        """
        period_grid, alpha_grid, _, phase_counts = self.grid_hypotheses(build_inputs=False)
        period_grid = np.asarray(period_grid, dtype=float)
        moving_period = float(self.moving_result["period"])
        column = int(np.argmin(np.abs(np.log(period_grid / moving_period))))
        alpha_count = len(alpha_grid)
        stride = 1 if phase_counts is None else alpha_count // int(phase_counts[column])
        planet_mass = self.planet_mass_grid[-1]
        inputs = self.search_inputs(period_grid[column], alpha_grid[::stride], planet_mass,
                                    self.max_moon_period(planet_mass), self.planet_impact_param)
        _, _, inputs, scores = self.evaluate_hypotheses(period_grid[column:column + 1], alpha_grid[::stride],
                                                        inputs, None, progress=False)
        placeholder_score = (ExoMoonLeastSquares.MAX_RESIDUAL, ExoMoonLeastSquares.MAX_RESIDUAL, self.min_radius,
                             np.nan, False, ())
        full_inputs, full_scores = [], []
        for index, period in enumerate(period_grid):
            for row, alpha in enumerate(alpha_grid):
                if index == column:
                    full_inputs.append(inputs[row // stride])
                    full_scores.append(scores[row // stride])
                else:
                    full_inputs.append(_GridCell(float(period), float(alpha)))
                    full_scores.append(placeholder_score)
        evaluated = np.zeros((alpha_count, len(period_grid)), dtype=bool)
        evaluated[::stride, column] = True
        self.grid_evaluated = evaluated
        self.template_grid_skipped = True
        logging.info("Template grid scored only at the moving-moon period (templates=False): P = %.4f d (grid "
                     "period %.4f d), %d phases of %d hypotheses; the template SNR spectrum is not computed elsewhere",
                     moving_period, period_grid[column], len(inputs), alpha_count * len(period_grid))
        return period_grid, alpha_grid, full_inputs, full_scores

    @staticmethod
    def fill_phase_subsets(alpha_count, phase_counts, search_inputs, all_residuals):
        """Expand the per-period phase subsets of the adaptive grid to the full (alpha, period) rectangle.

        Period j evaluated alpha_grid[::alpha_count // phase_counts[j]], in order. Each cell takes
        the evaluated hypothesis at or before it, so a stride starts with the evaluated one.

        Returns
        -------
        tuple
            (search_inputs, all_residuals, evaluated): the lists with the alpha index varying
            fastest, and the boolean (alpha_count, periods) matrix of evaluated cells.
        """
        if int(np.sum(phase_counts)) != len(search_inputs):
            raise ValueError(f"The phase subsets hold {int(np.sum(phase_counts))} hypotheses, the search "
                             f"{len(search_inputs)}")
        full_inputs, full_residuals = [], []
        evaluated = np.zeros((alpha_count, len(phase_counts)), dtype=bool)
        start = 0
        for column, count in enumerate(phase_counts):
            stride = alpha_count // count
            for row in range(alpha_count):
                full_inputs.append(search_inputs[start + row // stride])
                full_residuals.append(all_residuals[start + row // stride])
            evaluated[::stride, column] = True
            start += count
        return full_inputs, full_residuals, evaluated

    def evaluated_residuals(self, all_residuals):
        """Return the scores of the hypotheses the last `grid_search` evaluated, without the filled cells."""
        if self.grid_evaluated is None or len(all_residuals) != self.grid_evaluated.size:
            return all_residuals
        # all_residuals has the alpha index fastest: the transposed matrix in C order.
        return [residual for residual, kept in zip(all_residuals, self.grid_evaluated.T.ravel()) if kept]

    def adaptive_grid_for(self, min_period, max_period, planet_mass):
        """Return (period_grid, alpha_grid, phase_counts) of the adaptive grid for this target and log it.

        tau = a_m / v_p comes from the planet mass of the search (the moon mass is negligible in a_m),
        D is the moon transit duration of the search and T the span of the epochs it uses (see
        `adaptive_moon_grid`). The summary is kept in grid_info.
        """
        mass = planet_mass * M_earth_to_M_sun
        duration = self.search_input(max_period, 0.0, planet_mass, max_period,
                                     self.planet_impact_param).moon_transit_duration
        epochs = np.asarray(self.bary_t0s, dtype=float)
        span = float(np.max(epochs) - np.min(epochs)) if len(epochs) > 1 else 0.0
        period_grid, alpha_grid, phase_counts, info = self.adaptive_moon_grid(
            min_period, max_period, lambda periods: self.moon_offset(self.compute_semimajor_axis(mass, periods)),
            duration, span, tolerance=self.grid_tolerance, moon_motion=self.moon_motion,
            dlnp_max=self.GRID_DLNP_MAX, min_phases=self.GRID_MIN_PHASES, max_phases=self.GRID_MAX_PHASES,
            min_periods=self.SPECTRUM_KERNEL, fine_samples=self.GRID_FINE_SAMPLES)
        self.grid_info = info
        if info["all_unresolvable"]:
            regime = "the moon is unresolvable (2 tau <= %.2f D) over the whole range" % self.grid_tolerance
        elif info["unresolvable_below"] > period_grid[0]:
            regime = "unresolvable (2 tau <= %.2f D, one phase) below P = %.3f d" % (self.grid_tolerance,
                                                                                    info["unresolvable_below"])
        else:
            regime = "resolvable over the whole range"
        logging.info("Moon grid (adaptive, shift <= %.2f of the moon transit): %d periods x %d phases, %d hypotheses "
                     "evaluated (%d-%d phases per period%s; fixed grid %d x 25 = %d); tau %.3f-%.3f d, D %.3f d "
                     "(shortest %.3f d%s), T %.0f d; %s", self.grid_tolerance, info["periods"], info["phases"],
                     info["hypotheses"], info["phase_counts_range"][0], info["phase_counts_range"][1],
                     ", %d needed at the longest period, capped" % info["phases_needed_max"]
                     if info["phases_capped"] else "", self.period_grid_size, self.period_grid_size * 25,
                     info["tau_min"], info["tau_max"], duration, info["shortest_duration"],
                     " with moon motion" if self.moon_motion else "", span, regime)
        return period_grid, alpha_grid, phase_counts

    def log_planet_bounds(self, all_residuals):
        """Log once per search how many grid hypotheses hold a planet correction at a physical bound.

        Sets planet_bounds_hypotheses: {"hypotheses", "at_bound", "by_bound": {label: count}}, the
        per-epoch depth bounds counted together; None with the bounds off.
        """
        if self.planet_bounds is None:
            self.planet_bounds_hypotheses = None
            return
        counts, at_bound = {}, 0
        for scores in all_residuals:
            active = scores[5] if len(scores) > 5 else ()
            if active:
                at_bound += 1
                for label in {"depth>=0" if label.startswith("depth>=0") else label for label in active}:
                    counts[label] = counts.get(label, 0) + 1
        self.planet_bounds_hypotheses = {"hypotheses": len(all_residuals), "at_bound": at_bound,
                                         "by_bound": dict(sorted(counts.items()))}
        logging.info("Planet corrections held at a physical bound in %d of %d hypotheses%s", at_bound,
                     len(all_residuals), (": " + ", ".join(f"{label} {count}" for label, count in sorted(counts.items())))
                     if counts else "")

    def take_injected_time(self):
        """After an injection that moved the planet (planet_ttv), use the shifted, sorted times."""
        if getattr(self, "injected_time", None) is not None:
            self.time = self.injected_time
            self.flux_err = self.injected_flux_err

    # Report attributes that each run sets again (see `run`).
    REPORT_ATTRIBUTES = ("report_fold", "report_planet_epochs", "report_moon", "report_stacks", "report_state",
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
        self.time, self.flux, self.flux_err = self.subtract_planet_transit(self.time, self.flux, self.flux_err, mode=self.subtract_mode, plot=plot)
        self.build_search_templates()
        self.check_model_validity()
        self.set_red_noise_factor(before_trim)
        self.moving_result = None
        self.moving_timing = None
        self.template_grid_skipped = False
        self.moving_snr_spectrum = None
        if self.moving_moon:
            # On the detrended curve before the planet subtraction, with the fitted planet (see `MovingMoonSearch`).
            # Kept for the scrambled-phase nulls, which rerun this search with the moon phases permuted.
            self.moving_prep = self.moving_prepare(before_planet_fit.time, before_planet_fit.flux,
                                                   before_planet_fit.flux_err)
            self.moving_result = self.moving_scan(self.moving_prep)
            if self.moving_result is not None and getattr(self, "figures", True) and (plot or self.keep_report_data):
                # The spectrum of the detection statistic, for the figures and the report only (one more scan).
                try:
                    self.moving_snr_spectrum = self.moving_spectrum(self.moving_prep)
                except Exception as error:  # an output only: never stop the search
                    logging.warning("Could not compute the moving-moon SNR spectrum: %s", error)
            if self.moving_timing_enabled:
                candidates = self.moving_top_hypotheses(self.moving_prep, self.moving_timing_candidates) \
                    if self.moving_timing_candidates > 1 else None
                self.moving_timing = self.moving_timing_check(self.moving_result, candidates)
        if self.planet_shape_check_inputs is not None:
            self.planet_shape_check = self.check_planet_shape(*self.planet_shape_check_inputs,
                                                              noise_factor=self.red_noise_factor)
        if not self.templates and self.moving_result is not None:
            period_grid, alpha_grid, search_inputs, all_residuals = self.moving_template_grid()
        elif self.approximate_search:
            period_grid, alpha_grid, search_inputs, all_residuals = self.approximate_grid_search(progress=False)
            if self.approximate_info is not None:
                logging.info("Approximate search: %d of %d hypotheses scored exactly (the %d best ranked by the "
                             "approximate joint fit and the phases of the best period)", self.approximate_info["exact"],
                             self.approximate_info["hypotheses"], self.approximate_info["exact_ranked"])
        else:
            period_grid, alpha_grid, search_inputs, all_residuals = self.grid_search()
        alpha_grid_size = len(alpha_grid)
        evaluated_residuals = self.evaluated_residuals(all_residuals)
        no_data_count = sum(bool(np.isnan(all_residual[3])) for all_residual in evaluated_residuals)
        if no_data_count > 0:
            logging.warning("%d/%d scenarios had no in-window or out-of-window data and were scored as no detection",
                            no_data_count, len(evaluated_residuals))
        unusable_template_count = sum(all_residual[4] for all_residual in evaluated_residuals)
        if unusable_template_count > 0:
            logging.warning("%d/%d scenarios had no usable template (depth 0 at observed times)",
                            unusable_template_count, len(evaluated_residuals))
        self.log_planet_bounds(evaluated_residuals)
        best_residuals_per_scenarios = []
        best_residuals_spectra = []
        best_residuals_spectra_values = []
        best_residual_per_period = np.inf
        best_residual_per_period_values = []
        best_alpha_per_period = []
        best_snr_per_period = []
        residuals_matrix = np.full((alpha_grid_size, len(period_grid)), np.nan)
        snr_matrix = np.full((alpha_grid_size, len(period_grid)), np.nan)
        max_residual = 0
        for i in np.arange(0, len(search_inputs)):
            if i % alpha_grid_size == 0 and i != 0:
                best_residuals_spectra = best_residuals_spectra + [best_residual_per_period]
                best_residuals_spectra_values = best_residuals_spectra_values + best_residual_per_period_values
                best_residual_per_period = np.inf
                best_residual_per_period_values = []
            all_residual = all_residuals[i]
            residuals = all_residual[0]
            residuals_baseline = all_residual[1]
            radius = all_residual[2]
            model_snr = all_residual[3]
            moon_period = search_inputs[i].moon_period
            moon_initial_alpha = search_inputs[i].moon_alpha
            corrected_residual = residuals / residuals_baseline if residuals_baseline > 1e-10 else 1.0
            if not (0 < corrected_residual < ExoMoonLeastSquares.MAX_RESIDUAL / 2):
                corrected_residual = 1.0
            if corrected_residual > max_residual and corrected_residual < ExoMoonLeastSquares.MAX_RESIDUAL / 2:
                max_residual = corrected_residual
            best_residuals_per_scenarios.append(
                [moon_period, moon_initial_alpha, corrected_residual, radius])
            residuals_matrix[i % alpha_grid_size][
                i // alpha_grid_size] = corrected_residual
            snr_matrix[i % alpha_grid_size][
                i // alpha_grid_size] = model_snr
            if i % alpha_grid_size == 0:
                best_alpha_per_period.append([moon_initial_alpha, corrected_residual])
            elif best_alpha_per_period[i // alpha_grid_size][1] > corrected_residual:
                best_alpha_per_period[i // alpha_grid_size] = [moon_initial_alpha, corrected_residual]
            if best_residual_per_period > corrected_residual:
                best_residual_per_period = corrected_residual
                best_residual_per_period_values = [residuals_baseline, radius, moon_period, moon_initial_alpha]
            if i % alpha_grid_size == 0:
                best_snr_per_period.append([moon_initial_alpha, model_snr])
            elif not np.isnan(model_snr) and not best_snr_per_period[i // alpha_grid_size][1] >= model_snr:
                # "not >=" also replaces a NaN kept from the first alpha of this period.
                best_snr_per_period[i // alpha_grid_size] = [moon_initial_alpha, model_snr]
        best_residuals_spectra = best_residuals_spectra + [best_residual_per_period]
        best_residuals_spectra = np.array(best_residuals_spectra)
        best_residuals_spectra[np.isnan(best_residuals_spectra)] = np.nanmax(best_residuals_spectra)
        best_residuals_spectra_values = best_residuals_spectra_values + best_residual_per_period_values
        residuals_matrix[np.isnan(residuals_matrix)] = np.nanmax(residuals_matrix)
        residuals_matrix[residuals_matrix > ExoMoonLeastSquares.MAX_RESIDUAL / 2] = max_residual
        best_residuals_spectra[np.isnan(best_residuals_spectra)] = np.nanmax(best_residuals_spectra)
        residuals_per_scenario_baseline_args = np.argwhere(best_residuals_spectra > ExoMoonLeastSquares.MAX_RESIDUAL / 2).flatten()
        best_residuals_spectra[residuals_per_scenario_baseline_args] = max_residual
        snr_spectrum = np.transpose(best_snr_per_period)[1]
        kernel = ExoMoonLeastSquares.SPECTRUM_KERNEL
        SR, power_raw, power, SDE_raw, SDE = ExoMoonLeastSquares.spectra(best_residuals_spectra, 1, kernel)
        snr_median = ExoMoonLeastSquares.running_median(snr_spectrum, kernel)
        snr_norm = snr_spectrum - snr_median
        snr_norm_std = np.nanstd(snr_norm)
        snr_sde_spectrum = snr_norm / snr_norm_std if snr_norm_std > 0 else np.zeros_like(snr_norm)
        best_scenario_per_snr_args = np.argsort(np.nan_to_num(np.transpose(best_snr_per_period)[1], nan=-np.inf))
        # --- H8: one hypothesis for every reported statistic ---
        best = self.select_best(period_grid, alpha_grid, snr_matrix)
        if best is None:
            best_snr_idx = best_scenario_per_snr_args[-1]
            best_snr_period, best_snr_alpha, selected_snr = period_grid[best_snr_idx], alpha_grid[0], np.nan
        else:
            best_snr_idx, best_snr_period, best_snr_alpha, selected_snr = best
        best_input = self.search_input(best_snr_period, best_snr_alpha, self.planet_mass, period_grid[-1],
                                       self.planet_impact_param)
        # The radius comes from the same hypothesis as the SNR and the SDE (audit item H8).
        # H14: it is the template-inverted radius of the least-squares amplitude.
        self.last_planet_depth_correction = None
        self.last_planet_fit = None
        best_result = self.search(best_input, return_lc=True)
        if self.last_planet_fit is not None and self.last_planet_fit["t0_shifts"]:
            self.planet_t0_shifts = [{"t0": float(self.bary_t0s[index]), "shift_minutes": float(shift * 1440)}
                                     for index, shift in sorted(self.last_planet_fit["t0_shifts"].items())
                                     if index < len(self.bary_t0s)]
            logging.info("Planet mid-times fitted with the best moon: shifts of %.2f min rms over %d epochs",
                         np.sqrt(np.mean(np.square([shift["shift_minutes"] for shift in self.planet_t0_shifts]))),
                         len(self.planet_t0_shifts))
        if self.last_planet_fit is not None and self.last_planet_fit.get("epoch_depths"):
            self.planet_epoch_depths = [{"t0": float(self.bary_t0s[index]), "depth_ppm": float(value * 1e6)}
                                        for index, value in sorted(self.last_planet_fit["epoch_depths"].items())
                                        if index < len(self.bary_t0s)]
            values = [entry["depth_ppm"] for entry in self.planet_epoch_depths]
            logging.info("Planet depth fitted per epoch with the best moon: mean %+.0f ppm, scatter %.0f ppm over %d "
                         "epochs", np.mean(values), np.std(values), len(values))
        if self.planet_bounds is not None and self.last_planet_fit is not None:
            self.planet_shape_bounds_active = list(self.last_planet_fit.get("bounds_active", []))
            self.planet_shape_at_bound = bool(self.planet_shape_bounds_active)
            if self.planet_shape_at_bound:
                logging.info("The best moon holds the planet corrections at the physical bound: %s",
                             ", ".join(self.planet_shape_bounds_active))
        if self.last_planet_fit is not None and self.last_planet_fit.get("shape"):
            self.planet_shape_corrections = dict(self.last_planet_fit["shape"])
            if "impact_squared" in self.planet_shape_corrections and self.planet_shape_impact is not None:
                b0 = self.planet_shape_impact
                b2 = b0 ** 2 + self.planet_shape_corrections["impact_squared"]
                self.planet_shape_corrections["impact"] = float(np.sqrt(max(b2, 0.0)) - b0)
            logging.info("Planet shape fitted with the best moon: %s (changes to the subtracted impact parameter "
                         "and limb darkening)", ", ".join(f"{name} {value:+.4f}" for name, value
                                                         in self.planet_shape_corrections.items()))
            # The quadratic limb darkening enters the flux linearly, so its columns are exact (and u1, u2,
            # correlated by about 0.98, can drift together along their degenerate direction); the impact
            # parameter column is a first-order derivative in b^2, so its range is a change of b^2.
            impact_squared = self.planet_shape_corrections.get("impact_squared", 0.0)
            self.planet_shape_correction_large = bool(abs(impact_squared) > self.MAX_LINEAR_IMPACT_SQUARED_CORRECTION)
            if self.planet_shape_correction_large:
                logging.warning("Planet impact parameter corrected by %+.3f (b^2 %+.4f) with the best moon, beyond the "
                                "%.2f b^2 first-order range of its column: the subtracted planet geometry differs much "
                                "from the data, so the correction is approximate",
                                self.planet_shape_corrections.get("impact", 0.0), impact_squared,
                                self.MAX_LINEAR_IMPACT_SQUARED_CORRECTION)
        if self.planet_depth_column is not None and self.last_planet_depth_correction is not None:
            self.planet_depth_correction = float(self.last_planet_depth_correction * 1e6)
            logging.info("Planet depth fitted with the best moon: %+.0f ppm on the fold-fit depth %.0f ppm (negative "
                         "when the fold fit had taken part of the moon as planet depth)",
                         self.planet_depth_correction, self.null_planet_params().rp ** 2 * 1e6)
        moon_radius = float(best_result[2]) if len(best_result[-1]) else 0.0
        self.best_snr_radius = moon_radius
        # H15: the radius comes from the amplitude, so a dip deeper than the searched range is
        # reported as measured and flagged, not limited to max_radius.
        self.best_snr_radius_above_range = bool(moon_radius > self.max_radius)
        self.best_snr_radius_below_range = bool(0 < moon_radius < self.min_radius)
        if self.best_snr_radius_below_range:
            logging.warning("Best SNR radius %.2f R_earth is below the searched range (min %.2f R_earth): the "
                            "dip is shallower than the smallest moon searched for", moon_radius, self.min_radius)
        self.best_snr_radius_above_tidal_survival = bool(moon_radius > self.max_surviving_moon_radius)
        self.best_snr_radius_above_tidal_survival_retrograde = bool(moon_radius >
                                                                    self.max_surviving_moon_radius_retrograde)
        margin = f"Barnes & O'Brien 2002, {TIDAL_SURVIVAL_AGE_GYR:.0f} Gyr, k2/Q x {TIDAL_SURVIVAL_K2_Q_FACTOR:.1f}"
        if self.best_snr_radius_above_tidal_survival and (not self.search_retrograde or
                                                          self.best_snr_radius_above_tidal_survival_retrograde):
            logging.warning("Best SNR radius %.2f R_earth is above the largest moon that survives tidal migration, "
                            "%.2f R_earth prograde%s even with a generous margin (%s): such a moon is unlikely, though "
                            "the bound is an order-of-magnitude estimate", moon_radius, self.max_surviving_moon_radius,
                            f" and {self.max_surviving_moon_radius_retrograde:.2f} R_earth retrograde"
                            if self.search_retrograde else "", margin)
        elif self.best_snr_radius_above_tidal_survival:
            logging.warning("Best SNR radius %.2f R_earth is above the largest prograde moon that survives tidal "
                            "migration, %.2f R_earth with a generous margin (%s), but below the retrograde bound "
                            "%.2f R_earth: it is plausible as a captured retrograde moon, whose orbit sense EMLS "
                            "cannot tell", moon_radius, self.max_surviving_moon_radius, margin,
                            self.max_surviving_moon_radius_retrograde)
        if self.best_snr_radius_above_range:
            logging.warning("Best SNR radius %.2f R_earth is above the searched range (max %.2f R_earth): the "
                            "dip is deeper than any moon searched for, for example a planet residual or a "
                            "stellar companion", moon_radius, self.max_radius)
        # The SDE of the SNR spectrum at the selected period, a diagnostic only (audit item H7).
        snr_spectrum_std = np.nanstd(snr_spectrum - snr_median)
        self.sde = float((snr_spectrum[best_snr_idx] - snr_median[best_snr_idx]) / snr_spectrum_std) \
            if snr_spectrum_std > 0 and np.isfinite(snr_spectrum[best_snr_idx]) else None
        half_orbit_dur_max = best_input.half_moon_max_orbit_transit_duration
        half_orbit_dur_rec = best_input.half_moon_orbit_transit_duration
        half_moon_dur = best_input.half_moon_transit_duration
        rec_t0s, inj_t0s, frame_t0s = [], [], []
        has_injected = hasattr(self, 'injected_flux_moon_pandora')
        shifts = self.barycentre_shifts if self.barycentre_shifts is not None \
            and len(self.barycentre_shifts) == len(self.bary_t0s) else [0.0] * len(self.bary_t0s)
        self.moon_crossings = self.moon_window_centres = self.moon_duration_scales = None
        if self.moon_motion:
            tau = ExoMoonLeastSquares.compute_moon_ts(0.0, half_orbit_dur_rec, half_moon_dur)
            crossings, centres, scales = self.moon_crossing_offsets(best_snr_period, best_snr_alpha, tau,
                                                                    half_moon_dur, self.bary_t0s)
            self.moon_crossings = [float(value) for value in crossings]
            self.moon_window_centres = [float(value) for value in centres]
            self.moon_duration_scales = [float(value) for value in scales]
            if len(crossings):
                frozen = np.array([ExoMoonLeastSquares.compute_moon_t0(self.planet_t0, t0, best_snr_period,
                                                                       best_snr_alpha, tau)[0] - t0
                                   for t0 in self.bary_t0s])
                logging.info("Moon motion: the best moon crosses the star up to %.2f h away from the frozen offsets, "
                             "and its transits last %.2f-%.2f times the planet-speed duration",
                             24 * np.max(np.abs(crossings - frozen)), np.min(scales), np.max(scales))
        for index, (t0_i, shift_i) in enumerate(zip(self.bary_t0s, shifts)):
            max_tau = ExoMoonLeastSquares.compute_moon_ts(t0_i, half_orbit_dur_rec, half_moon_dur)
            rec_t0, _ = ExoMoonLeastSquares.compute_moon_t0(
                self.planet_t0, t0_i, best_snr_period, best_snr_alpha, max_tau)
            if self.moon_crossings is not None:
                rec_t0 = t0_i + self.moon_crossings[index]
            # The search runs in the frame of the linear ephemeris; the reported times are the real ones.
            frame_t0s.append(rec_t0)
            rec_t0s.append(rec_t0 + shift_i)
            if has_injected:
                mask_w = np.abs(self.inject_flux_time - t0_i) < half_orbit_dur_max
                inj_flux = self.injected_flux_moon_pandora[mask_w]
                # One entry per epoch, so injected and recovered times stay paired by epoch.
                inj_t0s.append(self.inject_flux_time[mask_w][np.argmin(inj_flux)] if np.any(inj_flux < 1.0) else None)
        self.recovered_t0s = rec_t0s
        self.assess_planet_overlap(frame_t0s, half_orbit_dur_rec, half_moon_dur)
        self.injected_t0s = inj_t0s if any(t0 is not None for t0 in inj_t0s) else None
        self.recovered_period = float(best_snr_period)
        self.recovered_alpha = float(best_snr_alpha)
        self.recovered_sense = self.allowed_senses(best_snr_period)

        if inject_params is not None:
            period_err = abs(best_snr_period - inject_params['moon_period']) / inject_params['moon_period']
            alpha_err = abs(np.cos(best_snr_alpha) - np.cos(inject_params['initial_alpha']))
            period_match, alias_match, alias_k, alias_period, min_alias_err, alias_mirror = \
                ExoMoonLeastSquares.classify_recovered_period(inject_params['moon_period'], self.planet_period,
                                                              best_snr_period)
            self.injection_alias_k = alias_k
            self.injection_alias_mirror = alias_mirror
            injected_sense = "retrograde" if inject_params.get('retrograde', False) else "prograde"
            self.injection_sense_match = injected_sense in self.recovered_sense.split(" or ")
            logging.info("Orbit sense: injected %s, found %s (the sense is only told by the stable limits; a "
                         "retrograde moon at alpha transits as a prograde one at alpha + pi)", injected_sense,
                         self.recovered_sense)
            logging.info("INJECTION RECOVERY (SNR): injected P=%.4f d, alpha=%.4f rad -> recovered P=%.4f d, alpha=%.4f rad (delta_P=%.2f%%, delta_cos-alpha=%.4f)",
                         inject_params['moon_period'], inject_params['initial_alpha'],
                         best_snr_period, best_snr_alpha, period_err * 100, alpha_err)
            if alias_k is not None and (alias_k != 0 or alias_mirror):
                logging.info("  Best alias match: %s k=%d, P_alias=%.4f d (delta=%.2f%%)",
                             "mirror" if alias_mirror else "sampling", alias_k, alias_period, min_alias_err * 100)
            self.recovered_period = float(best_snr_period)
            self.recovered_alpha = float(best_snr_alpha)
            # I1: recovered needs a detection, the moon times within half a moon transit, and the
            # period; a sampling alias with matching times is reported apart. The period counts as
            # recovered only when the injected period itself (k = 0) is the nearest alias.
            self.injection_period_error = float(period_err)
            self.injection_timing_error = None
            timing_match = None
            if self.injected_t0s and len(rec_t0s) > 0:
                diffs = np.abs([rec - inj for rec, inj in zip(rec_t0s, self.injected_t0s) if inj is not None])
                self.injection_timing_error = float(np.median(diffs))
                timing_match = bool(self.injection_timing_error < half_moon_dur)
            pending_recovery = (timing_match, period_match, alias_match)

        self.max_snr = float(selected_snr)
        # Without the template grid (templates=False) its residual spectrum, and so its SDE, is not computed.
        self.max_sde = None if self.template_grid_skipped else float(SDE)
        self.aliases = self.alias_family(period_grid, snr_spectrum, best_snr_period)
        close = [alias for alias in self.aliases if (alias["k"] != 0 or alias["mirror"])
                 and alias["snr_below_best"] is not None and alias["snr_below_best"] < 1]
        if close:
            logging.info("Period aliases within 1 SNR of the best (P=%.4f d): %s; the period is not identified "
                         "among them (audit item H9)", best_snr_period,
                         ", ".join(f"{'mirror ' if alias['mirror'] else ''}k={alias['k']} P={alias['period']:.4f} d "
                                   f"SNR {alias['snr']:.2f}"
                                   for alias in close[:5]))
        self.absorbed_fraction = self.measure_absorbed_fraction(before_planet_fit, best_input, rec_t0s)
        self.assess_single_event(best_input)
        # The detection statistic: the template SNR, or with moving_moon the moving-moon SNR alone (the nulls return
        # the same statistic, see `null_statistic`); the template search is then a diagnostic. The larger of the two
        # was the statistic before 2026-12-04: the moving search alone places more injected moons at the same false
        # alarms on Kepler and PLATO, and the template SNR adds look-elsewhere without adding moons.
        self.detection_statistic = self.max_snr
        if self.moving_moon:
            self.detection_statistic = float(self.moving_result["snr"]) if self.moving_result is not None \
                and np.isfinite(self.moving_result["snr"]) else float("nan")
        if null_snrs is not None:
            self.null_snrs = [float(value) for value in null_snrs]
        elif self.null_runs > 0:
            self.null_snrs = self.run_nulls(before_trim, period_grid, self.detection_statistic)
        self.assess_false_alarm(self.detection_statistic)
        if self.fap is None:
            logging.info("No false-alarm probability: SNR %.2f at P=%.4f d, alpha=%.3f rad is a search statistic "
                         "without a calibrated significance%s", self.max_snr, best_snr_period, best_snr_alpha,
                         "" if self.null_runs or null_snrs is not None else " (no null runs requested)")
        else:
            logging.info("SNR %.2f at P=%.4f d, alpha=%.3f rad: false-alarm probability %.2g (Gumbel fit to %d "
                         "nulls; %d%% bootstrap upper value %.2g; empirical %.2g), %s at the %.2g threshold%s",
                         self.max_snr, best_snr_period, best_snr_alpha, self.fap, len(self.null_snrs),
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
            # The same statistic the pseudo-epoch nulls calibrate: with moving_moon the moving-moon SNR; both
            # searches are rerun on each scrambled curve (scramble_parts keeps the two).
            self.scramble_snrs = self.run_scrambled_nulls(self.detection_statistic)
            self.assess_scrambled_false_alarm(self.detection_statistic)
            self.moving_prep = None
            if self.scramble_fap is not None:
                logging.log(logging.INFO if self.scramble_passed else logging.WARNING,
                            "Scrambled-phase nulls: false-alarm probability %.2g (%d%% bootstrap upper value %.2g; "
                            "empirical %.2g over %d runs; the verdict is the empirical rank) -> %s. They keep the real planet residuals, so a signal "
                            "they reproduce does not need a moon%s", self.scramble_fap, FAP_UPPER_PERCENTILE,
                            self.scramble_fap_upper, self.scramble_fap_empirical, len(self.scramble_snrs),
                            {True: "passes", False: "fails"}.get(self.scramble_passed, "undecided (too few runs)"),
                            "" if self.period_constrained is not False else "; the period is not constrained "
                            "(audit item G17), where even a real moon tends to fail")
        elif self.scramble_runs > 0:
            logging.info("Scrambled-phase nulls not run: false-alarm probability %s is not below the trigger %s",
                         None if self.fap is None else f"{self.fap:.2g}", self.scramble_trigger_fap)
        if inject_params is not None:
            timing_match, period_match, alias_match = pending_recovery
            if self.detected is None:
                self.recovered = self.recovered_alias = None
                logging.info("Injection recovery undetermined: recovery needs a false-alarm probability (null runs)")
            else:
                times_ok = timing_match if timing_match is not None else True
                self.recovered = bool(self.detected and times_ok and period_match)
                self.recovered_alias = bool(self.detected and times_ok and not period_match and alias_match)
                logging.info("Injection recovery: detected=%s, moon times %s (median error %s d, tolerance %.4f d), "
                             "period match=%s, alias=%s (nearest alias k=%s) -> recovered=%s", self.detected,
                             "match" if timing_match else ("not checked" if timing_match is None else "differ"),
                             None if self.injection_timing_error is None else round(self.injection_timing_error, 4),
                             half_moon_dur, period_match, alias_match, self.injection_alias_k, self.recovered)

        try:
            if getattr(self, "figures", True):
                self.write_figures(period_grid, alpha_grid, snr_matrix, snr_spectrum, best_residuals_spectra, power,
                                   snr_sde_spectrum, best_snr_period, best_snr_alpha, selected_snr, best_input,
                                   rec_t0s, inj_t0s if has_injected else None, inject_params)
        except Exception as e:
            logging.warning("Could not write the EMLS figures: %s", e)
        if self.keep_report_data:
            self.report_state = {"period_grid": np.asarray(period_grid), "alpha_grid": np.asarray(alpha_grid),
                                 "snr_matrix": snr_matrix, "snr_spectrum": np.asarray(snr_spectrum, dtype=float),
                                 "best_period": float(best_snr_period), "best_alpha": float(best_snr_alpha),
                                 "best_snr": float(selected_snr), "frame_t0s": list(frame_t0s),
                                 "half_moon_duration": float(half_moon_dur),
                                 "half_orbit_duration": float(half_orbit_dur_rec),
                                 "half_max_orbit_duration": float(half_orbit_dur_max),
                                 "moon_motion": bool(self.moon_motion), "moon_crossings": self.moon_crossings,
                                 "moon_window_centres": self.moon_window_centres,
                                 "moon_duration_scales": self.moon_duration_scales,
                                 "recovered_sense": self.recovered_sense,
                                 "injected": inject_params,
                                 "moving_spectrum": self.moving_spectrum_figure_data(
                                     inject_params['moon_period'] if inject_params is not None else None)}
