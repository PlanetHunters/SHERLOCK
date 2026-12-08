"""The null distribution from pseudo-epoch searches and the false-alarm probability.
"""
import copy
import logging
import multiprocessing
import tempfile
from multiprocessing import Pool
import time as clock
import batman
import numpy as np
from scipy import stats
from sherlockpipe.exomoon.constants import AU_TO_RSUN, R_earth_to_R_sun


MIN_NULL_RUNS = 20


MIN_CLEAR_NULL_RUNS = MIN_NULL_RUNS


FAP_BOOTSTRAP_SAMPLES = 1000


FAP_UPPER_PERCENTILE = 95


MIN_INDEPENDENT_OFFSETS = 3


MIN_SCRAMBLE_EPOCHS = 8



PROGRESS_STEPS = 10


def log_progress(label, done, total, failed, snrs, start, enabled_level):
    """Log the progress of a silenced loop of searches, about every tenth of `total`.

    The null and scrambled loops disable logging below WARNING so that each search stays quiet;
    this re-enables enabled_level (the level in force before the loop) for one line, so a long
    run can be followed: searches done, failed, the SNR so far, the elapsed time and an estimate
    of the time left at the current rate.
    """
    step = max(1, int(np.ceil(total / PROGRESS_STEPS)))
    if done % step != 0 or done == total:
        return
    elapsed = clock.monotonic() - start
    remaining = elapsed / done * (total - done)
    silenced = logging.root.manager.disable
    logging.disable(enabled_level)
    try:
        logging.info("%s: %d/%d done, %d failed, SNR median %s, largest %s, elapsed %.1f min, about %.1f min left",
                     label, done, total, failed,
                     "%.2f" % np.median(snrs) if snrs else "-", "%.2f" % np.max(snrs) if snrs else "-",
                     elapsed / 60, remaining / 60)
    finally:
        logging.disable(silenced)


# Null and scrambled searches in parallel (`NullDistribution.parallel_nulls`): each worker process keeps a copy of the
# search and of the light curve before trimming, set once by the pool initializer.
_NULL_WORKER = None


def _set_null_worker(search, before_trim):
    """Pool initializer: keep the search and its untrimmed copy in the worker process."""
    global _NULL_WORKER
    _NULL_WORKER = (search, before_trim)


def _null_worker(curve):
    """SNR of one pseudo-epoch null curve (as `run_nulls` in series), NaN on failure, None without a curve."""
    if curve is None:
        return None
    search, before_trim = _NULL_WORKER
    try:
        value = search.null_statistic(before_trim, *curve)
        return tuple(float(v) for v in value) if isinstance(value, tuple) else float(value)
    except Exception:
        return float("nan")


def _scramble_worker(item):
    """Statistic of one scrambled-phase search (as `run_scrambled_nulls` in series), NaN on failure."""
    phase_map, order = item
    try:
        return _NULL_WORKER[0].scrambled_statistic(phase_map, order)
    except Exception:
        return float("nan")


def _scramble_worker_serial(search, item):
    """`_scramble_worker` on the search itself, without a pool."""
    try:
        return search.scrambled_statistic(*item)
    except Exception:
        return float("nan")


def scrambled_moving_prep(prep, order):
    """A copy of a moving-moon prepared curve whose epoch e takes the moon phase of epoch order[e] (also in its
    binned ranking curve); the data, weights and planet columns stay."""
    epochs = np.asarray(prep["epochs"], dtype=float)[np.asarray(order)]
    scrambled = dict(prep, epochs=epochs)
    if prep.get("binned") is not None:
        scrambled["binned"] = dict(prep["binned"], epochs=epochs)
    return scrambled


class NullDistribution:
    """The null distribution from pseudo-epoch searches and the false-alarm probability.
    """

    def null_offsets(self, trim_half_window, exclusion):
        """Offsets from each planet epoch, in days, at which a pseudo-epoch holds neither planet nor moon."""
        step = trim_half_window / 4
        return np.arange(exclusion, self.planet_period - exclusion + step / 2, step)

    def null_valid_offsets(self, before_trim, trim_half_window, offsets):
        """Return, per epoch, the offsets whose window holds at least half the points of the real epoch.

        Returns
        -------
        list of numpy.ndarray
            One array of usable offsets per epoch of bary_t0s.
        """
        time = np.sort(before_trim.time)

        def counts(centres):
            centres = np.asarray(centres, dtype=float)
            return np.searchsorted(time, centres + trim_half_window) - np.searchsorted(time, centres - trim_half_window)

        valid = []
        for t0 in self.bary_t0s:
            needed = max(self.min_cadences_per_t0, 0.5 * counts([t0])[0])
            valid.append(offsets[counts(t0 + offsets) >= needed])
        return valid

    @staticmethod
    def independent_offsets(valid, trim_half_window):
        """Return how many of the offsets are at least one window (2 trim_half_window) apart, so share no data."""
        count, last = 0, -np.inf
        for offset in np.sort(valid):
            if offset - last >= 2 * trim_half_window:
                count, last = count + 1, offset
        return count

    def null_curve(self, before_trim, rng, trim_half_window, valid_offsets):
        """Build one pseudo-epoch light curve for the null distribution (audit item H10).

        For each epoch, the data around a random offset from it, where neither the planet nor any
        searched moon can transit, are moved onto the epoch, and the fitted planet is injected
        there. The search therefore sees the same epochs, geometry and noise, with no moon.
        valid_offsets holds the usable offsets of each epoch (see `null_valid_offsets`).

        Returns
        -------
        tuple or None
            (time, flux, flux_err, epochs, exposures), or None when fewer than half the epochs have
            a usable offset. exposures holds each moved point's own exposure when the light curve
            has exposures per point, else None.
        """
        order = np.argsort(before_trim.time)
        time, flux, flux_err = before_trim.time[order], before_trim.flux[order], before_trim.flux_err[order]
        params = self.null_planet_params()
        pieces, epochs = [], []
        # When the statistic depends on the planet timing (`null_follows_timing`) the injected planet keeps the
        # measured timing of each epoch, so the nulls carry the real planet timing variations (from another planet as
        # well as from a moon) and the statistic is calibrated against them.
        ttvs = list(getattr(self, "ttvs", []) or [])
        follow = self.null_follows_timing()
        for index, (t0, valid) in enumerate(zip(self.bary_t0s, valid_offsets)):
            if len(valid) == 0:
                continue
            offset = rng.choice(valid)
            window = np.abs(time - (t0 + offset)) < trim_half_window
            piece_time = time[window] - offset
            piece_exposure = self.exposure_at(time[window])
            params.t0 = t0 + (float(ttvs[index]) if follow else 0.0)
            planet = self.transit_model(params, piece_time, piece_exposure).light_curve(params)
            pieces.append((piece_time, flux[window] * planet, flux_err[window],
                           np.broadcast_to(np.asarray(piece_exposure if piece_exposure is not None else 0.0,
                                                      dtype=float), piece_time.shape)))
            epochs.append(t0)
        if len(epochs) == 0 or len(epochs) < len(self.bary_t0s) / 2:
            return None
        null_time = np.concatenate([piece[0] for piece in pieces])
        order = np.argsort(null_time)
        exposures = np.concatenate([piece[3] for piece in pieces])[order] if self.exposure_lookup is not None \
            else None
        return (null_time[order], np.concatenate([piece[1] for piece in pieces])[order],
                np.concatenate([piece[2] for piece in pieces])[order], epochs, exposures)

    def null_follows_timing(self):
        """True when the null planets must carry the measured planet timing: with the joint planet-timing term, and
        with the moving search on the timing model (moving_planet_frame='model'), whose planet sits on a timing model
        fitted to the measured mid-times. A planet moved by another body leaves there the part of its timing that the
        model does not follow, which the moon columns can take; clockwork null planets have none, so the false-alarm
        probability would be too low. The null curve then also gets the timing pre-pass of the real search
        (`measure_epoch_offsets`), so its windows follow its planet as in the real search. Needs one measured
        timing per epoch."""
        ttvs = list(getattr(self, "ttvs", []) or [])
        timing = bool(getattr(self, "moving_joint_timing", False)) or \
            (bool(getattr(self, "moving_moon", False)) and getattr(self, "moving_planet_frame", "measured") == "model")
        return timing and len(ttvs) == len(self.bary_t0s)

    def null_runs_templates(self):
        """Whether the null and scrambled searches run the template search: always without moving_moon (its SNR is the
        statistic); with moving_moon only with null_templates True, since the statistic calibrated is then the moving
        SNR and the template SNR of each null was only kept beside it (null_parts, scramble_parts; NaN when skipped).
        Skipping it (default) does not change the false-alarm probability and saves a quarter to a third of a run
        (2026-12-08, PLATO profile)."""
        return not getattr(self, "moving_moon", False) or bool(getattr(self, "null_templates", False))

    def parallel_nulls(self):
        """True when the null and scrambled searches run several at once, one per process: with the approximate
        grid (each search then runs in one process), more than one CPU, and not already inside a worker process.
        The curves (and scrambled phases) are drawn in the same order as in series and the sequential stops are
        applied in that order, so the SNRs and the stopping point are those of the serial run; a batch can only
        compute a few searches past the stop, which are discarded."""
        cpus = getattr(self, "cpus", 1) or 1
        if getattr(self, "moving_moon", False) and self.moving_use_gpu():
            # With the moving scan on the GPU the nulls run in this process: a forked worker cannot use the CUDA
            # context of its parent, and spawned workers would rerun the caller's script. The scans, most of the
            # cost, are on the GPU; run several targets at once to use the CPUs.
            return False
        return bool(getattr(self, "approximate_nulls", False) and cpus > 1
                    and not multiprocessing.current_process().daemon)

    def null_grid_search(self):
        """The grid search of the null and scrambled searches: `approximate_grid_search` with approximate_nulls
        (default), else the exact `grid_search`."""
        if getattr(self, "approximate_nulls", False):
            return self.approximate_grid_search(progress=False)
        return self.grid_search(progress=False)

    def null_planet_params(self):
        """Return the fitted planet model that the null searches inject and subtract."""
        params = batman.TransitParams()
        params.t0 = 0.0
        params.per = self.planet_period
        params.rp = self.planet_rp_over_rstar if self.planet_rp_over_rstar is not None \
            else self.planet_radius * R_earth_to_R_sun / self.star_radius
        params.a = self.planet_a_over_rstar if self.planet_a_over_rstar is not None \
            else self.planet_semimajor_axis * AU_TO_RSUN / self.star_radius
        params.inc = self.planet_inc
        params.ecc = self.planet_ecc
        params.w = self.planet_arg_periastron
        params.u = self.ab
        params.limb_dark = "quadratic"
        return params

    def null_statistic(self, before_trim, time, flux, flux_err, epochs, exposures=None):
        """Return the detection SNR of the full search on one pseudo-epoch light curve."""
        null = copy.copy(before_trim)
        null.time, null.flux, null.flux_err = time, flux, flux_err
        if exposures is not None:
            # The moved points keep their own exposures, looked up now at their new times.
            order = np.argsort(time, kind="stable")
            null.exposure_lookup = (np.asarray(time, dtype=float)[order], np.asarray(exposures, dtype=float)[order])
        null.bary_t0s = list(epochs)
        null.null_runs = 0
        null.skip_fold_fit = True
        null.stage_plots = False  # the planet-stage figures of a null would go to a temporary folder: not drawn
        null.red_noise_factor = self.red_noise_factor
        for name in ("planet_inc", "planet_impact_param", "planet_a_over_rstar", "planet_rp_over_rstar",
                     "planet_duration"):
            setattr(null, name, getattr(self, name))
        params = self.null_planet_params()
        null.planet_radius = params.rp * self.star_radius / R_earth_to_R_sun
        with tempfile.TemporaryDirectory() as plots_dir:
            null.object_dir = plots_dir
            if self.null_follows_timing():
                # The timing pre-pass of the real search, before the detrending (see `search_run`).
                null.measure_epoch_offsets(null.time, null.flux, null.flux_err)
            if null.detrend_window is not None:
                null.time, null.flux, null.flux_err = null.detrend(null.time, null.flux, null.flux_err)
            null.time, null.flux, null.flux_err = null.remove_non_transit_flux(
                null.time, null.flux, null.flux_err, null.bary_t0s, np.max(null.planet_mass_grid))
            before_subtraction = (null.time, null.flux, null.flux_err)
            null.time, null.flux, null.flux_err = null.subtract_planet_transit(null.time, null.flux, null.flux_err,
                                                                               mode=self.subtract_mode)
            moving = None
            if getattr(self, "moving_moon", False):
                moving = null.moving_scan(null.moving_prepare(*before_subtraction))
            best = None
            if self.null_runs_templates():
                null.build_search_templates()
                period_grid, alpha_grid, _, residuals = null.null_grid_search()
                best = null.select_best(period_grid, alpha_grid,
                                        self.snr_matrix(residuals, len(alpha_grid), len(period_grid)))
        value = np.nan if best is None else best[3]
        if not getattr(self, "moving_moon", False):
            return value
        # With the moving-moon search: (detection statistic, template SNR, moving SNR), so `run_nulls` can keep the
        # two parts (null_parts) besides the statistic it calibrates, the moving SNR (see `search_run`).
        moving_snr = np.nan if moving is None else float(moving["snr"])
        return (moving_snr, float(value), moving_snr)

    def run_nulls(self, before_trim, period_grid, observed_snr=None):
        """Return the null distribution of the detection SNR from null_runs pseudo-epoch searches (audit item H10).

        Each null search uses windows of this light curve placed away from the planet transits
        (see `null_curve`), so it keeps the target's own noise, gaps and correlated noise (audit
        item H11), and goes through the same planet fit, grid and selection as the real search.
        The windows of different null runs overlap, so they are not independent; the number of
        independent offsets per epoch is recorded in null_independent_offsets.

        Sequential stop: with null_stop_fap set and the observed SNR given, the searches stop once
        k nulls reach the observed SNR with (k + 1) / (null_runs + 1) > null_stop_fap, after at least
        MIN_NULL_RUNS. k can only grow with more nulls, so the empirical false-alarm probability of
        the full null_runs could not end below null_stop_fap, and the target cannot be a detection at
        fap_threshold < null_stop_fap. The probabilities are then computed from the nulls run so far.

        Parameters
        ----------
        before_trim : ExoMoonLeastSquares
            Copy of this search before the epochs were trimmed.
        period_grid : numpy.ndarray
            Moon period grid of the real search.
        observed_snr : float, optional
            SNR of the real search, needed for the sequential stop.

        Returns
        -------
        list of float
            The SNR of each completed null search.
        """
        self.null_stopped_early = False
        self.null_stopped_clear = False
        trim_half_window = self.trim_half_window(np.max(self.planet_mass_grid))
        search_half_window = self.search_input(period_grid[-1], 0.0, self.planet_mass, period_grid[-1],
                                               self.planet_impact_param).half_moon_max_orbit_transit_duration
        exclusion = trim_half_window + search_half_window
        offsets = self.null_offsets(trim_half_window, exclusion)
        valid_offsets = self.null_valid_offsets(before_trim, trim_half_window, offsets) if len(offsets) else []
        # Independent positions where the data exist, the median over the epochs.
        self.null_independent_offsets = int(np.median([self.independent_offsets(valid, trim_half_window)
                                                       for valid in valid_offsets])) if valid_offsets else 0
        if len(offsets) == 0:
            logging.warning("No null runs: the data kept around each transit (+-%.2f d) plus the widest moon window "
                            "(+-%.2f d) leave no room within the %.2f d period for windows without the planet or a "
                            "moon, so no false-alarm probability is given", trim_half_window, search_half_window,
                            self.planet_period)
            return []
        logging.info("Null searches scored %s", "with the approximate grid (exact fit of the %d best ranked "
                     "hypotheses and the phases of the best period)" % self.approximate_exact
                     if getattr(self, "approximate_nulls", False) else "exactly on every hypothesis")
        logging.info("Null distribution: %d searches on pseudo-epochs offset %.2f-%.2f d from each transit "
                     "(%d independent offsets with data per epoch)", self.null_runs, offsets[0], offsets[-1],
                     self.null_independent_offsets)
        if self.null_independent_offsets < MIN_INDEPENDENT_OFFSETS:
            logging.warning("No null runs: only %d independent pseudo-epoch offsets with data per epoch (at least %d "
                            "needed), so the null searches would reuse the same data and no false-alarm "
                            "probability is given", self.null_independent_offsets, MIN_INDEPENDENT_OFFSETS)
            return []
        rng = np.random.default_rng(self.null_seed)
        snrs, failed = [], 0
        self.null_parts = []  # [statistic, template SNR, moving SNR] per null with moving_moon
        previous_disable = logging.root.manager.disable
        start = clock.monotonic()
        logging.disable(logging.WARNING)
        parallel = self.parallel_nulls()
        batch = int(self.cpus) if parallel else 1
        pool = None
        try:
            if parallel:
                pool = Pool(processes=int(self.cpus), initializer=_set_null_worker, initargs=(self, before_trim))
            run, stop = 0, False
            while run < self.null_runs and not stop:
                # The curves are drawn in the serial order; a batch computes them at once.
                curves = [self.null_curve(before_trim, rng, trim_half_window, valid_offsets)
                          for _ in range(min(batch, self.null_runs - run))]
                if pool is not None:
                    results = pool.map(_null_worker, curves, chunksize=1)
                else:
                    results = []
                    for curve in curves:
                        if curve is None:
                            results.append(None)
                            continue
                        try:
                            results.append(self.null_statistic(before_trim, *curve))
                        except Exception:
                            results.append(np.nan)
                for snr in results:
                    run += 1
                    if isinstance(snr, tuple):
                        self.null_parts.append(list(snr))
                        snr = snr[0]
                    if snr is None:
                        failed += 1
                        log_progress("Null searches", run, self.null_runs, failed, snrs, start, previous_disable)
                        continue
                    if np.isfinite(snr):
                        snrs.append(float(snr))
                    else:
                        failed += 1
                    log_progress("Null searches", run, self.null_runs, failed, snrs, start, previous_disable)
                    if self.null_can_stop(snrs, observed_snr):
                        self.null_stopped_early = True
                        stop = True
                        break
                    if self.null_is_clear(snrs, observed_snr):
                        self.null_stopped_clear = True
                        stop = True
                        break
        finally:
            if pool is not None:
                pool.terminate()
                pool.join()
            logging.disable(previous_disable)
        if self.null_stopped_clear:
            logging.info("Null searches stopped after %d of %d: none reaches the observed SNR %.2f and the upper "
                         "false-alarm probability is already below %.2g", len(snrs), self.null_runs, observed_snr,
                         self.null_clear_fap)
        if self.null_stopped_early:
            logging.info("Null searches stopped after %d of %d: %d reach the observed SNR %.2f, so the false-alarm "
                         "probability cannot end below %.2g", len(snrs), self.null_runs,
                         int(np.sum(np.array(snrs) >= observed_snr)), observed_snr, self.null_stop_fap)
        if failed:
            logging.warning("%d/%d null runs failed: too few pseudo-epochs with data, or the search gave no SNR",
                            failed, self.null_runs)
        if snrs:
            logging.info("Null SNR over %d runs: median %.2f, 95th percentile %.2f, largest %.2f", len(snrs),
                         np.median(snrs), np.percentile(snrs, 95), np.max(snrs))
        return snrs

    def null_can_stop(self, snrs, observed_snr, runs=None):
        """Return whether the null searches can stop: the false-alarm probability cannot end below null_stop_fap.

        True after at least MIN_NULL_RUNS nulls when k of them reach the observed SNR and
        (k + 1) / (null_runs + 1) > null_stop_fap, the lowest empirical probability the full null_runs
        could give (see `run_nulls`).
        """
        stop_fap = getattr(self, "null_stop_fap", None)
        if stop_fap is None or observed_snr is None or not np.isfinite(observed_snr) or len(snrs) < MIN_NULL_RUNS:
            return False
        reached = int(np.sum(np.asarray(snrs) >= observed_snr))
        return (reached + 1) / ((self.null_runs if runs is None else runs) + 1) > stop_fap

    def null_is_clear(self, snrs, observed_snr):
        """Return whether the null searches can stop because the signal is clear: the mirror of `null_can_stop`.

        True after at least MIN_CLEAR_NULL_RUNS nulls when none reaches the observed SNR and the upper
        false-alarm probability of the nulls so far (`false_alarm_upper`) is below null_clear_fap,
        which is below fap_threshold. More nulls would refine a probability that is already an
        extrapolation of the Gumbel tail past the largest null, but could not bring it above the
        threshold unless the nulls so far were unrepresentative; the bootstrap upper value of the first
        MIN_CLEAR_NULL_RUNS (= MIN_NULL_RUNS, 20) already allows for that, since fewer nulls give a wider
        bootstrap and a higher upper value. On the 27 real targets with 100 nulls (PLATO and Kepler) a
        stop at 20 happens on 18 and at 30 on 19, and on 150 Gumbel draws near the limit on 70 and 74,
        never changing the verdict of all 100. On a PLATO-like target with 128 transits (search 6 min)
        and SNR 77, it saves 80 of 100 null searches.
        """
        clear_fap = getattr(self, "null_clear_fap", None)
        if clear_fap is None or observed_snr is None or not np.isfinite(observed_snr) \
                or len(snrs) < MIN_CLEAR_NULL_RUNS or np.any(np.asarray(snrs) >= observed_snr):
            return False
        upper, _ = self.false_alarm_upper(observed_snr, snrs)
        return upper is not None and upper < clear_fap

    def false_alarm(self, snr, null_snrs=None):
        """Return (Gumbel, empirical) false-alarm probabilities of an SNR against the null runs.

        The Gumbel distribution, fitted to the null maxima, gives the probability; the empirical
        value (k + 1) / (N + 1) is a check that cannot go below 1 / (N + 1). Both are None with
        fewer than MIN_NULL_RUNS nulls. null_snrs defaults to the pseudo-epoch nulls.
        """
        null_snrs = self.null_snrs if null_snrs is None else null_snrs
        nulls = np.array([value for value in (null_snrs or []) if np.isfinite(value)])
        if len(nulls) < MIN_NULL_RUNS or not np.isfinite(snr):
            if null_snrs:
                logging.warning("Only %d null runs completed, fewer than %d: no false-alarm probability",
                                len(nulls), MIN_NULL_RUNS)
            return None, None
        empirical = float((np.sum(nulls >= snr) + 1) / (len(nulls) + 1))
        try:
            loc, scale = stats.gumbel_r.fit(nulls)
            fap = float(stats.gumbel_r.sf(snr, loc, scale)) if scale > 0 else empirical
        except Exception:
            fap = empirical
        return fap, empirical

    def false_alarm_upper(self, snr, null_snrs=None):
        """Return the FAP_UPPER_PERCENTILE percentile of the Gumbel false-alarm probability over bootstrap
        resamples of the null runs, and whether an Anderson-Darling test rejects the Gumbel fit at 5 %.

        With N nulls the measured probability cannot go below 1 / (N + 1), so a detection at a 0.01 threshold
        with 100 nulls is always the Gumbel tail extrapolated past the largest null. The bootstrap measures how
        much that extrapolation depends on which nulls were drawn, and the detection asks the upper value to be
        below the threshold. The Gumbel (GEV shape 0) is kept rather than a free-shape GEV: the free shape
        fitted to 100 maxima is poorly constrained, and on real nulls it comes out negative (a shorter tail),
        so the Gumbel is the conservative tail. Returns (None, None) without enough nulls. null_snrs
        defaults to the pseudo-epoch nulls.
        """
        null_snrs = self.null_snrs if null_snrs is None else null_snrs
        nulls = np.array([value for value in (null_snrs or []) if np.isfinite(value)])
        if len(nulls) < MIN_NULL_RUNS or not np.isfinite(snr):
            return None, None
        rng = np.random.default_rng(self.null_seed)
        faps = []
        for _ in range(FAP_BOOTSTRAP_SAMPLES):
            sample = rng.choice(nulls, len(nulls))
            try:
                loc, scale = stats.gumbel_r.fit(sample)
                faps.append(float(stats.gumbel_r.sf(snr, loc, scale)) if scale > 0 else np.nan)
            except Exception:
                faps.append(np.nan)
        faps = np.array(faps)
        upper = float(np.percentile(faps[np.isfinite(faps)], FAP_UPPER_PERCENTILE)) if np.any(np.isfinite(faps)) \
            else None
        try:
            test = stats.anderson(nulls, dist='gumbel_r')
            rejected = bool(test.statistic > test.critical_values[list(test.significance_level).index(5.0)])
        except Exception:
            rejected = None
        return upper, rejected

    def assess_false_alarm(self, snr):
        """Set fap, fap_empirical, fap_upper, fap_extrapolated, null_fit_rejected, fap_combined and detected.

        fap_combined is fap_upper joined with the planet-timing check of the moving-moon hypothesis
        (`combined_false_alarm`; fap_upper without one). detected is fap_combined < fap_threshold, so it holds
        whichever nulls the bootstrap draws; all are None without enough null runs.
        """
        self.fap, self.fap_empirical = self.false_alarm(snr)
        if self.fap is None:
            self.fap_upper = self.fap_extrapolated = self.null_fit_rejected = self.detected = None
            self.fap_combined = None
            return
        self.fap_upper, self.null_fit_rejected = self.false_alarm_upper(snr)
        if self.fap_upper is None:
            self.fap_upper = self.fap
        completed = int(np.sum(np.isfinite(np.asarray(self.null_snrs, dtype=float))))
        self.fap_extrapolated = bool(self.fap < 1 / (completed + 1))
        self.fap_combined = self.combined_false_alarm(self.fap_upper)
        self.detected = bool(self.fap_combined < self.fap_threshold)

    def combined_false_alarm(self, fap):
        """The false-alarm probability with the planet-timing check of the moving-moon hypothesis, or fap.

        With a timing check p (`moving_timing_check`), the better of the photometric fap and Fisher's combination
        of fap and p, times 2 for taking the better of two (Bonferroni): a moon the photometry finds alone is kept
        (a light moon barely moves its planet), and the wobble of a heavy one adds its evidence. When the timing
        selected one of several photometric candidates, Fisher's combination uses that candidate's photometric
        value and its weighted timing probability. Without a check (no moving search, fewer epochs) it is fap.
        """
        check = getattr(self, "moving_timing", None)
        if fap is None or not check or check.get("p") is None:
            return fap
        selected = check.get("selected")
        if selected:
            # The hypothesis the timing selects among the photometric candidates: its own photometric value (its
            # SNR against the same nulls, never below the best's) and its weighted timing probability.
            fap_selected = fap
            if selected["index"] > 0 and np.isfinite(selected.get("snr", np.nan)):
                upper, _ = self.false_alarm_upper(float(selected["snr"]))
                fap_selected = max(float(fap), 1.0 if upper is None else float(upper))
            p_time = float(selected["p_weighted"])
        else:
            fap_selected, p_time = float(fap), float(check["p"])
        fisher = float(stats.combine_pvalues([max(fap_selected, 1e-300), p_time], method="fisher").pvalue)
        return float(min(1.0, 2 * min(float(fap), fisher)))

    def run_scrambled_nulls(self, observed_snr):
        """Return the SNR of searches with the moon phases of the epochs scrambled (referee comment M1).

        The pseudo-epoch nulls hold the noise of the target but a perfect planet, so they miss the
        real transit-to-transit changes of the planet signal, which the planet fit leaves in the
        moon window. These searches keep the real, planet-subtracted epochs and only give each
        epoch the moon phase of another one (a random permutation, see `moon_phase_times`): every
        planet residual stays, while the moon positions lose the coherence of an orbit. A signal
        that scrambled phases reproduce does not need a moon. A real moon with small offsets
        (period_constrained False) moves little under the scrambling and is reproduced too, so
        these nulls are conservative there; they vet candidates and do not enter `detected`.

        Same grid, selection and sequential stops (null_stop_fap, null_clear_fap) as the real search, on its own
        prepared light curve, after every real statistic has been measured.

        Parameters
        ----------
        observed_snr : float
            SNR of the real search.

        Returns
        -------
        list of float
            The SNR of each completed scrambled search; empty with fewer than MIN_SCRAMBLE_EPOCHS
            epochs, where few permutations differ.
        """
        self.scramble_stopped_early = False
        self.scramble_stopped_clear = False
        self.scramble_parts = []  # [statistic, template SNR, moving SNR] per scrambled search with moving_moon
        epochs = [float(t0) for t0 in self.bary_t0s]
        if len(epochs) < MIN_SCRAMBLE_EPOCHS:
            logging.warning("No scrambled nulls: %d epochs, fewer than %d, leave too few distinct phase permutations",
                            len(epochs), MIN_SCRAMBLE_EPOCHS)
            return []
        logging.info("Scrambled nulls: up to %d searches on the real epochs with permuted moon phases",
                     self.scramble_runs)
        rng = np.random.default_rng(self.null_seed + 1)
        snrs = []
        previous_disable = logging.root.manager.disable
        start = clock.monotonic()
        logging.disable(logging.WARNING)
        parallel = self.parallel_nulls()
        batch = int(self.cpus) if parallel else 1
        pool = None
        try:
            if parallel:
                pool = Pool(processes=int(self.cpus), initializer=_set_null_worker, initargs=(self, None))
            run, stop = 0, False
            while run < self.scramble_runs and not stop:
                # The permutations are drawn in the serial order; a batch searches them at once.
                maps = []
                for _ in range(min(batch, self.scramble_runs - run)):
                    order = rng.permutation(len(epochs))
                    while np.all(order == np.arange(len(epochs))):
                        order = rng.permutation(len(epochs))
                    maps.append(({epoch: epochs[index] for epoch, index in zip(epochs, order)}, order))
                if pool is not None:
                    results = pool.map(_scramble_worker, maps, chunksize=1)
                else:
                    results = [_scramble_worker_serial(self, item) for item in maps]
                for value in results:
                    run += 1
                    snr = value[0] if isinstance(value, tuple) else value
                    if np.isfinite(snr):
                        snrs.append(float(snr))
                        if isinstance(value, tuple):
                            self.scramble_parts.append([float(v) for v in value])
                    log_progress("Scrambled nulls", run, self.scramble_runs, run - len(snrs), snrs, start,
                                 previous_disable)
                    if self.null_can_stop(snrs, observed_snr, self.scramble_runs):
                        self.scramble_stopped_early = True
                        stop = True
                        break
                    if self.null_is_clear(snrs, observed_snr):
                        self.scramble_stopped_clear = True
                        stop = True
                        break
        finally:
            if pool is not None:
                pool.terminate()
                pool.join()
            self.moon_phase_map = None
            self._search_stack_cache = None
            logging.disable(previous_disable)
        if snrs:
            logging.info("Scrambled-null SNR over %d runs%s: median %.2f, 95th percentile %.2f, largest %.2f",
                         len(snrs), " (stopped early)" if self.scramble_stopped_early
                         else " (stopped, clear)" if self.scramble_stopped_clear else "", np.median(snrs),
                         np.percentile(snrs, 95), np.max(snrs))
        return snrs

    def scrambled_statistic(self, phase_map, order):
        """Detection statistic of one scrambled-phase search: the template SNR, or with moving_moon the tuple
        (statistic = moving SNR, template SNR, moving SNR) as `null_statistic`.

        The template search takes the phases through moon_phase_map; the moving-moon search through its prepared
        curve (moving_prep) with the epochs that set the moon phase permuted by order, the same permutation, so
        the planet columns and the data of every epoch stay and only the moon orbit loses its coherence.
        """
        self.moon_phase_map = phase_map
        self._search_stack_cache = None
        best = None
        try:
            if self.null_runs_templates():
                period_grid, alpha_grid, _, residuals = self.null_grid_search()
                best = self.select_best(period_grid, alpha_grid,
                                        self.snr_matrix(residuals, len(alpha_grid), len(period_grid)))
        finally:
            self.moon_phase_map = None
            self._search_stack_cache = None
        template = np.nan if best is None else float(best[3])
        if not getattr(self, "moving_moon", False):
            return template
        prep = getattr(self, "moving_prep", None)
        moving = None if prep is None else self.moving_scan(scrambled_moving_prep(prep, order))
        moving_snr = np.nan if moving is None else float(moving["snr"])
        return (moving_snr, float(template), moving_snr)

    def assess_scrambled_false_alarm(self, snr):
        """Set scramble_fap, scramble_fap_empirical, scramble_fap_upper and scramble_passed for an SNR.

        scramble_passed is the empirical rank: True when the scrambled searches leave
        scramble_fap_empirical = (k + 1) / (n + 1) below fap_threshold (with 100 runs and 0.01, the real
        SNR above every scrambled one), or when they stopped because the signal is clear; False when a
        scrambled search reaches the real SNR otherwise; None when none does but too few runs completed
        for the rank to reach the threshold. Not the Gumbel upper value: with
        few epochs a scrambled orbit still catches most of a real moon (PLATO, 8 transits: scrambled
        median 0.8 of the real SNR, every one below it), and the bootstrap upper value of that narrow
        tail stays at 0.02-0.07, failing real moons the rank separates (2026-12-04: 41 of 44 real moons
        pass against 30, with the same small-moon false alarms rejected). All stay None without
        scrambled nulls.
        """
        self.scramble_fap, self.scramble_fap_empirical = self.false_alarm(snr, self.scramble_snrs or [])
        if self.scramble_fap is None:
            self.scramble_fap_upper = self.scramble_passed = None
            return
        upper, _ = self.false_alarm_upper(snr, self.scramble_snrs)
        self.scramble_fap_upper = self.scramble_fap if upper is None else upper
        if self.scramble_stopped_clear:
            self.scramble_passed = True
        elif self.scramble_fap_empirical < self.fap_threshold:
            self.scramble_passed = True
        elif not np.any(np.asarray(self.scramble_snrs) >= snr):
            self.scramble_passed = None  # none reached the real SNR, but too few runs for the rank to decide
        else:
            self.scramble_passed = False
