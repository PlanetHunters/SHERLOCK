"""Approximate scoring of the moon grid, used to find the best hypothesis with few exact evaluations.

Every hypothesis of the grid is scored by the joint fit of `split_stacked` (moon window, planet depth, mid-time and
shape corrections) on the same stacked points. Its normal equations are those of the points without a window, the
same for every hypothesis, plus the row and column of the window, which are sums over the points inside it. With the
cumulative sums of each epoch those sums cost two look-ups per epoch, so all hypotheses are scored at a fraction of
the exact cost. Two steps of the exact fit are left out: the upper clipping of each hypothesis, replaced by one clip
of the planet residuals of the whole stack, and the physical bounds of the planet corrections. The approximate SNR
therefore only ranks the hypotheses; the selected hypothesis and its SNR come from the exact fit of the best ranked
ones (`approximate_grid_search`).
"""
import logging
import multiprocessing
from multiprocessing import Pool

import numpy as np

from sherlockpipe.exomoon.joint_fit import _planet_model, _planet_normal_equations

# Worker processes of `approximate_grid_search`: each keeps the search object, set once by the pool initializer.
_APPROXIMATE_WORKER = None


def _set_approximate_worker(search):
    """Pool initializer: keep the search object in the worker process."""
    global _APPROXIMATE_WORKER
    _APPROXIMATE_WORKER = search


def _approximate_worker(search_inputs):
    """Approximate SNRs of a slice of the hypotheses (`ApproximateGrid.approximate_snrs`)."""
    return _APPROXIMATE_WORKER.approximate_snrs(search_inputs)


def _exact_worker(search_input):
    """Exact scores of one hypothesis, in the format of `grid_search` (as search._worker_search)."""
    scores = _APPROXIMATE_WORKER.search(search_input)
    return tuple(scores) + (tuple(getattr(_APPROXIMATE_WORKER, "last_planet_bounds_active", ())),)


class ApproximateGrid:
    """Approximate ranking of the moon hypotheses and the grid search built on it."""

    # Grids with at least this many hypotheses split the approximate ranking among the CPUs (by period); smaller
    # grids take a few seconds in one process, less than the cost of the split.
    APPROXIMATE_PARALLEL_MIN = 50000

    def approximate_parallel(self):
        """True when `approximate_grid_search` can use a pool of self.cpus processes: more than one CPU and not
        inside a worker process (the parallel nulls already use one process per search)."""
        cpus = getattr(self, "cpus", 1) or 1
        return bool(cpus > 1 and not multiprocessing.current_process().daemon)

    @staticmethod
    def period_chunks(search_inputs, count):
        """Split the hypotheses into about count consecutive slices that do not cut a period."""
        starts = [0] + [index for index in range(1, len(search_inputs))
                        if search_inputs[index].moon_period != search_inputs[index - 1].moon_period]
        target = max(1, len(search_inputs) // max(1, count))
        chunks, first = [], 0
        for start in starts[1:]:
            if start - first >= target:
                chunks.append((first, start))
                first = start
        chunks.append((first, len(search_inputs)))
        return chunks

    def approximate_clip(self, stack):
        """Return the points of the stack that the upper clip removes from the planet fit without a moon window.

        The exact fit clips each hypothesis after its own planet fit (`split_stacked`); here the clip is done once,
        on the residuals of the planet terms fitted without a window, with the same 3 sigma upper clip in units of
        each point's error. Flares and other high points are then out of every window.
        """
        n_columns = stack["n_columns"]
        flux = stack["flux"]
        if n_columns > 2:
            keep = [column for column in range(n_columns) if column != 1]
            normal, right = stack["normal"], stack["right"]
            coefficients = np.zeros(n_columns)
            coefficients[keep] = np.linalg.lstsq(normal[np.ix_(keep, keep)], right[keep], rcond=None)[0]
            # The planet terms only, as split_stacked subtracts them: no constant and no window.
            coefficients[:2] = 0.0
            outside = np.zeros(len(flux), dtype=np.bool_)
            flux = flux - _planet_model(stack["terms"][0], outside, *stack["terms"][1:], coefficients)
        return self.upper_clip((flux - 1) * stack["root_weights"])

    def approximate_snrs(self, search_inputs):
        """Return an approximate SNR of each hypothesis, to rank them, or None when it cannot be computed.

        The value is the moon amplitude of the unconstrained joint fit over its standard error, with the upper clip
        of `approximate_clip` and without the noise scale of the exact SNR (a factor common to all hypotheses). The
        hypotheses of one period are solved together. None without the stacked planet columns (no planet fit with
        the moon), where the exact search is used.
        """
        if len(search_inputs) == 0:
            return None
        extra = self.search_planet_depth_column()
        if extra is None:
            return None
        stack = self.search_stack(search_inputs[0], extra)
        if stack is None:
            return None
        kept = ~self.approximate_clip(stack)
        time, flux, weights, slot = stack["time"][kept], stack["flux"][kept], stack["weights"][kept], stack["slot"][kept]
        terms = stack["terms"]
        terms = (terms[0][kept], terms[1][kept], terms[2][kept], terms[3][kept], *terms[4:])
        epoch_index, depth_column, t0_column, shapes, shape_columns, depth_lookup, depth_shared, t0_lookup = terms
        n_columns = stack["n_columns"]
        if n_columns > 2:
            normal, right = _planet_normal_equations(
                np.ascontiguousarray(epoch_index), np.zeros(len(flux), dtype=np.bool_),
                np.ascontiguousarray(depth_column), np.ascontiguousarray(t0_column), np.ascontiguousarray(shapes),
                shape_columns, depth_lookup, depth_shared, t0_lookup, np.ascontiguousarray(weights),
                np.ascontiguousarray(flux), n_columns)
        else:
            normal = np.array([[np.sum(weights), 0.0], [0.0, 0.0]])
            right = np.array([np.sum(weights * flux), 0.0])
        others = [column for column in range(n_columns) if column != 1]
        position = {column: index for index, column in enumerate(others)}
        epochs = stack["epochs"]
        # Per epoch, sorted by time: the cumulative sums of the weight, the weighted flux, the point count and the
        # weighted planet columns the window row needs (each point has its own epoch index, -1 away from the
        # transit, as in _point_terms).
        per_epoch = []
        for slot_index in range(len(epochs)):
            points = np.flatnonzero(slot == slot_index)
            points = points[np.argsort(time[points], kind="stable")]
            point_epochs = epoch_index[points]
            epoch = int(point_epochs.max()) if np.any(point_epochs >= 0) else -1
            own = point_epochs == epoch if epoch >= 0 else np.zeros(len(points), dtype=bool)
            columns, values = [0], [np.ones(len(points))]
            depth = depth_shared if depth_shared >= 0 else (depth_lookup[epoch] if epoch >= 0 else -1)
            if depth >= 0:
                columns.append(int(depth))
                values.append(depth_column[points] * (own if depth_shared < 0 else point_epochs >= 0))
            for term in range(len(shape_columns)):
                if shape_columns[term] >= 0:
                    columns.append(int(shape_columns[term]))
                    values.append(shapes[points, term])
            mid_time = t0_lookup[epoch] if epoch >= 0 else -1
            if mid_time >= 0:
                columns.append(int(mid_time))
                values.append(t0_column[points] * own)
            point_weights = weights[points]
            cumulative = np.vstack([np.r_[0.0, np.cumsum(point_weights * value)] for value in values])
            per_epoch.append((time[points], np.r_[0.0, np.cumsum(point_weights)],
                              np.r_[0.0, np.cumsum(point_weights * flux[points])], np.arange(len(points) + 1),
                              [position[column] for column in columns], cumulative))
        total_count = len(flux)
        phase_epochs = stack["phase_epochs"]
        motion = getattr(self, "moon_motion", False)
        snrs = np.full(len(search_inputs), np.nan)
        start = 0
        while start < len(search_inputs):
            period = search_inputs[start].moon_period
            stop = start + 1
            while stop < len(search_inputs) and search_inputs[stop].moon_period == period:
                stop += 1
            group = search_inputs[start:stop]
            half = group[0].half_moon_transit_duration
            tau = self.compute_moon_ts(0.0, group[0].half_moon_orbit_transit_duration, half)
            alphas = np.array([search_input.moon_alpha for search_input in group])
            base = (((phase_epochs - self.planet_t0) % period) / period) * 2 * np.pi
            phases = (alphas[:, None] + base[None, :]).ravel()
            if motion:
                # As moon_crossing_offsets, for every phase of this period at once.
                omega = 2 * np.pi / period
                count = len(phases)
                levels = np.repeat([0.0, -half, half], count)
                all_phases = np.tile(phases, 3)
                picks = np.repeat(["nearest", "first", "last"], count)
                roots = self.solve_moon_offset(all_phases, tau, omega, levels, picks,
                                               guess=levels + tau * np.cos(all_phases + omega * levels))
                first, last = roots[count:2 * count], roots[2 * count:]
                centres = 0.5 * (first + last)
                widths = 0.5 * (last - first) if half > 0 else np.full(count, half)
            else:
                centres = np.cos(phases) * tau
                widths = np.full(len(phases), half)
            centres = centres.reshape(len(group), len(epochs)) + epochs[None, :]
            widths = widths.reshape(len(group), len(epochs))
            row = np.zeros((len(group), len(others)))
            inside_weight = np.zeros(len(group))
            inside_flux = np.zeros(len(group))
            inside_count = np.zeros(len(group), dtype=np.int64)
            for slot_index, (epoch_time, weight_sum, flux_sum, count_sum, columns, cumulative) in enumerate(per_epoch):
                low = np.searchsorted(epoch_time, centres[:, slot_index] - widths[:, slot_index], side="left")
                high = np.searchsorted(epoch_time, centres[:, slot_index] + widths[:, slot_index], side="right")
                inside_weight += weight_sum[high] - weight_sum[low]
                inside_flux += flux_sum[high] - flux_sum[low]
                inside_count += count_sum[high] - count_sum[low]
                row[:, columns] += (cumulative[:, high] - cumulative[:, low]).T
            systems = np.broadcast_to(normal, (len(group), n_columns, n_columns)).copy()
            systems[:, 1, others] = row
            systems[:, others, 1] = row
            systems[:, 1, 1] = inside_weight
            sides = np.zeros((len(group), n_columns, 2))
            sides[:, :, 0] = right
            sides[:, 1, 0] = inside_flux
            sides[:, 1, 1] = 1.0
            try:
                solutions = np.linalg.solve(systems, sides)
            except np.linalg.LinAlgError:
                solutions = np.array([np.linalg.lstsq(system, side, rcond=None)[0]
                                      for system, side in zip(systems, sides)])
            amplitude, variance = solutions[:, 1, 0], solutions[:, 1, 1]
            valid = (inside_count > 0) & (total_count - inside_count >= 2) & (variance > 0)
            with np.errstate(invalid="ignore", divide="ignore"):
                snrs[start:stop] = np.where(valid, -amplitude / np.sqrt(np.where(variance > 0, variance, 1.0)), np.nan)
            start = stop
        return snrs

    def approximate_grid_search(self, progress=False):
        """`grid_search` with the exact fit only on the hypotheses the approximate SNR ranks first.

        The approximate SNR (`approximate_snrs`) ranks every hypothesis of the grid; the approximate_exact best
        ranked are scored exactly, and so are all the evaluated phases of the period of the best exact one, which
        the phase refinement of `select_best` uses. grid_evaluated marks the exactly scored cells, so `select_best`
        picks among them: the selected hypothesis and its SNR are those of the full search whenever its best
        hypothesis is among them. The other cells keep the approximate SNR, scaled to the exact ones by their median
        ratio, for the spectra, and no residual gain. Without the stacked planet columns the full grid is scored.

        Returns
        -------
        tuple
            As `grid_search`.
        """
        period_grid, alpha_grid, search_inputs, phase_counts = self.grid_hypotheses()
        pool = None
        try:
            if self.approximate_parallel():
                pool = Pool(processes=int(self.cpus), initializer=_set_approximate_worker, initargs=(self,))
            if pool is not None and len(search_inputs) >= self.APPROXIMATE_PARALLEL_MIN:
                chunks = self.period_chunks(search_inputs, 4 * int(self.cpus))
                parts = pool.map(_approximate_worker, [search_inputs[first:last] for first, last in chunks],
                                 chunksize=1)
                approximate = None if any(part is None for part in parts) else np.concatenate(parts)
            else:
                approximate = self.approximate_snrs(search_inputs)
            if approximate is None or not np.any(np.isfinite(approximate)):
                logging.info("Approximate grid not available here (no stacked planet columns or no scored "
                             "hypothesis): every hypothesis is scored exactly")
                if pool is not None:
                    pool.terminate()
                    pool.join()
                    pool = None
                return self.evaluate_hypotheses(period_grid, alpha_grid, search_inputs, phase_counts, progress)
            ranked = np.argsort(-np.where(np.isfinite(approximate), approximate, -np.inf), kind="stable")
            exact = {}

            def score(indices):
                pending = [int(index) for index in indices if int(index) not in exact]
                if pool is not None and len(pending) > 1:
                    results = pool.map(_exact_worker, [search_inputs[index] for index in pending], chunksize=1)
                else:
                    results = []
                    for index in pending:
                        scores = self.search(search_inputs[index])
                        results.append(tuple(scores) + (tuple(getattr(self, "last_planet_bounds_active", ())),))
                exact.update(zip(pending, results))

            score(ranked[:max(1, int(self.approximate_exact))])
            finite = [index for index in exact if np.isfinite(exact[index][3])]
            if finite:
                best = max(finite, key=lambda index: exact[index][3])
                period = search_inputs[best].moon_period
                score([index for index, search_input in enumerate(search_inputs) if search_input.moon_period == period])
        finally:
            if pool is not None:
                pool.terminate()
                pool.join()
        computed = np.zeros(len(search_inputs), dtype=bool)
        computed[list(exact)] = True
        ratios = [exact[index][3] / approximate[index] for index in exact
                  if np.isfinite(exact[index][3]) and np.isfinite(approximate[index]) and approximate[index] > 0]
        scale = float(np.median(ratios)) if ratios else np.nan
        all_residuals = [exact[index] if computed[index] else
                         (self.MAX_RESIDUAL, self.MAX_RESIDUAL, self.min_radius, float(approximate[index] * scale),
                          False, ()) for index in range(len(search_inputs))]
        self.approximate_info = {"hypotheses": len(search_inputs), "exact": int(computed.sum()),
                                 "exact_ranked": int(min(len(search_inputs), max(1, int(self.approximate_exact)))),
                                 "scale": scale}
        if phase_counts is not None:
            search_inputs, all_residuals, evaluated = self.fill_phase_subsets(len(alpha_grid), phase_counts,
                                                                             search_inputs, all_residuals)
            _, flags, _ = self.fill_phase_subsets(len(alpha_grid), phase_counts, list(computed), list(computed))
            self.grid_evaluated = evaluated & np.asarray(flags, dtype=bool).reshape(len(phase_counts),
                                                                                      len(alpha_grid)).T
        else:
            self.grid_evaluated = computed.reshape(len(period_grid), len(alpha_grid)).T.copy()
        return period_grid, alpha_grid, search_inputs, all_residuals
