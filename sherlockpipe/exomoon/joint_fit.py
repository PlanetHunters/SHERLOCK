"""The joint fit of each moon hypothesis: the moon window with the planet depth, mid-time
and shape corrections, on the stacked epochs.
"""
import logging
from numba import njit
import numpy as np
from scipy.optimize import linprog


@njit(cache=True)
def _point_terms(point, epoch, inside, depth_column, t0_column, shapes, shape_columns, depth_lookup, depth_shared,
                 t0_lookup, columns, values):
    """Fill the non-zero (column, value) pairs of one point of the `planet_fit` design; return how many."""
    columns[0], values[0] = 0, 1.0
    columns[1], values[1] = 1, 1.0 if inside[point] else 0.0
    count = 2
    index = epoch[point]
    column = depth_shared if depth_shared >= 0 else (depth_lookup[index] if index >= 0 else -1)
    if column >= 0:
        columns[count], values[count] = column, depth_column[point]
        count += 1
    for term in range(shape_columns.shape[0]):
        if shape_columns[term] >= 0:
            columns[count], values[count] = shape_columns[term], shapes[point, term]
            count += 1
    column = t0_lookup[index] if index >= 0 else -1
    if column >= 0:
        columns[count], values[count] = column, t0_column[point]
        count += 1
    return count


@njit(cache=True)
def _planet_normal_equations(epoch, inside, depth_column, t0_column, shapes, shape_columns, depth_lookup,
                             depth_shared, t0_lookup, weights, flux, n_columns):
    """Return (D^T W D, D^T W f) of the `planet_fit` design, summed over each point's non-zero columns."""
    normal = np.zeros((n_columns, n_columns))
    right = np.zeros(n_columns)
    columns = np.empty(4 + shape_columns.shape[0], dtype=np.int64)
    values = np.empty(4 + shape_columns.shape[0])
    for point in range(epoch.shape[0]):
        count = _point_terms(point, epoch, inside, depth_column, t0_column, shapes, shape_columns, depth_lookup,
                             depth_shared, t0_lookup, columns, values)
        weight = weights[point]
        for first in range(count):
            weighted = values[first] * weight
            right[columns[first]] += weighted * flux[point]
            for second in range(count):
                normal[columns[first], columns[second]] += weighted * values[second]
    return normal, right


@njit(cache=True)
def _window_cross_terms(selection, epoch, inside, depth_column, t0_column, shapes, shape_columns, depth_lookup,
                        depth_shared, t0_lookup, weights, flux, n_columns):
    """Return the moon-window row and column (index 1) of D^T W D and D^T W f for the selected points.

    Added to the normal equations of the same points without the window, they give the
    equations with these points inside it.
    """
    normal = np.zeros((n_columns, n_columns))
    right = np.zeros(n_columns)
    columns = np.empty(4 + shape_columns.shape[0], dtype=np.int64)
    values = np.empty(4 + shape_columns.shape[0])
    for position in range(selection.shape[0]):
        point = selection[position]
        count = _point_terms(point, epoch, inside, depth_column, t0_column, shapes, shape_columns, depth_lookup,
                             depth_shared, t0_lookup, columns, values)
        weight = weights[point]
        normal[1, 1] += weight
        right[1] += weight * flux[point]
        for term in range(count):
            if columns[term] != 1:
                normal[1, columns[term]] += weight * values[term]
                normal[columns[term], 1] += weight * values[term]
    return normal, right


@njit(cache=True)
def _planet_model(epoch, inside, depth_column, t0_column, shapes, shape_columns, depth_lookup, depth_shared,
                  t0_lookup, coefficients):
    """Return the planet terms of the `planet_fit` design times their coefficients (columns 2 and up)."""
    model = np.zeros(epoch.shape[0])
    columns = np.empty(4 + shape_columns.shape[0], dtype=np.int64)
    values = np.empty(4 + shape_columns.shape[0])
    for point in range(epoch.shape[0]):
        count = _point_terms(point, epoch, inside, depth_column, t0_column, shapes, shape_columns, depth_lookup,
                             depth_shared, t0_lookup, columns, values)
        for term in range(2, count):
            model[point] += values[term] * coefficients[columns[term]]
    return model


class JointPlanetFit:
    """The joint fit of each moon hypothesis: the moon window with the planet depth, mid-time
    and shape corrections, on the stacked epochs.
    """

    # Planet shape terms fitted with each moon, one coefficient shared by all epochs (see planet_fit).
    PLANET_SHAPE_TERMS = ("impact_squared", "u1", "u2")
    # Largest change of b^2 the first-order geometry column covers (a change of b of 0.1 at b = 0.5).
    MAX_LINEAR_IMPACT_SQUARED_CORRECTION = 0.1

    def search_planet_depth_column(self):
        """Return the planet columns that `split_scenarios` stacks with the flux, or None.

        It is one array per point: the depth derivative, the mid-time derivative and the epoch
        index (the last two zero and -1 without the mid-time fit), when they match the light curve
        being searched.
        """
        column = self.planet_depth_column
        if column is None or self.time is None or len(column) != len(self.time):
            return None
        t0_column, epoch_index = self.planet_t0_column, self.planet_epoch_index
        if t0_column is None or len(t0_column) != len(self.time):
            t0_column, epoch_index = np.zeros(len(column)), np.full(len(column), -1)
        elif not self.fit_planet_t0:
            # The epoch index still places the per-epoch depth corrections.
            t0_column = np.zeros(len(column))
        shape = self.planet_shape_columns
        if not self.fit_planet_shape or shape is None or len(shape) != len(self.time):
            shape = np.zeros((len(column), len(self.PLANET_SHAPE_TERMS)))
        # Every hypothesis searches the same curve, so the stacked columns are built once per set
        # of inputs (the arrays are replaced, never changed in place, when the curve or the
        # planet model changes).
        key = (id(self.time), len(self.time), id(column), id(self.planet_t0_column), id(self.planet_epoch_index),
               id(self.planet_shape_columns), self.fit_planet_t0, self.fit_planet_shape)
        cached = getattr(self, "_search_columns_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        columns = np.column_stack((column, t0_column, epoch_index, shape))
        self._search_columns_cache = (key, columns)
        return columns

    @classmethod
    def planet_fit(cls, flux, inside, planet_columns, epoch_depth=False, flux_err=None, bounds=None):
        """Fit the moon window together with the planet corrections, on the stacked epochs.

        The stacked points are fitted with a constant, the moon window (1 inside, 0 outside), one
        planet depth correction shared by all epochs and one mid-time shift per epoch. The moon
        window is one template in the frame of the moon, the stacking of the search. The planet
        terms are the derivatives of the subtracted planet model, in the frame of the planet: the
        depth with respect to all epochs at once, the mid-time with respect to the points of its
        own epoch only. They separate from the moon because it sits at a different place of the
        planet transit in each epoch. A moon inside the transit deepens the fold fit by its mean
        depth and pulls each epoch's mid-time fit towards it; the subtraction then leaves both
        errors behind, and these terms return them. With epoch_depth the depth correction is one
        per epoch instead of one shared by all, for transits whose depth changes between epochs;
        a moon still separates from it because it covers a different part of each transit.

        Parameters
        ----------
        flux : numpy.ndarray
            Stacked flux.
        inside : numpy.ndarray of bool
            Points inside the moon window.
        planet_columns : numpy.ndarray, shape (n, 3)
            Depth derivative, mid-time derivative and epoch index of each point (see
            `search_planet_depth_column`).
        epoch_depth : bool, optional
            Fit one depth correction per epoch instead of one shared by all, default False.
        flux_err : numpy.ndarray, optional
            Flux errors. The fit is then weighted by their inverse variance, and the inflation
            compares with the weighted difference of means; equal errors give the unweighted fit.
        bounds : dict, optional
            Keep the depth and shape corrections physical (see `planet_correction_bounds` and
            `solve_planet_normal`); default None, unconstrained.

        Returns
        -------
        dict
            "model": the planet correction at each point, to subtract from the flux; "depth": the
            depth correction in flux units (negative when the subtracted planet was too deep);
            "t0_shifts": {epoch index: mid-time correction in days}; "epoch_depths": {epoch index:
            depth correction}, empty without epoch_depth, where "depth" is their mean; "inflation":
            the factor by which the planet terms widen the moon-depth uncertainty against the plain
            difference of means; with bounds, "bounds_active": the constraints held at the bound.
        """
        flux = np.asarray(flux, dtype=float)
        n_points, n_inside = len(flux), int(np.sum(inside))
        unchanged = {"model": np.zeros(n_points), "depth": 0.0, "t0_shifts": {}, "epoch_depths": {}, "shape": {},
                     "inflation": 1.0}
        if n_inside == 0 or n_points - n_inside < 2:
            return unchanged
        names, n_columns, terms = cls.planet_design(planet_columns, epoch_depth)
        if n_columns == 2:
            return unchanged
        weights = cls.point_weights(flux_err, n_points)
        inside = np.ascontiguousarray(inside, dtype=np.bool_)
        normal, right = _planet_normal_equations(terms[0], inside, *terms[1:], np.ascontiguousarray(weights),
                                                 flux, n_columns)
        solved = cls.solve_planet_normal(normal, right, names, n_columns, float(np.sum(weights[inside])),
                                         float(np.sum(weights[~inside])), bounds=bounds)
        if solved is None:
            return unchanged
        fit, planet_coefficients = solved
        fit["model"] = _planet_model(terms[0], inside, *terms[1:], planet_coefficients)
        return fit

    @classmethod
    def planet_design(cls, planet_columns, epoch_depth=False):
        """Return (names, n_columns, terms) of the `planet_fit` design for these planet columns.

        The design has a constant, the moon window and the planet terms. Each per-epoch term is
        zero outside its epoch, so each point has at most 4 + len(PLANET_SHAPE_TERMS) non-zero
        columns, and the normal equations are summed over those (`_planet_normal_equations`):
        the same sums as the dense product at a fraction of its cost. terms holds, in the order
        the numba kernels take them around the moon window: the epoch index, then (depth column,
        t0 column, shape columns, shape column indices, per-epoch depth column indices, shared
        depth column index, per-epoch t0 column indices).
        """
        n_points = len(planet_columns)
        depth_column, t0_column, epoch = planet_columns[:, 0], planet_columns[:, 1], planet_columns[:, 2].astype(int)
        names, n_columns = [], 2
        lookup_size = int(max(np.max(epoch), 0)) + 1 if n_points else 1
        depth_lookup = np.full(lookup_size, -1, dtype=np.int64)
        depth_shared = -1
        depth_epochs = np.unique(epoch[(epoch >= 0) & (depth_column != 0)]) if epoch_depth else []
        if len(depth_epochs) > 0:
            for index in depth_epochs:
                depth_lookup[index] = n_columns
                n_columns += 1
                names.append(("depth", int(index)))
        elif np.any(depth_column != 0):
            depth_shared = n_columns
            n_columns += 1
            names.append("depth")
        n_shapes = len(cls.PLANET_SHAPE_TERMS)
        shapes = np.zeros((n_points, n_shapes))
        shape_columns = np.full(n_shapes, -1, dtype=np.int64)
        for offset, shape_name in enumerate(cls.PLANET_SHAPE_TERMS):
            if planet_columns.shape[1] > 3 + offset and np.any(planet_columns[:, 3 + offset] != 0):
                shapes[:, offset] = planet_columns[:, 3 + offset]
                shape_columns[offset] = n_columns
                n_columns += 1
                names.append(shape_name)
        t0_lookup = np.full(lookup_size, -1, dtype=np.int64)
        for index in np.unique(epoch[(epoch >= 0) & (t0_column != 0)]):
            t0_lookup[index] = n_columns
            n_columns += 1
            names.append(int(index))
        terms = (np.ascontiguousarray(epoch, dtype=np.int64), np.ascontiguousarray(depth_column, dtype=float),
                 np.ascontiguousarray(t0_column, dtype=float), shapes, shape_columns, depth_lookup, depth_shared,
                 t0_lookup)
        return names, n_columns, terms

    @classmethod
    def solve_planet_normal(cls, normal, right, names, n_columns, inside_weight, outside_weight, bounds=None):
        """Solve the `planet_fit` normal equations; return (fit without "model", coefficients) or None.

        A term the stacked points cannot tell from the others (an epoch with only a few points,
        for example) is dropped rather than fitted; None when only the constant and the moon
        window are left. coefficients holds the planet term of every design column (zero for
        the constant, the window and the dropped terms).

        With bounds (see `planet_correction_bounds`), the planet depth and shape corrections are
        kept in the physical region of `planet_constraints`. The fit is the least-squares solution
        first; only when it leaves the region is the constrained least squares solved, exactly
        (`constrained_planet_solution`). The constant and the moon window are never constrained,
        so the moon amplitude keeps its sign freedom, and it is still the weighted difference of
        means of the corrected flux in and out of the window (the gradient in those two
        coefficients stays zero at the constrained optimum).

        The inflation is the moon-amplitude uncertainty over that of a plain difference of means:
        the planet terms widen it to sqrt((N^-1)_11), the free-fit value, also when a bound is
        active (bounds["free_inflation"], the default). A bound changes the corrections, not how
        well the data tell the moon from the planet: when the moon window falls on the planet
        transit (the shortest moon periods), the moon and planet-depth columns are nearly the same
        and the free inflation is large; a bound that holds the planet depth at zero would, with
        the constrained covariance, drop that degeneracy and let the moon take the whole planet
        transit at a high SNR (found in the null searches of KOI-1792, SNR 12-27 against 1-2
        unbounded, 2026-11-24). With bounds["free_inflation"] False (the emls-paper-v2/v3 model),
        the active constraints A_W x = b_W are treated as equalities, the covariance of the
        coefficients is N^-1 - N^-1 A_W^T (A_W N^-1 A_W^T)^-1 A_W N^-1, and the inflation uses its
        (1, 1) element. It is never below 1, since holding every planet term fixed leaves the
        plain difference of means. "bounds_active" lists the constraints held at the bound.
        """
        keep = list(range(n_columns))
        if np.linalg.matrix_rank(normal) < n_columns:
            keep = [0, 1]
            for column_index in range(2, n_columns):
                trial = keep + [column_index]
                if np.linalg.matrix_rank(normal[np.ix_(trial, trial)]) == len(keep) + 1:
                    keep.append(column_index)
            names = [names[i - 2] for i in keep[2:]]
            if len(keep) == 2:
                return None
            normal, right = normal[np.ix_(keep, keep)], right[keep]
        normal_inverse = np.linalg.inv(normal)
        coefficients = normal_inverse @ right
        moon_variance = normal_inverse[1, 1]
        bounds_active = []
        if bounds is not None:
            labels, matrix, limits = cls.planet_constraints(names, bounds)
            if len(labels) and np.any(matrix @ coefficients > limits):
                coefficients, active = cls.constrained_planet_solution(normal_inverse, coefficients, matrix, limits)
                if active and not bounds.get("free_inflation", True):
                    held = normal_inverse @ matrix[active].T
                    moon_variance = moon_variance - held[1] @ np.linalg.solve(matrix[active] @ held, held[1])
                if active:
                    bounds_active = [labels[index] for index in active]
        planet_coefficients = np.zeros(n_columns)
        planet_coefficients[np.asarray(keep[2:], dtype=np.int64)] = coefficients[2:]
        fitted = dict(zip(names, coefficients[2:]))
        inflation = float(np.sqrt(moon_variance / (1 / inside_weight + 1 / outside_weight)))
        shape = {name: float(fitted.pop(name)) for name in cls.PLANET_SHAPE_TERMS if name in fitted}
        epoch_depths = {name[1]: float(fitted.pop(name)) for name in list(fitted) if isinstance(name, tuple)}
        depth = float(np.mean(list(epoch_depths.values()))) if epoch_depths else float(fitted.pop("depth", 0.0))
        fit = {"depth": depth, "t0_shifts": {name: float(value) for name, value in fitted.items()},
               "epoch_depths": epoch_depths, "shape": shape, "inflation": inflation}
        if bounds is not None:
            fit["bounds_active"] = bounds_active
        return fit, planet_coefficients

    @classmethod
    def planet_constraints(cls, names, bounds):
        """Return (labels, A, b): the physical region A x <= b of the joint-fit coefficients x.

        x holds the constant, the moon window and the planet terms in the order of names (the
        layout `solve_planet_normal` solves). The coefficients are changes of the subtracted
        planet: of its depth k^2 (per epoch or shared), of b^2 and of the quadratic limb darkening
        u1, u2 (see `planet_shape_derivatives`). After the change:

        - limb darkening in the physical region of the quadratic law, u1 >= 0, u1 + u2 <= 1 and
          u1 + 2 u2 >= 0 (Kipping 2013, MNRAS 435, 2152: positive intensity everywhere on the
          disk, decreasing towards the limb);
        - 0 <= b^2 <= max_impact_squared (see `planet_correction_bounds`);
        - every planet depth >= 0, no negative planet.

        The mid-time shifts are not constrained. A constraint whose terms are not in the design
        (shape fit off, or a dropped column) applies with that correction at zero; one with none
        of its terms is left out.
        """
        n = len(names) + 2
        position = {name: index + 2 for index, name in enumerate(names)}
        u1, u2 = bounds["u1"], bounds["u2"]
        rows = [("u1>=0", {"u1": -1.0}, u1),
                ("u1+u2<=1", {"u1": 1.0, "u2": 1.0}, 1.0 - u1 - u2),
                ("u1+2u2>=0", {"u1": -1.0, "u2": -2.0}, u1 + 2 * u2),
                ("b2>=0", {"impact_squared": -1.0}, bounds["impact_squared"]),
                ("b2<=%.4g" % bounds["max_impact_squared"], {"impact_squared": 1.0},
                 bounds["max_impact_squared"] - bounds["impact_squared"])]
        for name in names:
            if name == "depth":
                rows.append(("depth>=0", {name: -1.0}, bounds["depth"]))
            elif isinstance(name, tuple) and name[0] == "depth":
                rows.append(("depth>=0 (epoch %d)" % name[1], {name: -1.0}, bounds["depth"]))
        labels, matrix, limits = [], [], []
        for label, terms, limit in rows:
            row = np.zeros(n)
            for name, value in terms.items():
                if name in position:
                    row[position[name]] = value
            if np.any(row != 0):
                labels.append(label)
                matrix.append(row)
                limits.append(float(limit))
        return labels, np.asarray(matrix, dtype=float).reshape(len(labels), n), np.asarray(limits, dtype=float)

    @classmethod
    def constrained_planet_solution(cls, normal_inverse, unconstrained, matrix, limits):
        """Return (x, active): the exact minimum of the least squares subject to matrix x <= limits.

        The objective is the chi-squared of the joint fit, 1/2 x^T N x - x^T r up to a constant,
        whose unconstrained minimum is `unconstrained` = N^-1 r. It is strictly convex and the
        region is a polyhedron, so the minimum is unique and a primal active-set method finds it
        in a finite number of steps (Nocedal & Wright 2006, Algorithm 16.3). The minimum with a
        working set W of constraints held as equalities is
        x_W = x* - N^-1 A_W^T (A_W N^-1 A_W^T)^-1 (A_W x* - b_W), with multipliers
        (A_W N^-1 A_W^T)^-1 (A_W x* - b_W); it stops when x_W is feasible and every multiplier
        is non-negative (the KKT conditions). Every step is a small solve on the few constrained
        terms with the inverse already computed, so there is no tolerance or iteration of the
        solution itself, and it is deterministic. It starts from a feasible point: x* with every
        correction at zero when the subtracted planet is physical, else the centre of the region
        (`feasible_planet_start`). active lists the constraints held at the bound, in the order
        they were added.
        """
        n_constraints = len(limits)
        projected = normal_inverse @ matrix.T
        reduced = matrix @ projected
        start = cls.feasible_planet_start(unconstrained, matrix, limits)
        if start is None:
            logging.debug("The physical region of the planet corrections is empty for the kept columns; "
                          "the joint fit is left unconstrained")
            return unconstrained, []
        point, working = start, []
        scale = np.maximum(np.abs(limits), np.abs(matrix) @ np.abs(unconstrained)) + 1e-300
        for _ in range(10 * n_constraints + 20):
            if working:
                multipliers = np.linalg.solve(reduced[np.ix_(working, working)],
                                              matrix[working] @ unconstrained - limits[working])
                target = unconstrained - projected[:, working] @ multipliers
            else:
                multipliers, target = np.zeros(0), unconstrained
            step = target - point
            change = matrix @ step
            slack = np.maximum(limits - matrix @ point, 0.0)
            fraction, blocking = 1.0, None
            for index in range(n_constraints):
                if index not in working and change[index] > 1e-14 * scale[index]:
                    ratio = slack[index] / change[index]
                    if ratio < fraction:
                        fraction, blocking = ratio, index
            if blocking is not None:
                point = point + fraction * step
                working.append(blocking)
                continue
            point = target
            if len(working) == 0:
                break
            weakest = int(np.argmin(multipliers))
            if multipliers[weakest] >= -1e-12 * np.max(np.abs(multipliers)):
                break
            del working[weakest]
        else:
            logging.warning("The constrained planet correction did not converge in %d steps; the last feasible "
                            "point is kept", 10 * n_constraints + 20)
        return point, working

    @staticmethod
    def feasible_planet_start(unconstrained, matrix, limits):
        """Return a point that meets matrix x <= limits, or None when there is none.

        It is the unconstrained solution with every constrained term at zero (the subtracted planet
        unchanged) when that is feasible, which it is whenever the subtracted planet is physical.
        Otherwise the constrained terms are set to the centre of the region (the most interior
        point, a small linear programme), the others kept.
        """
        constrained = np.flatnonzero(np.any(matrix != 0, axis=0))
        start = np.array(unconstrained, dtype=float)
        start[constrained] = 0.0
        if np.all(matrix @ start <= limits):
            return start
        sub = matrix[:, constrained]
        norms = np.linalg.norm(sub, axis=1)
        # maximise t subject to sub y + |row| t <= limits, 0 <= t <= 1.
        result = linprog(np.r_[np.zeros(len(constrained)), -1.0], A_ub=np.column_stack((sub, norms)),
                         b_ub=limits, bounds=[(None, None)] * len(constrained) + [(0.0, 1.0)], method="highs")
        if not result.success:
            return None
        start[constrained] = result.x[:-1]
        if not np.all(matrix @ start <= limits + 1e-12 * (1 + np.abs(limits))):
            return None
        return start

    def planet_correction_bounds(self):
        """Return the reference of the physical region of the planet corrections, or None when it is off.

        {"u1", "u2": the limb darkening of the subtracted planet; "impact_squared": its b^2;
        "max_impact_squared": the largest corrected b^2; "depth": its k^2; "free_inflation": the
        `free_fit_inflation` option (see `solve_planet_normal`)}, all from `null_planet_params`, the
        model the derivative columns are taken at.

        The largest b^2 is (1 + k)^2, the last one with a transit, when the subtracted planet is
        grazing (b > 1 - k), and (1 - k)^2 otherwise: the b^2 column is the first-order change of a
        full transit, and a full transit becoming grazing loses its second and third contacts and
        its flat bottom, a change of shape no linear term in b^2 follows. A grazing solution would
        need the fold fit itself. No narrower range is imposed: within the full-transit regime the
        b^2 derivative changes smoothly, and a correction beyond its first-order range is flagged
        by planet_shape_correction_large (MAX_LINEAR_IMPACT_SQUARED_CORRECTION) instead.
        """
        if not getattr(self, "physical_planet_bounds", True):
            return None
        params = self.null_planet_params()
        k = float(params.rp)
        impact = float(self.impact_parameter(params.a, params.inc, params.ecc, params.w))
        grazing = impact > 1 - k
        return {"u1": float(params.u[0]), "u2": float(params.u[1]), "impact_squared": impact ** 2,
                "max_impact_squared": (1 + k) ** 2 if grazing else (1 - k) ** 2, "depth": k ** 2,
                "grazing": bool(grazing), "free_inflation": bool(getattr(self, "free_fit_inflation", True))}

    @classmethod
    def planet_correction(cls, fit, columns):
        """Return the planet correction of a `planet_fit` result on the columns of `search_planet_depth_column`."""
        if fit["epoch_depths"]:
            correction = np.zeros(len(columns))
            for index, value in fit["epoch_depths"].items():
                correction = correction + np.where(columns[:, 2] == index, value * columns[:, 0], 0.0)
        else:
            correction = fit["depth"] * columns[:, 0]
        for index, shift in fit["t0_shifts"].items():
            correction = correction + np.where(columns[:, 2] == index, shift * columns[:, 1], 0.0)
        for offset, name in enumerate(cls.PLANET_SHAPE_TERMS):
            if columns.shape[1] > 3 + offset:
                correction = correction + fit["shape"].get(name, 0.0) * columns[:, 3 + offset]
        return correction

    @classmethod
    def planet_depth_fit(cls, it_flux, oot_flux, it_column, oot_column, it_err=None, oot_err=None):
        """Fit the moon-window depth together with one planet depth correction, on the stacked epochs.

        The stacked points are fitted with a constant, the moon window (1 inside, 0 outside) and
        the planet depth column, the derivative of the subtracted planet model with respect to its
        depth placed at each epoch's own mid-time. The moon window is one template in the frame of
        the moon, the stacking of the search; the planet column is one depth change shared by all
        epochs, in the frame of the planet. They separate because the moon sits at a different
        place of the planet transit in each epoch. A moon inside the transit in most epochs deepens
        the fold fit by its mean depth, and the subtraction then leaves that depth back where the
        moon is absent; the shared correction returns it, so the moon is measured whole.

        Returns
        -------
        tuple
            (it_flux, oot_flux, correction, inflation): the fluxes with the planet correction
            removed, so their window depth is the fitted moon depth; the depth correction in flux
            units (negative when the subtracted planet was too deep); and the factor by which the
            planet column widens the moon-depth uncertainty against the plain difference of means.
            Without a usable column the fluxes come back unchanged, with correction 0 and
            inflation 1.
        """
        n_it = len(it_flux)
        column = np.concatenate((it_column, oot_column))
        columns = np.column_stack((column, np.zeros(len(column)), np.full(len(column), -1)))
        inside = np.concatenate((np.ones(n_it, dtype=bool), np.zeros(len(oot_flux), dtype=bool)))
        errors = None if it_err is None or oot_err is None else np.concatenate((it_err, oot_err))
        fit = cls.planet_fit(np.concatenate((it_flux, oot_flux)), inside, columns, flux_err=errors)
        return (it_flux - fit["model"][:n_it], oot_flux - fit["model"][n_it:], fit["depth"], fit["inflation"])
