import numpy as np
import foldedleastsquares as tls
from foldedleastsquares.core import search_period
from foldedleastsquares.stats import spectra
from foldedleastsquares.validate import validate_args

from lcbuilder.star.starinfo import StarInfo

from sherlockpipe.search.TlsSearcher import TlsSearcher
from sherlockpipe.search.transitresult import TransitResult


class GtlsSearcher(TlsSearcher):
    """
    TLS search with the period scan on the GPU (the pinned PyPI ``gputls`` distribution).

    The GPU only computes the chi2 of every trial period, which is the expensive part. The winning period is then
    refitted with ``foldedleastsquares`` and every statistic (SDE, FAP, transit times, depths, odd/even mismatch,
    model curves) is computed by the same code as the CPU search.
    """

    def search(self, sherlock_target, time, lc, star_info: StarInfo, transits_min_count: int,
               run_results, report, cadence, period_grid, detrend_source_period) -> TransitResult:
        if sherlock_target.search_engine != "gpu":
            raise ValueError("GTLS is only available for SEARCH_ENGINE='gpu'.")
        if sherlock_target.custom_transit_template is not None:
            raise ValueError("GTLS does not support custom transit templates.")

        try:
            from gputls import gtls
        except ModuleNotFoundError as error:
            if error.name == "gputls":
                raise ImportError(
                    "SEARCH_ENGINE='gpu' requires gputls==2.2.7. "
                    "Install it with 'python -m pip install gputls==2.2.7'."
                ) from error
            if error.name == "cupy":
                raise ImportError(
                    "SEARCH_ENGINE='gpu' requires CuPy. Install a CuPy build "
                    "matching the CUDA version available to this environment."
                ) from error
            raise

        template = self._template(sherlock_target.fit_method)
        periods = np.sort(np.asarray(period_grid, dtype=float))
        if periods.size == 0:
            raise ValueError("GTLS requires a non-empty period grid.")

        # Options with the same name and meaning in gputls and foldedleastsquares
        search_args = {
            "period_min": sherlock_target.period_min,
            "period_max": sherlock_target.period_max,
            "n_transits_min": transits_min_count,
            "T0_fit_margin": sherlock_target.t0_fit_margin,
            "oversampling_factor": sherlock_target.oversampling,
            "duration_grid_step": sherlock_target.duration_grid_step,
            "transit_template": template,
            "R_star": star_info.radius,
            "R_star_min": star_info.radius_min,
            "R_star_max": star_info.radius_max,
            "M_star": star_info.mass,
            "M_star_min": star_info.mass_min,
            "M_star_max": star_info.mass_max,
        }
        if star_info.ld_coefficients is not None:
            search_args["u"] = star_info.ld_coefficients

        # foldedleastsquares cleans the data and resolves the template parameters; the GPU searches the same points
        model = tls.transitleastsquares(time, lc)
        model, _ = validate_args(model, {**search_args, "period_grid": periods, "show_progress_bar": False})

        power_args = {**search_args, "periods": periods, "GPUDeviceID": sherlock_target.gpu_device_id,
                      "bar_location": 0}
        # No dy: both libraries rescale a given one to mean 1, which changes the chi2 scale the SDE depends on
        gpu_results = gtls(t=model.t, y=model.y, verbose=False).power(**power_args)
        # As in foldedleastsquares, no period can be worse than a flat line, whose chi2 is the number of points. The SDE
        # counts the periods below that level, so without this limit it differs from the CPU one
        chi2 = np.minimum(np.asarray(np.ma.getdata(gpu_results.chi2), dtype=float), len(model.y))

        results = self._tls_results(model, periods, chi2)
        return self._build_transit_result(power_args, results, time, cadence, run_results, report,
                                          detrend_source_period)

    @staticmethod
    def _tls_results(model, periods, chi2):
        """
        Builds the ``foldedleastsquares`` results object from a chi2 spectrum computed elsewhere.

        Parameters
        ----------
        model : foldedleastsquares.transitleastsquares
            The search object, with its arguments already validated.
        periods : numpy.ndarray
            Trial periods in ascending order.
        chi2 : numpy.ndarray
            Lowest chi2 of every trial period.
        """
        generator = model.transit_template_generators[model.transit_template]
        durations = generator.duration_grid(periods, shortest=1 / len(model.t), log_step=model.duration_grid_step)
        maxwidth_in_samples = int(np.max(durations) * np.size(model.y))
        maxwidth_in_samples += maxwidth_in_samples % 2
        lc_cache_overview, lc_arr = generator.get_cache(
            period_grid=periods, durations=durations, maxwidth_in_samples=maxwidth_in_samples, per=model.per,
            rp=model.rp, a=model.a, inc=model.inc, ecc=model.ecc, w=model.w, u=model.u, limb_dark=model.limb_dark)
        chi2_baseline = len(model.y)
        no_transits_were_fit = len(chi2) > 1 and np.max(chi2) == np.min(chi2)
        best_period = periods[0] if no_transits_were_fit else \
            periods[np.argmax(spectra(chi2, model.oversampling_factor, chi2_baseline)[2])]
        # Duration and depth of the winning period. (foldedleastsquares.power takes the duration from the period with the
        # lowest chi2, which is not always the winning one when no signal stands out)
        _, _, best_row, depth = search_period(
            generator, best_period, t=model.t, y=model.y, dy=model.dy, transit_depth_min=model.transit_depth_min,
            R_star_min=model.R_star_min, R_star_max=model.R_star_max, M_star_min=model.M_star_min,
            M_star_max=model.M_star_max, lc_arr=lc_arr, lc_cache_overview=lc_cache_overview,
            T0_fit_margin=model.T0_fit_margin)
        chi2red = chi2 / (len(model.t) - 4)
        return generator.calculate_results(
            no_transits_were_fit, chi2, chi2red, np.min(chi2), np.min(chi2red), periods,
            np.full(len(periods), depth), model, lc_arr, best_row, periods, durations,
            lc_cache_overview["duration"][best_row], maxwidth_in_samples, chi2_baseline)

    @staticmethod
    def _template(fit_method):
        if fit_method in ("default", "box", "grazing"):
            return fit_method
        raise ValueError("GTLS supports only the default, box, and grazing templates.")
