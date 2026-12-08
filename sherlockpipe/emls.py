"""Command line entrypoint for the EMLS exomoon search on a SHERLOCK results directory.

Example: ``python -m sherlockpipe.emls --candidate 3 --mask_candidates 1 2 4``
"""
from argparse import ArgumentParser, ArgumentTypeError

from sherlockpipe.exomoon.run import run_emls


def exposure_time_argument(value):
    """--exposure_time: 'auto', 'none' or a number of seconds (see run_emls)."""
    if value.lower() in ("auto", "none"):
        return value.lower()
    try:
        return float(value)
    except ValueError:
        raise ArgumentTypeError(f"--exposure_time must be 'auto', 'none' or seconds, got {value!r}")


def parse_args(argv=None):
    ap = ArgumentParser(description='Exomoon search (EMLS) around a SHERLOCK candidate')
    ap.add_argument('--object_dir', help="The SHERLOCK results directory. Defaults to the current one.",
                    required=False)
    ap.add_argument('--candidate', type=int, required=True, help="The candidate number to search moons around.")
    ap.add_argument('--mask_candidates', type=int, nargs='+', default=None,
                    help="Candidate numbers whose transits are masked before the search.")
    ap.add_argument('--planet_mass', type=float, default=None,
                    help="Planet mass in Earth masses. Forecast from the radius (Chen & Kipping 2017) if omitted.")
    ap.add_argument('--min_moon_radius', type=float, default=None,
                    help="Smallest moon radius in Earth radii. Default: planet radius / 20.")
    ap.add_argument('--max_moon_radius', type=float, default=None,
                    help="Largest moon radius in Earth radii. Default: planet radius / 2.")
    ap.add_argument('--period_grid_size', type=int, default=10000,
                    help="Number of moon periods searched with --fixed_grid.")
    ap.add_argument('--fixed_grid', action='store_true',
                    help="Search period_grid_size log-spaced periods x 25 phases instead of the grid set by the "
                         "physical scenario of the target.")
    ap.add_argument('--grid_tolerance', type=float, default=0.25,
                    help="Largest moon shift, as a fraction of the moon transit duration, that the nearest point of "
                         "the adaptive grid may leave.")
    ap.add_argument('--radius_grid_size', type=int, default=20, help="Number of moon radius templates.")
    ap.add_argument('--curve', type=int, default=None,
                    help="SHERLOCK curve number (lc_<curve>.csv), used as is unless 0. Default: lc_0.csv, the curve "
                         "before SHERLOCK detrending, detrended by EMLS with the moon windows masked.")
    ap.add_argument('--lc_file', default=None, help="Light curve CSV (time, flux, flux_err). Overrides --curve.")
    ap.add_argument('--no_fit', dest='use_fit', action='store_false',
                    help="Ignore the fit_[n] results even if they exist.")
    ap.add_argument('--exposure_time', type=exposure_time_argument, required=True,
                    help="Required: how long each point integrates. 'auto': the median point spacing of the light "
                         "curve, for mission data whose exposure spans the cadence (Kepler, TESS); 'none': an "
                         "instantaneous model, for curves evaluated at their time stamps (e.g. simulations injected "
                         "with Pandora's default supersampling_factor = 1); or the exposure in seconds. The planet "
                         "model, the moon templates and the null curves are averaged over it; a wrong exposure leaves "
                         "a planet residual that can pass as a moon.")
    ap.add_argument('--max_moon_density', type=float, default=5.5, help="Maximum moon density in g/cm3.")
    ap.add_argument('--subtract_mode', choices=['subtract', 'mask'], default='subtract',
                    help="Whether the planet transit is subtracted or masked.")
    ap.add_argument('--ttv_prior_minutes', type=float, default=None,
                    help="Timing variation in minutes allowed around the ephemeris in the per-transit t0 prior, "
                         "on top of the ephemeris uncertainty at that transit. Default: the largest planet TTV a searched "
                         "moon can cause. 0 removes the prior.")
    ap.add_argument('--null_runs', type=int, default=100,
                    help="Searches on pseudo-epochs away from the transits that calibrate the false-alarm "
                         "probability of the SNR. 0 skips them. With N nulls a probability below 1/(N+1) is the "
                         "Gumbel tail extrapolated past the largest null, so the default 100 always extrapolates "
                         "at the 0.01 threshold; use about 1000 to confirm a candidate.")
    ap.add_argument('--fap_threshold', type=float, default=0.01,
                    help="False-alarm probability below which the best hypothesis is a detection; the 95th percentile "
                         "of the false-alarm probability over bootstrap resamples of the nulls must be below it.")
    ap.add_argument('--null_stop_fap', type=float, default=0.1,
                    help="Stop the null searches once the false-alarm probability cannot end below this value, "
                         "because enough nulls already reach the observed SNR; it must be above --fap_threshold. "
                         "0 runs all --null_runs.")
    ap.add_argument('--scramble_runs', type=int, default=100,
                    help="Searches on the real transits with the moon phases permuted between epochs, run when the "
                         "false-alarm probability is below --scramble_trigger_fap. They keep the real planet "
                         "residuals and vet the best hypothesis (scramble_passed); they do not change detected. "
                         "0 skips them.")
    ap.add_argument('--scramble_trigger_fap', type=float, default=0.1,
                    help="Run the scrambled-phase nulls only below this false-alarm probability; 0 runs them always.")
    ap.add_argument('--detrend_window', type=float, default=None,
                    help="Biweight window in days for the EMLS detrending of lc_0.csv. Default: 3 planet durations.")
    ap.add_argument('--detrend_mask', default='auto', choices=['auto', 'moon_window', 'planet', 'none'],
                    help="What the EMLS detrending masks: the whole moon window of every epoch (moon_window), only "
                         "the planet transit (planet), or nothing with the planet model divided out (none). auto "
                         "takes planet when the moon window is more than twice the biweight window.")
    ap.add_argument('--impact_param', type=float, default=None,
                    help="Planet impact parameter to use instead of the fit; the inclination follows from it.")
    ap.add_argument('--fix_impact_param', action='store_true',
                    help="Keep the impact parameter in the planet fold fit instead of fitting it.")
    ap.add_argument('--cpus', type=int, default=None, help="The number of CPU cores to be used.")
    ap.add_argument('--null_clear_fap', type=float, default=1e-3,
                    help="Stop the null and scrambled searches once the signal is clear: none of at least 20 reaches "
                         "the observed SNR and the upper false-alarm probability is below this value. 0 runs them all.")
    ap.add_argument('--exact_nulls', action='store_true',
                    help="Score every hypothesis of every null and scrambled search exactly. By default the nulls use "
                         "the approximate grid: all hypotheses ranked by an approximate joint fit, the best ranked "
                         "ones scored exactly (same maximum SNR whenever the exact best is among them).")
    ap.add_argument('--approximate_search', action='store_true',
                    help="Use the approximate grid in the real search too (the selected hypothesis and its SNR stay "
                         "exact; the spectra are approximate outside the exactly scored cells). Default: every "
                         "hypothesis of the real search scored exactly.")
    ap.add_argument('--approximate_exact', type=int, default=50,
                    help="Best ranked hypotheses the approximate grid scores exactly, default 50.")
    ap.add_argument('--no_figures', action='store_true',
                    help="Fast mode: draw no figure and write no report (same results and emls_results.json).")
    ap.add_argument('--exclude_epochs', type=float, nargs='+', default=None,
                    help="Mid-times (days, light-curve time) of planet transits to leave out, for example one cut by "
                         "a data edge; each epoch and the points nearest to it are removed before the search.")
    return ap.parse_args(argv)


if __name__ == '__main__':
    args = parse_args()
    run_emls(args.object_dir, args.candidate, args.mask_candidates, args.planet_mass, args.min_moon_radius,
             args.max_moon_radius, args.period_grid_size, args.radius_grid_size, args.cpus, args.curve, args.lc_file,
             args.use_fit, args.max_moon_density, args.subtract_mode, args.exposure_time, args.ttv_prior_minutes,
             args.null_runs, args.fap_threshold, args.detrend_window, args.detrend_mask, args.impact_param,
             args.fix_impact_param, args.null_stop_fap or None, args.scramble_runs,
             args.scramble_trigger_fap or None, adaptive_grid=False if args.fixed_grid else None,
             grid_tolerance=args.grid_tolerance, exclude_epochs=args.exclude_epochs,
             null_clear_fap=args.null_clear_fap or None, approximate_nulls=not args.exact_nulls,
             approximate_search=args.approximate_search, approximate_exact=args.approximate_exact,
             figures=not args.no_figures)
