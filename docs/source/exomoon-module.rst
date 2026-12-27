=============================================
Exomoon search (EMLS)
=============================================

The ``emls`` module searches for the transit signature of a moon around a candidate found by SHERLOCK. EMLS, the
exomoon least-squares search, takes the light curve of the candidate, subtracts (or masks) the planet transit in every
epoch, and follows a moon through all the transits together: for every moon period and orbital phase it predicts where the
moon is in each epoch and fits one moon depth and one planet wobble to all of them. ``pandoramoon`` is used only to inject
moons in tests.

What the search does:

- It fits the planet first (from the fit of the candidate when ``fit_[N]`` exists, from the fold of the transits
  otherwise) and measures the planet timing of every epoch, so that the moon windows follow the planet timing variations.
- It evaluates the moon hypotheses in all the epochs together and keeps the best signal-to-noise ratio (SNR) at every period.
- It calibrates the false-alarm probability (FAP) of the best SNR with searches on pseudo-epochs, windows of the light curve
  away from the transits (the *null* searches).
- It vets the best hypothesis with searches on the real transits whose moon phases are permuted between epochs (the
  *scrambled* searches, ``scramble_passed`` in the results).
- It searches prograde and retrograde moons. With one observation per orbit of the planet the data cannot tell a moon period
  from its sampling and mirror aliases, so the results list the aliases of the selected period with their SNR
  (``alias_family``).

The search needs one CPU core: a whole search with its 100 null searches takes about 10 s to 80 s on a current desktop core,
depending on the light curve. More cores share the null searches. The null and scrambled searches rank all the hypotheses
with a fast approximate score and return the exact score of the best ones; the search of the real transits scores every
hypothesis exactly.

Usage
-----

Run it from the results directory of the target, or give it with ``--object_dir``. The candidate has to exist in the
``candidates.csv`` of the search:

.. code-block:: bash

   # A moon search around candidate 3, masking the transits of candidates 1, 2 and 4
   python3 -m sherlockpipe.emls --candidate 3 --exposure_time auto --mask_candidates 1 2 4

   # More null searches to confirm a candidate (see below)
   python3 -m sherlockpipe.emls --candidate 3 --exposure_time auto --null_runs 1000 --cpus 8

The inputs are read from the results directory: ``candidates.csv``, ``params_star.csv`` and, by default, ``lc_0.csv``,
the light curve before the SHERLOCK detrending, which EMLS detrends itself keeping the planet and the moon out of the
trend. Use ``--curve N`` to start from the detrended curve ``lc_N.csv`` instead, or ``--lc_file`` for your own csv
(``time, flux, flux_err``). If the fit of the candidate exists it is used; ``--no_fit`` ignores it.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Option
     - Meaning
   * - ``--candidate N`` (required)
     - Candidate to search moons around (1-based).
   * - ``--mask_candidates 1 2``
     - Candidates whose transits are masked before the search.
   * - ``--planet_mass``
     - Planet mass in Earth masses. If omitted it is forecast from the radius (Chen and Kipping 2017).
   * - ``--min_moon_radius``, ``--max_moon_radius``
     - Moon radii searched, in Earth radii. Defaults: planet radius / 20 and / 2.
   * - ``--max_moon_density`` [5.5]
     - Maximum moon density in g/cm3, for the Roche limit.
   * - ``--subtract_mode`` [subtract]
     - ``subtract`` or ``mask`` the planet transit.
   * - ``--exposure_time`` (required)
     - How long each point integrates: ``auto`` (the median point spacing, for Kepler or TESS data), ``none`` (points evaluated
       at their time stamps, as in some simulations) or the seconds. A wrong exposure leaves a planet residual that can pass as
       a moon.
   * - ``--ttv_prior_minutes``
     - Timing variation allowed around the ephemeris in the prior on the time of every transit. By default the largest planet
       variation a searched moon can cause; 0 removes the prior.
   * - ``--null_runs`` [100]
     - Null searches that calibrate the FAP. 0 skips them. With N nulls a probability below 1/(N+1) is an extrapolation of
       the tail of the null distribution, so with the default 100 a FAP at the 0.01 threshold is always extrapolated. Use about
       1000 to confirm a candidate.
   * - ``--fap_threshold`` [0.01]
     - FAP below which the best hypothesis is a detection. The 95th percentile of the FAP over bootstrap resamples of the nulls
       must be below it too.
   * - ``--null_stop_fap`` [0.1]
     - Stops the null searches once the FAP cannot end below this value. 0 runs all of them.
   * - ``--null_clear_fap`` [0.001]
     - Stops the null and scrambled searches once the signal is clear: none of at least 20 reaches the observed SNR and the
       upper FAP is below this value. 0 runs all of them.
   * - ``--scramble_runs`` [100], ``--scramble_trigger_fap`` [0.1]
     - Scrambled-phase searches, run when the FAP is below the trigger. 0 skips them.
   * - ``--detrend_window``, ``--detrend_mask`` [auto]
     - Biweight window in days of the EMLS detrending (default: 3 planet durations) and what it masks:
       ``moon_window``, ``planet``, ``none`` or ``auto``.
   * - ``--impact_param``, ``--fix_impact_param``
     - Planet impact parameter to use instead of the fit, and whether to keep it fixed in the planet fold fit.
   * - ``--exclude_epochs``
     - Mid-times of planet transits to leave out, for example one cut by a data edge.
   * - ``--moving_device`` {cpu,gpu,auto} [cpu]
     - Where the search of the real transits runs. The GPU needs ``numba-cuda`` and saves little time, because the null searches
       run on the CPU either way.
   * - ``--no_figures``
     - Draws no figure and writes no report; the results are the same.
   * - ``--cpus``
     - Processes of the search. By default all the CPUs but one.

Results
-------

The results are written to ``emls_<candidate>`` in the results directory: the plots, ``emls.log`` and
``emls_results.json`` with the inputs, where each one came from, and the results. The run is written to
``emls_<candidate>.partial`` and replaces a previous result only when it ends well; a failed run leaves its log, with the
error, in the partial directory. The main entries of ``emls_results.json``:

- ``best_period``, ``best_alpha``, ``best_radius``, ``max_snr``: the selected hypothesis (period in days, phase in radians, radius
  in Earth radii).
- ``fap`` (and its bounds) and ``detected``: the false-alarm probability of the best SNR and whether it passes the threshold.
- ``alias_family``: the sampling and mirror aliases of the selected period, each one with its SNR below the best one. A moon
  period whose alias has almost the same SNR cannot be told apart from the selected one with these data.
- the epochs used, dropped or flagged, the planet shape check and the timing of every epoch.

An EMLS detection is a screening result, not a discovery: read the log for the FAP and for the checks, repeat it with more
null searches and look at the per-epoch plots before calling anything a moon candidate.

Catalog search
--------------

``python3 -m sherlockpipe.exomoon --catalog kois`` (or ``tois``) runs the search over the planets of the catalogs that pass
the dynamical filters (for the KOIs, only those confirmed today), in order of the expected SNR of a 1 Earth radius moon. It is a
long run: it searches every target in turn, with the set-up of the validation runs. ``--help`` answers at once and lists the
options; an option that does not exist is refused (it used to be ignored).

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Option
     - Meaning
   * - ``--catalog`` {kois,tois} [tois]
     - Catalog whose planets are searched. The KOIs are the planets confirmed today.
   * - ``--refresh_confirmed``
     - Download again the table of confirmed Kepler planets that decides which KOIs are searched.
   * - ``--min_teff`` [5000], ``--max_teff`` [6500]
     - Range of the stellar effective temperature, in K.
   * - ``--min_period`` [70]
     - Shortest planet period, in days.
   * - ``--max_targets``
     - Stop after this many targets, taken in order of the expected SNR (default: all).

API Reference
-------------

.. autosummary::
   :toctree: _autosummary
   :template: custom-module-template.rst
   :recursive:

   sherlockpipe.emls
   sherlockpipe.exomoon
