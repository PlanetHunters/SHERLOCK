# Changelog

## Unreleased

### Fixed

- `lcbuilder` 1.0.1: `INITIAL_OIS_MASK` no longer erases the flux errors, and `AUTO_DETREND_ENABLED` only finds a
  periodicity when the amplitude of the peak is above 800 ppm and it is significant.
- The test of the automatic detrend uses a star that varies (AU Mic). It expected a periodicity of 8.50 days in TOI-270,
  whose peak of 83 ppm the earlier `lcbuilder` reported by mistake.
- `tkmatrix` 1.0.2, `exoml` 1.7.1 and `dearwatson` 3.0.1, which require the same `lcbuilder`.

### Changed

- The mass-radius forecast (`system_stability/mr_forecast.py`, used by the stability analysis and the exomoon search) takes
  the median of each of the 12 hyperparameters of Chen & Kipping (2017) instead of sampling their posterior. Masses differ
  by a few per cent, within their uncertainties of 50 % or more. The 89 MB `fitting_parameters.h5` is gone: the package
  weighed 93 MB and did not fit in the quota of PyPI.
- `tkmatrix` 1.0.1.


### Breaking

- The transit search is upstream `transitleastsquares` 2.5.2 instead of the `foldedleastsquares` fork, and `wotan` is 2.1.6.
  SHERLOCK now needs `dearwatson` 3.0.0, `exoml` 1.7.0, `lcbuilder` 1.0.0 and `tkmatrix` 1.0.0.
- The GPU search (GTLS) is gone: `SEARCH_ENGINE` is ignored with a warning and `GPU_DEVICE_ID` has no effect. The GPU of the
  Bayesian fit stays.
- `FIT_METHOD: tailed` and `CUSTOM_TRANSIT_TEMPLATE` stop with an error: TLS has the `default`, `grazing` and `box` models.
  `SherlockTarget` no longer takes `custom_transit_template`, `search_engine` or `gpu_device_id`.
- TLS does not try periods longer than half of the time span of the light curve.
- The duration of every TLS signal is now measured on the folded light curve (a trapezoid with free duration, ingress,
  centre and depth, `search/transit_shape.py`), and the depths, odd/even mismatch, transit count, S/N and in-transit mask
  follow it. TLS 2 alone gives durations that are too long for grazing transits and on coarse period grids, which dilutes
  the depth.
- The exomoon search keeps its own trend, the biweight of `wotan` 1.9 with which it was validated, now written out in
  `exomoon/biweight.py`; `wotan` 2 would differ at the 1e-6 level. Against `wotan` 1.9, 205225 points of 60 synthetic light
  curves differ at most in the last bit.

### Fixed

- Process pools no longer hang after parallel `numba` code: the `workqueue` threading layer is selected.
- The workers of a pool run the `numba` kernels (`wotan`, TLS) with one thread: each of them used every core of the
  machine, whatever `CPU_CORES` said.

### Added

- Search report: `<object_id>_search.pdf` (A4 landscape) in the execution directory, with a table of the signal that every Run
  selected and then the Run sheet of each, one per page. It is written again after every Run, so an interrupted search has it,
  and `python -m sherlockpipe.search.search_report <execution_dir>` makes it for an existing execution. A failure in it is
  logged and never stops the search.
- `python3 -m sherlockpipe.ir --properties matrix.yaml`: injection and recovery with MATRIX. It runs `tkmatrix`, now installed
  with SHERLOCK (`tkmatrix==1.0.0`), as it is: the same options, its own properties file and the same results.
- `python3 -m sherlockpipe.fit --gpu`: the noise estimation and the nested sampling of the fit (main, odd and even) on an NVIDIA GPU, off by default. It
  needs CuPy, as the GPU searches do, and `alexfitter==1.2.25`. It is refused with `--mcmc`; without CuPy or a GPU the command
  stops before it deletes the previous fit. The TTV fit (`ttvs.py`) stays on the CPU. On TIC 224298134
  (73,083 points, 19,710 of them in the fit) the whole command goes from 48.4 minutes with 7 cores of a busy machine to 19.5 with an
  RTX 5060 Ti shared with another job: the noise estimation from 13 to 1 and the three samplings from 19.6 to 4.8. What is left is
  mostly figures. The medians agree within 0.18 of their error, and log Z of five GPU runs of the main fit was 96896.3 to 96896.9
  (96896.4 on the CPU).

### Fixed

- `BEST_SIGNAL_ALGORITHM: 'quorum-snr'` multiplied `border_score` by `zero_epsilon` (`1e-6`) instead of adding it, scaling every SNR down by `1e-6` so searches always stopped after run 1.
- `TlsSearcher` divided `depth_err` by all predicted epochs across the time baseline (including epochs inside multi-year gaps with `NaN` depth), underestimating `depth_err` by 15–20x on separated TESS sectors. It now divides by the number of transits with data.
- `MIN_TRANSITS_COUNT` had no effect because `Sherlock.__run_object` passed `1` hard-coded to `LcbuilderHelper.calculate_period_grid` and TLS ignores `n_transits_min` when a `period_grid` is supplied. It now passes `min_transits_count`.
- Known-OI matching (`Sherlock.__find_matching_oi`) folded `abs(epoch - oi_epoch) % P` to `[0, P)` instead of `[-P/2, P/2]` (missing half of all matching TOIs/KOIs when the detected epoch fell slightly before the catalogue epoch) and only read `Epoch (BJD)`, missing CTOIs whose epoch is in `Transit Epoch (BJD)`.
- K2 OI loading (`OisManager.update_epic_csvs`) misspelled `epic_hostname` as `epic_hosname` (leaving `Object Id` missing for every K2 target) and multiplied `pl_trandep` (in percent) by `1e6` instead of `1e4` (100x too large in ppm).
- `TlsSearcher` crashed with `IndexError`/`TypeError` when TLS returned a no-transit-fit result (scalar `NaN` in `model_folded_model` and `transit_depths`), and `AverageSpectrumSignalSelector` re-searched a two-element period grid `[period, period + 1e-6]` without updating `result.fap` or `result.per_err` from the averaged spectrum.
- Bayesian fit prior on $\cos i$ (`Fitter.fill_candidate_params`) was hard-coded to `uniform 0.0 0.06`, excluding grazing and high-impact-parameter orbits for short-period planets ($P \lesssim 6\ \mathrm{d}$ around a Sun-like star). The upper bound now scales with `(R_* + R_p) / a` (doubled when fitting eccentricity, capped at `1.0`).
- `--properties` YAML loading in `sherlockpipe.vet`, `sherlockpipe.fit`, and `sherlockpipe.tidal` called `DataFrame.append` (removed in pandas 2), and `sherlockpipe.fit` also looked up `user_properties["planet"]` (instead of `"planets"`) and passed 2 arguments to 6-argument `HabitabilityCalculator.calculate_semi_major_axis`.
- `BlsSearcher` included masked `NaN` points in `it_flux`/`oot_flux` (yielding `NaN` SNR on runs after a masked transit) and computed `rp_rs` as `(depth * R_star**2)**2` instead of `sqrt(depth / 1000)`.
- `Sherlock.__detrend` built the detrending window grid with `np.arange(wl_min, wl_max, (wl_max - wl_min) / detrends_number)`, which could produce `detrends_number + 1` windows due to floating-point rounding. It now uses `np.linspace(..., endpoint=False)`.
- The catalogs of objects of interest (TOIs, CTOIs, KOIs, K2) were overwritten before the answer of the service was checked, so an
  error page replaced the good copy in `.sherlockpipe/` and the next search that used it failed. Now the answer must be the expected
  table; otherwise the previous copy is kept, and without one the other catalogs are loaded.
- The release runs a failed network test again, twice at most, as the nightly tests did.
- Exomoon detrending: the docstring of `resolved_detrend_mask` gives the costs of the two masks measured with the current code on
  Kepler-1514 b (whole window: 3.4 times more variability on the moon-transit time scale; planet only: 34-42 % of a moon outside the
  mask absorbed by the biweight), instead of November numbers. No change in behaviour.
- Target info report: a tall picture (the high RMS mask plot can be) did not fit in a page and the whole report was not
  written. No picture is now wider or taller than a page.
- Target info report: the pixel light curves of each sector were drawn 8.3 cm wide, three to a row, and could not be read.
  Each sector now has a page of its own, as wide as the page.
- **The single-transit search (`python -m sherlockpipe.moriarty`) could reject a clean transit because of scattered light hours away from it.**
  The background was measured in a wide window whose baseline a ramp could bend. It is now measured within two durations of the
  event (`exoml==1.6.4`, `dearwatson==2.5.4`). On the known transits of the calibration, those lost to the background veto go
  from 0.87 to 0.58 per cent.
- **GPU searches (`SEARCH_ENGINE: 'gpu'`) reported wrong statistics.** Every per-transit depth was the mean of all the
  transits (a periodic mask), epochs without data counted as transits, the odd/even mismatch was always about 0, the
  per-transit depths were flux levels instead of ppt, the depth error was too small by about the square root of the number
  of transits and the FAP was NaN. The GPU now only scans the periods; the best one is refitted with
  `foldedleastsquares` and the statistics are computed by the same code as in the CPU search. `gputls` goes from 0.6.1,
  which ignored the stellar radius and mass for the durations, lost precision on long light curves and gave more false
  alarms than the CPU search, to 2.2.7.
- **`INITIAL_OIS_MASK` did not mask the CTOIs** (their epoch is in `Transit Epoch (BJD)`, read as missing) and passed objects
  without a period, epoch or duration on to the mask. `Sherlock.ois_transit_masks` reads either epoch column, skips those
  objects and epochs that are not a time of the mission, and logs them. The KOIs and K2 objects were masked 2167 d off by
  `LcbuilderHelper.correct_epoch` (BTJD instead of BKJD); that is fixed in `lcbuilder` 0.28.1, which SHERLOCK gets through
  `exoml==1.6.2`.
- **The EMLS catalog driver (`python -m sherlockpipe.exomoon`) failed on every target since `lcbuilder` 0.27.0** (August 2026). It
  passed `eleanor_corr_flux` to `LcBuilder.build_object_info`, which dropped it when Eleanor support was removed; the `TypeError`
  was caught per cadence and reported as "No light curve for ...", so a whole catalog run ended without a single search and
  without an error. The tests did not see it because they replaced `LcBuilder` with a mock that accepts any arguments: they now
  use `create_autospec(LcBuilder)`, which refuses what the real class refuses, and a test reads the calls of the driver against the
  real signatures.
- `python -m sherlockpipe.exomoon --help` answers at once and lists the options (it ignored `--help` and started processing the
  catalog). The options are parsed with `argparse`: an option that does not exist is refused instead of ignored, and
  `--catalog` accepts `kois` or `tois`. The documentation smoke test no longer needs a known exception for this command.

### Changed

- `dearwatson==2.5.3` and `exoml==1.6.3`, which bring `lcbuilder==0.28.2` and `foldedleastsquares==1.1.15`: the same search
  results, with the work after the period search (final epoch fit, pink noise, data cleaning) much faster. It matters most
  for GPU searches.
- **MORIARTY names the events on the transits of the run's signals without masking them.** Every row of `candidates.csv`
  not given with `--candidates` is matched against the events (known-transit rule of the search, ephemeris of `fit_[N]` when
  it exists): an event on one of their transits gets the signal number in the new column `sherlock_signal` of `events.csv`
  and is listed apart with the known transits in the report ("SHERLOCK signal N (not masked)"). The search itself runs on
  the whole light curve, without the gaps that masking leaves; before, an event on a transit of a signal of the run was
  reported as a new single transit unless the signal was masked with `--candidates`.
- **MORIARTY (`python -m sherlockpipe.moriarty`) runs the calibrated single-transit search** of `exoml` 1.6.1
  (`exoml.santo.single_transits.search_star`), the chain of the MORIARTY catalogue search, instead of the old
  uncalibrated one (BLS fit of a detrended window, projected S/N filter, the first SANTO model). Every event with network
  score >= 0.5 is reported, with a `pass_*` column per filter: mandatory, the a priori rules and the fit, S/N corrected
  for red noise >= 5, transit shape (delta BIC >= 25.64), distance to a gap >= 0.5 d and the background veto; and the
  calibrated network threshold (0.90 below 1200 s, 0.55 from 1200 s). The two shared-time vetoes of the catalogue need
  many stars and are not applied to one star.
- New outputs in `moriarty/` (`moriarty_1,2/` with masked candidates): `events.csv` (every event), `scores.csv` (network
  score per cadence), `cards.csv` (the WATSON single-transit cards of every event of `dearwatson` 2.5.1, with its verdict
  and the page of its sheet) and the report `<object id>_moriarty.pdf` (was `<object id>.pdf`): A4 landscape with the
  SHERLOCK header, the star and the settings, the light curve with every event coloured by verdict, the table of cards
  of all the events and one page per event, red ones included, with the WATSON sheet, from the most to the least
  worrying. Red: a mandatory filter fails; amber: an optional check (centroids, pointing, neighbours, asteroids...) warns
  or the network score is below its calibrated threshold. `<object id>_fit.csv`, `predictions.csv` and the PNG figures
  are no longer written.
- **Transits masked by the run are known transits for MORIARTY.** lcbuilder deletes the cadences of the
  `INITIAL_TRANSIT_MASK` and `INITIAL_OIS_MASK` transits before `lc_predetrends.csv` is written; the search now writes
  them to `transit_masks.csv` in the results directory (`source`, `name`, `P`, `T0`, `D` in minutes) and MORIARTY passes
  them to the search as known transits, as it does with `--candidates` (older runs: the `INITIAL_TRANSIT_MASK` of
  `properties.yaml`). An event at one of them is named a known transit instead of failing the gap rule.
- `--candidates 1,2,3` is the new name of `--mask_candidate` (still accepted): the signals of the SHERLOCK search whose
  transits are known. **The objects of interest of the target in SHERLOCK's TOI, CTOI, KOI and K2 catalogues
  (`~/.sherlockpipe`) are known transits too by default** (`--no_catalog_mask` to skip), with their ephemeris
  uncertainties, the epochs in the mission time of the identifier (BKJD for Kepler and K2) and the CTOI epochs read
  from their own column. The events at a known transit stay in `events.csv` but the report lists them apart, in a table
  of the known transits (transits on the light curve, events of the network at them, highest score), without cards or
  pages: on TOI-2079, the 8 events are transits of TOI-2079.01 and .02 and the report has no new event.
- `cards.csv` is written with its header only when there is no new event (it failed before).
- The report gives the **rules coverage**: the fraction of the observed time (stretches of data between gaps of 0.5 d
  or more) where the a priori rules would accept a new transit of 1, 2 and 4 h. The calibrated gap rule counts the
  cadences of a known transit as missing data, so a star with a short-period planet keeps only part of its light curve
  open: on TOI-2079 (planet b at 1.49 d) 95/91/85 % without known transits and 69/50/20 % with b and c masked.
- The pixel cards and panels of the sheets use the **target pixel files of the run** (`tpfs/`, 120 s for SPOC) and
  query TESScut only for events no local file covers (`dearwatson` 2.5.1). On the five transits of TOI-237.01 in
  sector 2 (1.2 h), the pixel photometry measures every depth from the TPF (5.7-8.0 ± 2 ppt for 4.9 ppt) and none from
  the 1800 s full-frame images; the dip location has a similar significance from both. The card `FFI photometry` is now
  `Pixel photometry` (`cards.csv` columns `pixel_photometry_*`).
- The report never stops the run: WATSON and reportlab are imported when needed, every section is isolated, a failed
  section or sheet is replaced by a line that says why, and the PDF is written aside and renamed. The previous results
  are replaced only when the new search has finished.
- Options: `--threshold` is now `--min_score` (the old name still works, deprecated); new `--cpus`, `--offline` (no TIC,
  TESScut, SkyBoT or ExoFOP queries for the cards) and `--model`; `--batch_size` defaults to 1024 (speed only);
  `--disable_snr_projected` is ignored with a warning. The model is the asset of the `exoml` release `moriarty-model-1`,
  downloaded to `~/.exoml/models` the first time (it was a Dropbox zip in `~/.sherlockpipe/moriarty`), or
  `EXOML_MORIARTY_MODEL`.
- Pins: `exoml==1.6.2` and `dearwatson==2.5.2`, which bring `lcbuilder==0.28.1` (Kepler and K2 epochs of the objects of interest
  converted to BKJD; it used BTJD, 2167 d off) and pin one another exactly.
- Pins: `dearwatson==2.5.1` (local pixel files for the cards) and, now that MORIARTY imports it directly, `exoml==1.6.1` (a
  known transit is named before a missing S/N; `clean_light_curve` and `predict_scores` exported) in `setup.py`.

- The Docker image of a release carries exactly that release: `python-publish.yml` passes the tag as `SHERLOCK_VERSION` and the
  `Dockerfile` installs that version, retrying while the index of pip catches up with PyPI and failing if the installed version is
  not the asked one (it used to install whatever the latest was at that moment). `tools/verify_image.sh VERSION` checks the
  published image, and it is part of the release in AGENTS.md.

### Performance

- **The Bayesian fit (`sherlockpipe.fit`) computes the transit with `batman` instead of `ellc`** (`only_planets,True` in the allesfitter
  template, `alexfitter` 1.2.23). The TTV fit (`ttvs.py`) turns it off, because the analytic model does not do TTVs. On TOI 237.01
  (TIC 305048087, 2534 points, Gaussian-process baseline, host-density prior, secondary eclipse, 4 cores, tolerance 0.5) the whole fit goes
  from 1060 s (`alexfitter` 1.2.22 with `only_planets`) to 228 s; the nested sampling alone from ~830 s to 90 s. With `ellc` the same fit
  had not finished after 32 minutes (stopped there). Per likelihood call, one core: 18.6 ms with `ellc`, 0.19 ms now. The posteriors of the
  two runs agree: the largest difference of a median is 0.07 sigma. What is left of the 228 s is mostly the noise estimation (~125 s, a
  Gaussian-process MCMC) and the nested sampling.
- A search of TIC 305048087 (sector 2, 8 cores) goes from 185 s to 118 s, with the same output files:
  - The figure of the detrends (`detrends/Detrends_<id>.png`) holds every detrend and was drawn and saved once per detrend
    (six identical files): it is drawn once.
  - In a search the field-of-view plots and the target info report (`*_info.pdf`) are made in a forked process while the
    signals are searched, and not before. The sectors still go one after the other (the archives refuse parallel requests).
    `--explore` makes them in line, as before. Without `fork` everything runs in line.
  - `lcbuilder` 0.28.0 no longer lists everything the archives hold for the target (10 to 35 s, only written to the log) unless
    asked, and skips the authors with no data of the mission (`Kepler` is in the default `AUTHOR`; a TESS target searched with it
    took ~5 s and came back empty). `--explore` asks for the listing, because it is what an explore is for.
  - Every pool of the package starts its workers with one BLAS thread (`sherlockpipe.threads`), so that the threads of the linear
    algebra do not wait for one another. A test fails for a `Pool` without it.
- `dearwatson` 2.3.0: the vetting runs the TRICERATOPS validation next to the rest of it, downloads the TRILEGAL population
  once and validates the scenarios at the same time (273 s to 191 s with the 5 scenarios of the default, same files).
  `dearwatson` 2.4.0: the light curve of every pixel in the field-of-view figure is drawn in one axes, 3 to 6 times faster.

### Changed

- Dependencies: `lcbuilder` 0.28.0, `exoml` 1.5.1 and `dearwatson` 2.4.0 (they pin one another exactly).
- `fov/fov_Flux_pixels[S].png` (`dearwatson` 2.4.0) is the light curve of every pixel without the background that the pixels
  share and without its own slow trend, every panel in units of the noise of its pixel, with the first and last day of every
  orbit and the instants when most of the field moves at once in grey and the points below -3 sigma in red. Before, it was the
  raw flux, dominated in every pixel by the scattered light of the sector.

### Changed

- EMLS moving-moon search, much faster on one CPU core, same model and same results up to rounding. The null and
  scrambled searches, which only need their best SNR, rank the whole grid from tables, score again the hypotheses close
  to the best and return the exact score of the finalists (`moving_rank_cpu.best_gain`); how many are scored again is
  set by the errors measured in that search. The real search uses a vectorised exact scan (`exact_scan`). The period
  grid, the biweight trend (`biweight`, the wotan algorithm) and the Gumbel fit (`gumbel`, the scipy maximum
  likelihood) are compiled, and the planet model is computed only near the transit. The null searches no longer use the
  GPU, so they can run in parallel with `moving_device='gpu'`. The attribute `moving_fast = False` restores the plain
  scan of every hypothesis.
- EMLS planet-timing check: the wobble amplitude is bounded by the moon found (`min(q_max, q_per_k15 k2^1.5)` at the
  largest moon density and the wobble bound of the search, times its offset tau), the same bound as the photometric
  fit, and p is a one-sided t test of that amplitude against the scatter of the measured offsets. It replaces the
  free amplitude ranked among random hypotheses (`moving_timing_draws` is removed), with which a moon the photometry
  did not see became a weak candidate on planets that their companions move. New `moving_timing` keys
  `amplitude_max_minutes` and `free_amplitude_minutes`.

### Added

- EMLS vetting report: the moon radius now carries its 1-sigma error (`best_radius_err`), or, when the measured dip is
  not positive, a 2-sigma upper limit (`best_radius_upper_2sigma`, shown as "no dip, < R") instead of 0.00. A new flag,
  "Signal from the moon dip", gives the share of the SNR the dip carries alone (`moon_dip_snr`, `moon_dip_fraction`)
  and warns below 50 per cent: the rest comes from the planet wobble, a pattern of planet shifts rather than a dip.
  Search and probabilities are unchanged.
- EMLS vetting report: the folded page drops its third panel (planet, corrections and moon in one line), which could
  not tell a baseline step from a moon.
- EMLS joint fit: a per-epoch baseline (`MovingMoonSearch.MOVING_EPOCH_BASELINE`, default `offset_slope`; `offset` or
  `none`). Every epoch gets its own flux offset and slope within the moon window, so the per-epoch baselines that the
  detrending of an active star leaves (it masks the moon windows) are no longer taken by the depth corrections and the
  moon. The compiled CPU and GPU scan kernels now take up to 4 per-epoch columns (block-diagonal projection).

- EMLS is now the moving-moon search alone. For each hypothesis (moon period, phase) the moon is followed through
  every transit (its sky position from its orbit, the planet at each measured mid-time) and one amplitude, the moon's
  (R_m/R_*)^2, is fitted over all epochs together with the planet wobble and the planet freedoms (a depth per epoch;
  offset, mid-time, a/R*, b^2 and limb darkening shared). The statistic is the square root of the chi-squared gain over
  the planet freedoms, divided by the red-noise factor, calibrated by the same search on pseudo-epochs (nulls) and
  vetted by scrambled moon phases. `run_emls` and the command line run it; `moving_device` / `--moving_device` choose
  the CPU or the GPU.
- The diagnostics of the selected hypothesis come from the moving model (`moving_fit_best`): radius, moon mid-time and
  depth per epoch, the SNR of each epoch alone and without it (`epoch_stats`, `single_event`), the share of the moon
  signal within the planet transit, the planet corrections fitted with the moon (`planet_epoch_depths`,
  `planet_shape_corrections`) and the share of the moon the planet fit absorbs (`moving_absorbed_fraction`). Aliases
  come from the moving SNR spectrum, which every run keeps (every period is scored exactly).
- Figures and report on the moving model: the moving SNR spectrum with the SNR at the false-alarm threshold
  (`search_overview.png`), the data of every epoch stacked at its moon mid-time (`hypothesis_1.png`), each transit with
  the moving model (`epochs/`), and the vetting report decides on the detection statistic and `fap_combined`.
- EMLS moving-moon search on the GPU, optional: `moving_device` ('cpu', the default; 'gpu'; 'auto'). It needs
  numba-cuda and a CUDA GPU (`pip install "numba-cuda[cu13]"`); without a usable GPU, or after a GPU error, the
  compiled CPU kernel runs, which gives the same results. With the GPU the null and scrambled searches run in the
  search process; run several targets at once to use the CPUs.
- EMLS fast mode without figures: `figures=False` (`run_emls(figures=False)`, command line `--no_figures`): no figure
  and no report, the same results and result files.
- EMLS planet-timing check of the moon found (`moving_timing`, default on): whether the moon predicts the measured
  planet timing: the wobble amplitude, bounded by the largest wobble the moon found can make (the bound of the
  photometric fit), fitted to the measured mid-time offsets and tested against their scatter (one-sided t test). `fap_combined` (the better of the photometric `fap_upper` and Fisher's combination
  with the check, times 2) decides `detected`. New result keys `fap_combined` and `moving_timing`.

### Fixed

- EMLS moving-moon search: a Gaussian prior on the per-epoch planet depth corrections (`MOVING_DEPTH_PRIOR`, default on),
  centred on the fold depth, with the width of the epoch-to-epoch scatter of the depths of the planet-only fit or their
  median error if larger. Without it a moon that never leaves the transit could take part of the planet depth in every
  epoch (moonless synthetic planets of Kepler-1519 b: an in-transit moon at SNR 4.4, gone with the prior). Benchmark
  (48 Kepler injections, 34 PLATO systems, 42 synthetic planets): 28 flagged / 21 placed against 27 / 20, PLATO 26 / 19
  / 7 against 28 / 20 / 8, synthetic false alarms unchanged. An optional prior on the shared shape corrections
  (`MOVING_SHAPE_SIGMA`, off) did not remove that moon.
- EMLS scrambled-phase nulls: distinct permutations, never repeated, and from 7 epochs (`MIN_SCRAMBLE_EPOCHS`, was 8):
  at 7 epochs injected moons pass (Kepler-1514 b), at 6 they fail as the grid finds another orbit for most orders
  (Kepler-953 b).
- EMLS vetting report: the planet panel of each epoch shows the whole moon window, as the moon and combined panels do,
  with the planet fitted to that transit alone and, dashed, the planet as the joint fit with the best moon leaves it
  (a depth the moon takes shows as the gap between the two); it showed only the data of the per-epoch planet fit (about two transit durations), so the shared time axis was empty beyond it.
- EMLS wobble bound: the planet shift of the wobble, q tau, stays within twice the larger of the scatter of the measured
  planet mid-times and their median precision (`MOVING_WOBBLE = "scatter"`, the default; 'free', 'timing' and 'off'
  remain for comparisons). Without the bound the wobble shifted KOI-119.02 to its mass bound and Kepler-1708 b by 9 min
  (its mid-times scatter 1.4 min). Benchmark unchanged (Kepler 27/20, PLATO 28/20/8, synthetic false alarms 1/42). With
  two transits the cap is all that checks the shift (two mid-times always fit a linear ephemeris): Kepler-1708 b has
  FAP 0.028 with the wobble and 0.060 without.
- EMLS figures and report draw the moon model alone: the planet shift of the wobble is subtracted with the planet
  (`epochs/`, `hypothesis_1.png`, the report moon panels; `report_moving` shown/model/planet_part), and each epoch
  figure gives that shift in minutes. Drawn on the moon panels it showed as a dip and a bump at the planet ingress and
  egress.
- EMLS report: the planet, moon and combined panels of each epoch share one time window (the moon window, widened to
  the planet data), so the planet and moon panels compare at the same scale; the planet panel was narrower.
- EMLS moving-moon model (from an independent review, each change then validated alone on a fixed benchmark: 48
  injected Kepler moons with controls, 34 PLATO systems and 42 synthetic planets without moons; the final model flags
  and places 27/20 Kepler moons against 27/18 before, recovers 20 PLATO moons with 8 wrong against 20 and 9, and keeps
  the synthetic false alarms at 1/30 and 0/12): the moon crosses the star along the chord and at the speed of the fitted
  planet model, with e and w (the circular 2 pi a / P and a cos i before, wrong at e != 0), its time offsets keep the
  input transit speed; the moon keeps its own clock in real time inside the model instead of being delayed by the
  planet timing variation (also in injections with a barycentre shift, now equal to Pandora with only t0_bary moved),
  while the planet-timing check draws its patterns at the predicted epochs (at the measured mid-times, which hold the
  timing variations tested, short random periods fitted them); the planet design has the shared b^2 and
  limb-darkening columns; the moon dip is averaged over the exposure; the bounded two-amplitude fit finds its exact
  maximum (`_bounded_best`); a warning when moving_max_phases caps the phase grid; the null early stop accounts for the
  planet-timing check. Tried and not kept: a wobble column of the change during the transit only (lost 5-20 % of the
  injected-moon SNR; the full moon-phase displacement takes back the pull of a moon dip on the measured mid-time), a
  robust rescaling of the weights (a deep moon inflated the scale; measured outside the moon windows it still cost 8 %
  of the injected-moon SNR over the nulls; the SNR stays in units of the error bars and the false-alarm probability,
  from nulls on the same errors, does not depend on their scale), and time offsets rescaled to the fitted speed (5 of
  20 PLATO moons got a wrong period through the impact-duration degeneracy).
- EMLS vetting report: the decision, the empirical false alarm and the null panel used the template SNR against the
  nulls of the moving SNR; the decision is now by the false-alarm probability alone once nulls exist (no SNR floor).

### Removed

- EMLS template search and everything only it used: the template grid (fixed, adaptive and approximate), the moon
  templates, the window stacking, the joint template fit with its physical bounds, the SDE spectra, the frozen-moon
  timing, and the options `period_grid_size`, `radius_grid_size`, `min_orbit_window`, `adaptive_grid`,
  `grid_tolerance`, `approximate_nulls`, `approximate_search`, `approximate_exact`, `moon_motion`,
  `physical_planet_bounds`, `free_fit_inflation`, `moving_moon` (always on), `templates`, `null_templates` (and the
  command-line `--period_grid_size`, `--radius_grid_size`, `--fixed_grid`, `--grid_tolerance`, `--exact_nulls`,
  `--approximate_search`, `--approximate_exact`), the result keys `sde`, `max_sde`, `null_parts`, `scramble_parts`,
  `planet_depth_correction_ppm`, `planet_t0_shifts` and the planet-bound keys. The moving search decided the
  detection since 2026-12-04; the template grid gave only diagnostics and was the slowest step on 1-min data.
- EMLS experimental options that were rejected or never validated: `moving_planet_frame` (the timing-model frame lost
  18 of 52 moons on the PLATO-like held-out test), `ttv_quadratic`, `moving_joint_timing`, `moving_timing_candidates`,
  `moving_epoch_t0`, `moving_epoch_planet`, `moving_rank_bin`, `moving_exact_periods`.
- The SPOCK stability calculator, which was never used (it was not wired into `run_stability`, `spock` was not
  installed and it used `DataFrame.append`), and `StabilityCalculator.plot_simulation`, which could not run.

### Changed

- EMLS moving-moon search, faster with the same results up to rounding: the projection on the planet design uses its
  block structure (shared columns plus one depth column per epoch), the wobble sums come from phase-free moments, and
  points out of the moon's reach are skipped (3.5 times faster per scan on a 128-epoch PLATO-like curve).
- EMLS `moving_sense` now defaults to (1,): in the projected model the retrograde sense at phase alpha is the prograde
  sense at -alpha, so the second sense repeated every hypothesis (gains equal to 1e-13) at twice the cost. The sense of
  a moon found is not measured.
- EMLS null searches and the timing pre-pass no longer draw the planet-stage figures, which went to temporary folders,
  and the sinusoid grid of the timing model is fitted in one compiled call (the same model; the excess scatter is found
  by bisection to 1e-12 d instead of brentq, which moves the results at the level of the optimizer tolerances).

- The Bayesian fit report (`<object id>_fit.pdf`) is a landscape document instead of two portrait pages of tables and a
  folded curve with overlapping axes. For every fitted candidate: its summary (verdict, folded transit with the
  posterior model, key parameters against their priors with the stellar density of the star as a reference), its
  consistency (odd against even fits and every transit against the model) and its corner plot, which includes the
  stellar density; plus one page, shared, on the convergence of the nested sampling and the noise (residuals without the
  Gaussian process baseline). Posteriors that pile up against the edge of their priors are reported. The allesfitter
  files stay in the fit directory. The module `bayesian_fit.fit_report` (`FitReport`) is replaced by
  `bayesian_fit.fit_landscape_report` and `bayesian_fit.fit_results`.
- The system stability run writes `stability_report.pdf` next to `stability_megno.csv`: a landscape document with the
  stability map of two swept dimensions (the eccentricities of two bodies when both are swept, otherwise the two most
  decisive ones; the other dimensions are marginalised and the cells whose orbits cross are hatched), the verdict,
  the MEGNO distribution, the survival of the scenarios, what drives the stability (the share of regular, chaotic and
  unstable scenarios at every value of every swept dimension), more maps and representative scenarios. It is built on
  the table of scenarios, so it does not depend on how the space was parametrized (grid, free parameters, a fit).
  MEGNO < 2.5 is regular, up to 5 chaotic and 5 or more unstable. A failure writing it never breaks the run.
- Stability: `stability_megno.csv` has the new columns `megno_min`, `megno_max`, `megno_std` (spread between
  repetitions) and `seed`. `--free_params` accepts `omega_big` for the longitude of the ascending node.
- Update WATSON integration to `dearwatson==2.1.2`: the vetting report is a compact landscape PDF (verdict and
  signal, WATSON-NET and TRICERATOPS, source offset, centroids and optical ghost with the per-sector pixel maps,
  every single transit as a thumbnail, and detailed sheets only for the flagged transits) instead of 80+ portrait
  pages. The separate `*_summary.pdf` is no longer generated, so `--only_summary` has no effect.

- The ground-based observation plan report (`python -m sherlockpipe.plan`) is a landscape document instead of a
  portrait one with a table of miniature airmass plots (1.25 x 0.75 inches, without tick labels). It has the target,
  the candidate and the constraints; a calendar of opportunities with one row per observatory, every transit of
  the plan as a faint line, every observable event as a dot sized and coloured by its observable fraction, and the
  moon illumination underneath; a shortlist of the 10 best opportunities with the observable fraction, the window
  in UTC, the local time, the altitude and airmass at the mid-transit, the moon and the timing uncertainty; one
  event card per transit that compares the observatories that can observe it on a common UTC axis (the night
  shaded, the altitude, the observable part, the transit and the window of its timing uncertainty); and an
  appendix with every window and what limits each observatory. An observatory without events is explained
  (for example that the target never rises above the minimum altitude from there) instead of silently missing.
  `--max_cards` sets how many transits get a card, the best ones (20 by default, 0 for all). The ranking is
  observable fraction x min(altitude, 60 deg) / 60 deg x (1 - moon illumination / 2). The planner no longer writes the
  per-event images and returns all the mid-transit times of the plan instead of the images directory.
- The Run plots are replaced by the Run sheet, with the same file names and new content. The function that drew
  them, `plot.plotting.save_transit_plot`, is removed.
- EMLS figures are paper ready: one style for every figure (`plots.PAPER_RC`, `plots.paper_figure`) with
  20-22 pt axis labels and tick labels, 19 pt titles, 16 pt legends, longer and thicker ticks, thicker lines
  and markers, and the Okabe & Ito colour-blind safe palette (EMLS model vermillion, injected moon blue,
  planet bluish green, nulls reddish purple; checked under simulated protanopia, deuteranopia and
  tritanopia). Colour is never the only cue: each element also has its own line style or marker. Legends
  go below the figure (`plots.legend_below`) so they never cover data, faint scatter points are shown at
  full opacity in the legend, and long titles and labels are wrapped. The planet-stage figures
  (`planet_figures.py`) use the same style, with times in hours from mid-transit, fluxes in ppm and
  timing offsets in minutes against the epoch time.
- EMLS catalog driver (`python -m sherlockpipe.exomoon`) now runs the set-up the validation used and the
  paper describes: no wotan pre-flattening (5 T14), EMLS detrends the raw curve itself with a 3 T14
  biweight and the 'auto' mask (`detrend_window`, `detrend_mask`), runs 100 pseudo-epoch nulls
  (`null_runs`) for the false-alarm probability, and models the exposure ('auto'). Before, the driver
  searched a pre-flattened curve, whose trend could absorb part of a moon, and gave no FAP. The
  settings are module constants (`DETREND_DURATIONS`, `NULL_RUNS`, `DRIVER_CPUS`), and
  `test_koi_driver_reaches_the_search` checks them.
- `sherlockpipe/exomoon.py` (5 659 lines) is now the package `sherlockpipe/exomoon/`, one module per
  stage: `constants`, `exposure` (per-point exposures, averaged models, weights), `orbits` (moon
  dynamics, limits, hypotheses), `planet` (fold fit, per-epoch times, subtraction, derivatives),
  `joint_fit` (moon window with the planet corrections, numba kernels), `stacking` (epoch stacking
  and clipping), `statistics` (SNR, template residuals, red noise, SDE), `templates`, `detrending`,
  `injection` (Pandora, absorbed fraction, recovery), `nulls` (pseudo-epochs, FAP), `search`
  (`ExoMoonLeastSquares`, which inherits one mixin class per stage module), `catalog` (KOI/TOI
  parameters, dynamical filters, cadence combination), `__main__` (the catalog driver, `python -m
  sherlockpipe.exomoon`), `plots` (was `exomoon_plots.py`) and `run` (was `exomoon_run.py`).
  The code moved verbatim; references to `ExoMoonLeastSquares` inside moved methods became
  `self.` or, for static methods, `cls.` (they are classmethods now), so patches on the class still
  apply. `from sherlockpipe.exomoon import ...` keeps working through the package's re-exports. A
  Pandora injection on the KOI-125.01 mixed-cadence curve gives the same SNR (30.0644855136334) as
  before the split.
- EMLS planet stage split further: `transit_fits` (`TransitFits`: single-epoch and fold fits,
  geometry from the shape, contact and ingress durations), `planet_derivatives`
  (`PlanetDerivatives`: depth, mid-time and shape derivatives for the joint fit) and
  `planet_figures` (`PlanetFigures`: fold, per-epoch and TTV figures); `PlanetModel` inherits
  them. `subtract_planet_transit` (355 lines) is now a short sequence of named steps:
  `input_transit_params`, `fold_epochs` (returns a `Fold` named tuple), `fold_fit_start` (B1/B2),
  `fit_planet_fold` (B4), `epoch_t0_priors` (C1), `realign_fold` (B6), `fit_epoch`,
  `epoch_fit_usable` (C4), `check_subtracted_epoch` (D1 and coverage; the coverage check was
  written twice), `masked_epoch_centre` (D4), `drop_rejected_epochs` and `ttv_diagnostics`. On
  KOI-125.01 and KOI-189.01 (mixed cadence) and Kepler-1514 b, in subtract and mask mode, with and
  without a per-epoch radius, the subtracted curves, epochs, TTVs, fitted geometry, epoch flags
  and figure lists are identical to before, as are the logs. Two behaviour changes in cases that
  failed before: with the fold fit on and no epoch with `min_cadences_per_t0` points it raises
  `NoUsableEpochsError` instead of a `NameError`, and without `object_dir` the TTV periodogram is
  skipped instead of raising.
- Fixed: since the per-point exposures (6ec025b) the per-epoch figures (`epochs/T0_<t0>.png`) and
  the figures after them were not written: the moon model looked up the exposure of `time`, the
  `time` module, instead of the curve's times, and the error only reached a warning. Found by
  `regression_tests/test_emls_entrypoint.py`, which was not in the runs of `tests/exomoon`.

### Added

- EMLS result.json: `ttv_prepass` keeps the planet timing measured by the timing pre-pass (model, measured
  mid-times and precisions, window offsets and whether they were clipped at T14 / 4). `ttv_timing_model` is
  fitted after the windows follow those offsets, so it only holds the residual timing.
- EMLS synthetic-planet tool: `--point-exposures` integrates the injected planet over each point's own exposure,
  measured from the point spacing as EMLS does, so the false-alarm test runs on mixed 1-min + 30-min curves.
- Run sheet: a one-page landscape image for every curve a Run searches (the PDCSAP flux and each detrend,
  `Run_<n>_PDCSAP-FLUX_<id>.png` and `Run_<n>_<ws|ks>=<value>_<id>.png`) and for the selected signal
  (`Run_<n>_SELECTED_<curve>_<id>.png`), with the file names the old Run plots had. Each page has the folded transit
  (odd and even curves, binned mean with standard errors, model from the TLS fit, residuals), the TLS SDE
  spectrum (as large as the page allows, with the selected period and its harmonics, and the harmonics
  spectrum when `use_harmonics_spectra` is on), the transit parameters with checks that flag what looks
  problematic (SDE and SNR against the search thresholds, FAP, border score, harmonic of another signal, odd/even
  mismatch, χ² between epochs and epochs whose depth disagrees with the mean), and the epochs. Epochs are
  drawn according to how many have data, because one panel per epoch does not scale: up to 24 one panel per
  epoch; up to 150 compact thumbnails, framed only when the epoch disagrees with the mean depth; above that a
  stacked epoch map where consecutive epochs of the same observing segment are stacked until each row reaches
  S/N 4, next to the depth of each row and the three most deviating and three highest S/N stacks. Every layout
  carries a short description of how to read it (the stacked map has a full one). Epochs are found with a
  binary search on the sorted time array, so a million points and thousands of epochs take about three
  seconds per image. TLS lists every epoch between the first and the last observation, also the empty ones; the sheet
  only counts epochs with data and says how many TLS listed. Like the target info report, the sheet can never
  stop a search: it is written through a guarded, lazily imported method.

- Target info report: every search writes `<object_id>_info.pdf` (A4 landscape) in the execution directory,
  after the preprocessing and the detrends and before the first Run. It gathers the star parameters, the search
  setup, the data used per sector, the alternative data that was available (sector by product, with the used
  exposure marked; long lists are split in blocks or collapsed into ranges), the preprocessing steps with the
  number of points each one removed (outliers and masks are recomputed from `lc.csv` and checked against
  `lc_predetrends.csv`; whatever they do not explain is reported as "Other steps"), the preprocessed curve per
  sector, the trend removed by every detrend window and its residual RMS, the initial and final periodicity, the
  TRICERATOPS and pixel field of view, and, when those steps ran, the stellar oscillations removed
  (`sa/signals.csv`), the auto-detrend and the high RMS mask. Nothing that was written before is removed. The
  report never stops a search if it fails, and can be made afterwards for an existing execution with
  `python -m sherlockpipe.search.target_info_report <execution_dir>`. Rendering the TRICERATOPS PDFs uses
  pypdfium2 (new dependency, ships its own PDFium, no system library); without it those pages are left out
  with a warning.

- EMLS grid search: every hypothesis stacks the same points (the widest moon-orbit window
  around each epoch), so `search_stack` builds them once with their weights, planet columns
  and the planet normal equations without the moon window, and `split_stacked` only adds the
  window terms (`_window_cross_terms`) and removes the clipped points per hypothesis; the
  upper clipping is astropy's sigma_clip algorithm without its overhead (`upper_clip`, same
  mask on 700 heavy-tailed test samples). The pool workers get the EMLS object once through an
  initializer instead of a copy with every chunk of 100 hypotheses (20.6 MB on the KOI-125.01
  mixed curve, mostly the per-point exposure table and the injection flux). On that curve a
  hypothesis takes 4 ms against 54 ms at 6ec025b (same stacked points and order, fluxes within
  1e-13, SNR within 3e-7 relative over 400 hypotheses), and a full 250 000-hypothesis search
  with 6 CPUs on a loaded machine went from 4:47 to 3:12 with the initializer alone; a null's
  own setup (detrending, planet subtraction) takes 2.4 s.
- EMLS search is about 5 times faster with the same results. The joint planet fit
  (`planet_fit`) sums its normal equations over each point's non-zero columns in numba
  (`_planet_normal_equations`, `_planet_model`) instead of building the dense design of
  points x (2 + 2 epochs + 3) columns, whose product took 79 % of the search time; each
  epoch's moon-orbit window is found by bisection on the sorted curve; the epochs are
  concatenated once instead of one by one; and the planet columns are built once per curve
  instead of once per hypothesis. On the KOI-125.01 1-minute + 30-minute curve (41 950 points
  in the windows, 33 epochs) a hypothesis went from 54 to 11 ms; over 400 hypotheses the SNR
  differs from the previous code by at most 5e-7 relative.
- EMLS handles light curves that mix cadences without assuming a mission. With
  `exposure_time="auto"` each point's exposure is measured from the spacing to its nearest
  point (5-point running median, spacings within 10 % grouped, small groups at a whole
  multiple of a larger one taken as missing points of it); when more than one cadence holds
  over 5 % of the points or of the time, every point is modelled with its own exposure in the
  planet fits, the injected moons, the null pseudo-epochs and the planet correction columns
  (`exposure_at`, `PerPointExposureModel`), and an array of per-point exposures can be passed.
  One cadence keeps one exposure as before. The flux errors of each cadence are put on one
  scale by their point-to-point scatter. The moon statistic (`box_snr`), the joint planet fit
  (`planet_fit`), the window depths, the upper-outlier clipping (now in units of each point's
  error) and the red-noise factor (bins weighted, each adjacent difference divided by its own
  expected noise) weight each point by its inverse variance, with the noise scale still
  measured from the scatter, so with equal errors they are the unweighted statistics. The moon
  templates use the exposure that carries most of the weight. Reason: the user wants the
  highest resolution, Kepler short cadence covers only some quarters, and on a mixed curve
  the unweighted mean lets the noisier 1-minute points dominate. On a synthetic curve with
  2, 10 and 30-minute segments (6 h box moon, 17 epochs, 300 noise realisations) the
  unweighted SNR was 3.39, the weighted 4.88 and binning everything to 30 minutes 4.83, with
  null scatter 0.92 in all three; one median exposure for every point left a 1.95 % planet
  with in-transit residuals of 0.74 sigma (chi-squared +792 over 1465 points), none with the
  per-point exposure. The KOI driver asks for Kepler 60 s and 1800 s, one build per cadence,
  and `combine_cadence_curves` keeps a quarter held at both once, at short cadence (lcbuilder
  sorts a multi-cadence curve by time, after which the two cannot be told apart). The CLI
  passes `exposure_time="auto"` to EMLS when the curve mixes cadences and no
  `--exposure_time` is given.
- EMLS figures (`sherlockpipe/exomoon_plots.py`) replace `stats.png`, `residuals_map.png`,
  `Residuals <n>.png`, `SDE <n>.png`, `SNR <n>.png` and `T0_<t0>_moon_model.png`:
  `search_overview.png` (SNR spectrum with the FAP threshold and the sampling aliases of the
  selected period, diagnostic spectra below), `snr_map.png` (SNR over period and phase),
  `hypothesis_<n>.png` (the selected hypothesis and the next SNR peaks at other periods,
  stacked, with a zoom), `null_distribution.png` (nulls, Gumbel fit, selected SNR and the
  FAP verdict), `epochs/T0_<t0>.png` (each transit with the planet corrections of the best
  fit) and `planet_epoch_depths.png`: each epoch's planet depth fitted without a moon
  against the share of it the selected moon would take, both about their means (the planet
  depth absorbs the means), with their correlation and the chi-squared of the depth changes
  with and without the moon (also in `epoch_depth_comparison`). A real moon drives those
  depth changes; spots do not. Epochs where the moon may be over the planet disk (for the
  coplanar orbit of the template) are drawn hollow and not counted: a moon there would
  have its dip hidden, but whether it is over the disk depends on its orbit inclination,
  which a few degrees change and EMLS does not know (on a coplanar KOI-189.01 Rp/5
  injection, Pandora gives no dip in 3 of 36 epochs). The
  15 extra hypothesis searches of the old figures are down to 3; the overview's SDE panel
  title carries the reported SDE values.
- EMLS fits one planet depth correction per epoch with each moon hypothesis
  (`fit_planet_epoch_depth`, default on), instead of one shared by all epochs.
  Real Kepler transits change depth between epochs: on KOI-189.01, KOI-125.01,
  KOI-855.01 and KOI-686.01 the mean in-transit residual scatters about twice as
  much between epochs as on the pseudo-epoch nulls or on identical synthetic
  planets processed through the whole pipeline, and the first and second halves
  of each transit move together (r 0.73-0.86), so whole transits are deeper or
  shallower. The nulls did not have that scatter, so the FAP was optimistic.
  A moon separates from the epoch depths because it covers a different part of
  each transit: on the Rp/5 injections the best SNR any method can reach drops
  by 8-15 %. `planet_epoch_depths` reports them at the best hypothesis.
- EMLS synthetic planet false-alarm test
  (`sherlockpipe/regression_tests/emls_synthetic_planet/synthetic_planet.py`): removes
  the real transits, injects the planet at shifted ephemerides without a moon (exact
  model, limb darkening error, exposure smearing) and counts detections, with the FAP
  from the nulls of the real curve (`nulls` command, once per target). It reads an
  `emls_results.json` and a .csv or .npz curve; `plan` prints the job lines and
  `summary` the counts. Run it before changing how EMLS models the planet;
  `RESULTS.md` has the KOI-189.01 and Kepler-1514 b results.
- EMLS false-alarm probability (audit item H10): `--null_runs` (default 100)
  searches on pseudo-epochs, windows of the same light curve away from the
  planet transits and outside every searched moon window, moved onto the real
  epochs with the fitted planet injected. They keep the target's own noise,
  gaps and correlated noise and go through the same planet fit, grid and
  selection. A Gumbel fit to their SNR gives `fap`, with the empirical
  (k+1)/(N+1) as a check; `detected` is `fap_upper < --fap_threshold`
  (default 0.01), where `fap_upper` is the 95th percentile of the Gumbel
  `fap` over 1000 bootstrap resamples of the nulls. With N nulls no
  probability below 1/(N+1) is measured, so at the default 100 nulls every
  detection extrapolates the Gumbel tail past the largest null; on
  Kepler-1514 b the same injection gave 5.5e-5 or 7.5e-4 depending on the
  null set. `fap_extrapolated` marks such a `fap` and the log recommends about
  1000 nulls to confirm a candidate; `null_fit_rejected` is an
  Anderson-Darling rejection of the Gumbel at 5 %. The Gumbel stays rather
  than a free-shape GEV, whose shape comes out negative on the real nulls
  (a shorter tail), so it is the conservative tail. Without data away from
  the transits, or with fewer than 20 completed nulls, `fap` and `detected`
  are null and the log says why.
- EMLS single-event flag (audit item H12): each epoch's depth and SNR and the
  leave-one-out SNR at the best hypothesis are stored in `epoch_stats`.
  `single_event` is set when leaving one transit out keeps less than half the
  SNR, or with one transit; it does not change `detected`.
- EMLS period aliases (audit item H9): `alias_family` in
  `emls_results.json` lists the sampling aliases 1/P' = 1/P + k/P_planet of
  the selected period inside the grid, |k| up to 30, with their SNR and SNR
  below the best, and the log names those within 1 SNR. The injection alias
  check also goes to |k| = 30.
- `emls_results.json` records `fap`, `fap_upper`, `fap_empirical`,
  `fap_extrapolated`, `null_fit_rejected`, `fap_threshold`,
  `detected`, the null runs and their SNRs, `single_event`, `loo_snr_min`,
  `epoch_stats`, `sde` and the `sherlockpipe_version` (audit item I8).

- `python -m sherlockpipe.emls --candidate N`: run the EMLS exomoon search on a
  candidate of a SHERLOCK results directory, like `vet` and `fit`. It reads the
  detrended curve the candidate was found in (`lc_<curve>.csv`), the star from
  `params_star.csv`, and the planet from `candidates.csv`, replaced by the
  `fit_[N]` results when they exist. Options: `--mask_candidates`,
  `--planet_mass` (otherwise forecast with Chen & Kipping below 8 R_earth and
  one Jupiter mass above), `--min_moon_radius`/`--max_moon_radius`,
  `--period_grid_size` (default 10000), `--curve`/`--lc_file` and `--no_fit`.
  Outputs go to `emls_N/`, including `emls_results.json`.

### Fixed


- The target info report was not written in a real search: Sherlock passes the window lengths as a numpy array and
  `self.window_lengths or ...` raised `ValueError` (the guard kept the search alive, but the PDF was missing).
- The odd and even fits doubled the period of each candidate while keeping the stellar density prior of the star, which
  made `a/R*` grow by 2^(2/3) and the transit duration 26 % longer than the data allows (1.56 h against 1.26 h in the
  main fit of TIC 224298134), and their priors on `rsuma` and `cosi` of the main fit left both fits against the edge of
  them. They now fit the same period and priors as the main fit, on the light curve without the points around the
  transits of the other parity (`Fitter.odd_even_curve`): the odd fit keeps the 1st, 3rd, 5th... transit and the even
  fit the 2nd, 4th....
- Stability: the longitude of the ascending node used the values of the argument of periastron (a fixed `OM: 0` was
  simulated with the angles of `O`), `--free_params omega` also swept it, scenario indexes repeated, a free angle
  returned a different number of values than the bins requested (or failed for more than 360 bins), the candidates
  path crashed because the period and the radius were pandas Series, `--ecc_max` was an integer option and the
  free eccentricity ignored it, `--max_ecc` did nothing (it is now an alias of `--ecc_max`) and the argument bins of
  the longitude of the ascending node were filled from the argument of periastron.
- Stability: the random angles (`rand`) were drawn from the global generator, shared by the forked workers and not
  reproducible. Every scenario has now its own seed (`seed` column; `--seed` sets the base one, a random one is
  logged otherwise) and so does every repetition, which also seeds the MEGNO variational vector.
- Stability: the MEGNO was read at about 5 times (1, 4, 17, 72 and 300 years for a 300 years run) and the time of
  loss was the checkpoint that followed it. It is read 20 times per decade from 10 orbits of the innermost planet
  (`checkpoints_per_decade`) and the time of loss is the time the simulation really reached (a 500 scenarios run
  went from 5 to 66 distinct loss times).

- Observation plan: the observation window could start after it ended (Calar Alto, 4 December 2026: 17:53 to 06:06)
  because the evening twilight nearest to the mid-time can be the next evening; the night is now the one that
  holds the first observable sample. `plan_event` returned None when it failed, which stopped the whole plan with
  "'NoneType' object is not subscriptable"; it now returns (None, None), the error is logged and the event is
  dropped. The documented `--lat --lon --alt` path did not work (`DataFrame.append` is gone in pandas 2 and the
  column was called "long" where the code reads "lon"); the coordinates are now read as numbers. A K2 target
  ignored the time unit given with `--time_unit`. The moon illumination of the report was truncated (0.29 was
  shown as 28%). The table captions of the old report repeated "Table 3" and skipped "Table 4".
  The depth of the candidate was written 1000 times too big (`AllesfitterDataExtractor.extract_depth` gives parts per
  million and the plan labelled it ppt); the plan converts it to ppt, as the vetting and single transits runs
  already did.
- EMLS catalog driver: a planet without a catalog mass gets the same mass as in the
  `sherlockpipe.emls` command (Chen & Kipping forecast, one Jupiter mass for giants)
  instead of R^1.5, which made giants about 8 times too light and their Hill sphere,
  widest stable moon orbit and moon period grid too small (audit item F7). The
  eccentricity comes from the KOI catalog (`koi_eccen`, `koi_longp`) when present, else
  the orbit is circular, instead of e = 0.15 and w = 0 for every target, which lowered
  the outer moon limit from 0.49 to 0.41 Hill radii (F8). The TOI b = 0 start (B5) needs
  no change: the planet fold fit frees b.
- EMLS catalog driver: the companion filter checks every CONFIRMED or CANDIDATE planet of the system, not only those above the SNR cut, so a faint close companion (KOI-1070.03, SNR 5.2, next to KOI-1070.02) now drops its neighbour; rows without a period or radius are skipped. The Hill-Roche check asks that the Domingos et al. (2006) outer limit EMLS searches up to, 0.4895 (1 - 1.0305 e) r_H, lies beyond the fluid Roche limit, instead of an unsourced r_H > 2 r_Roche that ignored the eccentricity (the same for a circular orbit: r_H > 2.04 r_Roche). KOIs with SNR > 15: 730 -> 728 (KOI-1070.02 and KOI-2092.01 removed); the first targets are unchanged.
- EMLS catalog driver: the tidal survival filter is Barnes & O'Brien (2002) Eq. 8, applied
  per target as in HEK VI (Teachey, Kipping & Schmitt 2018) and Kipping & Yahalomi (2023, MNRAS 518, 3482): the
  largest moon that survives tidal migration for 5 Gyr, with the EMLS outer moon limit as
  a_crit and log10(k2/Q) = -2.90 - 0.187 Rp/R_earth (kept at Jupiter's value above
  11.2 R_earth), converted to a radius with the Chen & Kipping (2017) relation. A target is
  dropped when that radius is below the smallest moon searched (Rp/20), and the largest
  moon searched is capped at it. The previous rule, P > 10 d M^(1/6) age^(1/4), is not in
  the paper it cited (Heller et al. 2014) and grew stricter with planet mass, the opposite
  of tidal theory (audit item F6). With the Hill-Roche and companion cuts, the 2882 KOIs
  with SNR > 15 go to 730 targets (1046 before), and almost none below 10 d survive, as
  Dobos et al. (2021) find. The filter takes planet masses from the Chen & Kipping mean
  relation (`mean_planet_mass`, within about 10 % of the forecast median); only the
  targets searched get the forecast, which costs about 0.3 s a planet, so the selection
  takes seconds instead of about 12 minutes.
- EMLS in-transit coverage check counts the points within T14 of the fitted
  mid-time. It counted the points where the planet model dims, which with the
  exposure modelled reaches half an exposure beyond T14, so on Kepler long cadence
  an epoch one point short could pass: KOI-125.01 kept T0 1306.2 with 7 of the 10
  expected points (limit 7.7), an epoch after a data gap with a ramp of about
  1500 ppm inside the transit.
- EMLS planet shape check scales its bin errors by the red-noise factor, so
  correlated noise no longer fails it: Kepler-1514 b (beta 4.1) failed with p from
  1e-5 to 1e-37, and now passes. It stays a flag and does not change `detected`: a
  moon inside the transit fails it as a planet residual does (injected Rp/5 moons on
  KOI-189.01 give chi2 140-235 for 20 bins, the unsmeared KOI-686.01 planet 90), and
  the same test on the residual of the best hypothesis, with its moon windows left
  out, failed an injected moon and passed the false one, so neither works as a veto.
  `planet_shape_correction_large` warns when the fitted impact-parameter correction
  exceeds 0.1, beyond the first-order range of its column.
- EMLS planet shape column for the geometry is the derivative in b^2 instead of b
  (`impact_squared`; `planet_shape_corrections["impact"]` is the resulting change of
  b). The flux is even in b, so the b derivative vanishes for a central transit and
  its coefficient was unbounded: Kepler-1514 b (b 0.004) and KOI-125.01 (b 0.003)
  reported impact corrections of 10.6 and 26.1; they are now +0.10 and +0.16 in b, with
  the same SNR and FAP. `planet_shape_correction_large` now marks a b^2 correction
  beyond 0.1, the range of the b^2 column (a change of b of 0.1 at b = 0.5).
- EMLS measures the exposure time by default. `ExoMoonLeastSquares` used an
  instantaneous model unless `exposure_time` was given, so the catalog driver and
  any direct use of the class modelled Kepler long cadence without smearing; only
  `python -m sherlockpipe.emls` measured it. On KOI-686.01 (ingress about 1 h) the
  unsmeared planet residual gave a false moon at SNR 5.7 and FAP 0.003; with the
  29.4 min exposure it drops to SNR 4.6 and FAP 0.063, and the planet shape check
  chi2 from 111 to 44 for 20 bins. The default is now `exposure_time="auto"`, the
  median point spacing; `None` keeps the instantaneous model and warns when the
  points are spaced by more than 2 min.
- EMLS outer moon orbit (audit items G5, G6): the widest searched orbit is the
  Domingos et al. (2006) prograde limit a = 0.4895 (1 - 1.0305 e_p) r_H, with
  the planet eccentricity, instead of half the Hill period (0.63 r_H, above
  every published prograde limit). The log states a/r_H and the period.
- EMLS eccentric planets (audit item G11): moon transit durations and the
  moon offsets a_m / v_p scale with the planet speed at conjunction,
  sqrt(1 - e^2) / (1 + e sin w), so the window matches the eccentric template
  (within 2 % of batman T14 at e = 0.3).
- EMLS moon offsets a_m / v_p use the planet speed measured by the input
  transit fit, v_p = 2 R* sqrt((1 + Rp/R*)^2 - b^2) / T14, instead of
  2 pi a / P with the input e and w, which catalogs rarely fit. On
  Kepler-1514 b the catalog duration is 1.65 times what the assumed e = 0.15,
  w = 0 give, so the offsets were 1.65 times too short and an injected 10 d
  moon was found at 19-21 d; it is now found at 9.6-9.8 d or a sampling
  alias of 10 d. The log compares this speed with the one from a, e and w
  and warns above 10 %; the fold-fitted T14 only checks the input one and
  warns above 10 %. A search duration is no T14 (`duration_from_fit=False`,
  set by `python -m sherlockpipe.emls` when the duration comes from
  candidates.csv and not from a fit): then the speed is 2 pi a / P with e and
  w until the fold fit, and the fold fit's T14 and b after it. The
  eccentricity still sets the Domingos stability limit. The real Kepler-706 b
  regression now injects its Pandora moon on the orbit the observed T14 and
  b give (a/R* 67.7), not on the logg-based one (62.2), whose speed the
  planet in the data does not have.
- EMLS injection geometry: `inject_moon` sets Pandora's a/R* to
  v_p P sqrt(1 - e^2) / (1 + e sin w) / (2 pi) with the same transit planet
  speed, so the injected planet crosses the star in the input T14 and the
  injected moon has the offsets a_m / v_p the search assumes, for any e and
  w (checked against Pandora to 0.1 %). With the input a, an assumed e or w
  injected a moon around a planet faster or slower than the one in the light
  curve (1.65 times faster on Kepler-1514 b), so injection-recovery tested
  another system. The log gives both a/R* and warns above 10 %.
- EMLS moon window on the planet transit (audit item G17):
  `planet_overlap_fraction` (share of epochs where the best moon window
  touches the planet transit), `planet_overlap_mean`, `best_tau` and
  `period_constrained` in `emls_results.json`; with an offset below T14/4 the
  period is flagged as not constrained by the data, and the log says the
  signal rests on the planet subtraction.
- EMLS default period grid (audit item G19): 10000 periods for the class too,
  as for the command (2000 captured 0.90-0.93 of moons at their period).
- EMLS fold fit (audit item B8): it ends with a bounded least-squares run on
  the residuals, so it converges on large folds where Powell's relative
  tolerance stopped early; chi2 is within 0.1 of a least-squares fit from the
  truth on a 62100-point fold.
- EMLS fold realignment (audit item B6): after the first fold, each epoch's
  mid-time is fitted with the C1 prior, the fold is rebuilt on those times and
  the shape refitted. The new shape is kept when the fold chi2 drops by more
  than N + 4 + 3 sqrt(2N) for N epochs. The moon stage keeps the linear
  ephemeris for the moon phases. A 30-minute TTV now gives rp within 0.3 %.
- EMLS fold rp start (audit item B2): the fold radius starts from the observed
  central depth with the input shape, and its +-1 sigma bound is centred
  there, so a catalog radius from another stellar radius no longer rejects
  the epochs; 20 % high now keeps 12/12 epochs.
- EMLS planet shape check (audit item D2): the stacked residual over
  +-0.75 T14 is tested with a chi2 in 20 phase bins; a p-value below 1e-3
  logs a warning and sets `planet_shape_check.ok` false (a moon inside the
  transit can trip it too).
- EMLS mask mode (audit items D4, E2, E3): an epoch without in-transit data
  or with an unusable fit is masked around its ephemeris time; the default
  mask is 1.1 T14 / 2 plus one cadence wide (`mask_duration_factor` still
  sets it), so no ingress or egress point is left; the run logs the mean
  fraction of the widest moons' transit time that survives the mask, as a
  warning below 50 %.
- EMLS detrending (audit item A1): the command now reads `lc_0.csv`, the
  curve before SHERLOCK detrending, and EMLS detrends it with a biweight
  (`--detrend_window`, default three planet durations) in which every point
  within the widest moon window of each transit is masked, so neither the
  planet nor a searched moon shapes the trend. All points are divided by the
  trend, which is a straight line across each mask. On the audit fixture at
  1000 ppm (2.5 R_earth moon at 0.25 and 1.5 T14) 0.99-1.00 of the moon and
  the planet survive, against 0.24-0.46 of the moon with the unmasked
  biweight. `--curve N` uses a SHERLOCK curve as before, and without
  `lc_0.csv` the candidate's curve is used with a warning. On noise the
  interpolated trend raises the median best SNR by about 9 % (2.87 to 3.12
  over six runs); the null runs go through the same detrending.
- EMLS detrending mask (`--detrend_mask`, default `auto`): where the moon
  window is more than twice the biweight window, the line across it misses
  the stellar variability. On Kepler-1514 b with a 5.3 M_J planet (5.8 d
  window, 2.7 d biweight) it left 222 ppm scatter and 170 ppm offsets
  between epochs inside the windows, of the size of the moons searched for.
  `auto` then masks only +-0.75 T14 around each epoch (`planet`): 94 ppm and
  19 ppm there, and injected moons at Rp/3, Rp/4 and Rp/5 went from SNR
  6.9/4.3/3.4 to 7.6/6.7/5.1 (Rp/4 now detected, FAP 5e-4), with the
  control at FAP 0.35. The cost is the part of a moon outside the mask that
  the biweight absorbs: about 20 % on Kepler at 30-min cadence, where the moon
  points stand out from the noise, and up to 44 % on the audit fixture
  (2-min cadence, moon within the point noise). So narrower windows keep the
  whole-window mask (`moon_window`). `none` masks nothing and divides the
  planet model out first. The choice is logged and written to
  `emls_results.json` (`detrending.mask`).
- EMLS planet shape fitted with each moon: the stacked fit also takes one
  impact parameter and two limb darkening (u1, u2) corrections shared by all
  epochs, the derivatives of the subtracted planet model. A limb darkening
  error of +-0.15 on KOI-189.01 (1.8 % deep) left a residual inside the
  transit that the moon window took as a moon in 10 of 20 synthetic planets
  without a moon. `fit_planet_shape = False` turns them off, and
  `emls_results.json` gives them (`planet_shape_corrections`). New inputs
  `--impact_param` and `--fix_impact_param` (`fix_impact_param=True`) set the
  impact parameter and keep it in the planet fold fit.
- EMLS planet depth and mid-times fitted with each moon: a moon inside the
  planet transit in most epochs deepened the fold fit by its mean depth and
  pulled each epoch's fitted mid-time towards itself (shift versus moon
  offset correlation +0.95 on Kepler-1514 b, +0.92 on KOI-189.01), and the
  subtraction left that depth and those shifts back in the moon window
  (+300 ppm on Kepler-1514 b, +700 ppm on KOI-189.01 with an Rp/5 moon).
  The search still stacks the epochs in the frame of the moon with one moon
  template; it now fits that window together with one planet depth
  correction shared by all epochs and one mid-time correction per epoch (the
  derivatives of the subtracted planet model with respect to its depth and
  to each epoch's mid-time), before the upper outlier clipping, and divides
  the SNR by the uncertainty those corrections add, and the chi-squared gain
  of the residual spectrum by its square (without it, noise runs reached a
  residual SDE of 6.9, above a 3 R_earth moon at 6.6). The null searches, the
  leave-one-out SNR and the epoch figures use the same fit. Rp/5 moons went
  from SNR 3.96 (FAP upper 0.016, not detected) to 5.71 (FAP 0.0005,
  detected) on Kepler-1514 b and from 6.2 to 14.1 on KOI-189.01, with
  controls at FAP 0.52 and 0.030; the search takes about 20 % longer and the
  nulls up to 70 % longer. `emls_results.json` gives the corrections at the
  best moon (`planet_depth_correction_ppm`, `planet_t0_shifts`);
  `fit_planet_t0 = False` keeps the depth correction only.
- EMLS injection before detrending (audit item A2): with the EMLS
  detrending, an injected moon is added to the undetrended curve, so
  recovery includes the detrending loss; the null pseudo-epochs are detrended
  the same way.
- EMLS per-epoch baseline (audit item A3): each epoch is divided by a straight
  line fitted to the points outside the widest moon window, not by a
  constant, so a residual slope does not move the planet mid-time (t0 rms
  0.24 min at +-3000 ppm/d, was 1.27 min) and a moon cannot shape it.
- EMLS SNR under correlated noise (audit item H11): the SNR is divided by a
  red-noise factor beta (Pont, Zucker & Queloz 2006), measured away from
  every transit and moon window by binning at the moon transit duration and
  comparing adjacent bins with the white-noise expectation; beta below one is
  set to one. With 20 % of the variance in AR(1) noise (0.1 d), runs above
  SNR 5 fell from 19/20 to 0/20; white noise is unchanged (beta 1.03).
  `emls_results.json` records `red_noise_factor` and `red_noise_measured`.
- EMLS template amplitude and moon radius (audit items H13, H14): the
  template amplitude is the weighted least-squares value, not the template
  peak set to the mean depth (about 12 % low), and the radius is inverted
  from it through the template set instead of sqrt(mean depth), which was
  19 % low at b = 0.9. Noiseless moons now give the amplitude within 1 % and
  the radius within 0.1 % for b up to 0.9.
- EMLS reports one hypothesis (audit items H7, H8): the SNR selects the
  period and phase, and the SNR, the SDE of the SNR spectrum (`sde`, a
  diagnostic) and the radius all come from that hypothesis, so they reproduce
  from one `search` call. The residual-spectrum SDE stays as `max_sde`, a
  diagnostic.
- EMLS injection recovery (audit item I1): `recovered` now needs a detection
  (false-alarm probability below the threshold), moon times within half a
  moon transit of the injected ones, and the period within 5 %. A sampling
  alias with matching times sets `recovered_alias` instead. Without a
  false-alarm probability both are None. Before, an undetectable moon was
  "recovered" 82 % of the time by chance. The period counts only when the
  injected period is the nearest member of its alias family
  1/P' = 1/P + k/P_planet: with the 5 % tolerance alone, the k = 1 alias of a
  10 d moon of Kepler-1514 b (217.8 d), 4.4 % away, was counted as the
  period. The nearest alias order is logged and kept as `injection_alias_k`.
- EMLS planet fit: the folded transit is fitted in duration, impact parameter
  and radius (T14, b, rp) instead of a/R* bounded to 2 %, so a transit longer
  than the catalog stellar density allows no longer leaves a moon-like
  residual. On a/R* 15 % low, the fitted T14 is within 2 % and the stacked
  residual below 5 % of the depth. The fit starts from several impact
  parameters, because b, rp and T14 are degenerate for grazing transits.
- EMLS: the moon durations and templates use the fitted a/R*, inclination
  and impact parameter. The semi-major axis in AU still sets the Hill sphere
  and the moon offsets.
- EMLS: each transit's mid-time has a Gaussian prior around the linear
  ephemeris, as wide as the ephemeris uncertainty at that transit plus the
  largest planet TTV a searched moon can cause: the heaviest moon
  (the Chen & Kipping mass of the largest searched radius, capped at the
  largest moon density) on the widest searched orbit
  (half the Hill period) moves the planet a_m M_m / (M_p + M_m) from the
  barycentre. `--ttv_prior_minutes` overrides it, and 0 removes the prior.
  The ephemeris uncertainty comes from the T0 and period errors of the
  `fit_[n]` results, sqrt(sigma_T0^2 + (n sigma_P)^2). Without them it is the
  uncertainty of a linear ephemeris fitted to the other transits' timing
  precisions (Carter et al. 2008), so a transit's own noise is not counted
  twice. `emls_results.json` records the allowance and the ephemeris source.
  Both per-transit fits bound t0 to half a duration.
- EMLS: a transit whose fit does not converge or whose t0 stops at its bound
  is dropped and listed in `epochs_dropped_fit`. A per-transit radius at its
  bound is kept and listed in `epochs_flagged_rp`. A fold fit at a bound is
  warned about and recorded in `fold_fit`.
- EMLS: a transit with a high in-transit residual RMS is kept and listed in
  `epochs_flagged_rms` instead of being dropped, because a moon dip inside
  the transit also raises it.
- EMLS: the run measures how much of the best moon signal the planet fit
  absorbs, by injecting it with the fitted geometry before the fit and
  repeating the fit, and records it as `planet_fit_absorbed_fraction`. When
  the data already contain that moon, the value is a lower bound. A moon within 0.3 T14 of the planet
  loses 21 % of its depth with a radius bound of 0.05 R_earth, 63 % with
  0.5 R_earth and 70 % with 2 R_earth, so the `fit_[N]` radius error, which
  bounds the fold radius, matters.

- EMLS: the planet fits and moon templates are averaged over the exposure
  (`exposure_time` in `ExoMoonLeastSquares`; in `sherlockpipe.emls`,
  `--exposure_time` or the median point spacing of the light curve). On
  30-minute data the
  planet model now matches the exposure-averaged transit within about 2 ppm
  instead of 826 ppm, and the moon templates within 0.2 % of the depth
  instead of 21-30 %. Data at 2-minute cadence or shorter are unchanged.
  The averaging uses sub-exposure midpoints, because batman's own
  supersampling converges slowly at long cadence.
  The Pandora moon injected by `run(inject_params=...)` is averaged the same
  way, so injection tests compare like with like.
  The command measures one exposure for the whole curve as its median point
  spacing, which also covers binned curves. It does not read `EXPTIME` from
  `properties.yaml`, which only selects the downloaded cadences. A curve that
  mixes cadences is modelled with its median spacing, which follows the
  cadence with the most points. The run then warns and names each cadence
  with its share of the points and of the time, which `emls_results.json`
  records as `cadences` and `mixed_cadence`. A `--exposure_time` that
  matches none of the cadences is warned about too.
- EMLS: the SDE spectrum no longer contains placeholder scores. A hypothesis
  without a dip, or with a brightening, scores exactly as the null, and every
  positive dip is fitted, including dips shallower than `min_radius`. A
  best-SNR radius below the range is flagged (`best_snr_radius_below_range`,
  `best_radius_below_range`). On noise the SDE no longer piles up at
  sqrt(N - 1).
- EMLS: a best-SNR moon radius above `max_radius` is reported as measured and
  flagged (`best_snr_radius_above_range`, `best_radius_above_range` in
  `emls_results.json`) with a warning, because the dip is deeper than any moon
  searched for.
- EMLS: remove the call to the never-committed `sherlockpipe.exomoon_ir`
  assessment module, which logged a traceback on every run. The run now states
  that no false-alarm assessment is applied.
- EMLS: fix a set of defects in the exomoon search (`sherlockpipe/exomoon.py`)
  found by an audit of the algorithm. Among them: the first epoch was counted
  twice, the physical constants were approximate, alpha refinement used the
  wrong polynomial coefficient, the SDE was read at the wrong index, and the
  out-of-transit weighting differed between the null and moon models.
- EMLS: the maximum moon offset is now `a_m / v_p`, independent of the impact
  parameter and of the maximum moon radius.
- EMLS: moon depth and SNR are measured against the surrounding out-of-window
  flux, with the noise of both means, so baseline offsets and outlier clipping
  no longer count as signal.
- EMLS: each epoch is divided by its out-of-transit median before the planet
  fits, so a constant normalisation offset no longer leaves a step after the
  planet is subtracted.
- EMLS: alpha uses the same reference epoch in injection, search and recovery;
  injected and recovered moon times are paired by epoch; a NaN SNR no longer
  hides a period; and the planet duration comes from the fitted model rather
  than from the data sampling.
- EMLS catalog driver: KOI targets load and reach the search.

### Added

- Expose GTLS as SHERLOCK's GPU TLS backend, with GPU device selection and
  backend contract tests.
- Add ExoMoon analysis and calibrated EMLS-IR resources, alongside improved
  candidate vetting, scoring, and light-curve handling.

### Changed

- Update WATSON integration to `dearwatson==2.0.0`, with compatible
  `exoml==1.4.0`, `lcbuilder==0.27.0`, and `alexfitter==1.2.20` dependencies.
- Document the CUDA 13/CuPy installation profile and Poppler requirements for
  WATSON report generation.
