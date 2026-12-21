=============================================
Single transits (MORIARTY)
=============================================

The ``moriarty`` module looks for transit events that happen only once in the light curve, or too few times for the
periodic search to accept them. It runs on the results directory of a SHERLOCK search.

MORIARTY scores every cadence of the light curve with the fine-tuned SANTO network of ``exoml`` and runs the chain of
the calibrated single-transit catalogue search (``exoml.santo.single_transits.search_star``): the light curve is cut
into segments, the network regions become events, the a priori rules (known transits, gaps, momentum dumps, the
window) select them, each event is characterized (box fit with a polynomial baseline, S/N corrected for red noise,
transit shape against a step, a sinusoid and a polynomial, periods allowed by the duration, the star and the other
epochs, planet radius, centroid, pointing and background checks from ``lc_data.csv``) and the calibrated decision is
applied. Then the WATSON single-transit cards (``dearwatson``) are computed for every event and the report is written.

Known transits. The signals of the SHERLOCK search given with ``--candidates``, the objects of interest of the target in
the TOI, CTOI, KOI and K2 catalogues that SHERLOCK keeps in ``~/.sherlockpipe`` (unless ``--no_catalog_mask``; with their
ephemeris uncertainties, CTOI epochs included) and the transits that the SHERLOCK run removed from the
light curve (``INITIAL_TRANSIT_MASK`` and ``INITIAL_OIS_MASK``, which lcbuilder deletes before ``lc_predetrends.csv`` is
written; the search lists them in ``transit_masks.csv``) are passed to the search as known transits: an event at one of
them is rejected with the reason *known transit*. Those events are not new: the report lists them apart, in a table of
the known transits with how many of their transits fall on the light curve and how many the network found, without
cards or pages (``events.csv`` keeps them). The a priori gap rule of the calibrated search counts the cadences of
a known transit as missing data, whether they were removed or not, so a star with a short-period planet keeps only part
of its light curve open to new single transits.

Signals of the run. The other signals of the SHERLOCK search (every row of ``candidates.csv`` not given with
``--candidates``) are **not masked**: the search runs on the whole light curve, without the gaps that masking leaves, and
an event that falls on a transit of one of them (by the same known-transit rule, with the ephemeris of its fit when
``fit_[N]`` exists) gets that signal number in the column ``sherlock_signal`` of ``events.csv`` and is listed apart with
the known transits, as "SHERLOCK signal N (not masked)". So a run without ``--candidates`` already tells which events
are transits of signals SHERLOCK found and which are not; ``--candidates`` is only needed to take a signal out of the
search, for example when its transits are so frequent that their events crowd the report.

Rules coverage. The first page of the report gives the **rules coverage**: the
fraction of the observed time (the stretches of data between gaps of 0.5 d or more) where the rules would accept a new
transit of 1, 2 and 4 h. On TOI-2079, whose planet b has a period of 1.49 d, it is 95, 91 and 85 % without known
transits and 69, 50 and 20 % with planets b and c masked.

Pixels. The pixel panels and cards of the sheets (mean image, out-of-transit minus in-transit image, own photometry,
location of the dip) use the target pixel files that the run keeps in ``tpfs/`` (the cadence of the light curve, no
download) and a TESScut cutout of the full-frame images only for the events no local file covers. With short transits
this matters: a 1.2 h transit has about two 1800 s full-frame images inside it, too few for the photometry.

Usage
-----

Run it from the results directory of the target, or give it with ``--object_dir``:

.. code-block:: bash

   # Search single transits, masking the transits of candidates 1 and 2 that SHERLOCK already found
   python3 -m sherlockpipe.moriarty --candidates 1,2,3

   # Without the online checks of the cards, with 4 processes for the characterization
   python3 -m sherlockpipe.moriarty --offline --cpus 4

The first time it runs, the model (47 MB, the asset of the ``exoml`` release ``moriarty-model-1``) is downloaded to
``~/.exoml/models`` and its SHA256 is checked. This needs an internet connection. ``--model`` or the environment
variable ``EXOML_MORIARTY_MODEL`` use a copy that is already on disk.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Option
     - Meaning
   * - ``--object_dir``
     - Absolute path of the results directory, when it is not the current one.
   * - ``--candidates`` [none]
     - Signals of the SHERLOCK search (rows of ``candidates.csv``, 1-based, comma separated, e.g. ``1,2,3``) whose
       transits are known, so that MORIARTY looks for single transits on the light curve without them: one transit
       duration at each side of every mid-transit is left out of the baselines and an event close to one of them is
       rejected by the rules and listed apart. The ephemeris of the fit (``fit_[N]``) is used when it exists. The
       signals not given here are not masked: they only name the events on their transits (``sherlock_signal``).
       ``--mask_candidate`` is the old name and still works.
   * - ``--no_catalog_mask``
     - Do not take the objects of interest of the target in SHERLOCK's TOI, CTOI, KOI and K2 catalogues as known
       transits (they are by default; a catalogue that is not downloaded is skipped).
   * - ``--lc_file`` [``lc_predetrends.csv``]
     - Light curve of the results directory to analyse. The calibration used the light curve before any detrend.
   * - ``--min_score`` [0.5]
     - Events whose network score is below it are not reported. ``--threshold`` is a deprecated alias.
   * - ``--cpus`` [1]
     - Processes for the characterization of the events.
   * - ``--offline``
     - Do not query the TIC, TESScut, SkyBoT and ExoFOP for the cards (those cards are then grey).
   * - ``--model`` [none]
     - Path of the fine-tuned SANTO model.
   * - ``--batch_size`` [1024]
     - Batch size of the network predictions (speed and memory only: the scores do not depend on it).
   * - ``--disable_snr_projected``
     - Deprecated and ignored: the calibrated search has no projected S/N filter.

What is reported and what the colours mean
------------------------------------------

**Every event whose network score reaches** ``--min_score`` (0.5) **is reported**, with one card per check:

* **Red**: a mandatory filter of the calibrated search fails: the a priori rules or the characterization (``Rules``),
  the S/N corrected for red noise (at least 5), the transit shape (delta BIC at least 25.64), the distance to a gap of
  0.5 d or more, or to a segment edge (at least 0.5 d), and the background veto (the background rises between 0.5 and
  1.5 times the depth during the event, with p < 0.01). The background is measured within two durations of the
  mid-time, so scattered light hours away from the event does not count.
* **Amber**: an optional check warns (centroids, pointing, known asteroids, neighbours, the photometry and the location
  of the dip in the full-frame images, the other epochs...), even strongly (its note then says ``strong``), or the
  network score is below its calibrated threshold (0.90 for cadences below 1200 s, 0.55 from 1200 s).
* Green: nothing to report. Grey: not measured (e.g. offline). Blue: information (a TOI, or other dips that a period
  would explain).

An event passes every calibrated filter (``candidate`` in ``events.csv``) when it has no red card and its network
card is not amber. The two shared-time vetoes of the catalogue search (events at the same time on many stars, made by
the spacecraft) need many stars observed at the same time and are **not applied** to one star: before trusting an
event, check whether other stars of the same sector show a dip at the same time.

The background card adds the background of ``lc_data.csv`` back to the flux that lcbuilder keeps, which is the PDCSAP
flux (there is no SAP flux in the results directory), so in a crowded aperture that check is approximate. The
background veto of the search has the calibrated limits; the catalogue search of the paper measured the background in a
wider window when the data allowed it, so a few events can have another background value than in that search.

Results
-------

The results are written to a ``moriarty`` directory inside the results directory, or ``moriarty_1,2`` when candidates
1 and 2 are masked. The previous results of the same directory are replaced only when the new search has finished.

* ``events.csv``: every event of the search (``exoml`` ``EVENT_COLUMNS``): ``t0``, ``duration_h``, ``depth_ppt``,
  ``snr_red``, ``shape_dbic``, ``max_score``, ``gap_distance_d``, the background, centroid and pointing statistics, the
  periods and the planet radius, ``selection`` and ``status``, one ``pass_*`` column per filter and ``candidate``, and
  ``sherlock_signal``: the number of the SHERLOCK signal (row of ``candidates.csv``) whose transit the event falls on,
  empty when it falls on none (signals given with ``--candidates`` are masked instead, see above).
* ``scores.csv``: the network score of every cadence (``time``, ``score``).
* ``cards.csv``: one row per event, from the most to the least worrying (a red card counts 3, an amber card 1), with
  the ``page`` of its sheet in the report, its ``verdict`` (red, amber, green, grey) and, per card,
  ``<card>_colour``, ``<card>_value`` and ``<card>_note``. It is not written when the cards cannot be computed.
* ``<object id>_moriarty.pdf``: the report, A4 landscape with the SHERLOCK header. The first page has the star, the
  settings of the run (the calibrated thresholds, the masked candidates, the model, the versions) and the counts of
  events by verdict; the second page the whole light curve and the network score with every event shaded in the colour
  of its verdict and numbered; then the table of cards of all the events, with links to the sheets; then **one page per
  event, red events included**, in the order of the table: the WATSON single-transit sheet (the segment, the event with
  the box fit and the alternative models, the background added back, the centroids, the pointing, the network score,
  the pixels (the target pixel file of the run, or a full-frame-image cutout when online) with the location of the dip,
  and the periods allowed by the other epochs).
* ``transit_masks.csv`` in the results directory, written by the search (not by MORIARTY): the transits removed from
  the light curve before the search, read by MORIARTY as known transits.
* ``moriarty.log`` in the results directory: the log of the run, with one line per event and the filters it fails.

The report never stops the search: every section is built on its own and a section that fails is replaced by a line
that says why; if the cards cannot be computed, the table shows the filters of the search instead and there are no
sheets. The PDF is written aside and renamed at the end.

API Reference
-------------

.. autosummary::
   :toctree: _autosummary
   :template: custom-module-template.rst
   :recursive:

   sherlockpipe.moriarty
   sherlockpipe.single_transits
