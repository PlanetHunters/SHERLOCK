.. SHERLOCK PIPEline documentation master file, created by
   sphinx-quickstart on Thu Jul  8 08:43:51 2021.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

=====================
Search for candidates
=====================

The candidates search is the entrypoint of the **SHERLOCK PIPEline**. The first action that the astronomer might want
to check on a lightcurve is a search of transiting candidates signals. From a friendly usage perspective, the easiest
way to perform a search process is by running:

``python3 -m sherlockpipe --properties yourPropertiesFile.yaml``

You only need to provide a YAML file with any of the properties contained in the internal
`properties.yaml <https://github.com/PlanetHunters/SHERLOCK/blob/master/sherlockpipe/properties.yaml>`_
provided by the pipeline. You'd need to fill at least one object under the ``TARGETS`` section for the
pipeline to do something. If you still have any doubts please refer to the
`examples/properties <https://github.com/PlanetHunters/SHERLOCK/tree/master/examples/properties>`_ directory

.. warning::

   Set ``EXPTIME``, the cadence of the light curve in seconds (``EXPTIME: [120]`` for the TESS 2-minute data, 200, 600 or 1800 for
   the full-frame images), globally or for each target. With the default empty value a target such as TIC 305048087 gets no light
   curve: the run ends with ``AttributeError: 'NoneType' object has no attribute 'time'`` in the log although the command exits
   with code 0. Choosing the ``AUTHOR`` is not enough.

Additionally, you could only want to inspect the preparation stage of **SHERLOCK** and therefore, you can execute it without
running the analyse phase so you can watch the light curve, the periodogram and the initial report to take better
decisions to tune the execution parameters. Just launch **SHERLOCK** with:

``python3 -m sherlockpipe --properties my_properties.yaml --explore``

and it will end as soon as it has processed the preparation stages for each object. In this mode the log also lists
everything that the archives hold for the target (every author, cadence and sector), which a search does not ask for: that
listing costs 10 to 35 s of waiting for MAST and is only information. ``--results_dir`` sets the directory where the results
are written.

------------------
Preparation stage
------------------

SHERLOCK needs to identify the type of source[s] that the user has selected in order to choose the proper data cooking
flow to finally provide standard information for the target star and the photometric measurements in time series format.
The easiest way to depict the process is by following the next diagram:


.. mermaid::

   flowchart TB
       A[Prepare data] --> B{Check mode}
           B --> C[Long cadence target]
           B --> D[Short cadence target]
           B --> E[File target]
           C --> F{Mission}

           D --> Short_builder[Build Lightcurve]
           Lightkurve[/Lightcurve\] -.-> Short_builder
           Short_builder --> StarInfo[Get Star Params]

           F --> TESS_Long[Build TESS Lightcurve]
           F --> Kepler_Long[Build Kepler Lightcurve]
           F --> K2_Long[Build K2 Lightcurve]
           ELEANOR[/ELEANOR Postcard/TessCut\] -.-> TESS_Long
           LightKurve[/Kepler TargetPixelFile\] -.-> Kepler_Long
           LightKurve[/Kepler TargetPixelFile\] -.-> K2_Long
           TESS_Long --> StarInfo[Get Star Params]
           TESS_Long --> StarInfo
           Kepler_Long --> StarInfo
           K2_Long --> StarInfo

           StarInfo --> Target_lightcurve(Prepared lightcurve and star params)

           E --> HasName{Has target name?}
           File[/CSV File\] -.-> BuildFromFile
           File[/CSV File\] -.-> BuildFromFile1
           HasName -- No --> BuildFromFile[Build lightcurve]
           HasName -- Yes --> BuildFromFile1[Build lightcurve]
           BuildFromFile --> Target_lightcurve
           BuildFromFile1 --> StarInfo

           Target_lightcurve --> SelectPeriods[Select Period Limits]
           SearchZone[/Search Zone Selector/] -.-> SelectPeriods
           SelectPeriods --> CleanCurve[Clean light curve]
           CustomPreparer[/User Clean Algorithm/] -.-> CleanCurve[Clean lightcurve]
           SGRMS[/SG Smooth and RMS clean/] -.-> CleanCurve
           CleanCurve --> HighPeriod[Detrend high-amplitude freq]
           HighPeriod --> ApplyMask[Apply time and transit masks]
           ApplyMask --> PreparedData(Prepared data)


In the preparation stage the user also would be able to select some pre-settings that would modify the search
pre-conditions. One of them is the *Search Zone Selector* which will allow you to tell *SHERLOCK* to only search for candidates around the optimistic habitable zone or the
restricted habitable zone of the star. In addition, you could give your own `SearchZone <https://github.com/PlanetHunters/SHERLOCK/tree/master/sherlockpipe/sherlockpipe/search_zones/SearchZone.py>`_ implementation based
on the star properties.

For a complete custom *SHERLOCK* pre-processing we added the *User clean Algorithm* that you can provide with an implementation
of the base `CurvePreparer <https://github.com/PlanetHunters/lcbuilder/tree/master/lcbuilder/lcbuilder/curve_preparer/CurvePreparer.py>`_.

---------------
Search stage
---------------
Once the preparation stage is already performed, the search iterations begin. SHERLOCK uses `wotan <https://github.com/hippke/wotan>`_ to generate ``N``
different lightcurves whose main difference is the window size of the detrending algorithm used to generate them. That
is, we increase the window size from the lowest possible value that would not affect a long transit until an upper value
that can be customized by the user. To illustrate the search algorithm we provide the next figure:

.. mermaid::

   flowchart TB
       A[Detrend target lightcurve] -.-> B[/Detrended light curves\]
       A --> C[Search for candidate]
       ModelTemplate[/Transit Template/] -.-> C
       B -.-> C
       C --> D[Compute best candidate for lightcurve]
       D --> F{More detrends?}
       F -- Yes --> G[Select different window size]
       G --> C
       F -- No --> Compute[Compute Best Signal]
       D -.-> Signals[/Selected signals set\]
       Signals[/Selected signals set\] -.-> Compute
       SelectionAlgorithm[/Selection Algorithm/] -.-> Compute
       Compute --> Good{Bad signal or max runs reached?}
       Good -- No --> Mask[Mask selected signal]
       Mask --> C
       Good -- Yes --> End(No more signals)


We will proceed to explain some of the boxes from the diagram. The *Transit Template* one represents the selected option
of the kind of transit shape to be searched for into the folded light curve:

* **tls**: A batman-modeled transit shape (the default, ``FIT_METHOD: "tls"``).
* **bls**: The classical Box-Least Squares model; ``bls-periodogram`` uses its periodogram.
* **grazing**: A grazing transit model.
* **tailed**: An approach to a tailed-object transit model like comets or disintegrating planets (this is currently included as an experimental feature).
* **custom**: You can even implement your own transit model by extending our custom ``foldedleastsquares`` (fork from ``transitleastsquares``) `TransitTemplateGenerator <https://github.com/martindevora/tls/blob/master/foldedleastsquares/template_generator/transit_template_generator.py>`_ class and injecting it with ``CUSTOM_TRANSIT_TEMPLATE``.

The search runs on the CPU by default and uses ``CPU_CORES`` processes, which spread the periods of the search. If you have an
NVIDIA GPU, ``SEARCH_ENGINE: 'gpu'`` (and ``GPU_DEVICE_ID``) scans the periods of the TLS search on it with GTLS (the best period is then refitted
and its statistics computed as in a CPU search); see :doc:`installation`.

The injected *Selection Algorithms* is the selection of the user of the way to decide which signal is the best one for each run
(``BEST_SIGNAL_ALGORITHM``). The default is ``quorum``:

* **basic** and **basic-snr**: SHERLOCK selects the signal with the highest SDE (or SNR) from all the detrended light curves of the current run.
* **border-correct** and **border-correct-snr**: SHERLOCK corrects the SDE (or SNR) of the signal of each detrended light curve depending on how many of its transits take place beside empty-data regions, so it chooses signals whose transits are well observed.
* **quorum** and **quorum-snr**: Built on top of the border correct algorithms, they also count how many detrends agree on the same signal. ``QUORUM_STRENGTH`` scales the votes and ``MIN_QUORUM`` is the share of agreeing signals below which SHERLOCK stops because the last run has no persistent signal.
* **average-spectrum**: SHERLOCK averages the residuals of all the detrends and selects the highest SDE of the average spectrum.
* **Custom algorithm**: The user can also inject his own signal selection algorithm by implementing the `SignalSelector <https://github.com/PlanetHunters/SHERLOCK/tree/master/sherlockpipe/scoring/SignalSelector.py>`_ class that we provide, and setting ``CUSTOM_SELECTION_ALGORITHM``.

The search ends when a run finds no signal over ``SNR_MIN`` and ``SDE_MIN`` or when ``MAX_RUNS`` runs have been executed.
After every run the selected signal is masked (``MASK_MODE``) and the search starts again.

---------------
Reporting
---------------

SHERLOCK writes the results of every analysed object into a new directory named after it and the sectors, for example
``TIC305048087_[2]`` (``_all`` when all of them are used):

* **<name>_search.pdf**: The results of the search in one document, the one to read first: a table with the signal that every run selected and then the sheet of each, one per page (folded transit, TLS spectrum, parameter checks and the individual transits). It is written again after every run. For an older execution: ``python3 -m sherlockpipe.search.search_report <directory>``.
* **candidates.csv**: One row per accepted signal, in the order that SHERLOCK found it. **The row number, starting at 1, is the candidate number that the fit, vetting, stability, plan and exomoon modules ask for.** The main columns are ``curve`` (the detrend it was found in), ``period`` (days), ``per_err``, ``duration`` (minutes), ``t0``, ``depth`` (ppt), ``snr``, ``sde``, ``border_score`` (the closer to 1, the farther the transits are from gaps and borders), ``oi`` (the TOI or KOI that matches it), ``rad_p`` (planet radius in Earth radii), ``rp_rs``, ``a``, ``hz`` (habitable zone), ``run``, ``score``, ``fap``, ``harmonic``, ``depth_err``, ``depth_sig``, ``transits`` and ``sectors``.
* **Object report and candidates logs**: ``<name>_report.log`` is the entire log of the run and ``<name>_candidates.log`` lists the most promising candidates at the end. Example content:

   .. code-block::

      Listing most promising candidates for ID TIC305048087_[2]:
      Detrend no. Period    Per_err   Duration  T0      Depth   Depth_err  Depth_sig  SNR     SDE
      0           5.4334    0.00760   70.66     1355.25 5.298   0.63       8.29       8.52    17.08
      1           0.9226    0.00024   10.60     1354.18 2.939   0.61       4.81       4.81    10.23

* **Run directories** (``1/``, ``2/``, ...): The png images of the detrended fluxes and their suggested transits for each run, and ``Run_N_SELECTED_...png``, the selected one. Example of one detrended flux transit selection image:

   .. image:: _static/example_run.png
      :alt: Example Run

* **Light curve csv files**: ``lc.csv`` is the light curve as built from the mission data after the pre-processing of the preparation stage (time, flux, flux error and sector). ``lc_0.csv`` is the curve that the search uses before any detrend, and ``lc_predetrends.csv`` a copy of it that other modules read, like MORIARTY. ``lc_1.csv``, ``lc_2.csv``... are the detrended ones, with the columns ``time,flux,flux_err``. ``lc_data.csv`` is the full table of the download, with the background flux, the quality flags, the centroids and the pointing motion. Example:

   .. code-block::

      time,flux,flux_err
      1816.0895073542242,0.9916135,0.024114653
      1816.0908962630185,1.0232307,0.024185425
      1816.0922851713472,1.0293404,0.024151148
      ...

* **params_star.csv**: Several parameters of the host star. **properties.yaml** and **apertures.yaml** store the properties of the run and the apertures.
* **transits_stats.csv**: The depth of every individual transit of each candidate.
* **Lomb-Scargle periodogram plot** (``periodicity``): Showing the period strengths. Example:

   .. image:: _static/periodogram.png
      :alt: Periodogram

* **RMS masking plot** (``rms_mask``): In case the High RMS masking pre-processing is enabled. Example:

   .. image:: _static/rms.png
      :alt: RMS

* **Phase-folded period plot**: In case auto-detrend or manual period detrend is enabled.

   .. image:: _static/autodetrend.png
      :alt: RMS

* **fov** and **tpfs**: The field-of-view plots (one per sector) and the target pixel files used for them. In a search they are
  made **while the signals are being searched**, so they can appear after the first runs have started; in ``--explore`` mode
  they are ready when the command ends. ``fov_Flux_pixels[S].png`` is the light curve of every pixel of the cutout: from
  ``dearwatson`` 2.4.0 it has the background that the pixels share and the slow trend of each one removed, every panel in
  units of the noise of its pixel, the first and last day of every orbit and the instants when most of the field moves at
  once in grey (not counted), and the points below -3 sigma in red. It is a screening aid: it does not say which star dips.
* **detrends**: Plots of the detrending models.

The later steps add their own directories next to these ones: ``fit_[N]``, ``vet_N``, ``emls_N``, ``moriarty`` and ``ttvs``.
