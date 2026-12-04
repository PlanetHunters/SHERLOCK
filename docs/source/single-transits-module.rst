=============================================
Single transits (MORIARTY)
=============================================

The ``moriarty`` module looks for transit events that happen only once in the light curve, or too few times for the
periodic search to accept them. It runs on the results directory of a SHERLOCK search. MORIARTY uses the SANTO neural network
of ``exoml`` to predict, along the light curve, the probability of a transit, groups the positive regions into events, fits a
box-shaped transit to each one and estimates the orbital periods that the event and the data allow.

Usage
-----

Run it from the results directory of the target, or give it with ``--object_dir``:

.. code-block:: bash

   # Search single transits, masking the transits of candidates 1 and 2 that SHERLOCK already found
   python3 -m sherlockpipe.moriarty --mask_candidate 1,2

The first time it runs, the SANTO model is downloaded to ``~/.sherlockpipe/moriarty``. This needs an internet connection.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Option
     - Meaning
   * - ``--object_dir``
     - Absolute path of the results directory, when it is not the current one.
   * - ``--mask_candidate`` [none]
     - Candidates of the search, as a comma separated list (1-based), whose transits are masked as already known.
   * - ``--lc_file`` [``lc_predetrends.csv``]
     - Light curve of the results directory to analyse.
   * - ``--batch_size`` [256]
     - Batch size of the neural network predictions.
   * - ``--threshold`` [0.5]
     - Probability above which a region of the light curve is classified as a single transit.
   * - ``--disable_snr_projected``
     - Disables the check of the projected SNR that filters the periods whose phase-folded transits would be detectable.

Results
-------

The results are written to a ``moriarty`` directory inside the results directory: a csv with the fit of every single transit
(``<object id>_fit.csv``) and a PDF report.

API Reference
-------------

.. autosummary::
   :toctree: _autosummary
   :template: custom-module-template.rst
   :recursive:

   sherlockpipe.moriarty
   sherlockpipe.single_transits
