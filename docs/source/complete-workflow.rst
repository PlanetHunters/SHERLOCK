=============================================
Complete SHERLOCK Workflow
=============================================

This tutorial chains the modules of SHERLOCK, from the search of a signal to its follow-up. Every command is run in the
results directory that the search creates for the target (the one named like ``TIC305048087_[2]``), except the search itself.

Overview
--------

1. **Search**: detect transit signals in the light curve of a target.
2. **Fit**: estimate the parameters of a candidate with a Bayesian fit.
3. **Vet**: vet the candidate and validate it statistically against false positives.
4. **Stability**: assess the dynamical stability of the system.
5. **Plan**: find the transits that can be observed from the ground.
6. **Exomoons**: search for a moon around the candidate.

The candidates are numbered by the rows of ``candidates.csv``, starting at 1, and that number (``N`` below) is what the
commands ask for. Before the first search, and when you want fresh catalogs, run ``python3 -m sherlockpipe.update``.

Step 1: Search
--------------

Write a properties file with the targets and the search settings. Always set ``EXPTIME``, the cadence in seconds of the light
curve to download; without it a target with several cadences may get no light curve at all:

.. code-block:: yaml

   TARGETS:
     'TIC 305048087':
       SECTORS: [2]
   EXPTIME: [120]
   PERIOD_MIN: 0.5
   PERIOD_MAX: 15
   MAX_RUNS: 5

Look first at the preparation of the light curve, and then run the search:

.. code-block:: bash

   python3 -m sherlockpipe --properties properties.yaml --explore
   python3 -m sherlockpipe --properties properties.yaml

For more properties files see the
`examples/properties <https://github.com/PlanetHunters/SHERLOCK/tree/master/examples/properties>`_ directory. Then move into
the results directory, look through ``<name>_search.pdf`` (every run and its selected signal) and read ``candidates.csv``:

.. code-block:: bash

   cd "TIC305048087_[2]"

Step 2: Fit
-----------

.. code-block:: bash

   python3 -m sherlockpipe.fit --candidate 1

The results are written to ``fit_[1]``, with a PDF report. Several candidates can be fitted together with ``--candidate 1,2``.
For a custom configuration use ``--properties fit.yaml`` instead.

Step 3: Vetting
---------------

.. code-block:: bash

   python3 -m sherlockpipe.vet --candidate 1

The vetting uses the parameters of the fit when ``fit_[1]`` exists, so run the fit first. It writes to ``vet_1``. It needs
Poppler (``poppler-utils``) installed on the system, see :doc:`installation`.

Step 4: Stability
-----------------

For a system of several candidates, give the numbers of the ones to use:

.. code-block:: bash

   python3 -m sherlockpipe.stability --candidate 1,2

or describe the scenarios in a properties file, optionally together with the candidates:

.. code-block:: bash

   python3 -m sherlockpipe.stability --properties stability.yaml

Step 5: Observation plan
------------------------

The plan reads the ephemeris of the fit, so ``fit_[1]`` has to exist:

.. code-block:: bash

   python3 -m sherlockpipe.plan --candidate 1 --observatories observatories.csv

``observatories.csv`` lists the observatories; see the
`example <https://github.com/PlanetHunters/SHERLOCK/blob/master/examples/observatories.csv>`_. A single site can be given with
``--lat``, ``--lon``, ``--alt`` and ``--tz`` instead.

Step 6: Exomoons
----------------

.. code-block:: bash

   python3 -m sherlockpipe.emls --candidate 1 --exposure_time auto

See :doc:`exomoon-module` for the options and for how to read the result.

All in one script
-----------------

.. code-block:: bash

   #!/bin/bash
   set -e
   python3 -m sherlockpipe.update
   python3 -m sherlockpipe --properties properties.yaml
   cd "TIC305048087_[2]"
   python3 -m sherlockpipe.fit --candidate 1
   python3 -m sherlockpipe.vet --candidate 1
   python3 -m sherlockpipe.plan --candidate 1 --observatories observatories.csv
   python3 -m sherlockpipe.emls --candidate 1 --exposure_time auto

The search can run for hours and the fit and the vetting for hours or days, so launch the script in the background and read
its log, for example with ``nohup bash workflow.sh > workflow.log 2>&1 &``.
