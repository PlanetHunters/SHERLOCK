=============================================
Injection and Recovery Module (MATRIX)
=============================================

The ``ir`` module answers how small a planet, and at which period, the search could have found in the light curve of a target. It
injects synthetic transits over a grid of periods, radii and epochs and tries to recover each one. It is
`MATRIX <https://github.com/PlanetHunters/tkmatrix>`_ (``tkmatrix``), which SHERLOCK installs and launches as it is.

Usage
-----

.. code-block:: bash

   python3 -m sherlockpipe.ir --properties properties.yaml

   # Write the results somewhere else than the current directory
   python3 -m sherlockpipe.ir --properties properties.yaml --dir /path/to/output

   # Keep the injected light curves, or continue an interrupted run
   python3 -m sherlockpipe.ir --properties properties.yaml --preserve
   python3 -m sherlockpipe.ir --properties properties.yaml --resume

It is the same as ``python3 -m tkmatrix`` with the same options.

.. important::

   The properties file is the one of **MATRIX**, not the one of a SHERLOCK search, and the module does not read the results
   directory of a search. Write in it the detrending, the masks and the limits that you want the recovery to use.

A small example:

.. code-block:: yaml

   TARGET: 'TIC 220513363'
   SECTORS: [1]
   AUTHOR: 'SPOC'
   EXPOSURE_TIME: 120
   MIN_PERIOD: 1
   MAX_PERIOD: 10
   STEPS_PERIOD: 10
   MIN_RADIUS: 0.5
   MAX_RADIUS: 3
   STEPS_RADIUS: 10
   PHASES: 4
   DETREND_WS: 0.5
   CPUS: 8

``PHASES`` is the number of epochs of each period and radius, so this grid has 400 scenarios and each one is a search. Every property
is explained in the
`reference file <https://github.com/PlanetHunters/tkmatrix/blob/master/tkmatrix/properties.yaml>`_ of MATRIX.

Results
-------

The run creates a ``<target>_ir_<n>`` directory, for example ``TIC220513363_ir_0``:

- ``a_tls_report.csv``: one row per scenario, with whether it was found, and the SNR, SDE, period, epoch and duration recovered.
- ``a_tls_report_per_run.csv``: the same for every search run of each scenario.
- ``inj-rec.png``: the map of the recovery rate over period and radius.

With an ``RV`` block in the properties it does the injection and recovery of radial velocities. See the
`documentation of MATRIX <https://tkmatrix.readthedocs.io/>`_ for that and for how to cite it.

API Reference
-------------

.. autosummary::
   :toctree: _autosummary
   :template: custom-module-template.rst
   :recursive:

   sherlockpipe.ir
