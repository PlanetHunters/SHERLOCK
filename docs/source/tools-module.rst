=============================================
Other tools
=============================================

Besides the search and the follow-up modules, SHERLOCK has some commands that you will need less often.

Metadata update
---------------

SHERLOCK uses the catalogs of TOIs, KOIs and EPICs, which the missions keep updating. The first execution downloads them,
and you can refresh them with:

.. code-block:: bash

   python3 -m sherlockpipe.update            # only if the last update is old enough
   python3 -m sherlockpipe.update --force    # ignore the timestamp and update now
   python3 -m sherlockpipe.update --clean    # remove everything and download it again (implies --force)
   python3 -m sherlockpipe.update --only_ois # refresh only the objects of interest

You can also ask the search to refresh the objects of interest before it starts with ``UPDATE_OIS: True`` in your properties
file.

Tidal locking
-------------

``python3 -m sherlockpipe.tidal --candidate N`` computes the time that a planet needs to become tidally locked, with the
formalism of Holman and Tremaine (2001), for candidate ``N`` of the results directory. It reads ``candidates.csv`` and
``params_star.csv``. Instead of a candidate, ``--properties planet.yaml`` takes the parameters of a planet from a YAML file.
``--object_dir`` gives the results directory when it is not the current one.

Transit timing variations
-------------------------

``python3 -m sherlockpipe.ttvs`` measures the timing variations of the transits of a fitted candidate. It fits every transit
with ``allesfitter`` nested sampling, with the ephemeris fixed to the best fit of the main fit, and writes the results and the log
to a ``ttvs`` directory. Run it on the results of a fit, the ``fit_[N]/main`` directory, or give that directory with
``--object_dir``. ``--cpus`` sets the processes, ``--ttvs_error`` (0.07 days by default) the error window of each single
transit fit, and ``--only_initial`` only shows the initial guess of the timings without running the fit.

Interior prediction (Haunter)
-----------------------------

``python3 -m sherlockpipe.haunter --input_csv planets.csv`` predicts the radius, the entropy and the temperature at 1000 bar and
the ``f_s`` of the interior of a planet from its mass, core mass fraction, envelope metallicity, water core metallicity and surface
temperature and pressure. It is a standalone script that the search does not use. ``--output_csv``, ``--batch_size``
and ``--model_dir`` complete it. It downloads its models the first time it runs.

.. note::

   This script needs the models of the Haunter version that its release of ``exoml`` expects. Since ``exoml`` 1.5.0, whose Haunter
   was rebuilt (other inputs and outputs and another architecture), the models that the script downloads fail to load, and it stays
   unusable until new models are published.

SHERLOCK as a service
---------------------

``python3 -m sherlockpipe.service`` watches a directory and runs the SHERLOCK tasks that the users drop there as YAML files:
a search, and for the directories of a previous search the fit, vetting, plan and stability whose properties files are present. It
needs ``--input_dir`` (the drop-in directory), ``--working_dir``, ``--output_dir`` (where the results are moved) and ``--cpus``, and
``--pa``, the application password used to send an email notification when a task ends. It checks the directory every minute
and removes the old outputs daily.

.. note::

   ``apscheduler`` is not installed with SHERLOCK, and this command needs it: ``python3 -m pip install apscheduler``.

API Reference
-------------

.. autosummary::
   :toctree: _autosummary
   :template: custom-module-template.rst
   :recursive:

   sherlockpipe.update
   sherlockpipe.tidal
   sherlockpipe.ttvs
   sherlockpipe.haunter
