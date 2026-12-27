=============================================
SHERLOCK PIPEline
=============================================

The SHERLOCK PIPEline enhances the process of searching transiting exoplanet candidates by giving the astronomer
many of the tools needed to perform the job in the discovery phase of new candidates, easing the research procedures
by abstracting the scientist of cumbersome, monotone and sometimes code-demanding tasks. At the end, SHERLOCK has
become an end-to-end scientific software, starting from the plain search of transiting exoplanet candidates and
finishing with their ground-based observation plans. Every step is a command that you launch with
``python3 -m sherlockpipe.<module>`` and that reads and writes the results directory of the target, which is created
by the search (the injection and recovery does not read it: it has its own properties file):

.. list-table::
   :header-rows: 1
   :widths: 22 38 40

   * - Step
     - Command
     - Page
   * - Search for candidates
     - ``python3 -m sherlockpipe --properties my.yaml``
     - :doc:`search-proc`
   * - Bayesian fit
     - ``python3 -m sherlockpipe.fit --candidate N``
     - :doc:`fit-module`
   * - Vetting and statistical validation
     - ``python3 -m sherlockpipe.vet --candidate N``
     - :doc:`vet-module`
   * - System stability
     - ``python3 -m sherlockpipe.stability --candidate 1,2``
     - :doc:`stability-module`
   * - Observation plan
     - ``python3 -m sherlockpipe.plan --candidate N --observatories obs.csv``
     - :doc:`plan-module`
   * - Exomoon search (EMLS)
     - ``python3 -m sherlockpipe.emls --candidate N --exposure_time auto``
     - :doc:`exomoon-module`
   * - Single transits (MORIARTY)
     - ``python3 -m sherlockpipe.moriarty``
     - :doc:`single-transits-module`
   * - Injection and recovery (MATRIX)
     - ``python3 -m sherlockpipe.ir --properties matrix.yaml``
     - :doc:`ir-module`
   * - Metadata, tidal locking, TTVs and others
     - ``python3 -m sherlockpipe.update`` ...
     - :doc:`tools-module`

``N`` is the number of the candidate: the row of the ``candidates.csv`` file of the search, starting at 1. For a
complete example that chains the steps, see :doc:`complete-workflow`.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   search-proc
