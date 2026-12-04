.. SHERLOCK PIPEline documentation master file, created by
   sphinx-quickstart on Thu Jul  8 08:43:51 2021.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

=============================================
Stability Module
=============================================

The ``stability`` module in SHERLOCK provides tools for assessing the dynamical stability of multi-planet systems. This module helps determine whether a detected planetary system configuration is physically plausible over long timescales.

Overview
--------

The stability module offers capabilities for:

- N-body simulations of planetary systems
- Assessment of orbital stability over different timescales
- Identification of unstable orbital configurations
- Determination of stable regions for additional planets
- Stability maps and visualizations

Usage
-----

The stability module is run from the results directory of the target, or with ``--object_dir`` (absolute path). It takes the
planets from the candidates of the search, from a properties file, or from both:

.. code-block:: bash

   # The system formed by candidates 1, 2 and 4 of the search
   python3 -m sherlockpipe.stability --candidate 1,2,4

   # Using a properties YAML configuration file
   python3 -m sherlockpipe.stability --properties stability.yaml

   # The candidates plus additional bodies that the properties file defines
   python3 -m sherlockpipe.stability --candidate 1,2,4 --properties stability.yaml

   # Additional optional parameters
   python3 -m sherlockpipe.stability --properties stability.yaml --years 1000 --dt 0.05 --cpus 4

   # See examples/properties/stability.yaml for the configuration file
   # `<https://github.com/PlanetHunters/SHERLOCK/blob/master/examples/properties/stability.yaml>`_

The options that set the scenarios are ``--period_bins``, ``--ecc_bins``, ``--ecc_max``, ``--inc_bins``, ``--omega_bins``,
``--omega_big_bins``, ``--mass_bins`` and ``--star_mass_bins`` (the number of values of each parameter), ``--years`` and ``--dt``
(the length and the step of the simulation), ``--repetitions``, ``--free_params`` and ``--cpus``.

The input configuration file (when used) typically includes:

- Planet masses, radii, and orbital parameters
- Simulation duration and timestep
- Output preferences for stability metrics
- Integration method settings

Stability report
----------------

The run writes ``stability_report.pdf`` next to ``stability_megno.csv`` (in ``stability`` or ``stability_<properties>``).
It is a landscape document built on the table of scenarios, so it does not depend on how the space was
parametrized (a grid in a properties file, ``--free_params``, or the posterior of a fit):

1. the stability map of two swept dimensions: the eccentricities of two bodies when both are swept (the typical
   case), otherwise the two most decisive dimensions. The other dimensions are marginalised (the median MEGNO is
   shown) and the cells where the orbits cross are hatched. With the verdict, the MEGNO distribution and the survival
   of the scenarios;
2. what drives the stability: for every swept dimension, the share of regular (MEGNO < 2.5), chaotic (up to 5) and
   unstable (5 or more, or lost) scenarios at each value, and a sensitivity ranking;
3. more maps for the other pairs of dimensions;
4. the most regular, a middle and the least stable scenario drawn from their parameters, and how the run was made.

Crossing orbits are only a hint: a resonance can keep two planets apart in a configuration whose orbits cross, so
those scenarios are simulated and counted like the others. A failure writing the report never breaks the run.

API Reference
-------------

.. autosummary::
   :toctree: _autosummary
   :template: custom-module-template.rst
   :recursive:
   
   sherlockpipe.stability

Integration with External Packages
----------------------------------

The stability module integrates with specialized N-body simulation packages to perform stability analysis, providing a user-friendly interface to configure and run these simulations within the SHERLOCK environment.
