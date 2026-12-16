.. SHERLOCK PIPEline documentation master file, created by
   sphinx-quickstart on Thu Jul  8 08:43:51 2021.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

=============================================
Fit Module
=============================================

The ``fit`` module in SHERLOCK allows you to perform Bayesian parameter estimation for exoplanet transit models. This module integrates with ``allesfitter`` to provide a comprehensive fitting environment.

Overview
--------

The fit module is responsible for:

- Preparing light curve data for model fitting
- Setting up priors and model configurations
- Running MCMC or Nested Sampling algorithms
- Generating posterior distributions
- Creating diagnostic plots and fit reports

Usage
-----

The fit module is run from the results directory of the target, or with ``--object_dir`` (absolute path):

.. code-block:: bash

   # Fit candidate 1 of the search
   python3 -m sherlockpipe.fit --candidate 1

   # Fit two candidates together
   python3 -m sherlockpipe.fit --candidate 1,2

   # A fit described by a properties file, for a signal that is not in the candidates of the search
   python3 -m sherlockpipe.fit --properties fit.yaml

The results are written to ``fit_[N]`` in the results directory (``fit_[1, 2]`` for several candidates), with the ``main`` fit of
allesfitter, the fits of the odd and even transits, ``fit.log`` and the report. See
`examples/fitting <https://github.com/PlanetHunters/SHERLOCK/tree/master/examples/fitting>`_ for properties files.

The main options:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Option
     - Meaning
   * - ``--candidate``
     - Candidates, as a comma separated list (1-based), used for the noise estimation and for the fit.
   * - ``--only_fit_candidate``
     - Candidates to fit, when they are fewer than the ones given with ``--candidate``.
   * - ``--only_initial``
     - Stops after the initial fit.
   * - ``--mcmc``
     - Samples with MCMC instead of the default nested sampling. ``--tolerance`` (0.01) is the tolerance of the nested sampling.
   * - ``--detrend`` [``gp``]
     - ``gp`` or ``no``: the detrending that is fitted together with the transit.
   * - ``--fit_orbit``
     - Fits the eccentricity and the argument of periastron.
   * - ``--disable_odd_even``, ``--odd_even_tolerance``
     - Disables the odd-even fits, and the tolerance of their comparison.
   * - ``--rho_err_multi``, ``--sigma_err_multi``, ``--yerr_err_multi``
     - Sigma multipliers of the error of the stellar density, the GP sigma and the flux errors in the final fit (1 by default).
   * - ``--cpus``
     - Number of processes.
   * - ``--gpu``
     - Runs the noise estimation and the nested sampling on an NVIDIA GPU (see below). It cannot be used with ``--mcmc``.

Fit on the GPU
--------------

.. code-block:: bash

   python3 -m sherlockpipe.fit --candidate 1 --gpu

It needs an NVIDIA GPU and CuPy, installed as for the GPU searches (see :doc:`installation`). Off by default. If CuPy or the GPU
are missing, the command stops with the reason before it touches the results of a previous fit.

- The noise estimation and the nested sampling of the main, odd and even fits run on the GPU. The figures and the report are made
  on the CPU with one process, so ``--cpus`` has no effect.
- The model, the priors and the files are the ones of the CPU fit. Each random walk of the sampler takes 32 steps, about
  as many as on the CPU, and 100 with ``--fit_orbit``. The posteriors agree within the noise of the sampling but are not identical.
- The GPU is the first one CuPy sees: choose another with ``CUDA_VISIBLE_DEVICES``. ``GPU_DEVICE_ID`` is only for the search.
- The TTV fit (``sherlockpipe.ttvs``) always runs on the CPU.

Fit report
----------

When the fit ends, ``<object id>_fit.pdf`` is written next to the results (in ``fit_[n]/main``). It is a landscape
document with, for every fitted candidate (SOI), three pages, and a last page shared by all of them:

1. the summary: a verdict, the folded transit with the posterior model, the key parameters against their priors
   (including the stellar density, with the one of the star as a reference) and the limb darkening and noise;
2. the consistency: the odd and even fits against the main one, and every transit against the posterior model;
3. the corner plot of the radius ratio, the impact parameter, the stellar density, the duration, the depth and the
   period;
4. (once, at the end) whether the nested sampling converged and whether the noise, once the Gaussian process baseline
   is removed, is white.

A posterior that piles up against the edge of its prior, a stellar density that disagrees with the one of the
orbit, or odd and even fits that sit at the edge of their priors are reported as warnings. The files of
allesfitter (``results/ns_corner.pdf``, ``ns_trace.pdf``, ``ns_fit_*.pdf``, the tables, the ``odd`` and ``even``
folders and the logs) are kept as they are. A failure writing the report never breaks the fit.

API Reference
-------------

.. autosummary::
   :toctree: _autosummary
   :template: custom-module-template.rst
   :recursive:
   
   sherlockpipe.fit
   sherlockpipe.bayesian_fit

Integration with External Packages
----------------------------------

The fit module uses ``allesfitter`` as its main backend for parameter estimation. This integration allows SHERLOCK to leverage:

- Multiple sampling algorithms (emcee, dynesty)
- Comprehensive model capabilities
- Publication-ready plotting functions
