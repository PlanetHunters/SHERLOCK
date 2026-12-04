.. SHERLOCK PIPEline documentation master file, created by
   sphinx-quickstart on Thu Jul  8 08:43:51 2021.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

=============================================
Vet Module
=============================================

The ``vet`` module in SHERLOCK provides tools for vetting exoplanet candidates. It helps assess whether a detected transit signal is likely to be a genuine exoplanet or a false positive.

Overview
--------

The vet module implements several tests and metrics to evaluate candidate signals:

- Transit shape analysis
- Odd-even transit depth comparison
- Secondary eclipse detection
- Centroid shift analysis
- Statistical validation
- Integration with TESS and Kepler validation tools

This module leverages ``dearwatson`` , ``triceratops`` and other packages to provide comprehensive vetting capabilities.

.. note::

   The vetting report needs the Poppler commands ``pdfinfo`` and ``pdftoppm`` (``poppler-utils`` on Debian and
   Ubuntu). Without them the report fails at the end of the vetting. See :doc:`installation`.

Usage
-----

The vet module is run from the results directory of the target, or with ``--object_dir`` (absolute path):

.. code-block:: bash

   # Vet candidate 1 of the search
   python3 -m sherlockpipe.vet --candidate 1

   # Vet a signal that you describe in a properties file (see examples/properties/vet.yaml)
   python3 -m sherlockpipe.vet --properties vet.yaml

The results are written to ``vet_N`` in the results directory, with the report and the figures of the vetting. If the candidate
has been fitted (``fit_[N]/main`` exists) the vetting uses the fitted period, epoch, duration and depth, so run the fit
first. See `examples/vetting <https://github.com/PlanetHunters/SHERLOCK/tree/master/examples/vetting>`_ for properties files.

The main options:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Option
     - Meaning
   * - ``--candidate``
     - Candidate of the search (1-based).
   * - ``--properties``
     - Properties file that describes the signal when it is not a candidate of the search.
   * - ``--cpus``
     - Number of processes.
   * - ``--only_summary``
     - Creates only the summary report.
   * - ``--sectors``
     - Sectors to use.
   * - ``--gpt``, ``--gpt_key``
     - Optional GPT analysis of the report, which needs your API key.
   * - ``--triceratops_bins`` [200], ``--triceratops_sigma_mode`` [values_snr], ``--triceratops_scenarios`` [5]
     - Settings of the TRICERATOPS validation: bins of the folded curve, the way the sigma is computed, and the scenarios.
   * - ``--triceratops_light_curve``, ``--triceratops_contrast_curve``, ``--triceratops_additional_stars``
     - Your own light curve, high-contrast imaging curve and nearby stars for TRICERATOPS.
   * - ``--triceratops_external_lc_files``, ``--triceratops_filt_lcs``
     - Ground-based light curves for TRICERATOPS+ and the filter of each one.
   * - ``--triceratops_ignore_ebs``
     - Rules out the eclipsing binary scenarios in the validation. Only recommended when follow-up observations discard them.
   * - ``--triceratops_ignore_background_stars``
     - Rules out the background star scenarios. Only recommended when archival imaging discards them.
   * - ``--triceratops_resolved_companion``
     - ``yes`` if there is a resolved companion, ``no`` if there are none. Leave it unset when you do not know.

The statistical validation with TRICERATOPS is part of this command; there is no separate validation module. The
WATSON-NET neural network of ``exoml`` is part of the vetting too.

API Reference
-------------

.. autosummary::
   :toctree: _autosummary
   :template: custom-module-template.rst
   :recursive:
   
   sherlockpipe.vet

Integration with External Packages
----------------------------------

The vet module uses several external tools and libraries:

- ``dearwatson`` for candidate validation
- ``triceratops`` for false positive assessment
- Visualization libraries for diagnostic plots
