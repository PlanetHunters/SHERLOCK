.. SHERLOCK PIPEline documentation master file, created by
   sphinx-quickstart on Thu Jul  8 08:43:51 2021.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

=============================================
Installation
=============================================

-------------
Requirements
-------------

*SHERLOCK* needs **Python 3.11 or newer** and three tools of the operating system, which ``pip`` cannot install for you:

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Tool
     - Debian and Ubuntu package
     - What needs it
   * - C compiler (``gcc``)
     - ``gcc``
     - Building some of the Python dependencies
   * - Fortran compiler (``gfortran``)
     - ``gfortran``
     - ``ellc``, which is built from source when *SHERLOCK* is installed
   * - Poppler (``pdfinfo``, ``pdftoppm``)
     - ``poppler-utils``
     - **The vetting module.** ``pdf2image`` calls these commands to convert the TRICERATOPS figures and the official
       mission Data Validation Reports into the vetting report. Without them ``python -m sherlockpipe.vet`` runs its
       checks and then fails when it builds the report. *SHERLOCK* warns at the start of a vetting if they are missing.

Install them on Debian or Ubuntu with::

   sudo apt install gcc gfortran poppler-utils

On macOS, ``brew install gcc poppler`` provides them (``gcc`` includes ``gfortran``); we have not tested it. With conda,
``conda install -c conda-forge poppler`` installs Poppler. Check them with::

   gcc --version
   gfortran --version
   pdfinfo -v
   pdftoppm -v

This is the whole list. We checked it in a clean ``python:3.11-slim`` container (Debian 12, x86-64) where only
``gcc``, ``gfortran`` and ``poppler-utils`` were installed: ``pip install sherlockpipe`` took about two minutes, every
module answered ``--help`` and a real ``--explore`` run built its light curve. Tk, HDF5, libpng, freetype, ``make``, ``g++``
and ``numpy`` or ``Cython`` installed beforehand were not needed. On a machine without a display set the environment
variable ``MPLBACKEND=Agg``.

-------------
Installing
-------------

*SHERLOCK* depends on many packages whose versions are fixed, so we strongly encourage you to use a virtual environment,
preferably a conda one (see the `conda installation guide <https://docs.anaconda.com/free/anaconda/install/linux/>`_)::

   conda create -n sherlock311 python=3.11
   conda activate sherlock311
   python -m pip install sherlockpipe
   python -m sherlockpipe.update

The last command downloads the TOI, KOI and EPIC tables and is only needed the first time. Do not upgrade the pinned
packages one by one (``lcbuilder``, ``exoml``, ``keras``...): upgrade ``sherlockpipe`` itself instead. The
`requirements.txt <https://github.com/PlanetHunters/SHERLOCK/blob/master/requirements.txt>`_ of the repository is a
freeze of a tested environment, useful to reproduce it, but it also lists the optional GPU packages.

GPU searches are optional. SHERLOCK installs ``gputls==2.2.7``, but does not
install CuPy or CUDA runtime packages as base dependencies. To use
``SEARCH_ENGINE: gpu``, install the CuPy distribution and any CUDA runtime
libraries compatible with the NVIDIA driver and CUDA environment on the host.
For example, on a CUDA 13 environment::

   python3 -m pip install cupy-cuda13x==14.1.1 nvidia-cuda-nvrtc==13.0.88 nvidia-cuda-runtime==13.0.96

For other CUDA versions, select the matching CuPy build instead. CPU searches
do not import the GPU backend or require CuPy.

GPU searches use the GPU only to scan the periods; the best period is refitted and all its statistics are computed by
the same code as the CPU search. ``gputls`` 2.2.7 and SHERLOCK 1.8.1 or earlier do not give the same numbers: in those
versions the per-transit depths, transit count, odd/even mismatch, depth error and FAP of a GPU search were wrong, so
revalidate GPU candidates found with them.

The Bayesian fit can run its nested sampling on the GPU with the same CuPy installation: ``python3 -m sherlockpipe.fit --gpu``
(see :doc:`fit-module`).

-------------
Docker usage
-------------
If you are not running on Linux or you're just curious, you can also use our Docker image from
`DockerHub <https://hub.docker.com/repository/docker/sherlockpipe/sherlockpipe>`_
or build it from our `Dockerfile <https://github.com/PlanetHunters/SHERLOCK/blob/master/Dockerfile>`_. The image already includes every tool listed in the requirements. Therefore, you
can also use as a Singularity container meanwhile they support Docker. You would need to install
`Docker <https://docs.docker.com/engine/install/>`_. Once you've got it, the steps to get the *SHERLOCK* container up
and running are::

   sudo docker pull sherlockpipe/sherlockpipe:latest
   sudo docker run -v someAbsoluteDirectoryFromYourHost:/home/sherlock --name sherlock -it sherlockpipe/sherlockpipe:latest /bin/bash

This way you will be logged into a container with the ability of running *SHERLOCK*, with your host work directory
mounted into the *SHERLOCK* container. Let's say that you have prepared a `properties.yaml` file with a *SHERLOCK*
execution definition into your host work directory. You could then execute the next commands in your container::

   cd /home/sherlock
   python3 -m sherlockpipe --properties properties.yaml --explore

And voilà! *SHERLOCK* should be running in explore mode for your defined targets. Any outputs created by *SHERLOCK* in
the current directory are automatically mapped into your host work directory, so you can inspect them easily on your
machine.

Every release of *SHERLOCK* has its own image tag (``sherlockpipe/sherlockpipe:1.8.0``): use it when you need the exact version
of a previous run. ``latest`` is always the newest release. To build the image yourself with an exact version::

   docker build --build-arg SHERLOCK_VERSION=1.8.0 -t sherlock .

Without the argument the latest version of PyPI is installed.

-------------
Dependencies
-------------

All the needed dependencies should be included by your `pip` installation of *SHERLOCK*. If you are
interested you can inspect the requirements list under
`setup.py <https://github.com/PlanetHunters/SHERLOCK/blob/master/setup.py>`_.

--------
Testing
--------

**SHERLOCK** comes with a light automated tests suite that can be executed with:

``tox``

This suite tests several points from the pipeline for the supported *Python* versions:

* The construction of the ``SHERLOCK`` *Python* object.
* The parameters setup of the ``SHERLOCK`` *Python* object.
* The provisioning of objects of interest files.
* Load and filtering of objects of interest.
* Different kind of short **SHERLOCK** executions.

In case you want to test the entire *SHERLOCK* functionality we encourage you to
run some (or all) the `manual examples <https://github.com/PlanetHunters/SHERLOCK/tree/master/examples>`_.
If so, please read the instructions provided there to execute them.
