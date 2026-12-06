.. _installation:

============
Installation
============

This page shows you how to install facet, a Python package, either from a
checkout of its repository into a virtual environment or in a container image
built from the recipes the repository ships. py-feat's code installs with
facet. The other three detectors come from their providers, and
:ref:`detector_setup` describes how to set up each one. Once facet is
installed, the :doc:`usage` shows you how to run detection and analysis.

.. _requirements:

Requirements
============

facet needs Python 3.11 or 3.12. ``requires-python`` in ``pyproject.toml``
is ``>=3.11,<3.13``. On Python 3.13, the installation fails during resolution.
``numpy==1.26.4``, one of the pinned dependencies, also publishes no Python
3.13 wheels.

facet runs on Linux, macOS and Windows.

.. note::

   If you want the GPU builds of the detectors on Linux or Windows, you need
   an NVIDIA GPU with CUDA 12.1 or 12.4. On macOS, torch runs on the CPU, and
   on Apple silicon through MPS.

The commands on this page use `uv <https://docs.astral.sh/uv/>`_. If uv is
missing on your machine, install it with:

.. code-block:: bash

    curl -LsSf https://astral.sh/uv/install.sh | sh

Pinned dependencies
-------------------

facet pins each runtime dependency to a single version, ``numpy==1.26.4``
among them. ``uv.lock`` records the full resolved environment. The published
results were produced with these pins.

.. warning::

   Because of the pins, you cannot install facet into an environment that
   already contains a different ``numpy``, ``scipy`` or ``pandas``. We
   recommend a virtual environment of its own for facet, or a container
   image, which comes with the environment ``uv.lock`` records.

Changing the pins
-----------------

Pins change only in minor and major releases. If you need another version of
a dependency, edit its pin in ``pyproject.toml``, then regenerate ``uv.lock``
and the container definitions, which install from the lock:

.. code-block:: bash

    uv lock
    ./generate_images.sh both detector-images

.. _python_installation:

.. _from_source:

Source installation
===================

Clone the GitHub repository. If you want a release, check out its tag:

.. code-block:: bash

    git clone https://github.com/VCCN-lab/facet.git
    cd facet
    git checkout v0.1.1    # optional: a tagged release

Create a virtual environment with ``uv venv`` and activate it:

.. code-block:: bash

    uv venv --python 3.11 .venv
    source .venv/bin/activate      # Linux/macOS
    .venv\Scripts\activate         # Windows

Pick one of the three variants below, depending on your hardware and on
whether you plan to contribute. All three install the same package and differ
in the extras they add.

.. tab-set::

   .. tab-item:: CPU

      To run the detectors on the CPU, install facet, py-feat and the torch and
      torchvision builds py-feat needs:

      .. code-block:: bash

          uv pip install -e .

      uv resolves their versions for your platform.

   .. tab-item:: GPU

      On Linux or Windows with an NVIDIA GPU, install the torch build for your
      CUDA version first, then facet with the ``gpu`` extra, which pins
      ``torch==2.5.1`` and ``torchvision==0.20.1``:

      .. code-block:: bash

          uv pip install torch==2.5.1 torchvision==0.20.1 \
              --index-url https://download.pytorch.org/whl/cu121
          uv pip install -e ".[gpu]"

      The index URL names the CUDA version. Pick the one your system has:
      ``cu121`` for CUDA 12.1 or ``cu124`` for CUDA 12.4. On macOS, the same
      extra installs torch's CPU and MPS build:

      .. code-block:: bash

          uv pip install -e ".[gpu]"

   .. tab-item:: Development

      If you plan to contribute, add the test suite, the code-quality tools
      and the documentation toolchain with the ``dev`` and ``docs`` extras:

      .. code-block:: bash

          uv pip install -e ".[dev,docs]"        # CPU
          uv pip install -e ".[gpu,dev,docs]"    # GPU

      Before you open a pull request, run the checks CI runs:

      .. code-block:: bash

          uv run --active pytest tests/ -q
          uv run --active black --check facet tests examples
          uv run --active flake8 facet tests examples
          uv run --active codespell
          uv run --active make -C docs clean html

      The documentation build fails on any warning. :doc:`contributing`
      describes the checks and the example gallery.

``-e`` installs the checkout in editable mode. A ``git pull`` or a local edit
takes effect without reinstalling. You reinstall only after a change to the
dependencies.

``uv pip install`` resolves the dependencies facet leaves unpinned at the time
you run it. If you need the exact environment ``uv.lock`` records, use
``uv sync``. It installs into ``.venv``, with the extras you name with
``--extra``. The container images install the same way:

.. code-block:: bash

    uv sync --locked --extra gpu

.. _optional_dependencies:

Optional dependencies
=====================

You need an extra only for the feature it adds. To add one, name it in
brackets after the path, as in ``uv pip install -e ".[gpu,hdf5]"``, or pass
``--extra <name>`` to ``uv sync``. The table lists the extras defined under
``[project.optional-dependencies]`` in ``pyproject.toml``:

.. list-table::
   :header-rows: 1
   :widths: 16 32 52

   * - Extra
     - Packages
     - What it adds
   * - ``gpu``
     - ``torch==2.5.1``, ``torchvision==0.20.1``
     - The torch and torchvision versions for OpenFace 3.0 and PyAFAR, with
       the CUDA or the CPU build selected by the index you name at install
       time.
   * - ``hdf5``
     - ``h5py==3.16.0``
     - HDF5 output from ``AUResultWriter``, which you select with an ``.h5``
       or ``.hdf5`` output path.
   * - ``containers``
     - ``neurodocker==2.1.2``
     - Generating the container definitions with ``generate_images.sh``.
   * - ``notebook``
     - ``ipykernel``
     - A Jupyter kernel for the environment, which the container images
       install.
   * - ``dev``
     - ``pytest``, ``pytest-cov``, ``black``, ``flake8``, ``codespell``,
       ``ipython``
     - The test suite and the code-quality tools.
   * - ``docs``
     - ``sphinx``, ``sphinx-rtd-theme``, ``numpydoc``, ``ipython``,
       ``sphinx_copybutton``, ``sphinx_gallery``, ``sphinx-argparse``,
       ``sphinx_design``, ``sphinx_tabs``, ``sphinx-jsonschema``
     - Building this documentation.
   * - ``paper``
     - ``pingouin==0.5.5``
     - The statistical tests of :ref:`reproducing_publication`. pingouin is
       licensed under GPL-3.0, and no other extra installs it.

.. _verifying_installation:

Installation check
==================

To check the installation, print the installed version and the help of the
command-line interface:

.. code-block:: bash

    facet --version
    facet --help

Then check the package, and whether torch sees a GPU:

.. code-block:: python

    from importlib.metadata import version

    import torch

    print(f"facet version: {version('facet-au')}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")

A working facet and a working detector are separate checks. Each detector
page describes the detector's installation and its check: :ref:`openface2`,
:ref:`openface3`, :ref:`pyfeat` and :ref:`pyafar`. You install OpenFace 2.x,
OpenFace 3.0 and PyAFAR separately.

.. note::

   py-feat installs with facet and downloads its model weights the first time
   you initialize a detector. Your first run needs network access.

.. _software_containers:

Software containers
===================

A container image comes with the environment ``uv.lock`` records. Use one on
a cluster, or on any machine where you do not want to install facet yourself.
The repository ships the container recipes in ``containers/``: Dockerfiles for
Podman and Docker, and definition files for Apptainer and Singularity. The
base image contains facet and its dependencies, with no detectors and no model
weights. :doc:`containers` describes every image, the detector images among
them, and shows you how to add a detector to the base image under each engine.

Build the base image from a checkout:

.. tab-set::

   .. tab-item:: Podman

      .. code-block:: bash

          git clone https://github.com/VCCN-lab/facet.git
          cd facet
          podman build -t facet-base:local -f containers/Dockerfile.base .

   .. tab-item:: Docker

      .. code-block:: bash

          git clone https://github.com/VCCN-lab/facet.git
          cd facet
          docker build -t facet-base:local -f containers/Dockerfile.base .

   .. tab-item:: Apptainer

      .. code-block:: bash

          git clone https://github.com/VCCN-lab/facet.git
          cd facet
          apptainer build --fakeroot facet-base.sif \
              containers/Singularity.base.def

``--fakeroot`` needs a subordinate uid range for your user. If you build on a
shared machine, go through :ref:`singularity` first. It describes the
Apptainer build and the settings it needs there.

Every image starts ``facet``, through its entrypoint or, in a SIF, its
runscript. Everything after the image name goes to facet as a subcommand and
its options:

.. tab-set::

   .. tab-item:: Podman

      .. code-block:: bash

          podman run --rm facet-base:local --version
          podman run --rm facet-base:local detect bids --help

   .. tab-item:: Docker

      .. code-block:: bash

          docker run --rm facet-base:local --version
          docker run --rm facet-base:local detect bids --help

   .. tab-item:: Apptainer

      .. code-block:: bash

          apptainer run --cleanenv facet-base.sif --version
          apptainer run --cleanenv facet-base.sif detect bids --help

Do not repeat ``facet`` after the image name. In
``facet-base:local facet detect bids``, the parser takes ``facet`` for a
subcommand and rejects it. To run another program in the image, use
``--entrypoint``, as in ``--entrypoint /bin/bash``. Under Apptainer, use
``apptainer exec`` or ``apptainer shell``. For a detection run, you need an
image that contains the detector. :ref:`building-locally` describes how the
detector images are built, and :ref:`detector_install_in_container` shows you
how to add a detector to the base image.

.. _troubleshooting:

Troubleshooting
===============

**A package builds from source during installation**

uv found no wheel for your platform, most often for ``numpy``, ``torch`` or
``torchvision``. Without a compiler toolchain, the source build fails. To
avoid the build, install the wheels first and then facet:

.. code-block:: bash

    uv pip install "numpy==1.26.4" --only-binary=numpy
    uv pip install torch torchvision --only-binary=:all:
    uv pip install "py-feat==0.6.0"
    uv pip install -e .

**Import errors after installing**

facet pins its dependencies exactly. An environment that already contains a
different ``numpy``, ``scipy`` or ``pandas`` cannot satisfy them. To resolve
the conflict, create a fresh environment for facet, as in
:ref:`python_installation`.

**CUDA version mismatch**

The torch wheel does not match your CUDA version. Reinstall torch from the
index for your version, then facet with the ``gpu`` extra:

.. code-block:: bash

    # CUDA 12.1
    uv pip install torch==2.5.1 torchvision==0.20.1 \
        --index-url https://download.pytorch.org/whl/cu121
    uv pip install -e ".[gpu]"

**OpenFace 2.x binary not found**

``initialize()`` raises ``FileNotFoundError`` when it cannot find OpenFace's
``FeatureExtraction`` binary. facet looks for the binary in this order:

#. the ``binary_path`` entry of ``extra_params``
#. ``FeatureExtraction`` on ``PATH``
#. ``/usr/local/bin``, ``/opt/OpenFace/build/bin`` and ``~/OpenFace/build/bin``

If your build sits elsewhere, name the binary in the detector's
configuration:

.. code-block:: python

    from dataclasses import replace

    detector.config = replace(
        detector.config,
        extra_params={
            **detector.config.extra_params,
            "binary_path": "/path/to/FeatureExtraction",
        },
    )

You can also add its directory to ``PATH``:

.. code-block:: bash

    export PATH="$PATH:/path/to/OpenFace/build/bin"      # Linux/macOS
    set PATH=%PATH%;C:\path\to\OpenFace\build\bin        # Windows

If you have no build of OpenFace 2.x, :ref:`openface2` describes the
build.

**A container run fails or writes no files**

:ref:`container_troubleshooting` lists the container errors, among them
permission errors on a mounted directory and a missing detector.
