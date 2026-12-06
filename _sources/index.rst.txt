==================================================
FACET: Facial Action Coding and Evaluation Toolbox
==================================================

.. image:: https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg
        :target: https://www.python.org/downloads/

.. image:: https://img.shields.io/badge/License-BSD_3--Clause-blue.svg
        :target: https://opensource.org/licenses/BSD-3-Clause

.. image:: https://img.shields.io/github/actions/workflow/status/VCCN-lab/facet/docs.yml?branch=main&label=docs
        :target: https://github.com/VCCN-lab/facet/actions/workflows/docs.yml

.. image:: https://img.shields.io/github/actions/workflow/status/VCCN-lab/facet/ci.yml?branch=main&label=CI
        :target: https://github.com/VCCN-lab/facet/actions/workflows/ci.yml

Welcome to facet. The package extracts facial action units (AUs) from
videos and images with five detectors, OpenFace 2.x, OpenFace 3.0, py-feat,
PyAFAR and the AFAR MATLAB toolbox, and analyzes them. It is made for researchers who measure facial
expressions in videos and who need to know how far detectors agree with each
other and with ground truth.

.. grid:: 1 1 2 2
    :gutter: 3

    .. grid-item-card:: Getting started
        :link: installation
        :link-type: doc
        :class-card: sd-border-0
        :shadow: md

        Install facet with uv, or build a container image, and set up the detectors.

        **Quick install:** ``git clone https://github.com/VCCN-lab/facet.git && cd facet && uv venv && uv pip install -e .``

    .. grid-item-card:: Usage guide
        :link: usage
        :link-type: doc
        :class-card: sd-border-0
        :shadow: md

        Step-by-step pages on detection over a video, a BIDS dataset or a directory,
        and on the analyses of its output.

    .. grid-item-card:: Detectors
        :link: detectors/overview
        :link-type: doc
        :class-card: sd-border-0
        :shadow: md

        A page for each of OpenFace 2.x, OpenFace 3.0, py-feat, PyAFAR and AFAR, with its
        outputs, AU coverage and license.

    .. grid-item-card:: Examples
        :link: auto_examples/index
        :link-type: doc
        :class-card: sd-border-0
        :shadow: md

        Gallery examples that run each detector and analysis, in Python and on the
        command line.

Overview
========

facet allows you to run all four AU detectors through one Python API and one
command line. Their respective output can then be used by facet to
furthermore analyze each frame over time, correct landmark displacement for
head pose, and compare detectors with each other and with ground truth.

Key features
------------

.. grid:: 1 1 3 3
    :gutter: 2

    .. grid-item-card:: Four detectors
        :link: detector_selection
        :link-type: ref
        :class-card: sd-border-0
        :shadow: sm

        Run OpenFace 2.x, OpenFace 3.0, py-feat, PyAFAR and AFAR through one interface.

    .. grid-item-card:: Temporal analysis
        :link: temporal_analysis
        :link-type: ref
        :class-card: sd-border-0
        :shadow: sm

        Find onsets, offsets and apexes, and cross-correlate two AUs.

    .. grid-item-card:: Pose correction
        :link: landmark_analysis
        :link-type: ref
        :class-card: sd-border-0
        :shadow: sm

        Compute landmark displacement with head motion removed.

    .. grid-item-card:: Comparison and metrics
        :link: cross_detector_validation
        :link-type: ref
        :class-card: sd-border-0
        :shadow: sm

        Measure the agreement between two detectors, and F1, ROC AUC and ICC
        against ground truth.

    .. grid-item-card:: Visualization
        :link: visualization
        :link-type: ref
        :class-card: sd-border-0
        :shadow: sm

        Plot AU timeseries, heatmaps and detector agreement.

    .. grid-item-card:: Publication dataset
        :link: publication_stimuli
        :link-type: ref
        :class-card: sd-border-0
        :shadow: sm

        Download the publication clips from Zenodo, with their checksums verified.

|

Quick example
=============

The two tabs below detect the AUs of one video, in Python and on the command
line.

.. tab-set::

    .. tab-item:: Python

        This example detects the AUs of each frame with ``PyFeatDetector`` and hands the
        frames to ``TemporalAUAnalyzer``, which finds where AU 12 starts and stops:

        .. code-block:: python

            from facet.au_detection.detectors import PyFeatDetector
            from facet.au_detection.temporal import TemporalAUAnalyzer

            detector = PyFeatDetector()
            detector.initialize()

            # One AUResult per frame
            results = detector.detect_video("expression_video.mp4")
            for frame in results[:3]:
                print(frame.frame_id, frame.au_intensity, frame.au_presence)

            analyzer = TemporalAUAnalyzer(onset_threshold=0.5)
            dynamics = analyzer.compute_onset_offset(results, au_id=12)
            print(f"AU 12 onsets: {dynamics.onset_frames}")
            print(f"AU 12 offsets: {dynamics.offset_frames}")

    .. tab-item:: Command line

        ``facet detect video`` saves the AUs of each frame of one video. To work on a
        whole dataset, run the next three commands: they download the publication
        dataset, run detection over it, and run ``facet analyze temporal`` on the
        derivatives of that BIDS dataset:

        .. code-block:: bash

            uv run facet detect video expression_video.mp4 --detector pyfeat --output expression_video_aus.csv

            uv run facet dataset download --output ./data/ds-facet
            uv run facet detect bids --bids-dir ./data/ds-facet --detector pyfeat
            uv run facet analyze temporal --bids-dir ./data/ds-facet --detector pyfeat --aus 6 12

``detect_video`` returns one ``AUResult`` per frame, with AU intensity and presence, and
landmarks and head pose where the detector provides them. The :ref:`usage` shows you
the other analyses, and the :doc:`example gallery <auto_examples/index>` runs each one.

|

Installation
============

facet needs Python 3.11 or 3.12. You can install it from a checkout of the
repository, or run it in a software container you build from the repository's
recipes.

.. tab-set::

   .. tab-item:: From source

      Clone the repository, create a virtual environment with ``uv venv``, and
      install the checkout into it in editable mode with ``uv pip install -e .``:

      .. code-block:: bash

         git clone https://github.com/VCCN-lab/facet.git && cd facet
         uv venv
         uv pip install -e .
         uv run facet --help

      If you plan to contribute, add the test, lint and documentation tools
      with the ``dev`` and ``docs`` extras:

      .. code-block:: bash

         uv pip install -e ".[dev,docs]"

   .. tab-item:: Software containers

      The repository ships recipes for Podman and Docker and for Apptainer and
      Singularity: a base image without detectors, an image with all four detectors,
      and one image per detector. No image is published. Build the one you need,
      for example the py-feat image, and run detection over a BIDS dataset with
      it:

      .. tab-set::

         .. tab-item:: Podman

            .. code-block:: bash

               # From the repository root
               podman build -t facet-pyfeat:local -f containers/Dockerfile.pyfeat .
               podman run --rm --user root -v /path/to/data:/data facet-pyfeat:local \
                   detect bids --bids-dir /data/ds-facet --detector pyfeat

         .. tab-item:: Docker

            .. code-block:: bash

               # From the repository root
               docker build -t facet-pyfeat:local -f containers/Dockerfile.pyfeat .
               docker run --rm --user "$(id -u):$(id -g)" -v /path/to/data:/data facet-pyfeat:local \
                   detect bids --bids-dir /data/ds-facet --detector pyfeat

         .. tab-item:: Apptainer

            .. code-block:: bash

               # From the repository root
               apptainer build --fakeroot facet-pyfeat.sif containers/Singularity.pyfeat.def
               apptainer run --cleanenv -B /path/to/data:/data facet-pyfeat.sif \
                   detect bids --bids-dir /data/ds-facet --detector pyfeat

      Every image starts ``facet``, through its entrypoint or, in a SIF, its runscript.
      The arguments after the image name are a facet subcommand and its options. :doc:`containers`
      shows you how to build and run the images with Podman, Docker or Apptainer and
      how to add a detector to the base image, and points you to the detector
      licenses.

The :doc:`installation guide <installation>` covers GPU support, the detectors and
common problems.

|

Citation
========

If you use facet in your work, cite the preprint:

.. code-block:: bibtex

   @article{nizamoglu2026facet,
     title={Benchmarking and Quantifying Facial Motion With Controlled Photorealistic Avatars},
     author={Nizamo{\u{g}}lu, Hilal and Herholz, Peer and Dobs, Katharina},
     year={2026},
     journal={PsyArXiv},
     doi={10.31234/osf.io/jpa6v_v2},
     url={https://doi.org/10.31234/osf.io/jpa6v_v2}
   }

The repository's ``CITATION.cff`` contains the same reference, and GitHub's "Cite
this repository" button renders it as BibTeX or APA. When you report results
from a detector, cite that detector too: each detector page gives its
reference.

|

Support and contributing
========================

.. grid:: 1 1 2 2
    :gutter: 3

    .. grid-item-card:: Bug reports and feature requests
        :link: https://github.com/VCCN-lab/facet/issues
        :class-card: sd-border-0
        :shadow: sm

        Open a GitHub issue for a bug, a feature you need or a usage question.

    .. grid-item-card:: Contributing
        :link: contributing
        :link-type: doc
        :class-card: sd-border-0
        :shadow: sm

        Set up the development environment, run the checks and open a pull request.

    .. grid-item-card:: API reference
        :link: api_ref
        :link-type: doc
        :class-card: sd-border-0
        :shadow: sm

        The modules, classes and functions of facet.

    .. grid-item-card:: Changelog
        :link: release-history
        :link-type: doc
        :class-card: sd-border-0
        :shadow: sm

        The changes in each version.

|

.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: Getting started

   installation
   containers
   usage

.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: Detectors

   detectors/overview
   detectors/openface2
   detectors/openface3
   detectors/pyfeat
   detectors/pyafar
   detectors/afar_matlab

.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: Examples

   auto_examples/index

.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: Reference

   api_ref
   cli
   contributing
   release-history
