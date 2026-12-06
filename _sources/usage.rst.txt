.. _usage:

Usage guide
===========

This guide walks you through an analysis with facet, from getting the
stimuli to plotting the result. facet runs facial action unit (AU) detectors
over your videos, stores their per-frame output as BIDS derivatives, and then
analyzes those derivatives over time, across detectors and against a known
ground truth. Each page below covers one task through the Python API and,
where one exists, the ``facet`` command line. It names the files the task
creates and links to gallery examples that run it on the publication
stimuli.

Quick start
-----------

For a first detection you need a video and a detector.

.. note::

   py-feat installs with facet. You need no separate detector installation
   for the example below.

To detect the AUs in every frame of ``my_video.mp4`` with py-feat, run:

.. tab-set::

   .. tab-item:: Python

      .. code-block:: python

         from facet.au_detection.api import detect_aus_from_video

         results = detect_aus_from_video("my_video.mp4", detector="pyfeat")

         print(f"{len(results)} frames")
         print(f"AU12 in the first frame: {results[0].au_intensity[12]:.2f}")

   .. tab-item:: Command line

      .. code-block:: bash

         facet detect video my_video.mp4 --detector pyfeat --output aus.csv

The Python call returns one ``AUResult`` per frame, and the command saves
``frame_id`` and one intensity and one presence column per AU to
``aus.csv``. To run the same detection over a BIDS dataset or a directory of
videos, see :doc:`usage/detection`. The gallery example
:ref:`sphx_glr_auto_examples_python_plot_basic_au_detection.py` runs it on a
publication clip.

Core concepts
-------------

**Detector**
   facet drives four AU detectors: OpenFace 2.x, OpenFace 3.0, py-feat and
   PyAFAR. You name one with ``--detector`` on the command line, and with
   ``detector`` or ``detector_version`` in Python. The command line defaults
   to ``openface2``, and ``detect_aus_from_video`` to ``"openface"``, which
   is also OpenFace 2.x. Unless you name another detector, you get OpenFace
   2.x. An unknown name raises an error. See
   :doc:`detectors/overview`.

**AUResult**
   A detector returns one :class:`~facet.au_detection.detectors.AUResult` per
   frame or image. ``au_intensity`` and ``au_presence`` map an AU number to a
   value, and ``landmarks``, ``head_pose``, ``confidence``, ``frame_id``,
   ``timestamp`` and ``metadata`` contain the rest of the frame's output. The
   analyses take a list of these frames, either from a detector or loaded
   back from derivatives. To analyze a dataset's derivatives, you need not
   run the detector again. See :doc:`usage/detection`.

**Derivatives and desc- entities**
   A detection over a dataset saves one TSV per output to
   ``derivatives/facet-<detector>/sub-<label>[/ses-<label>]/beh/``, named
   ``<stem>_desc-<output>_beh.tsv``. The ``desc-`` entity names the output:
   ``presence``, ``intensity``, ``intensityRescaled``, ``landmarks``,
   ``landmarks3d``, ``headpose``, ``pose6dof`` and ``emotions``. An analysis
   stores its results in ``derivatives/facet-<analysis>-<detector>/``, and a
   comparison in ``derivatives/facet-compare-<a>-<b>/``. See
   :doc:`usage/detection`.

**Native and rescaled intensity**
   ``desc-intensity`` contains intensity on the detector's native scale: 0-5
   for OpenFace 2.x and PyAFAR, 0-1 for py-feat and OpenFace 3.0.
   ``desc-intensityRescaled`` is that intensity divided by the scale's
   maximum, in 0-1 for every detector. We recommend it whenever you put
   detectors with different scales side by side. An intensity above the
   scale maximum raises an error. ``EnsembleDetector`` divides each member's
   intensities the same way before it combines them. Its combined intensity
   lies in 0-1 as well. See :ref:`detector_capabilities`.

**Derived presence**
   OpenFace 2.x reports presence from its own classifier, and PyAFAR reports
   an occurrence probability. For py-feat and OpenFace 3.0, which report
   intensity only, facet derives presence: 1 where intensity is above the
   preset's ``intensity_threshold`` (0.5), and 0 elsewhere. A frame with a NaN
   intensity has a NaN derived presence. Three detectors derive presence:
   py-feat, OpenFace 3.0 and ``AFARMatlabDetector``. If you build one of them
   with an ``intensity_threshold`` at or above the top of its intensity
   scale, it raises ``ValueError`` naming the threshold and the maximum.
   :doc:`usage/temporal` describes how the analyses use either signal.

**Missing per-frame values**
   A value a detector does not report for a frame is NaN, and the frame
   keeps its row. An OpenFace 2.x frame in which the face was not tracked is
   NaN in every AU, landmark and pose value, and keeps OpenFace's confidence.
   A frame without landmarks has NaN landmarks, and a py-feat frame without a
   face score has a NaN confidence. TSVs show NaN as ``n/a``, and JSON
   summaries as ``null``. See :doc:`usage/detection`.

Guide pages
-----------

.. grid:: 1 1 2 2
   :gutter: 2

   .. grid-item-card:: Data
      :link: usage/data
      :link-type: doc

      Download the publication stimuli, create a BIDS project, and convert
      a directory tree of videos.

   .. grid-item-card:: Detection
      :link: usage/detection
      :link-type: doc

      Run a first detection, use the detector classes, and detect AUs over a
      BIDS dataset or a directory of videos.

   .. grid-item-card:: Temporal analysis
      :link: usage/temporal
      :link-type: doc

      Find onsets, offsets, apexes and activation patterns, and compute the
      cross-correlation and synchrony of AU timeseries.

   .. grid-item-card:: Landmark analysis
      :link: usage/landmarks
      :link-type: doc

      Correct for head pose, compute landmark displacement over a dataset,
      and run the landmark computation on a GPU.

   .. grid-item-card:: Cross-detector comparison
      :link: usage/comparison
      :link-type: doc

      Measure the agreement between two detectors over the same material,
      AU by AU.

   .. grid-item-card:: Ground-truth metrics
      :link: usage/metrics
      :link-type: doc

      Score a detector against known AU labels.

   .. grid-item-card:: Visualization
      :link: usage/visualization
      :link-type: doc

      Plot per-video results and dataset-level AU figures, and write
      annotated videos.

   .. grid-item-card:: Utilities
      :link: usage/utilities
      :link-type: doc

      Load OpenFace 2.x and AFAR output files, write results to files,
      extract frames and write videos.

   .. grid-item-card:: Reproducing the publication
      :link: usage/reproducing
      :link-type: doc

      Reproduce the analyses of Nizamoğlu, Herholz and Dobs (2026) and
      compare them with the study's results.

   .. grid-item-card:: Detectors
      :link: detectors/overview
      :link-type: doc

      See what each detector reports, and its installation, outputs,
      configuration and license.

.. toctree::
   :maxdepth: 2
   :hidden:

   usage/data
   usage/detection
   usage/temporal
   usage/landmarks
   usage/comparison
   usage/metrics
   usage/visualization
   usage/utilities
   usage/reproducing

Examples by topic
-----------------

Every topic has a gallery example for the Python API and one for the command
line. The examples run on the publication stimuli when the documentation is
built, and the output on each page is what the code produced.

.. list-table::
   :header-rows: 1
   :widths: 18 30 30 22

   * - Topic
     - Python example
     - Command-line example
     - CLI reference
   * - Data
     - :ref:`sphx_glr_auto_examples_python_plot_download_and_convert.py`
     - :ref:`sphx_glr_auto_examples_cli_plot_cli_dataset.py`
     - :ref:`facet dataset <cli_reference>`
   * - First detection
     - :ref:`sphx_glr_auto_examples_python_plot_basic_au_detection.py`
     - :ref:`sphx_glr_auto_examples_cli_plot_cli_basic_detection.py`
     - :ref:`facet detect video, facet detect images <cli_reference>`
   * - BIDS datasets and video directories
     - :ref:`sphx_glr_auto_examples_python_plot_batch_processing.py`
     - :ref:`sphx_glr_auto_examples_cli_plot_cli_batch_processing.py`
     - :ref:`facet detect bids, facet detect directory <cli_reference>`
   * - OpenFace 2.x
     - :ref:`sphx_glr_auto_examples_python_plot_openface2_au_extraction.py`
     - :ref:`sphx_glr_auto_examples_cli_plot_cli_openface2_extraction.py`
     - :ref:`facet detect bids <cli_reference>`
   * - OpenFace 3.0
     - :ref:`sphx_glr_auto_examples_python_plot_openface3_au_extraction.py`
     - :ref:`sphx_glr_auto_examples_cli_plot_cli_openface3_extraction.py`
     - :ref:`facet detect bids <cli_reference>`
   * - py-feat
     - :ref:`sphx_glr_auto_examples_python_plot_pyfeat_au_extraction.py`
     - :ref:`sphx_glr_auto_examples_cli_plot_cli_pyfeat_extraction.py`
     - :ref:`facet detect bids <cli_reference>`
   * - PyAFAR
     - :ref:`sphx_glr_auto_examples_python_plot_pyafar_au_extraction.py`
     - :ref:`sphx_glr_auto_examples_cli_plot_cli_pyafar_extraction.py`
     - :ref:`facet detect bids <cli_reference>`
   * - Temporal analysis
     - :ref:`sphx_glr_auto_examples_python_plot_temporal_dynamics.py`
     - :ref:`sphx_glr_auto_examples_cli_plot_cli_temporal.py`
     - :ref:`facet analyze temporal <cli_reference>`
   * - Landmark displacement
     - :ref:`sphx_glr_auto_examples_python_plot_displacement_analysis.py`
     - :ref:`sphx_glr_auto_examples_cli_plot_cli_displacement.py`
     - :ref:`facet analyze displacement <cli_reference>`
   * - Cross-detector comparison
     - :ref:`sphx_glr_auto_examples_python_plot_cross_detector_comparison.py`
     - :ref:`sphx_glr_auto_examples_cli_plot_cli_compare.py`
     - :ref:`facet analyze compare <cli_reference>`
   * - Ground-truth metrics
     - :ref:`sphx_glr_auto_examples_python_plot_au_metrics.py`
     - :ref:`sphx_glr_auto_examples_cli_plot_cli_metrics.py`
     - :ref:`facet analyze metrics <cli_reference>`
   * - Visualization
     - :ref:`sphx_glr_auto_examples_python_plot_visualization.py`
     - :ref:`sphx_glr_auto_examples_cli_plot_cli_visualization.py`
     - ``--plot`` of :ref:`facet analyze <cli_reference>`

You can browse the full gallery at :doc:`auto_examples/index`.

Next steps
----------

- :ref:`installation` shows you how to install facet and a detector on your
  host.
- :ref:`containers` shows you how to build the detector images.
- :ref:`cli_reference` lists every subcommand and flag.
- :ref:`api_ref` documents every public function and class.
