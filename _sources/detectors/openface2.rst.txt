.. _openface2:

OpenFace 2.x
============

OpenFace 2.x is a C++ toolkit whose ``FeatureExtraction`` binary tracks a
face through a video and reports action units, 2D and 3D landmarks and head
pose. facet runs the binary once per video in a subprocess and loads the
CSV it produces. You need OpenFace 2.x for :ref:`displacement_analysis`: it
is the only detector that generates 3D landmarks and 6-DoF pose, the data
that analysis works from. It is also the only one that reports AU45 (Blink).
This page shows you how to install it, which files it creates, how to
configure it and how to cite it.

:Type: C++ binary (``FeatureExtraction``), one subprocess per video
:AUs: 18: 1, 2, 4, 5, 6, 7, 9, 10, 12, 14, 15, 17, 20, 23, 25, 26, 28, 45
:Intensity scale: FACS 0-5, for 17 of the 18 AUs; AU28 has presence only
:Presence: 0/1, from OpenFace's own classifiers
:Landmarks: 68 points, 2D in pixels and 3D in millimeters
:Head pose: pitch, yaw and roll in radians, plus 6-DoF pose
:Emotion: none
:Status: stable
:License: Carnegie Mellon University, academic/non-profit noncommercial
   research use only (see `Citation and license`_)
:Image: ``facet-openface2.sif`` / ``facet-openface2:local``

Installation
------------

You cannot install OpenFace 2.x from PyPI. To install it on your host,
follow three steps:

1. Get OpenFace 2.x from
   `TadasBaltrusaitis/OpenFace <https://github.com/TadasBaltrusaitis/OpenFace>`_.
   For Windows, the releases page has prebuilt binaries. On Linux and
   macOS, you build it from source, which needs CMake, OpenCV and dlib.
2. Follow the platform build instructions in that repository, including
   its ``download_models.sh``, which fetches the landmark models.
3. Make the ``FeatureExtraction`` binary findable.

facet looks for the binary in this order:

1. the ``binary_path`` entry of ``extra_params``
2. ``FeatureExtraction`` on ``PATH``
3. ``/usr/local/bin/FeatureExtraction``
4. ``/opt/OpenFace/build/bin/FeatureExtraction``
5. ``~/OpenFace/build/bin/FeatureExtraction``

If facet finds the binary nowhere, initialization raises
``FileNotFoundError``. If the binary fails a
``-help`` call, initialization raises ``RuntimeError``.

To check the binary, print its help:

.. code-block:: bash

   FeatureExtraction -help

.. note::

   To skip the compilation, run OpenFace 2.x in the ``facet-openface2``
   image, which comes with a build.

``facet-install-detector openface2`` compiles a build into the base image,
which takes about 25-40 minutes. :ref:`detector_install_in_container` shows
you how. If OpenFace 2.x is installed on your host, you can also mount that
installation into an image, as :ref:`host_detector_mount` describes.

.. _openface2_outputs:

Outputs
-------

OpenFace 2.x produces seven files per video, the most of the four
detectors. The first three contain the action units, as they do for every
detector. The other four describe the face geometry. Every file has one row
per processed frame:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - File
     - Columns
   * - ``desc-presence``
     - ``frame_id`` and ``AU01`` to ``AU45``: 0 or 1 for each of the 18 AUs
   * - ``desc-intensity``
     - ``frame_id`` and 17 AU columns on the FACS 0-5 scale; no ``AU28``
   * - ``desc-intensityRescaled``
     - The intensity divided by 5
   * - ``desc-landmarks``
     - ``frame_id``, ``x_0`` to ``x_67`` and ``y_0`` to ``y_67`` in pixels
   * - ``desc-landmarks3d``
     - ``frame_id``, ``X_<i>``, ``Y_<i>`` and ``Z_<i>`` for the 68 points,
       in millimeters
   * - ``desc-headpose``
     - ``frame_id``, ``pitch``, ``yaw`` and ``roll`` in radians
   * - ``desc-pose6dof``
     - ``frame_id``, ``Tx``, ``Ty`` and ``Tz`` in millimeters, and ``Rx``,
       ``Ry`` and ``Rz`` in radians

AU28 (Lip Suck) appears in ``desc-presence`` alone. An analysis that
iterates over the intensity columns skips it.

.. important::

   When you compare OpenFace 2.x with a detector whose native scale is 0-1,
   such as py-feat, use ``desc-intensityRescaled``. The FACS 0-5 values in
   ``desc-intensity`` are on a different scale.

When OpenFace loses the face on a frame, its CSV marks the frame with
``success`` 0. Every value of that frame is NaN, stored as ``n/a``. To
judge how well each frame was tracked, look at the ``confidence`` of each
``AUResult``. It is OpenFace's per-frame tracking confidence, and the lost
frames have one as well.

Before ``FeatureExtraction`` runs, facet checks the frame window against the
video. An ``end_frame`` past the video's frame count, or a ``start_frame`` at
or past it, raises ``ValueError`` with a message naming the frame and the
count. An ``end_frame`` equal to the frame count reaches the last frame. If
the CSV has a different number of frames than the video, facet raises
``ValueError`` naming both counts.

Configuration
-------------

The preset is ``OPENFACE2_CONFIG`` in :mod:`facet.au_detection.config`.
Presence comes from OpenFace itself and ignores the preset's
``intensity_threshold`` (1.0). The binary has no ``device`` setting and runs
on the CPU. Apptainer's ``--nv`` has no effect on it. The preset sets these
``extra_params``:

.. list-table::
   :header-rows: 1
   :widths: 18 14 68

   * - Key
     - Default
     - Meaning
   * - ``binary_path``
     - ``None``
     - Path to ``FeatureExtraction``. ``None`` searches as listed under
       `Installation`_.
   * - ``output_dir``
     - ``None``
     - Directory the binary writes its CSV into, where the CSV stays. Set
       it when you want to keep the CSV. With ``None``, each run writes into
       a temporary directory, and facet removes it once it has parsed the
       CSV.
   * - ``wild``
     - ``False``
     - Passes ``-wild``, OpenFace's setting for videos recorded in the wild.
   * - ``2Dfp``
     - ``True``
     - Passes ``-2Dfp``: 2D landmarks.
   * - ``3Dfp``
     - ``True``
     - Passes ``-3Dfp``: 3D landmarks.
   * - ``pose``
     - ``True``
     - Passes ``-pose``: head pose and 6-DoF pose.
   * - ``aus``
     - ``True``
     - Passes ``-aus``: action units.

If your build is outside the search path, name it with ``binary_path``:

.. code-block:: python

   from facet.au_detection.bids_processing import process_bids_openface

   process_bids_openface(
       "./data/ds-facet",
       detector_version="openface2",
       extra_params_overrides={"binary_path": "/path/to/FeatureExtraction"},
   )

.. _skipping_outputs:

Output switches
^^^^^^^^^^^^^^^

``2Dfp``, ``3Dfp``, ``pose`` and ``aus`` each add one ``FeatureExtraction``
flag. Turn a switch off when you do not need its output. Setting a switch
to ``False`` drops its flag. The binary then computes less and leaves that
output's columns out of its CSV. In each ``AUResult``, the output's fields
stay empty:

- without ``2Dfp``, ``landmarks`` is ``None``
- without ``3Dfp``, ``metadata["landmarks_3d"]`` is ``None``
- without ``pose``, ``head_pose`` and ``metadata["pose_translation"]`` are
  ``None``
- without ``aus``, ``au_presence`` and ``au_intensity`` are empty dicts

All other fields have the same values as in a run with every switch on.
To turn switches off, pass a modified copy of the preset as the detector
configuration:

.. code-block:: python

   from dataclasses import replace

   from facet.au_detection.config import OPENFACE2_CONFIG
   from facet.au_detection.detectors import OpenFace2Detector

   # AUs and 2D landmarks: no 3D landmarks, no head pose
   config = replace(
       OPENFACE2_CONFIG,
       extra_params={**OPENFACE2_CONFIG.extra_params, "3Dfp": False, "pose": False},
   )
   detector = OpenFace2Detector(config)

The command line runs the preset with every switch on. If you plan to run
``facet analyze displacement``, keep ``3Dfp`` and ``pose`` on as well,
because the analysis works from the files these two produce. py-feat,
PyAFAR and OpenFace 3.0 have no switch to skip an output.

Gallery examples
----------------

- :ref:`sphx_glr_auto_examples_python_plot_openface2_au_extraction.py`
  detects with ``process_bids_openface`` and loads the seven files it
  created.
- :ref:`sphx_glr_auto_examples_cli_plot_cli_openface2_extraction.py`
  runs ``facet detect bids --detector openface2`` inside the OpenFace 2.x
  image over one subject.

Citation and license
--------------------

To cite OpenFace 2.x, use this BibTeX entry:

.. code-block:: bibtex

   @inproceedings{baltrusaitis2018openface,
     title={OpenFace 2.0: Facial behavior analysis toolkit},
     author={Baltru{\v{s}}aitis, Tadas and Zadeh, Amir and Lim, Yao Chong and Morency, Louis-Philippe},
     booktitle={2018 13th IEEE International Conference on Automatic Face \& Gesture Recognition},
     pages={59--66},
     year={2018},
     organization={IEEE}
   }

OpenFace 2.x is licensed by Carnegie Mellon University for academic and
non-profit noncommercial research use only. If you want to use it
commercially, you need a separate license from CMU.

.. warning::

   The license gives you no right to distribute, copy, sell or sublicense
   OpenFace 2.x. Derivatives become owned by the Licensor and must be sent
   to the author within thirty days of any related publication.

The
`full text <https://github.com/TadasBaltrusaitis/OpenFace/blob/master/OpenFace-license.txt>`__
governs, and :ref:`detector_licenses` compares the four detectors.

See also
--------

- :doc:`overview`: all four detectors, their outputs and AU coverage
- :ref:`displacement_analysis`: the analysis that uses the 3D landmarks
  and 6-DoF pose
- :ref:`containers`: the OpenFace 2.x image
- :doc:`openface3`: CMU's PyTorch detector, with 98-point landmarks
