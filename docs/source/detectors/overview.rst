.. _detector_selection:

Detectors overview
==================

facet runs five action unit (AU) detectors: OpenFace 2.x, OpenFace 3.0,
py-feat, PyAFAR and the AFAR MATLAB toolbox, and you name one of them for each
detection run. Your
choice decides which AUs you get, on which intensity scale, and which
further derivatives come with them: landmarks, head pose and emotion. Pick
the detector by the AUs and outputs your analysis needs. This page shows
you what each detector reports, which files it creates, how you select a
detector, and the license each one comes under.

.. _detector_capabilities:

Detector comparison
-------------------

The table sets the five detectors side by side. Each of them also has its
own page, which covers installation, outputs, configuration and citation.

.. list-table::
   :header-rows: 1
   :widths: 12 10 6 12 13 11 11 11 7 7

   * - Detector
     - Type
     - AUs
     - Intensity scale
     - Presence
     - Landmarks
     - Head pose
     - Emotion
     - Status
     - License
   * - :doc:`OpenFace 2.x <openface2>`
     - C++ binary (``FeatureExtraction``)
     - 18
     - FACS 0-5, for 17 of 18 AUs
     - 0/1 from OpenFace's own classifiers
     - 68 points, 2D and 3D
     - pitch, yaw, roll in radians; 6-DoF pose
     - --
     - stable
     - CMU, noncommercial
   * - :doc:`OpenFace 3.0 <openface3>`
     - PyTorch multitask model
     - 8
     - 0-1 (cosine score)
     - 0/1, intensity above the threshold
     - 98 points, 2D
     - yaw and pitch in radians; roll 0
     - 8 unnamed logits
     - development release
     - CMU, noncommercial
   * - :doc:`py-feat <pyfeat>`
     - Python/PyTorch
     - 17
     - 0-1 (probability)
     - 0/1, intensity above the threshold
     - 68 points, 2D
     - pitch, yaw, roll in degrees
     - 7 named probabilities
     - stable
     - MIT code; weights vary
   * - :doc:`PyAFAR <pyafar>`
     - TensorFlow/Keras
     - 12
     - FACS 0-5, for 5 of 12 AUs
     - occurrence probability 0-1
     - 468 points, 2D (MediaPipe face mesh)
     - pitch, yaw, roll in degrees
     - --
     - experimental
     - Pitt, Utrecht, Miami; noncommercial
   * - :doc:`AFAR (MATLAB) <afar_matlab>`
     - MATLAB toolbox through the MATLAB Engine API
     - 12
     - 0-1 (probability)
     - 0/1, probability above the threshold
     - --
     - --
     - --
     - experimental
     - CMU, noncommercial

We recommend that you start with py-feat. It comes with facet, runs on any
machine facet runs on, and downloads its model weights on first use. For
:ref:`displacement_analysis`, use OpenFace 2.x: it is the only detector that
generates 3D landmarks and 6-DoF pose, the inputs of that analysis. If you need
AU24 (Lip Pressor), use PyAFAR, the only detector that reports it. OpenFace
3.0 covers the fewest AUs and is published as a development release.

Outputs
-------

Every detector creates three AU files per video. The other files appear
when the detector provides the data for them. After :ref:`bids_detection`, you find
the files under ``derivatives/facet-<detector>/``. After
:ref:`directory_detection`, they are in the output project. The ``desc-``
entity in each file name tells you what the file contains.

.. list-table::
   :header-rows: 1
   :widths: 24 13 13 13 13 24

   * - File
     - OpenFace 2.x
     - OpenFace 3.0
     - py-feat
     - PyAFAR
     - Read by
   * - ``desc-presence``
     - 18 AUs
     - 8 AUs
     - 17 AUs
     - 12 AUs
     - temporal analysis, metrics
   * - ``desc-intensity``
     - 17 AUs
     - 8 AUs
     - 17 AUs
     - 5 AUs
     - temporal analysis, metrics, comparison
   * - ``desc-intensityRescaled``
     - 17 AUs
     - 8 AUs
     - 17 AUs
     - 5 AUs
     - comparison (default)
   * - ``desc-landmarks``
     - 68 points
     - 98 points
     - 68 points
     - 468 points
     - --
   * - ``desc-landmarks3d``
     - 68 points
     - --
     - --
     - --
     - displacement analysis
   * - ``desc-headpose``
     - radians
     - radians, roll 0
     - degrees
     - degrees
     - --
   * - ``desc-pose6dof``
     - yes
     - --
     - --
     - --
     - displacement analysis
   * - ``desc-emotions``
     - --
     - 8 logits and an index
     - 7 probabilities
     - --
     - --

OpenFace 2.x produces seven files per video, OpenFace 3.0 and py-feat six,
and PyAFAR five. A missing value appears as ``n/a`` in a TSV and as
``null`` in JSON.

Each detector reports intensity on its own scale:

- FACS 0-5 for OpenFace 2.x and PyAFAR
- a probability between 0 and 1 for py-feat
- a cosine score between 0 and 1 for OpenFace 3.0

``desc-intensityRescaled`` divides each detector's intensity by the top of
its scale. The rescaled values of every detector lie between 0 and 1. If an
intensity lies above the top of its scale, facet raises ``ValueError``.
``facet detect directory`` stores the divisor as ``IntensityScaleMax`` in
its sidecars. ``facet detect bids`` creates no per-file sidecars.

.. important::

   Raw intensities from two detectors are on different scales and cannot be
   compared directly. When you compare intensities across detectors, use
   ``desc-intensityRescaled``.

What a presence value means depends on the detector. Presence comes from
three sources:

- OpenFace 2.x stores the 0/1 presence its own classifiers predict.
- py-feat and OpenFace 3.0 predict no presence. facet derives it as 1 where
  the intensity is above ``DetectorConfig.intensity_threshold`` (0.5 in both
  presets) and 0 elsewhere. A NaN intensity gives a NaN presence.
- PyAFAR provides its occurrence probability, a value between 0 and 1.

With ``facet detect directory``, the ``desc-presence`` sidecars describe
where the detector's presence comes from. For py-feat and OpenFace 3.0, they
also record the threshold as ``IntensityThreshold``.

The landmark and pose files have these columns:

- ``desc-landmarks``: ``x_<i>`` and ``y_<i>``, in pixels for OpenFace 2.x,
  OpenFace 3.0 and py-feat, and in normalized image coordinates (0-1) for
  PyAFAR
- ``desc-landmarks3d``: ``X_<i>``, ``Y_<i>`` and ``Z_<i>`` in millimeters
- ``desc-pose6dof``: ``Tx``, ``Ty`` and ``Tz`` in millimeters, and ``Rx``,
  ``Ry`` and ``Rz`` in radians

Each detector numbers the points in its own layout. Across detectors, a
column name does not refer to the same facial location.

.. _au_coverage:

AU coverage
-----------

Before you choose a detector, check in the table that it covers the AUs
you study. **P, I** marks presence and intensity, and **P** presence alone,
which for PyAFAR is its occurrence probability. ``--`` marks an AU the
detector does not report.

.. list-table::
   :header-rows: 1
   :widths: 36 16 16 16 16

   * - Action unit
     - OpenFace 2.x
     - OpenFace 3.0
     - py-feat
     - PyAFAR
   * - AU1 Inner Brow Raiser
     - P, I
     - P, I
     - P, I
     - P
   * - AU2 Outer Brow Raiser
     - P, I
     - P, I
     - P, I
     - P
   * - AU4 Brow Lowerer
     - P, I
     - P, I
     - P, I
     - P
   * - AU5 Upper Lid Raiser
     - P, I
     - --
     - P, I
     - --
   * - AU6 Cheek Raiser
     - P, I
     - P, I
     - P, I
     - P, I
   * - AU7 Lid Tightener
     - P, I
     - --
     - P, I
     - P
   * - AU9 Nose Wrinkler
     - P, I
     - P, I
     - P, I
     - --
   * - AU10 Upper Lip Raiser
     - P, I
     - --
     - P, I
     - P, I
   * - AU12 Lip Corner Puller
     - P, I
     - P, I
     - P, I
     - P, I
   * - AU14 Dimpler
     - P, I
     - --
     - P, I
     - P, I
   * - AU15 Lip Corner Depressor
     - P, I
     - --
     - P, I
     - P
   * - AU17 Chin Raiser
     - P, I
     - --
     - P, I
     - P, I
   * - AU20 Lip Stretcher
     - P, I
     - --
     - P, I
     - --
   * - AU23 Lip Tightener
     - P, I
     - --
     - P, I
     - P
   * - AU24 Lip Pressor
     - --
     - --
     - --
     - P
   * - AU25 Lips Part
     - P, I
     - P, I
     - P, I
     - --
   * - AU26 Jaw Drop
     - P, I
     - P, I
     - P, I
     - --
   * - AU28 Lip Suck
     - P
     - --
     - P, I
     - --
   * - AU45 Blink
     - P, I
     - --
     - --
     - --

In total, OpenFace 2.x reports 18 AUs, py-feat 17, PyAFAR 12 and OpenFace
3.0 8. From Python, you find each detector's AUs in ``STANDARD_AU_SETS`` in
:mod:`facet.au_detection.config`.

Detector selection
------------------

To select a detector, you name it: ``openface2``, ``openface3``,
``pyfeat``, ``pyafar`` or ``afar_matlab``. An unknown name raises ``ValueError`` in Python
and ends the command with an error on the command line.

To run py-feat over a BIDS dataset, pass its name:

.. tab-set::
   :sync-group: interface

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         from facet.au_detection.bids_processing import process_bids_openface

         summary = process_bids_openface(
             "./data/ds-facet",
             detector_version="pyfeat",
         )

   .. tab-item:: Command line
      :sync: cli

      .. code-block:: bash

         facet detect bids --bids-dir ./data/ds-facet --detector pyfeat

If you leave the detector out, you get OpenFace 2.x:

- ``--detector`` defaults to ``openface2`` on the command line.
- ``process_bids_openface`` and ``process_video_directory`` default to
  ``"openface2"``.
- :func:`facet.au_detection.api.detect_aus_from_video` defaults to
  ``"openface"``, which selects OpenFace 2.x as well.

Whenever you want another detector, name it. To run py-feat from the
command line, for example, pass ``--detector pyfeat``.

Use ``--device`` to choose where py-feat, OpenFace 3.0 and PyAFAR run:
``cuda``, which is the default, ``cpu`` or ``mps``. If you ask for ``cuda``
on a machine without CUDA, the detector warns you and runs on the CPU.
OpenFace 2.x ignores the option. With ``--batch-size``, you set how many
frames py-feat and PyAFAR process at once.

.. note::

   ``--num-workers``, ``--output-size`` and ``--face-model`` apply to
   py-feat alone. Pass one of them with another detector and the command
   stops with a usage error that names the flag, before any detection runs.

:ref:`detecting_aus` walks you through a first detection, and the
:ref:`cli_reference` lists every flag.

.. _detector_setup:

Installation per detector
-------------------------

facet installs py-feat's code for you. The other three detectors and
py-feat's model weights come from their providers, under the providers'
terms. Each detector page shows you how to install it on your host:

- :doc:`OpenFace 2.x <openface2>`: compiled from source, or
  prebuilt binaries on Windows
- :doc:`OpenFace 3.0 <openface3>`: the ``openface-test``
  package and its weights
- :doc:`py-feat <pyfeat>`: installed with facet; weights on
  first use
- :doc:`PyAFAR <pyafar>`: a wheel from the PyAFAR GitHub
  releases, TensorFlow, MediaPipe and dlib

To skip the installation on your host, run the detector's own image,
``facet-<detector>``. To add a detector to the base image, use the
``facet-install-detector`` command that comes with the image.
:ref:`detector_install_in_container` shows you how.

Ensemble detector
-----------------

One more class in :mod:`facet.au_detection.detectors` has no
``--detector`` name. You use it from Python:

- ``EnsembleDetector`` combines the predictions of several detectors.
  Before it combines them, it divides each member's intensities by the
  scale maximum of that member's ``config.model_name``. The combined
  intensity lies between 0 and 1.

The :ref:`api_ref` documents it. When facet puts a path into the MATLAB
script of ``afar_matlab``, it doubles every single quote, and a path with
``'`` in it arrives in MATLAB unchanged.

.. _detector_licenses:

Detector licenses
-----------------

facet's own code is licensed under BSD-3-Clause. That license does not
extend to the detectors. Each detector keeps its own terms. Those terms
apply to every image that contains the detector. Before you share an image,
check which terms come with it:

- a ``facet-<detector>`` image comes under that detector's terms
- the ``all`` image comes under the terms of all four
- the base image contains no detector

When you add a detector with ``facet-install-detector``, it prints the
detector's license and installs nothing before you accept it. Each
acceptance is appended to ``/opt/facet-detector-licenses.txt``.

.. warning::

   OpenFace 2.x, OpenFace 3.0, PyAFAR and AFAR are licensed for noncommercial
   research use only, and their licenses grant no right to distribute the
   detector. Check the terms before you share an image that contains one of
   them.

The table summarizes the headline terms. The full text of each license
governs.

.. list-table::
   :header-rows: 1
   :widths: 16 20 64

   * - Detector
     - License
     - Key terms
   * - OpenFace 2.x
     - Carnegie Mellon University, academic/non-profit noncommercial
       research use only
     - The licensee must be an academic institution, a non-profit
       organization, or an individual acting as such. Covers the licensee's
       own noncommercial internal research. No right to distribute, copy,
       sell, sublicense or give third parties access. Derivatives become
       owned by the Licensor and must be sent to the author within thirty
       days of any related publication. Commercial use needs a separate
       license from CMU.
       `Full text <https://github.com/TadasBaltrusaitis/OpenFace/blob/master/OpenFace-license.txt>`__
   * - OpenFace 3.0
     - Carnegie Mellon University, academic/non-profit noncommercial
       research use only
     - Terms parallel to OpenFace 2.x. Third-party materials, including
       RetinaFace (MIT) and the training datasets listed in Table 1 of the
       OpenFace 3.0 paper, carry their own terms, which apply in addition.
       The PyPI package ``openface-test`` ships no license metadata of its
       own. The upstream project license governs it.
       `Full text <https://github.com/CMU-MultiComp-Lab/OpenFace-3.0/blob/main/LICENSE>`__
   * - py-feat
     - MIT for the code; model weights vary
     - The package permits commercial use. The downloaded weights come from
       separate projects under their own licenses. img2pose, used for face
       detection and pose, is Creative Commons Attribution-NonCommercial
       4.0: you may not use those weights commercially. Others include
       RetinaFace (MIT), MTCNN, FaceBoxes, the ``pytorch_face_landmark``
       models and Residual Masking Network (MIT). Which weights are fetched
       depends on the models you configure.
       `Full text <https://github.com/cosanlab/py-feat/blob/main/LICENSE>`__
   * - PyAFAR
     - University of Pittsburgh, Utrecht University and University of
       Miami, academic/non-profit noncommercial research use only
     - The licensee must be an academic institution, a non-profit
       organization, or an individual acting as such. Covers the licensee's
       own noncommercial internal research, with no right to distribute,
       copy or sublicense. Derivatives become owned by the Licensor.
       `Full text <https://github.com/AffectAnalysisGroup/PyAFAR/blob/main/LICENSE>`__
   * - AFAR (MATLAB)
     - Carnegie Mellon University, academic/non-profit noncommercial
       research use only
     - Covers the licensee's own noncommercial internal research, with no
       right to distribute, copy, sublicense or give third parties access.
       Derivatives become owned by the Licensor. Publications must cite the
       three works the license lists. No facet image contains it, and you
       install it with MATLAB on your host.
       `Full text <https://github.com/AffectAnalysisGroup/AFARtoolbox/blob/master/LICENSE>`__

:ref:`containers` describes which images you can build and share.

See also
--------

- :ref:`detecting_aus`: a first detection, and the detector classes
- :ref:`cross_detector_validation`: agreement between two detectors
- :ref:`containers`: images that carry each detector
- :doc:`../auto_examples/index`: an extraction example per detector
