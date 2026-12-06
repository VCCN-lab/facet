.. _pyfeat:

py-feat
=======

py-feat (Python Facial Expression Analysis Toolbox) detects faces,
landmarks, action units, head pose and emotion. You can swap each of its
models individually. It is installed with facet and runs wherever facet
runs. Alongside the action units, it predicts seven named emotions. py-feat
generates no 3D landmarks and no 6-DoF pose. For
:ref:`displacement_analysis`, which needs both, use OpenFace 2.x. This page
shows you how to install it, which files it creates, how to configure it and
how to cite it.

:Type: Python/PyTorch, installed with facet
:AUs: 17: 1, 2, 4, 5, 6, 7, 9, 10, 12, 14, 15, 17, 20, 23, 25, 26, 28
:Intensity scale: 0-1, a probability
:Presence: 0/1, intensity above ``intensity_threshold`` (0.5)
:Landmarks: 68 points, 2D in pixels
:Head pose: pitch, yaw and roll in degrees
:Emotion: 7 named probabilities, for videos
:Status: stable
:License: MIT for the code; the model weights carry their own licenses
   (see `Citation and license`_)
:Image: ``facet-pyfeat.sif`` / ``facet-pyfeat:local``

.. _pyfeat_installation:

Installation
------------

py-feat is a dependency of facet. When you install facet, as
:ref:`installation` describes, you get py-feat with it. It needs no
compiled binary and no wheel from a third-party repository. You can run it
on your host without a container.

Its model weights are not part of the package. They download from py-feat's
GitHub releases into the ``resources`` directory of the installed package
the first time a detector is initialized.

.. note::

   The first run needs network access for the weight download and takes
   longer than later ones.

To download the weights ahead of your first run, initialize a detector once:

.. code-block:: python

   from facet.au_detection.detectors import PyFeatDetector

   detector = PyFeatDetector()
   detector.initialize()  # downloads the weights on first use

To check the package, import its ``Detector``:

.. code-block:: bash

   python -c "from feat import Detector; print('py-feat ready')"

The base image comes with the package but without the weights. The
``facet-pyfeat`` image and the ``all`` image contain both. To download the
weights into a running base image, run ``facet-install-detector pyfeat`` as
root. :ref:`detector_install_in_container` walks you through it.

.. _pyfeat_outputs:

Outputs
-------

py-feat produces six files per video:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - File
     - Columns
   * - ``desc-presence``
     - ``frame_id`` and the 17 AU columns, 0 or 1
   * - ``desc-intensity``
     - ``frame_id`` and the 17 AU columns, probabilities 0-1
   * - ``desc-intensityRescaled``
     - The intensity divided by 1, the same values
   * - ``desc-landmarks``
     - ``frame_id``, ``x_0`` to ``x_67`` and ``y_0`` to ``y_67`` in pixels
   * - ``desc-headpose``
     - ``frame_id``, ``pitch``, ``yaw`` and ``roll`` in degrees
   * - ``desc-emotions``
     - ``frame_id``, ``anger``, ``disgust``, ``fear``, ``happiness``,
       ``sadness``, ``surprise`` and ``neutral``, which sum to 1 per frame

Presence is 1 where the intensity is above ``intensity_threshold`` and 0
elsewhere. A NaN intensity gives a NaN presence. The ``desc-presence``
sidecar of ``facet detect directory`` describes this derivation and stores
the threshold as ``IntensityThreshold``.

Since presence already applies one threshold, decide which signal your
temporal analysis should use. ``compute_onset_offset`` works from presence
by default. With ``use_intensity=True``, it works from the intensity.
:ref:`temporal_analysis` explains both.

Each video result's ``frame_id`` is the video frame number in the
``frame`` column of py-feat's table. A frame window and stride apply to
that number, and the stride counts from ``start_frame``, as for the other
detectors. py-feat itself steps from frame 0. When ``start_frame`` is a
multiple of the stride, facet passes the stride to py-feat as
``skip_frames``. Otherwise, py-feat processes every frame, and facet keeps
the frames on the stride. To have py-feat skip the frames between, choose a
``start_frame`` on a multiple of the stride.

py-feat reports a frame without a face as a row of NaN. In your results,
that frame has NaN in every AU, landmark and pose value. facet checks the
window against the frame count of the video file at any stride. A window
that reaches past the video raises ``ValueError`` before py-feat runs, as
:ref:`detecting_aus` describes. On a frame with several faces, facet keeps
the first face py-feat reports, and one warning per video tells you how many
frames had several. A py-feat table without a ``frame`` column raises
``ValueError``.

The confidence of each ``AUResult`` is py-feat's ``FaceScore``, or NaN when
py-feat reports none.

For emotion, you need video detection. Single-image detection with
:meth:`~facet.au_detection.detectors.PyFeatDetector.detect` returns the AUs,
landmarks and head pose of the first face, with a warning when there are
several, and no emotion. ``facet detect images`` returns no emotion either.
An image without a face gives the result of a lost frame:

- NaN presence and intensity for every AU
- a NaN confidence
- no landmarks or head pose

.. _pyfeat_configuration:

Configuration
-------------

The preset is ``PYFEAT_CONFIG`` in :mod:`facet.au_detection.config`, with
``intensity_threshold`` 0.5 on the 0-1 scale, ``batch_size`` 32 and
``num_workers`` 4. A config with an ``intensity_threshold`` of 1.0 or more
raises ``ValueError`` when the detector is built.

py-feat runs on ``DetectorConfig.device``, which defaults to ``cuda``. If
you ask for ``cuda`` on a machine without CUDA, the detector warns you and
runs on the CPU. As a PyTorch model, py-feat runs much faster on a GPU.

You can configure the face detector, landmark, AU, emotion and head pose
models one by one. facet passes the five model keys of ``extra_params`` to
py-feat's ``Detector`` when it initializes the detector, and it passes
``output_size`` to py-feat's video detection. The preset sets these
``extra_params``:

.. list-table::
   :header-rows: 1
   :widths: 20 18 62

   * - Key
     - Default
     - Meaning
   * - ``detector``
     - ``"retinaface"``
     - Face detection model. The command line offers ``retinaface``,
       ``faceboxes``, ``mtcnn`` and ``img2pose``.
   * - ``landmark_model``
     - ``"mobilefacenet"``
     - Landmark model.
   * - ``au_model``
     - ``"xgb"``
     - AU model.
   * - ``emotion_model``
     - ``"resmasknet"``
     - Emotion model.
   * - ``facepose_model``
     - ``"img2pose"``
     - Head pose model.
   * - ``output_size``
     - ``700``
     - Size in pixels each frame is rescaled to before detection; smaller
       values run faster and less accurately. The preset does not set it,
       and py-feat reads it when you give it.

The model names are py-feat's own, and its documentation lists the
alternatives. Which weights are fetched, and under which licenses, depends
on the models you select. Check those licenses before you use a model
commercially.

To run py-feat on the CPU with a batch size of 16, FaceBoxes and frames
rescaled to 400 pixels, pass overrides:

.. tab-set::
   :sync-group: interface

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         from facet.au_detection.bids_processing import process_bids_openface

         process_bids_openface(
             "./data/ds-facet",
             detector_version="pyfeat",
             config_overrides={"batch_size": 16, "device": "cpu"},
             extra_params_overrides={"detector": "faceboxes", "output_size": 400},
         )

   .. tab-item:: Command line
      :sync: cli

      .. code-block:: bash

         facet detect bids --bids-dir ./data/ds-facet --detector pyfeat \
             --batch-size 16 --device cpu --face-model faceboxes --output-size 400

Both tabs run the same detection. Here's what the overrides in this call do:

- ``--batch-size 16`` processes 16 frames at once.
- ``--device cpu`` runs py-feat on the CPU.
- ``--face-model faceboxes`` uses FaceBoxes for face detection.
- ``--output-size 400`` rescales each frame to 400 pixels before detection.

``--num-workers``, ``--output-size`` and ``--face-model`` apply to py-feat
alone. If you pass one of them with another detector, the command stops
with a usage error that names the flag. You set the other model names from
Python.

Gallery examples
----------------

- :ref:`sphx_glr_auto_examples_python_plot_pyfeat_au_extraction.py`
  detects with ``process_bids_openface``, counts the six files per clip and
  loads the intensity, presence and emotion files.
- :ref:`sphx_glr_auto_examples_cli_plot_cli_pyfeat_extraction.py`
  runs ``facet detect bids --detector pyfeat`` on the host over one
  subject.

Citation and license
--------------------

To cite py-feat, use this BibTeX entry:

.. code-block:: bibtex

   @article{cheong2021py,
     title={py-feat: Python Facial Expression Analysis Toolbox},
     author={Cheong, Jin Hyun and Jolly, Eshin and Chang, Luke J},
     journal={arXiv preprint arXiv:2104.03509},
     year={2021}
   }

py-feat's code is MIT-licensed and permits commercial use. The weights it
downloads come from separate projects under their own licenses, among them
RetinaFace (MIT), MTCNN, FaceBoxes, the ``pytorch_face_landmark`` models
and Residual Masking Network (MIT).

.. warning::

   img2pose, used for face detection and pose, is Creative Commons
   Attribution-NonCommercial 4.0. You may not use those weights
   commercially. The preset's ``facepose_model`` is ``img2pose``.

The `full text <https://github.com/cosanlab/py-feat/blob/main/LICENSE>`__
governs the code, and :ref:`detector_licenses` compares the four
detectors.

See also
--------

- :doc:`overview`: all four detectors, their outputs and AU coverage
- :doc:`openface3`: the other detector that reports emotion
- :ref:`detecting_aus`: a first detection with py-feat
- :ref:`sphx_glr_auto_examples_python_plot_cross_detector_comparison.py`:
  py-feat and OpenFace 2.x derivatives compared on the same clips
- :ref:`sphx_glr_auto_examples_python_plot_au_metrics.py`: a detector
  scored against the animated ground truth
- :ref:`containers`: the py-feat image
