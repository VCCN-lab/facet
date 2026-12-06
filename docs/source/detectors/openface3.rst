.. _openface3:

OpenFace 3.0
============

OpenFace 3.0 is CMU MultiComp Lab's PyTorch toolkit: RetinaFace finds the
face, a STAR model places 98 landmarks, and one multitask model predicts
action units, emotion and gaze. facet runs it frame by frame. It is
published on PyPI as ``openface-test``, a development release whose API may
change between versions. This page shows you how to install it, which
files it creates, how to configure it and how to cite it.

:Type: PyTorch multitask model, run frame by frame
:AUs: 8: 1, 2, 4, 6, 9, 12, 25, 26 (the DISFA subset)
:Intensity scale: 0-1, a cosine score
:Presence: 0/1, intensity above ``intensity_threshold`` (0.5)
:Landmarks: 98 points, 2D in pixels
:Head pose: yaw and pitch in radians from the gaze head; roll written as 0
:Emotion: 8 unnamed classes, as raw logits and the index of the largest
:Status: development release (``openface-test``)
:License: Carnegie Mellon University, academic/non-profit noncommercial
   research use only (see `Citation and license`_)
:Image: ``facet-openface3.sif`` / ``facet-openface3:local``

.. warning::

   ``openface-test`` is a development release with an unstable API, and its
   results are provisional. To reproduce them, pin the package version.

Installation
------------

The package and its model weights install separately. To install the
package and download the weights, run:

.. code-block:: bash

   uv pip install openface-test
   openface download --output /path/to/weights

Replace ``/path/to/weights`` with the directory you want the weights in.
The second command fetches three weight files that the wheel does not
contain:

- ``Alignment_RetinaFace.pth``
- ``Landmark_98.pkl``
- ``MTL_backbone.pth``

facet looks for them in ``/weights``. If you keep them in another
directory, name it in the ``weights_path`` entry of ``extra_params``, as
`Configuration`_ shows. Without PyTorch or the ``openface`` package,
initialization raises ``ImportError``.

To check the package, import it:

.. code-block:: bash

   python -c "import openface; print('openface3 ready')"

The ``facet-openface3`` image comes with the package and its weights in
``/weights``. To add both to the base image, use
``facet-install-detector openface3``, as
:ref:`detector_install_in_container` describes.

.. _openface3_outputs:

Outputs
-------

OpenFace 3.0 produces six files per video:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - File
     - Columns
   * - ``desc-presence``
     - ``frame_id`` and the 8 AU columns, 0 or 1
   * - ``desc-intensity``
     - ``frame_id`` and the 8 AU columns, 0-1
   * - ``desc-intensityRescaled``
     - The intensity divided by 1, the same values
   * - ``desc-landmarks``
     - ``frame_id``, ``x_0`` to ``x_97`` and ``y_0`` to ``y_97`` in pixels
   * - ``desc-headpose``
     - ``frame_id``, ``yaw`` and ``pitch`` in radians, and ``roll``, always 0
   * - ``desc-emotions``
     - ``frame_id``, ``emotion_logit_0`` to ``emotion_logit_7`` and
       ``emotion_index``

The intensities are cosine scores between 0 and 1 from the multitask model.

.. important::

   The cosine scores do not map to FACS intensity levels. When you set them
   beside another detector's intensities, compare the shape of their course
   over a clip.

Presence is 1 where the intensity is above ``intensity_threshold`` and 0
elsewhere. A NaN intensity gives a NaN presence. The ``desc-presence``
sidecar of ``facet detect directory`` describes this derivation and stores
the threshold as ``IntensityThreshold``.

``openface-test`` names none of its eight AU outputs. facet assigns them in
the order of the upstream ``demo2.py``. If an AU output has a number of
values other than eight, facet raises ``ValueError`` naming the number.

The landmark model reports 98 points for each face it finds. facet keeps
those of the first face, the one the multitask model works on. In a video
with two faces in frame, you get landmarks for one of them. The points
follow the model's own 98-point layout. Its ``desc-landmarks`` columns do
not match OpenFace 2.x or py-feat columns of the same name.

The emotion head is an eight-way linear layer with no softmax. The package
publishes no label for its eight classes. ``emotion_logit_<i>`` has the raw
value of class ``i``, and ``emotion_index`` the position of the largest, the
integer the toolkit's own ``demo`` reports. These columns differ from those
of py-feat's ``desc-emotions``, which contains seven named probabilities.
Turning a class into a named emotion needs a label order that upstream does
not state. If you need named emotions, use py-feat.

If no face is found on a frame or image, you get the result of a lost
frame:

- NaN presence and intensity for every AU
- a NaN confidence
- no landmarks or head pose

In the files, such a frame has ``n/a`` in every AU column and
keeps its row, with ``n/a`` values, in the landmark, head pose and emotion
files. Each detected face has a confidence of 1.0, because the model reports
none.

Each result's ``timestamp`` is the frame number divided by the frame rate. A
video that reports a frame rate of 0 or less raises ``ValueError``. facet
returns a result for every frame of the window. If OpenCV fails to decode a
frame, you get a result with NaN for every AU and no landmarks, along with a
warning that names the frame.

.. _openface3_configuration:

Configuration
-------------

The preset is ``OPENFACE3_CONFIG`` in :mod:`facet.au_detection.config`,
with ``intensity_threshold`` 0.5 on the 0-1 scale. A config with an
``intensity_threshold`` of 1.0 or more raises ``ValueError`` when the
detector is built.

The detector runs on ``DetectorConfig.device``, which ``--device`` sets and
which defaults to ``cuda``. If you ask for ``cuda`` on a machine without
CUDA, the detector warns you and runs on the CPU. To see which device it
uses, look at the ``device_id`` in the landmark model's start-up message.
``batch_size`` and ``num_workers`` have no effect on OpenFace 3.0. The
preset sets these ``extra_params``:

.. list-table::
   :header-rows: 1
   :widths: 18 14 68

   * - Key
     - Default
     - Meaning
   * - ``weights_path``
     - ``None``
     - Directory holding the three weight files. ``None`` reads
       ``/weights``.
   * - ``device``
     - absent
     - A device such as ``"cuda:1"``, to pick one GPU of several. When
       present, it takes precedence over ``DetectorConfig.device``.

To load the weights from another directory, set ``weights_path`` in a copy
of the preset:

.. code-block:: python

   from dataclasses import replace

   from facet.au_detection.config import OPENFACE3_CONFIG
   from facet.au_detection.detectors import OpenFace3Detector

   config = replace(
       OPENFACE3_CONFIG,
       extra_params={**OPENFACE3_CONFIG.extra_params, "weights_path": "/path/to/weights"},
   )
   detector = OpenFace3Detector(config)
   detector.initialize()  # warns that openface-test is a development release

With ``process_bids_openface``, pass the same entry as
``extra_params_overrides={"weights_path": "/path/to/weights"}``.

To run on another device from Python, for example on the CPU of a machine
without a GPU, set ``device`` in a copy of the preset and pass it to
``process_bids_openface``:

.. code-block:: python

   from dataclasses import replace
   from pathlib import Path

   from facet.au_detection.bids_processing import process_bids_openface
   from facet.au_detection.config import OPENFACE3_CONFIG

   config = replace(OPENFACE3_CONFIG, device="cpu")
   process_bids_openface(
       Path("/path/to/bids"), detector_version="openface3", detector_config=config
   )

Gallery examples
----------------

- :ref:`sphx_glr_auto_examples_python_plot_openface3_au_extraction.py`
  detects on your host or inside the OpenFace 3.0 image and shows what the
  landmark, head pose and emotion files contain.
- :ref:`sphx_glr_auto_examples_cli_plot_cli_openface3_extraction.py`
  runs ``facet detect bids --detector openface3`` inside the image over one
  subject.

Citation and license
--------------------

To cite OpenFace 3.0, use this BibTeX entry:

.. code-block:: bibtex

   @article{hu2025openface,
     title={OpenFace 3.0: A Lightweight Multitask System for Comprehensive Facial Behavior Analysis},
     author={Hu, Jiewen and Mathur, Leena and Liang, Paul Pu and Morency, Louis-Philippe},
     journal={arXiv preprint arXiv:2506.02891},
     year={2025}
   }

OpenFace 3.0 is licensed by Carnegie Mellon University for academic and
non-profit noncommercial research use only, on terms parallel to OpenFace
2.x. ``openface-test`` ships no license metadata of its own. The upstream
project license governs the package as well.

.. important::

   Third-party materials, including RetinaFace (MIT) and the training
   datasets listed in Table 1 of the OpenFace 3.0 paper, carry their own
   terms. These apply in addition to the OpenFace 3.0 license.

The
`full text <https://github.com/CMU-MultiComp-Lab/OpenFace-3.0/blob/main/LICENSE>`__
governs, and :ref:`detector_licenses` compares the four detectors.

See also
--------

- :doc:`overview`: all four detectors, their outputs and AU coverage
- :doc:`openface2`: the C++ detector with 3D landmarks and 6-DoF pose
- :doc:`pyfeat`: the other detector that reports emotion
- :ref:`containers`: the OpenFace 3.0 image
