.. _pyafar:

PyAFAR
======

PyAFAR (Python-based Automated Facial Action Recognition) from the Affect
Analysis Group runs MediaPipe's face mesh and TensorFlow/Keras models over a
whole video in one pass. facet runs its adult model, trained on BP4D+. If
your analysis includes AU24 (Lip Pressor), you need PyAFAR: it is the only
one of the four detectors that reports it. Its presence values are
occurrence probabilities, and it reports intensity for 5 of its 12 AUs.
This page shows you how to install it, which files it creates, how to
configure it and how to cite it.

:Type: TensorFlow/Keras models with a MediaPipe front end, one pass per
   video
:AUs: 12: 1, 2, 4, 6, 7, 10, 12, 14, 15, 17, 23, 24
:Intensity scale: FACS 0-5, for AU6, AU10, AU12, AU14 and AU17
:Presence: occurrence probability, 0-1
:Landmarks: 468 points (MediaPipe face mesh), 2D
:Head pose: pitch, yaw and roll in degrees
:Emotion: none
:Status: experimental
:License: University of Pittsburgh, Utrecht University and University of
   Miami, academic/non-profit noncommercial research use only
   (see `Citation and license`_)
:Image: ``facet-pyafar.sif`` / ``facet-pyafar:local``

Installation
------------

PyAFAR is licensed for noncommercial research use only, and your
installation is subject to its license. `Citation and license`_ summarizes
the terms. The wheel is published on the PyAFAR GitHub releases and
declares no dependencies. You install those yourself. To install the wheel,
then its dependencies, then cuDNN 9.3, run:

.. code-block:: bash

   uv pip install --no-deps \
       https://github.com/AffectAnalysisGroup/PyAFAR/releases/download/v4.0.0/PyAFAR_GPU-4.0-py3-none-any.whl

   uv pip install "tensorflow[and-cuda]==2.19.1" "mediapipe==0.10.21" \
       "scipy==1.11.4" scikit-image lightgbm FreeSimpleGUI dlib

   uv pip install --no-deps "nvidia-cudnn-cu12==9.3.0.75"

uv builds dlib from source, because dlib publishes no wheel on PyPI. For
the build, you need a C/C++ toolchain: ``build-essential``, ``cmake`` and
``pkg-config`` on Debian or Ubuntu.

.. warning::

   On a GPU, TensorFlow 2.19 needs cuDNN 9.3. torch installs 9.1, and the
   third command replaces it with 9.3.

To fetch the models, run ``download_models``, and to make PyAFAR load them
with ``compile=False``, as the images do, run the ``sed`` command:

.. code-block:: bash

   download_models
   sed -i 's/load_model(model_path)/load_model(model_path, compile=False)/g' \
       "$(python -c 'import PyAFAR_GUI, os; print(os.path.dirname(PyAFAR_GUI.__file__))')/adult_afar.py"

To check the package, print its model directory:

.. code-block:: bash

   python -c "from PyAFAR_GUI import models_dir; print(models_dir)"

Without the ``PyAFAR_GUI`` package, initialization raises ``ImportError``.
Without the downloaded models, it raises ``FileNotFoundError``.

To skip these steps, use the ``facet-pyafar`` image, which comes with
PyAFAR and its models. The image also contains TensorFlow and the CUDA
libraries. At about 8.1 GB as a SIF, against 5.5 GB for the OpenFace 2.x
image and 4.8 GB for the OpenFace 3.0 image, it is the largest detector
image. Check your free disk space before you build it.
``facet-install-detector pyafar`` adds PyAFAR and its models to the base
image, from the published wheel or from a local one you give with
``--wheel``. :ref:`detector_install_in_container` shows you how.

.. _pyafar_outputs:

Outputs
-------

PyAFAR produces five files per video:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - File
     - Columns
   * - ``desc-presence``
     - ``frame_id`` and the 12 AU columns, occurrence probabilities 0-1
   * - ``desc-intensity``
     - ``frame_id``, ``AU06``, ``AU10``, ``AU12``, ``AU14`` and ``AU17``,
       0-5
   * - ``desc-intensityRescaled``
     - The intensity divided by 5
   * - ``desc-landmarks``
     - ``frame_id``, ``x_0`` to ``x_467`` and ``y_0`` to ``y_467``
   * - ``desc-headpose``
     - ``frame_id``, ``pitch``, ``yaw`` and ``roll`` in degrees

``desc-presence`` contains PyAFAR's occurrence probability, stored
unchanged. The other detectors store 0 or 1 in this file.
:ref:`detector_capabilities` lists where each detector's presence comes
from.

.. important::

   When you set PyAFAR's presence next to another detector's, keep in mind
   that it is a probability. If you need presence as 0 or 1, apply a
   threshold yourself.

``facet analyze metrics`` counts a probability of at least 0.5 as present.
Temporal analysis compares it with its onset threshold, 0.5 by default.

Each intensity is one of six levels, 0 to 5. The seven AUs without
intensity have no column in the intensity files. Temporal apex search skips
them.

The landmarks come from MediaPipe's 468-point face mesh. With 468 points,
``desc-landmarks`` is far wider than the 68-point files of OpenFace 2.x and
py-feat. PyAFAR also reports a z coordinate for each point, which facet
discards.

.. warning::

   facet's facial-region definitions and its AU-to-landmark mapping index
   the 68-point model. They do not apply to PyAFAR's 468-point file.
   :ref:`landmark_analysis` describes both.

Run ``facet analyze temporal``, ``facet analyze compare`` and
``facet analyze metrics`` on your host. They work from these files and need
neither PyAFAR nor its image.

Each result's ``frame_id`` is the frame number in PyAFAR's ``Frame``
column. A frame window and stride apply to that number. facet checks the
window against the frame count of the video file. A window that reaches
past the video raises ``ValueError`` before PyAFAR runs, as
:ref:`detecting_aus` describes.

facet returns a result for every frame of the window. Where PyAFAR found
no face, its table leaves the frame out. facet keeps that frame's
``frame_id`` and gives the frame:

- NaN for every AU
- a NaN confidence
- no landmarks or head pose

Each ``AUResult`` of a frame with a face has a confidence of 1.0. For
single-image detection, facet saves the image as a one-frame video and
runs PyAFAR on it, with a warning.

.. _pyafar_configuration:

Configuration
-------------

The preset is ``PYAFAR_CONFIG`` in :mod:`facet.au_detection.config`, with
``batch_size`` 100. Presence comes from PyAFAR's occurrence models and
ignores ``intensity_threshold``.

PyAFAR runs on the GPU when ``DetectorConfig.device``, which ``--device``
sets, resolves to ``cuda``, and on the CPU otherwise. If you ask for
``cuda`` on a machine without CUDA, the detector warns you and runs on the
CPU. To keep PyAFAR off the GPU, pass ``--device cpu``. ``batch_size``,
which you set with ``--batch-size``, is the batch size of PyAFAR's
``adult_afar`` call. The preset sets these ``extra_params``:

.. list-table::
   :header-rows: 1
   :widths: 18 14 68

   * - Key
     - Default
     - Meaning
   * - ``max_frames``
     - ``1000``
     - Frames PyAFAR accumulates before each prediction pass. PyAFAR
       processes the whole video.
   * - ``pid``
     - ``False``
     - Runs PyAFAR's person tracker.

To run PyAFAR with a batch size of 50, and from Python with 500 frames per
prediction pass, pass overrides:

.. tab-set::
   :sync-group: interface

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         from facet.au_detection.bids_processing import process_bids_openface

         process_bids_openface(
             "./data/ds-facet",
             detector_version="pyafar",
             config_overrides={"batch_size": 50},
             extra_params_overrides={"max_frames": 500},
         )

   .. tab-item:: Command line
      :sync: cli

      .. code-block:: bash

         facet detect bids --bids-dir ./data/ds-facet --detector pyafar --batch-size 50

``max_frames`` and ``pid`` have no command-line flag. You set them from
Python.

From Python, ``device`` and ``batch_size`` are fields of the detector's
config. Both take effect whether you set them before the detector is built
or on an existing detector. To build a CPU detector with a batch size
of 16 and move it to the GPU later, run:

.. code-block:: python

   from dataclasses import replace

   from facet.au_detection.config import PYAFAR_CONFIG
   from facet.au_detection.detectors import PyAFARDetector

   detector = PyAFARDetector(replace(PYAFAR_CONFIG, device="cpu", batch_size=16))
   detector.config = replace(detector.config, device="cuda")

To quiet TensorFlow's logging, set ``TF_CPP_MIN_LOG_LEVEL=2`` in the
environment. Under Apptainer with ``--cleanenv``, pass it with ``--env``.
The variable lowers TensorFlow's own logging. The lines TensorFlow's C++
libraries print through absl, such as the GPU it creates a device on, stay
in the output.

Gallery examples
----------------

- :ref:`sphx_glr_auto_examples_python_plot_pyafar_au_extraction.py`
  detects on your host or inside the PyAFAR image and loads the occurrence
  probabilities and the five intensities.
- :ref:`sphx_glr_auto_examples_cli_plot_cli_pyafar_extraction.py`
  runs ``facet detect bids --detector pyafar`` inside the image over one
  subject.

Citation and license
--------------------

To cite PyAFAR, use this BibTeX entry:

.. code-block:: bibtex

   @inproceedings{hindujapyafar,
     title={PyAFAR: Python-based Automated Facial Action Recognition library for use in Infants and Adults},
     author={Hinduja, Saurabh and Ertugrul, Itir Onal and Bilalpur, Maneesh and Messinger, Daniel S and Cohn, Jeffrey F},
     booktitle={International Conference on Affective Computing and Intelligent Interaction},
     year={2023},
     organization={IEEE}
   }

PyAFAR is licensed by the University of Pittsburgh, Utrecht University and
the University of Miami for academic and non-profit noncommercial research
use only. The licensee must be an academic institution, a non-profit
organization, or an individual acting as such. The license covers the
licensee's own noncommercial internal research, with no right to
distribute, copy or sublicense. Derivatives become owned by the Licensor.
The
`full text <https://github.com/AffectAnalysisGroup/PyAFAR/blob/main/LICENSE>`__
governs. :ref:`detector_licenses` compares the four detectors.

See also
--------

- :doc:`overview`: all four detectors, their outputs and AU coverage
- :ref:`au_metrics`: scoring occurrence probabilities against a ground truth
- :ref:`temporal_analysis`: activations from the presence file
- :ref:`containers`: the PyAFAR image
