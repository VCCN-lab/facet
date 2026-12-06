.. _detecting_aus:

AU detection
============

This page shows you how to run a first detection, use the detector classes,
and detect AUs over a BIDS dataset or a directory of videos. It also covers
how facet records frames without a value.

You give a detector a video, or a list of images, and it returns one
:class:`~facet.au_detection.detectors.AUResult` per frame. Each result
contains AU intensity and presence and, where the detector provides them,
landmarks, head pose, confidence and emotions. You can run a detector over
one video, over every video of a BIDS dataset, or over a directory of videos.
The last two save the frames as derivatives. :ref:`detector_selection` lists
what each detector reports.

First detection
---------------

To get per-frame AU values from a video, make one call:

.. tab-set::

   .. tab-item:: Python

      ``detect_aus_from_video`` builds the detector, runs it and returns the
      frames:

      .. code-block:: python

         from facet.au_detection.api import detect_aus_from_video

         results = detect_aus_from_video("my_video.mp4", detector="pyfeat")

         for frame in results:
             print(f"Frame {frame.frame_id}:")
             print(f"  AU12 (Lip Corner Puller): {frame.au_intensity[12]:.2f}")
             print(f"  AU6 (Cheek Raiser): {frame.au_intensity[6]:.2f}")
             print(f"  AU presence: {frame.au_presence}")

   .. tab-item:: Command line

      ``facet detect video`` runs the same detection and saves the frames
      to ``aus.csv``:

      .. code-block:: bash

         facet detect video my_video.mp4 --detector pyfeat --output aus.csv

Both default to OpenFace 2.x: ``detector`` is ``"openface"`` in Python, and
``--detector`` is ``openface2`` on the command line. To save the frames to a
file, pass ``output_path`` in Python or ``--output`` on the command line. The
file has a ``frame_id`` column and one intensity and one presence column per
AU, named as in ``AU12_intensity`` and ``AU12_presence``. Its suffix decides
the format: ``.csv``, ``.json``, ``.h5``/``.hdf5`` or ``.mat``. HDF5 needs
the ``hdf5`` extra, and any other suffix raises ``ValueError`` before
detection runs. Without an output path, the Python call returns the frames
and saves nothing, and the command reports the frame count.

The returned frames also include landmarks, head pose and emotions. When you
need these in files, use :ref:`bids_detection` or :ref:`directory_detection`,
which save them to files.

.. note::

   py-feat installs with facet and runs without a container. OpenFace 2.x,
   OpenFace 3.0 and PyAFAR run from detector images. :ref:`examples_images`
   shows you how to build them, and :ref:`running_images` how to run a
   detection with them under Apptainer, Podman or Docker.

Each frame's ``metadata`` names the detector that produced it, along with
detector-specific output such as emotions. To list the AUs active in one
frame, call its ``get_active_aus``. It returns the AUs whose presence is at
or above ``threshold``, 0.5 by default.

To detect AUs in a list of images, use ``detect_aus_from_images`` or
``facet detect images``. Both work the same way, with one ``AUResult`` per
image, and each result's ``frame_id`` is the image's position in the list,
from 0. Image results from py-feat have no emotions: py-feat reports them
for video frames only. OpenFace 3.0 image results include its emotion
logits. To save the AUs of two images to ``aus.csv``, run:

.. code-block:: bash

   facet detect images face1.jpg face2.jpg --detector pyfeat --output aus.csv

In the gallery,
:ref:`sphx_glr_auto_examples_python_plot_basic_au_detection.py` detects AUs
in one clip and one image, and
:ref:`sphx_glr_auto_examples_cli_plot_cli_basic_detection.py` runs
``facet detect video`` and ``facet detect images``.

.. _detector_classes:

Detector classes
----------------

Each detector is a class with ``initialize()``, ``detect()`` for one decoded
RGB image, ``detect_video()`` for a video file, and ``get_available_aus()``.
Use a class when you run one detector over several videos or images. You
initialize the detector object once and reuse it across videos. Here, one
detector runs on an image and on a video:

.. tab-set::

   .. tab-item:: Python

      .. code-block:: python

         import cv2

         from facet.au_detection.detectors import (
             OpenFace2Detector,     # 18 AUs
             OpenFace3Detector,     # 8 AUs
             PyFeatDetector,        # 17 AUs
             PyAFARDetector,        # 12 AUs
         )

         detector = PyFeatDetector()
         detector.initialize()

         image = cv2.cvtColor(cv2.imread("face.jpg"), cv2.COLOR_BGR2RGB)
         result = detector.detect(image)
         print(f"Detected AUs: {result.au_intensity}")

         results = detector.detect_video("expression_video.mp4")
         print(f"{len(results)} frames")

   .. tab-item:: Command line

      ``--detector`` accepts the same four detectors by name:

      .. code-block:: bash

         facet detect video expression_video.mp4 --detector openface2
         facet detect video expression_video.mp4 --detector pyfeat \
             --start-frame 30 --end-frame 90 --stride 2

      Here's what's in the second call:

      - ``--detector pyfeat`` runs py-feat.
      - ``--start-frame 30`` starts the selection at frame 30.
      - ``--end-frame 90`` ends it at frame 89, the frame before 90.
      - ``--stride 2`` keeps every second frame of that window.

``detect_video`` returns the frames and saves nothing. To process part of a
video, or every n-th frame, select frames with ``start_frame``,
``end_frame`` and ``stride``, as in ``detect_aus_from_video``. On the command
line, ``--start-frame``, ``--end-frame`` and ``--stride`` do the same.
``detect video`` is the only subcommand that accepts them, and the BIDS and
directory routes have no frame range. The selection starts at
``start_frame``, continues with ``start_frame + stride`` and every further
``stride``-th frame, and ends at the frame before ``end_frame``. Every
detector selects the same frames, and each selected frame has a result.

How much time a selection saves depends on the detector. Any selection
shortens an OpenFace 3.0 run, as OpenFace 3.0 detects AUs in the selected
frames only. A stride shortens a py-feat run when ``start_frame`` is a
multiple of it. OpenFace 2.x and PyAFAR process the whole video and keep the
selected frames. For them, a selection does not shorten the run.

Before it runs, every detector checks the frame window and raises
``ValueError`` for:

- a negative ``start_frame`` or a ``stride`` below 1, naming the value
- a window that selects no frames, with ``end_frame`` at or before
  ``start_frame``
- a window that reaches past the video, with ``end_frame`` greater than the
  video's frame count or ``start_frame`` at or past it, where the message
  names the offending frame and the frame count

An ``end_frame`` equal to the frame count reaches the last frame. If the
output of OpenFace 2.x or the MATLAB AFAR toolbox has a different number of
frames than the video, they raise ``ValueError`` naming both counts.

Because it runs the MATLAB AFAR toolbox through the MATLAB Engine API for
Python, ``AFARMatlabDetector`` works from Python only.

.. _detector_configuration:

Detector configuration
^^^^^^^^^^^^^^^^^^^^^^

Each detector starts from a preset
:class:`~facet.au_detection.config.DetectorConfig`, and you can change it in
three ways:

- ``config`` replaces the whole preset of a detector you name.
- ``config_overrides`` replaces single fields, such as ``batch_size`` or
  ``device``.
- ``extra_params_overrides`` merges keys into the preset's ``extra_params``.

To change a setting or two and keep the rest of the preset, use the two
overrides. They work on a detector instance as well. Passing ``config``
together with an instance raises ``ValueError``, because an instance gets
its configuration when you construct it.

On the command line, ``detect video``, ``detect bids`` and
``detect directory`` accept five configuration flags:

- ``--device`` chooses the device py-feat, OpenFace 3.0 and PyAFAR run on.
  OpenFace 2.x has no device setting.
- ``--batch-size`` sets the frames per batch for py-feat and PyAFAR.
- ``--num-workers`` sets the data-loading workers py-feat decodes frames
  with.
- ``--output-size`` sets the size in pixels py-feat rescales frames to
  before detection. py-feat applies it to videos only.
- ``--face-model`` chooses the face detection model py-feat uses.

The last three tune py-feat's speed and accuracy, as :ref:`cli_reference`
describes. If you pass one of them with another detector, the command stops
with a usage error that names the flag, before any detection runs.
``detect images`` accepts ``--batch-size`` and none of the other flags. You
find the preset fields and ``extra_params``
of each detector on its page under :ref:`detector_selection`.

Most of the cost of a run comes from the detector. facet starts the OpenFace
2.x binary once per video, py-feat is a PyTorch model that gains most from a
GPU, and PyAFAR runs TensorFlow models over a whole video in one pass. None
of the five flags changes an OpenFace 2.x run. To shorten one of its runs,
narrow the material, for instance with ``--subjects`` on
``facet detect bids``.

In the gallery,
:ref:`sphx_glr_auto_examples_python_plot_pyfeat_au_extraction.py` drives one
detector and inspects its outputs, and
:ref:`sphx_glr_auto_examples_cli_plot_cli_pyfeat_extraction.py` runs the
same detector from the command line.

.. _bids_detection:

BIDS datasets
-------------

To detect AUs in every video of a BIDS dataset, make one call. It saves
per-video TSVs into ``derivatives/facet-<detector>/`` and keeps the BIDS
entities of the input:

.. tab-set::

   .. tab-item:: Python

      .. code-block:: python

         from facet.au_detection.bids_processing import process_bids_openface

         summary = process_bids_openface(
             bids_root="./data/ds-facet",
             detector_version="pyfeat",
         )

         print(f"Videos processed: {summary['videos_processed']}")
         print(f"Subjects: {summary['subjects']}")
         for output_file in summary["output_files"]:
             print(f"  wrote {output_file}")

      We recommend trying a detector on part of a dataset first. To restrict
      the run to some subjects, pass ``subjects=["Ada", "Cooper"]``. To set
      the
      configuration, pass ``detector_config=``, ``config_overrides=`` and
      ``extra_params_overrides=``.

   .. tab-item:: Command line

      The second command restricts the run to two subjects:

      .. code-block:: bash

         facet detect bids --bids-dir ./data/ds-facet --detector pyfeat
         facet detect bids --bids-dir ./data/ds-facet --detector pyfeat \
             --subjects Ada Cooper

facet looks for videos under ``sub-<label>/beh/`` and
``sub-<label>/ses-<label>/beh/``, with the extensions ``.avi``, ``.mp4``,
``.mov``, ``.mkv`` and ``.webm``. Each session's video is a separate entry,
and its derivatives mirror the input path, as in
``derivatives/facet-pyfeat/sub-Ada/ses-01/beh/``. For each video you get
these TSVs:

- ``desc-presence``, ``desc-intensity`` and ``desc-intensityRescaled`` for
  the AUs
- ``desc-landmarks``, ``desc-landmarks3d``, ``desc-headpose``,
  ``desc-pose6dof`` and ``desc-emotions``, where the detector reports those
  outputs

The AU TSVs name each column after its AU, as in ``AU01`` or
``AU12``. Next to them, the derivatives directory contains a
``dataset_description.json`` naming the detector. This route creates no
JSON sidecars.

.. warning::

   This route always saves its output in the dataset's own
   ``derivatives/`` and replaces existing files, and it has no ``--output``,
   no ``--overwrite`` and no frame-range flags. Running the same detector
   again overwrites its earlier output. To keep an earlier run, copy its
   derivatives elsewhere before you start the next one.

A directory without ``dataset_description.json`` raises ``ValueError``, as
does a dataset with no video for the selected subjects. In both cases the
command exits with a non-zero status. A video whose name does not end in
``_beh`` before its extension raises ``ValueError`` naming it, before any
detection runs. Two videos in one ``beh/`` directory that share a stem raise
it as well, also before detection. If the detector returns no frame for a
video, you get a ``UserWarning`` naming the video, the video gets no output
files, and the run continues.

The dataset analyses work from these derivatives and run without a detector.
Displacement analysis needs the 3D landmarks and 6-DoF pose that only
OpenFace 2.x produces, as :ref:`displacement_analysis` describes.
:ref:`detector_capabilities` lists which detector feeds which analysis.

In the gallery,
:ref:`sphx_glr_auto_examples_python_plot_batch_processing.py` runs a detector
over the publication dataset, and
:ref:`sphx_glr_auto_examples_cli_plot_cli_batch_processing.py` runs
``facet detect bids``.

.. _directory_detection:

Video directories
-----------------

To run a detector over a folder of clips outside a BIDS dataset, process the
folder into a BIDS-like project. The project contains a ``stimuli/``
directory of symlinks to the inputs, a ``derivatives/`` tree, a
``dataset_description.json``, and a JSON sidecar describing the columns of
every TSV it saves. The presence sidecar describes the detector's own
presence. For py-feat and OpenFace 3.0, it also records the threshold their
presence is derived at as ``IntensityThreshold``. facet looks only at the
videos directly inside the directory and does not search its subdirectories.
To process a directory of videos, run:

.. tab-set::

   .. tab-item:: Python

      .. code-block:: python

         from facet.au_detection.bids_processing import process_video_directory

         summary = process_video_directory(
             input_dir="/path/to/videos",
             output_dir="/path/to/output",
             dataset_name="ds-MyProject",
             detector_version="openface2",
         )
         print(f"Processed {summary['videos_processed']} videos")
         print(f"Project directory: {summary['project_dir']}")

   .. tab-item:: Command line

      .. code-block:: bash

         facet detect directory --input-dir /path/to/videos --detector openface2 \
             --output /path/to/output --name ds-MyProject --overwrite

      Here's what's in this call:

      - ``--input-dir`` names the directory of videos.
      - ``--detector openface2`` runs OpenFace 2.x.
      - ``--output`` sets the directory the project is created in. It
        defaults to the current directory.
      - ``--name`` names the project directory. It defaults to
        ``ds-FacetAUDetection``.
      - ``--overwrite`` replaces existing output files.

Either route creates this project:

.. code-block:: text

   ds-MyProject/
   ├── dataset_description.json
   ├── stimuli/
   │   ├── video1.avi → /path/to/videos/video1.avi  (symlink)
   │   └── clip2.mp4  → /path/to/videos/clip2.mp4   (symlink)
   └── derivatives/
       └── facet-openface2/
           ├── dataset_description.json
           ├── video1_desc-presence_beh.tsv
           ├── video1_desc-presence_beh.json        (sidecar)
           ├── video1_desc-intensity_beh.tsv
           ├── video1_desc-intensity_beh.json
           ├── video1_desc-intensityRescaled_beh.tsv
           ├── video1_desc-intensityRescaled_beh.json
           ├── video1_desc-headpose_beh.tsv
           ├── video1_desc-headpose_beh.json
           ├── video1_desc-landmarks_beh.tsv
           ├── video1_desc-landmarks_beh.json
           └── ...

facet creates the project at ``<output>/<name>``, where ``<output>`` and
``<name>`` are ``output_dir`` and ``dataset_name`` in Python.

.. warning::

   Without ``overwrite=True`` or ``--overwrite``, facet keeps each existing
   output file and warns you. A rerun runs the detector on every video
   either way. After an interruption, it redoes the detection of the
   finished videos and keeps their files. To replace the earlier output when
   you run a detection again, pass the option.

A directory that contains no video raises ``ValueError`` before any project
is created. The command then exits with a non-zero status. Two videos that
share a stem, such as ``clip1.avi`` and ``clip1.mp4``, raise ``ValueError``
naming both, again before any project is created. If the detector returns no
frame for a video, you get a ``UserWarning`` naming the video, the video gets
no output files, and the run continues.

In the gallery,
:ref:`sphx_glr_auto_examples_python_plot_batch_processing.py` processes a
flat directory of clips, and
:ref:`sphx_glr_auto_examples_cli_plot_cli_batch_processing.py` runs
``facet detect directory``.

Missing values
--------------

When a detector reports no value for a frame, the frame keeps its row in
every file and the missing values are NaN. In the landmark, head pose and
emotion files, a frame for which the detector returns none of that output
keeps its row and ``frame_id``, with NaN in every value column. An OpenFace
3.0 frame with no face found is one example. facet creates a file for one of
these outputs when at least one frame has that output.

Each detector fills such frames in its own way:

- An OpenFace 2.x frame in which the face was not tracked has NaN in every
  AU, landmark and pose value, and keeps OpenFace's confidence for that
  frame.
- A py-feat video frame without a face has NaN in every AU, landmark and
  pose value, as py-feat reports it. A py-feat frame without a face score
  has a NaN confidence.
- A py-feat or OpenFace 3.0 image without a face, passed to ``detect``,
  gets NaN presence and intensity for every AU of the detector, a NaN
  confidence, and no landmarks or head pose.
- A frame PyAFAR's table leaves out, where it found no face, has NaN for
  every AU, a NaN confidence, and no landmarks or head pose.
- For a frame OpenCV cannot decode, OpenFace 3.0 returns a result with NaN
  for every AU, and a warning names the frame.

For the detectors that derive presence from intensity, a NaN intensity
leads to a NaN presence. The derivative TSVs store NaN as ``n/a``.

The analyses treat these frames as gaps. :doc:`temporal` describes how
activations, apexes and correlations handle them.
