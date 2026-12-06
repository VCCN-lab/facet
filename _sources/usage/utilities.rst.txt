.. _io_utilities:

Utilities
=========

This page shows you how to load detector output files, write AU results, and
extract frames from videos. It covers the readers, the result writer, frame
extraction and batch video processing.

:mod:`facet.utils.au_io` loads detector output from OpenFace 2.x and the
MATLAB AFAR toolbox, and saves AU results as CSV, JSON, HDF5 and MAT files.
:mod:`facet.utils.video_utils` extracts frames from videos and runs a
function over every video in a directory.

OpenFace CSV output
-------------------

To work with the CSV that OpenFace 2.x FeatureExtraction writes, for instance
from a run outside facet, use :class:`~facet.utils.au_io.OpenFaceCSVReader`:

.. code-block:: python

   from facet.utils.au_io import OpenFaceCSVReader

   reader = OpenFaceCSVReader("openface_output.csv")

   landmarks_2d = reader.get_landmarks_2d()  # (n_frames, 68, 2)
   landmarks_3d = reader.get_landmarks_3d()  # (n_frames, 68, 3)

   pose = reader.get_head_pose()
   rotation = pose["rotation"]        # (n_frames, 3): Rx, Ry, Rz
   translation = pose["translation"]  # (n_frames, 3): Tx, Ty, Tz

   au_intensities = reader.get_au_intensities()  # dict of AU id to array
   au_presence = reader.get_au_presence()        # dict of AU id to array

.. note::

   The reader needs the ``confidence`` and ``success`` columns
   FeatureExtraction produces. A file without them raises ``ValueError``.

When OpenFace lost the face in a frame, it sets ``success`` to 0 there. On
such a frame, every landmark, pose and AU value is NaN, and the frame keeps
its row, its ``confidence`` and its timestamp. ``facet detect`` with
``--detector openface2`` handles its own OpenFace output the same way and
stores the NaN values as ``n/a`` in its TSVs.

FeatureExtraction leaves out the columns of each output flag you do not give
it:

- ``-2Dfp``: 2D landmarks, ``x_0`` to ``y_67``;
- ``-3Dfp``: 3D landmarks, ``X_0`` to ``Z_67``;
- ``-pose``: head pose, ``pose_Tx`` to ``pose_Rz``;
- ``-aus``: ``AU<NN>_r`` and ``AU<NN>_c``.

The reader accepts such a CSV and loads the outputs it contains. When the
landmark or pose columns are absent, ``get_frame_data`` returns None for
the matching entries among ``landmarks_2d``, ``landmarks_3d``,
``pose_rotation`` and ``pose_translation``. When the AU
columns are absent, it returns empty ``au_intensities`` and ``au_presence``
dicts. ``get_landmarks_2d``, ``get_landmarks_3d`` and ``get_head_pose``
raise ``ValueError`` naming the missing output, its FeatureExtraction flag
and the CSV. The message tells you which flag to add when you run
FeatureExtraction again. ``get_au_intensities`` and ``get_au_presence``
return empty dicts.

AFAR MAT output
---------------

For the ``.mat`` output of the MATLAB AFAR toolbox, use
:class:`~facet.utils.au_io.AFARMatReader`. The file can come from
:class:`~facet.au_detection.detectors.AFARMatlabDetector` through the MATLAB
Engine, or from the toolbox run separately:

.. code-block:: python

   from facet.utils.au_io import AFARMatReader

   reader = AFARMatReader("afar_output.mat")
   au_data = reader.get_au_intensities()  # dict of AU id to array
   au12 = au_data[12]                     # AU12 timeseries

``get_au_results`` returns the AU array, the AU names and the frame count.
The AU array has one row per frame and one column per AU, also for a file of
one frame or one AU. It raises ``ValueError`` for a file without an
``AFARresults`` structure, and for AU values that do not split into one
column per AU name. ``get_au_intensities`` returns an array over all frames
for each AU. With this reader, you can feed your AFAR output into the same
analyses as the output of the four AU detectors, for instance
:ref:`cross_detector_validation`.

Result files
------------

:class:`~facet.utils.au_io.AUResultWriter` writes one dictionary per frame to
a CSV, JSON, HDF5 or MAT file. Use it for rows you build yourself, for
instance from detection results. To save detection results in several
formats, use either route:

.. tab-set::

   .. tab-item:: Python

      .. code-block:: python

         from facet.au_detection.api import detect_aus_from_video
         from facet.utils.au_io import AUResultWriter, format_for_path

         # The format follows the suffix of output_path
         results = detect_aus_from_video("expression.mp4", output_path="results.json")

         # write takes one dict per frame
         rows = [
             {"frame_id": r.frame_id, "au_intensity": r.au_intensity, "au_presence": r.au_presence}
             for r in results
         ]
         AUResultWriter("results.csv", format="csv").write(rows)
         AUResultWriter("results.mat", format=format_for_path("results.mat")).write(rows)

   .. tab-item:: Command line

      .. code-block:: bash

         facet detect video expression.mp4 --output results.csv
         facet detect images face_01.png face_02.png --output results.json

Four routes pick the format from the suffix of their output path:

- ``output_path`` of ``detect_aus_from_video``;
- ``output_path`` of ``detect_aus_from_images``;
- ``--output`` of ``facet detect video``;
- ``--output`` of ``facet detect images``.

They accept ``.csv``, ``.json``, ``.h5`` or ``.hdf5``, and ``.mat``, in any
letter case. Another suffix raises ``ValueError`` before detection runs.
These routes save the frame number, AU intensities and AU presence of each
frame. To get the format a path's suffix names, call ``format_for_path``.

``AUResultWriter`` expects the format by name: ``"csv"``, ``"json"``,
``"hdf5"`` (or ``"h5"``) or ``"mat"``. Another name raises ``ValueError``.
Choose the format your analysis software opens, MAT for MATLAB for instance.
Each format stores the frames as follows:

- CSV: one row per frame with ``AU<NN>_intensity`` and ``AU<NN>_presence``
  columns.
- JSON: the list of dictionaries as strict JSON, with NumPy arrays as nested
  lists and every NaN written as ``null``.
- HDF5: one group per frame. This format needs the ``hdf5`` extra
  (``uv pip install -e ".[hdf5]"``).
- MAT: a ``results`` struct array with AU fields named ``AU01``, ``AU02`` and
  so on. A value of None, such as the ``frame_id`` of a result from a single
  image, is written as NaN.

.. _video_utilities:

Frame extraction
----------------

:class:`~facet.utils.video_utils.VideoFrameExtractor` extracts RGB frames
from ``start_frame``, inclusive, up to ``end_frame``, exclusive, taking every
``stride``-th frame. Use it when you want to pass frames of your choice to a
detector's ``detect`` or to code of your own. Here you take every 5th frame
of a video:

.. tab-set::

   .. tab-item:: Python

      .. code-block:: python

         from facet.au_detection.detectors import OpenFace2Detector
         from facet.utils.video_utils import VideoFrameExtractor

         detector = OpenFace2Detector()

         # Every 5th frame
         with VideoFrameExtractor("input.mp4", stride=5) as extractor:
             print(extractor.get_metadata())
             for frame_idx, frame in extractor.extract_frames():
                 result = detector.detect(frame)

             frame_100 = extractor.get_frame_at(100)

   .. tab-item:: Command line

      .. code-block:: bash

         facet detect video input.mp4 --start-frame 0 --end-frame 300 --stride 5

When OpenCV fails on a frame, ``extract_frames`` warns and skips it. To keep
a place for such a frame in your own output, pass ``yield_unreadable=True``.
``extract_frames`` then warns and yields the frame as ``(frame_idx, None)``.
``get_frame_at`` raises ``ValueError`` for a frame OpenCV fails on and for an
index outside the video.

A negative ``start_frame`` and a ``stride`` below 1 raise ``ValueError``
naming the value. You also get ``ValueError`` for an ``end_frame`` past the
end of the video, a video OpenCV cannot open, and a ``start_frame`` that is
not below ``end_frame``. A missing file raises ``FileNotFoundError``.
``get_metadata`` returns the path, frame count, frame rate, width, height and
``duration_sec``, which is NaN when the frame rate is unknown.

The gallery example
:ref:`sphx_glr_auto_examples_python_plot_basic_au_detection.py` takes every
20th frame of a clip with ``VideoFrameExtractor`` and detects AUs in each.

Batch video processing
----------------------

:class:`~facet.utils.video_utils.BatchVideoProcessor` calls a function with
each video in a directory and the output directory. Use it when you want
your own processing or output files for every video. In this example, the
function detects AUs in every ``.mp4`` file of ``./videos`` and saves one
CSV per video:

.. tab-set::

   .. tab-item:: Python

      .. code-block:: python

         from facet.au_detection.detectors import OpenFace2Detector
         from facet.utils.au_io import AUResultWriter
         from facet.utils.video_utils import BatchVideoProcessor

         detector = OpenFace2Detector()


         def process_video(video_path, output_dir):
             """Detect AUs in one video and write them as CSV."""
             results = detector.detect_video(video_path)
             writer = AUResultWriter(output_dir / f"{video_path.stem}.csv", format="csv")
             writer.write([result.to_dict() for result in results])
             return len(results)


         processor = BatchVideoProcessor(
             video_dir="./videos",
             output_dir="./output",
             pattern="*.mp4",
         )
         frame_counts = processor.process_videos(process_video)

   .. tab-item:: Command line

      .. code-block:: bash

         facet detect directory --input-dir ./videos --detector openface2 --output ./output

The processor searches the top level of ``video_dir``. When no file matches
``pattern``, it raises ``ValueError`` and creates no output directory.
``process_videos`` returns the function's return values in sorted filename
order.

.. warning::

   ``num_workers`` above 1 runs the videos in a ``multiprocessing`` pool,
   which needs a picklable function. Define the function at the top level of
   a module.

On the command line, ``facet detect directory`` uses a fixed output layout,
described in :ref:`directory_detection`.

To write annotated videos, use :class:`~facet.utils.video_utils.VideoWriter`
as :ref:`visualization` describes.
