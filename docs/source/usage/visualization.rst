.. _visualization:

Visualization
=============

This page shows you how to plot detector output and the AU coverage of a
stimulus set, and how to create annotated videos. You plot the objects the
detectors and analyzers return with
:class:`~facet.au_detection.visualization.AUVisualizer` and the AU coverage of
a stimulus set with :mod:`facet.data.au_plots`. To annotate videos, combine
``overlay_au_on_face`` with :class:`~facet.utils.video_utils.VideoWriter`. The
page covers the figures for detector output, the dataset-level AU figures,
saving figures, and annotated frames and videos.

Detector output figures
-----------------------

Each plotting method of ``AUVisualizer`` returns a Matplotlib figure and
saves no file. You can adjust the figure or save it yourself. To plot
detector results and the analyses computed from them, call the methods in
Python, or add ``--plot`` to an analysis command:

.. tab-set::

   .. tab-item:: Python

      .. code-block:: python

         import numpy as np

         from facet.au_detection.api import detect_aus_from_video
         from facet.au_detection.displacement_analysis import compute_displacement_matrices
         from facet.au_detection.temporal import TemporalAUAnalyzer
         from facet.au_detection.visualization import AUVisualizer

         analyzer = TemporalAUAnalyzer()
         visualizer = AUVisualizer()

         # One AUResult per frame of a video
         results = detect_aus_from_video("expression.mp4", detector="openface2")

         # Displacement matrices from the OpenFace 2.x derivatives of a dataset,
         # keyed by (subject, task, variant)
         matrices = compute_displacement_matrices("./data/ds-facet", detector_version="openface2")
         displacement_matrix = matrices[("Ada", "AU12", None)]

         # AUs as rows, frames as columns, from one array per AU
         activations = {
             au: np.array([frame.au_intensity.get(au, np.nan) for frame in results])
             for au in (1, 2, 4, 6, 12)
         }
         visualizer.plot_au_heatmap(activations)

         # One panel per AU over time, read from the frames directly
         visualizer.plot_au_intensities(results, au_list=[6, 12])

         # One AU's sequence with its velocity underneath
         sequence = analyzer.extract_au_sequence(results, au_id=12, use_intensity=True)
         visualizer.plot_temporal_dynamics(sequence, au_id=12, show_velocity=True)

         # Correlation as a function of lag, from the arrays the result carries
         corr = analyzer.cross_correlate_aus(results, au1_id=6, au2_id=12)
         visualizer.plot_cross_correlation(corr.correlation, corr.lags, au1_id=6, au2_id=12)

         # Frame-by-landmark displacement matrix, (n_frames, 51)
         visualizer.plot_displacement_heatmap(displacement_matrix)

   .. tab-item:: Command line

      Three analyses save figures when you add ``--plot``. To get the
      figures of all three, run:

      .. code-block:: bash

         facet analyze displacement --bids-dir ./data/ds-facet --detector openface2 --plot
         facet analyze temporal --bids-dir ./data/ds-facet --detector openface2 --aus 12 --plot
         facet analyze compare --bids-dir ./data/ds-facet --detectors openface2 pyfeat --plot

      Each command saves its figures next to its tables:

      - ``analyze displacement`` saves the displacement heatmap per video,
        at 150 dpi.
      - ``analyze temporal`` saves the temporal dynamics per video and AU,
        at 150 dpi.
      - ``analyze compare`` saves the detector comparison, at 300 dpi.

      ``facet analyze displacement --plot`` draws each heatmap with
      ``plot_displacement_heatmap`` and titles it with the clip's subject,
      task and variant. ``facet analyze temporal --plot`` draws
      ``plot_temporal_dynamics`` from the sequence that
      ``extract_velocity_sequence`` returns: the smoothed intensity for an AU
      that reports one, and the smoothed presence for a presence-only AU.
      Each command selects Matplotlib's non-interactive ``Agg`` backend. You
      can run them with no display attached.

``plot_au_heatmap`` accepts one array per AU, all of one length, from any
source of per-AU timeseries. If you want the x-axis in seconds, pass
``time_axis`` with one time in seconds per frame. The axis then labels every
k-th frame with its own time, with at most 15 labels. A ``time_axis`` of
another length raises ``ValueError``. Without ``time_axis``, the x-axis is
titled ``Frame`` and has no tick labels.

``plot_au_intensities`` works from the ``AUResult`` frames directly and draws
one panel per AU. Each panel is scaled to that AU's largest intensity.
Detector output on 0-1 fills its panel as fully as output on 0-5. Without
``au_list``, the function draws every AU with an intensity in any frame, 17
panels for OpenFace 2.x. Where a frame has no intensity for the AU, or a NaN
one, the AU's line has a gap.

``plot_temporal_dynamics`` plots one AU's sequence, given as an array, with
its velocity underneath. Add ``show_acceleration=True`` to show the
acceleration below the velocity. The curves are the velocity and acceleration
that ``TemporalAUAnalyzer.compute_velocity`` and ``compute_acceleration``
return. A NaN frame is a gap in them as well, and its neighbors use one-sided
differences.

``plot_cross_correlation`` marks the lag of the largest absolute correlation.

.. warning::

   The ``p_value`` and ``confidence_interval`` that ``cross_correlate_aus``
   reports for this peak are not corrected for the search across lags. They
   overstate the evidence for the marked peak, as :ref:`temporal_analysis`
   explains.

``plot_displacement_heatmap`` accepts a ``(n_frames, n_landmarks)`` matrix
and numbers the landmarks from 1. Such a matrix comes from
``compute_displacement_matrices``, or from the landmark columns of a TSV that
``facet analyze displacement`` created.

The AU heatmap, the intensity panels and the cross-correlation figure are
available in Python only, as are the figure size and the colormap. The
commands draw their figures at a fixed size and their heatmaps with a fixed
colormap. The detector comparison figure has neither setting in Python
either.

Dataset AU figures
------------------

To check which AUs a stimulus set covers, and for which avatar, use
:mod:`facet.data.au_plots`. It draws the AU figures of the publication from
the stimulus filenames and needs no derivatives.
``plot_au_frequency_scatter`` counts the clips per avatar and AU in the BIDS
tree of a converted dataset and draws one row per avatar, with the point size
showing the count. ``plot_au_distribution`` draws a subject-by-AU presence
matrix and annotates each row with the number of AUs that avatar has. It
accepts either the BIDS tree or a flat directory named as the stimuli were
before conversion, such as ``Ada_AU12.avi`` and ``Ada_browsAU12.avi``. To
draw both figures, and to save them to files, pass the dataset and an output
location:

.. code-block:: python

   from facet.data.au_plots import plot_au_distribution, plot_au_frequency_scatter

   figure = plot_au_frequency_scatter("./data/ds-facet", palette="colorblind")
   plot_au_frequency_scatter("./data/ds-facet", output_dir="./figures")

   plot_au_distribution("./data/ds-facet")
   plot_au_distribution("./data/ds-facet", output_path="./figures/distribution.png")

Each function returns the figure and saves a file only when you give it a
destination:

- ``output_dir`` for the scatter, which saves
  ``au_frequency_scatter_by_avatar.png`` in that directory;
- ``output_path`` for the presence matrix.

If the directory contains no AU stimuli, both functions raise
``ValueError``, and the scatter creates no ``output_dir``. Neither figure has
a command-line route.

.. seealso:: In the gallery,
   :ref:`sphx_glr_auto_examples_python_plot_visualization.py` draws every
   ``AUVisualizer`` figure and both dataset-level figures from the
   publication stimuli.
   :ref:`sphx_glr_auto_examples_cli_plot_cli_visualization.py` runs the
   three ``--plot`` analyses and shows the PNGs they saved.

.. _saving_figures:

Saving figures
--------------

Each function that draws a figure returns it. To save one, call its
``savefig`` method:

.. code-block:: python

   figure = visualizer.plot_au_intensities(results, au_list=[1, 2, 4, 12])
   figure.savefig("au_intensities.png", dpi=150, bbox_inches="tight")

For a run with no display, such as a cluster job or a CI build, select a
non-interactive Matplotlib backend before you import ``pyplot``:

.. code-block:: python

   import matplotlib

   matplotlib.use("Agg")

.. note::

   The ``--plot`` flags of ``facet analyze`` select that backend themselves.

Annotated frames and videos
---------------------------

``overlay_au_on_face`` draws onto a copy of an RGB frame and returns the copy
as an array. The frame you pass stays unchanged. Choose between two styles:

- ``style="text"``, the default, labels each AU whose presence reaches
  ``threshold`` with ``AU<id>: <intensity>``. Such an AU without an
  intensity, for example a presence-only AU of OpenFace 2.x or PyAFAR, gets
  ``AU<id>: presence <presence>``.
- ``style="landmarks"`` draws each landmark as a dot at its pixel position.
  PyAFAR reports landmarks as fractions of the image width and height. For a
  PyAFAR result, the dot of landmark ``(x, y)`` lands at
  ``(x * width, y * height)`` of the frame.

To annotate every frame of a video and save the frames as a video file, pass
each annotated frame to ``VideoWriter``:

.. code-block:: python

   from facet.au_detection.detectors import OpenFace2Detector
   from facet.au_detection.visualization import AUVisualizer
   from facet.utils.video_utils import VideoFrameExtractor, VideoWriter

   detector = OpenFace2Detector()
   visualizer = AUVisualizer()

   with VideoFrameExtractor("expression.mp4") as extractor, VideoWriter(
       "annotated.mp4", fps=extractor.fps
   ) as writer:
       for frame_idx, frame in extractor.extract_frames():
           result = detector.detect(frame)
           writer.write_frame(visualizer.overlay_au_on_face(frame, result, threshold=0.5))

Asking for ``style="landmarks"`` on a result without landmarks raises
``ValueError``, as does any style other than ``"text"`` and ``"landmarks"``.
``VideoWriter`` expects RGB frames and opens the file on the first frame.
Unless you give ``frame_size``, it uses the size of that first frame, and it
resizes any frame of another size. If your video player needs another codec,
set its FourCC code with ``codec``, which defaults to ``"mp4v"``. Annotated
videos have no command-line route.
