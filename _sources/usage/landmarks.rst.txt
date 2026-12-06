.. _landmark_analysis:

Landmark analysis
=================

This page shows you how to measure the displacement of facial landmarks and
relate it to the action units a detector reports. Landmarks move with the
whole head as well as with facial action. Raw landmark displacement mixes
the two. :mod:`facet.au_detection.landmarks` removes the rigid head motion,
measures each landmark's displacement from a reference frame, and relates
that displacement to the action units.
:mod:`facet.au_detection.displacement_analysis` runs the same steps over the
derivatives of a whole dataset. The page covers per-frame landmarks, pose
correction, AU and regional displacement, the dataset-level displacement
analysis and GPU computation.

Per-frame landmarks
-------------------

:class:`~facet.au_detection.landmarks.LandmarkAnalyzer` works from the
landmarks of the ``AUResult`` frames a detector returns. To extract the
landmarks of a video and correlate their displacement with an action unit,
run a detector and pass its results to the analyzer:

.. code-block:: python

   from facet.au_detection.detectors import OpenFace2Detector
   from facet.au_detection.landmarks import LandmarkAnalyzer

   detector = OpenFace2Detector()
   results = detector.detect_video("expression.mp4")

   analyzer = LandmarkAnalyzer(reference_frame=0)

   # (n_frames, 68, 2), NaN in a frame without landmarks
   landmarks = analyzer.extract_landmarks(results)

   # The previous frame's landmarks carried into a frame without any
   carried = analyzer.extract_landmarks(results, fill_missing=True)

   # Pearson r between AU12 intensity and the displacement of its landmarks
   r = analyzer.correlate_displacement_with_au(results, au_id=12, use_intensity=True)
   print(f"AU12: r = {r:.3f}")

``extract_landmarks`` returns one row per frame, with NaN for a frame whose
result has no landmarks. To carry landmarks across such frames, pass
``fill_missing=True``. Each of these frames then gets a copy of the previous
frame's landmarks, without interpolation, and a first frame with nothing
before it stays NaN. A frame whose landmarks are themselves NaN, such as an
OpenFace 2.x frame with ``success`` 0, stays NaN with either setting. Results
without any landmarks raise ``ValueError``.

``correlate_displacement_with_au`` measures displacement from the analyzer's
``reference_frame``. Pick a frame in which the face is neutral. The method
averages the displacement over the landmarks mapped to the AU and correlates
it with the AU over the frames that report both a value for the AU and
landmarks. It raises ``ValueError`` in six cases:

- the result list is empty
- fewer than three such frames remain
- either series has no variance over them
- no frame reports the AU
- the reference frame lies outside the clip or has no landmarks
- the AU has no landmark mapping

``compute_au_displacement`` and ``compute_regional_displacement`` measure
displacement from a ``reference_frame`` between 0 and the clip's last frame.
A negative or larger index raises ``ValueError`` naming it.
``compute_au_displacement`` needs at least 2 frames and raises ``ValueError``
naming the frame count for fewer.

Pose correction
---------------

.. note::

   Pose correction works on 3D landmarks and a 6-DoF head pose. Of the four
   detectors, only OpenFace 2.x produces them.

``inverse_affine_transform`` removes head rotation and translation from 3D
landmarks, and ``compute_pose_corrected_displacement`` returns each
landmark's distance from its position in a reference frame after that
correction. Whenever the head moves during a clip, use them to keep the head
motion out of the displacement you measure. To correct the landmarks of an
OpenFace 2.x CSV file and measure their displacement from frame 0, load the
landmarks and pose with ``OpenFaceCSVReader`` and pass them to both
functions:

.. code-block:: python

   from facet.au_detection.landmarks import (
       compute_pose_corrected_displacement,
       inverse_affine_transform,
   )
   from facet.utils.au_io import OpenFaceCSVReader

   reader = OpenFaceCSVReader("openface_output.csv")
   landmarks_3d = reader.get_landmarks_3d()  # (n_frames, 68, 3)
   pose = reader.get_head_pose()
   rotation = pose["rotation"]               # (n_frames, 3): Rx, Ry, Rz in radians
   translation = pose["translation"]         # (n_frames, 3): Tx, Ty, Tz

   corrected = inverse_affine_transform(landmarks_3d, rotation, translation, device="auto")

   # (n_frames, 68): distance from the landmark's position in frame 0
   displacement = compute_pose_corrected_displacement(
       landmarks_3d,
       rotation,
       translation,
       reference_frame=0,
   )

``device`` selects NumPy, PyTorch or CuPy for the transform, as
:ref:`gpu_landmarks` describes. ``facet analyze displacement`` applies the
same correction as part of :ref:`displacement_analysis`.

AU landmark ratio
-----------------

``compute_active_inactive_ratio`` compares the mean displacement of the
landmarks mapped to an AU with the mean displacement of every other landmark.
A ratio above 1 means the AU's own landmarks move more than the rest of the
face. Use it to check that a clip moves the face where its AU predicts. To
compute the ratio of AU12 from the displacement above, pass it with
landmarks on the first axis:

.. code-block:: python

   from facet.au_detection.landmarks import compute_active_inactive_ratio

   ratio_stats = compute_active_inactive_ratio(
       displacement.T,  # (n_landmarks, n_frames)
       au_id=12,        # AU12, Lip Corner Puller
   )

   print(f"AU12 landmarks: {ratio_stats['mean_active']:.3f}")
   print(f"Other landmarks: {ratio_stats['mean_inactive']:.3f}")
   print(f"Ratio: {ratio_stats['percent_ratio']:.1f}%")

.. important::

   The function expects landmarks on the first axis. The default mapping,
   ``AU_LANDMARK_MAPPING``, follows the 68-point model and needs input of
   shape ``(68, n_frames)`` or ``(68,)``. Other shapes raise ``ValueError``
   naming the shape.

For another landmark layout, pass your own ``au_landmark_mapping``. Every
index it maps must be a row of the input. An index outside the rows raises
``ValueError`` naming it. An AU with no landmark mapping, or a face
whose other landmarks do not move at all, also raises ``ValueError``. The
dataset-level counterpart,
:func:`~facet.au_detection.displacement_analysis.compute_expected_motion_ratio`,
expects ``(n_frames, 51)`` matrices, with frames on the first axis.

Regional displacement
---------------------

:class:`~facet.au_detection.landmarks.LandmarkRegionAnalyzer` summarizes the
displacement of one frame from a reference frame per facial region. It tells
you which part of the face moved. To summarize frame 30 of the corrected
landmarks against frame 0, pass both frames to ``compute_all_regions``:

.. code-block:: python

   from facet.au_detection.landmarks import LandmarkRegionAnalyzer

   region_analyzer = LandmarkRegionAnalyzer()

   region_stats = region_analyzer.compute_all_regions(
       corrected[30],  # (68, 3), frame 30
       corrected[0],   # (68, 3), the reference frame
   )

   print(f"Eyebrows: {region_stats['eyebrows']['mean']:.3f}")
   print(f"Mouth: {region_stats['mouth']['mean']:.3f}")
   print(f"Eyes: {region_stats['eyes']['mean']:.3f}")

Each region reports the mean, maximum, minimum, median and standard deviation
of its landmarks' displacement. The regions follow the OpenFace 68-point
model:

- ``eyebrows``: 17-26
- ``eyes``: 36-47
- ``nose``: 27-35
- ``mouth``: 48-67
- ``jaw``: 0-16

To get one region, call ``compute_region_displacement``. An unknown region
name raises ``ValueError``.

.. _displacement_analysis:

Dataset displacement analysis
-----------------------------

The displacement analysis works from the 3D landmarks and 6-DoF head pose
that OpenFace 2.x stores in a dataset's derivatives. It removes head motion
and expresses the displacement of each of the 51 within-face landmarks
relative to a neutral reference frame, in one matrix of shape
``(n_frames, 51)`` per clip. You can compare these matrices across avatars
and across animations, for example to see whether one animation moves the
face in the same way on every avatar. To compute the matrices of a dataset,
correlate them between avatars and compute an expected-motion ratio, use the
Python functions or the command line:

.. tab-set::

   .. tab-item:: Python

      .. code-block:: python

         import numpy as np

         from facet.au_detection.displacement_analysis import (
             compute_displacement_matrices,
             compute_expected_motion_ratio,
             compute_pairwise_displacement_correlations,
         )

         matrices = compute_displacement_matrices(
             bids_root="./data/ds-facet",
             detector_version="openface2",
             reference_frame=0,
             mean_scale=True,
         )

         # Keys are (subject, task, variant) tuples, for instance
         # ("Ada", "AU12", None) and ("Ada", "AU12", "brows")

         # One row per animation and avatar pair
         correlations = compute_pairwise_displacement_correlations(matrices)

         # Across avatar pairs for each animation
         by_animation = correlations.groupby("Animation")["pearsonr"].describe()

         # Across animations for each avatar pair
         by_pair = correlations.groupby("Pairs")["pearsonr"].describe()

         # Expected-motion ratio of AU12 on the matrix averaged over avatars
         au12 = [
             matrix
             for (_, task, variant), matrix in matrices.items()
             if task == "AU12" and variant is None
         ]
         mean_matrix = np.nanmean(au12, axis=0)
         ratio = compute_expected_motion_ratio(mean_matrix, au_id=12)
         print(f"AU12 expected-motion ratio: {ratio['ratio']:.3f}")

   .. tab-item:: Command line

      To run the analysis over the dataset and save heatmaps, run:

      .. code-block:: bash

         facet analyze displacement --bids-dir ./data/ds-facet --detector openface2 --plot

      Here's what's in this call:

      - ``--bids-dir`` names the root of the BIDS dataset.
      - ``--detector openface2`` uses the OpenFace 2.x derivatives.
      - ``--plot`` adds a heatmap per clip.

      The command saves its output in
      ``derivatives/facet-displacement-openface2/``, or in the directory you
      pass with ``--output``:

      - one ``desc-displacement`` TSV per clip, with a ``frame_id`` column
        and one column per within-face landmark
      - with ``--plot``, a heatmap PNG beside each TSV
      - a ``group_summary.json`` with the number of clips used
        (``n_clips``), the pairwise correlations, their mean per animation,
        and an expected-motion ratio per animation and mapped AU, computed
        on the matrix averaged over avatars. Each entry of that matrix
        averages the avatars that have a value for it.

      Each heatmap is titled with the clip's subject and task. The command
      works from the derivatives alone and runs on the host with no
      container. It also accepts these options:

      - ``--reference-frame`` sets the reference frame.
      - ``--no-mean-scale`` keeps each clip's matrix unscaled.
      - ``--overwrite`` replaces existing files. Without it, the command
        skips saving an existing file and warns you. A rerun computes every
        clip again and saves only the files that are missing.

The Python functions return the matrices and correlations and save nothing.
``reference_frame=0`` uses the first frame as the neutral reference. This
suits clips that start from a neutral face, such as the publication stimuli:
each starts and ends neutral, with the action unit peaking in the middle.
``mean_scale=True`` divides each clip's matrix by its own mean over the
frames and landmarks that have a value. The scaled matrix has a mean of 1
over them. We recommend keeping it on when you compare avatars. Without it,
a larger face shows larger displacement for the same animation.

A frame whose landmarks or head pose are NaN, such as a frame in which
OpenFace 2.x lost the face, is NaN in the clip's matrix and ``n/a`` in its
TSV. The analysis leaves out two kinds of clip, with a warning naming each:
a clip whose landmarks or head pose have no value in any frame, and a clip
whose reference frame has NaN landmarks or head pose. It continues with the
other clips. If every clip is left out, ``compute_displacement_matrices``
raises ``ValueError``. The pairwise correlation of two avatars uses the
entries both matrices have a value for, and the expected-motion ratio
averages the entries with a value.

The analysis looks for derivatives under both ``sub-<label>/beh`` and
``sub-<label>/ses-<label>/beh``. A clip recorded in a session is keyed by
``<subject>_ses-<label>``. Each session becomes a separate entry in the
matrices and in the pairwise correlations. The command saves the outputs of
such a clip under ``sub-<label>/ses-<label>/``, mirroring the derivatives.

``compute_pairwise_displacement_correlations`` correlates every pair of
avatars within an animation. It leaves out an animation with a single avatar
and warns you. The function raises ``ValueError`` when:

- no animation in the dataset has two avatars
- two avatars' matrices of one animation differ in size
- two matrices share fewer than 2 entries with a value, with both avatars
  named in the message
- a matrix has no variance over the shared entries

Averaging matrices of different sizes, as ``np.nanmean`` does above, raises
``ValueError`` as well. The command raises the error for such an animation at
the summary step, after it has saved the TSVs. A dataset with a single
subject fails at the same step, since no animation then has two avatars to
correlate.

The expected-motion ratio uses the 51 within-face landmarks and leaves out
the 17 points of the jawline. For an AU whose landmark mapping reaches into
the jawline, the ratio covers the remainder of its landmarks: AU17 over 3 of
6, and AU26 over 10 of 17. The function warns when it leaves landmarks out.
Keep this in mind when you interpret the ratio of such an AU.

.. warning::

   ``--detector`` accepts ``openface3``, but OpenFace 3.0 creates no
   ``desc-landmarks3d`` or ``desc-pose6dof`` files. With it, the command
   finds no derivatives and exits with a non-zero status. Run the analysis
   on OpenFace 2.x derivatives.

In the gallery,
:ref:`sphx_glr_auto_examples_python_plot_displacement_analysis.py` computes the
matrices, the pairwise avatar correlations and the expected-motion ratios on
the publication stimuli, and
:ref:`sphx_glr_auto_examples_cli_plot_cli_displacement.py` runs
``facet analyze displacement`` and opens the files it saved.

.. _gpu_landmarks:

GPU computation
---------------

``inverse_affine_transform`` and ``compute_pose_corrected_displacement``
compute on NumPy, PyTorch or CuPy, and you select the library per call with
``device``. This setting covers the landmark analysis only. Detectors get
their device from ``DetectorConfig.device``, which ``--device`` sets on the
command line.

PyTorch is installed with facet, and CuPy is optional. If you want CuPy on
CUDA 12.x, install it with:

.. code-block:: bash

   uv pip install cupy-cuda12x

To let facet pick the library from the input size, pass ``device="auto"``:

.. code-block:: python

   from facet.au_detection.landmarks import inverse_affine_transform

   corrected = inverse_affine_transform(
       landmarks_3d,
       rotation,
       translation,
       device="auto",  # or "cpu", "cuda", "cupy"
   )

``device`` accepts four values:

- ``"auto"``: NumPy when frames times landmarks is 10,000 or less. Above
  that, PyTorch on the GPU when PyTorch is installed and CUDA is available,
  CuPy when PyTorch is not installed and CuPy is, and NumPy otherwise.
- ``"cpu"``: NumPy.
- ``"cuda"``: PyTorch, on the GPU when CUDA is available. Without a CUDA
  device, PyTorch computes on the CPU and warns.
- ``"cupy"``: CuPy.

If the library you request is not installed, facet warns you and falls back
to NumPy. Any other value raises ``ValueError``. PyTorch computes in float64,
the precision of the NumPy route.
