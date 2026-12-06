.. _temporal_analysis:

Temporal analysis
=================

This page shows you how to follow the time course of an action unit in
detector output. An AU timeseries tells you more than its average: when the
action unit starts and stops, where it peaks, how fast it moves, and how it
relates to other action units over time.
:class:`~facet.au_detection.temporal.TemporalAUAnalyzer` extracts these from
the frame list a detector returns, or from derivatives you load back with
``read_au_results``. The page covers activation detection, apexes, the
treatment of frames without a value, pattern classification, the command-line
analysis, cross-correlation and synchrony.

Analyzer
--------

You set thresholds and smoothing once, on the analyzer, and they apply to
every call. To detect the activations, apexes and pattern of AU12 in a video,
use the analyzer in Python or the command line:

.. tab-set::

   .. tab-item:: Python

      .. code-block:: python

         from facet.au_detection.detectors import PyFeatDetector
         from facet.au_detection.temporal import TemporalAUAnalyzer

         detector = PyFeatDetector()
         detector.initialize()
         results = detector.detect_video("expression_video.mp4")

         analyzer = TemporalAUAnalyzer(onset_threshold=0.5, smoothing_sigma=1.0)

         # When AU12 activates and deactivates
         dynamics = analyzer.compute_onset_offset(results, au_id=12)
         print(f"AU12 onsets at frames: {dynamics.onset_frames}")
         print(f"AU12 offsets at frames: {dynamics.offset_frames}")
         print(f"AU12 mean duration: {dynamics.mean_duration:.1f} frames")

         # Frames at which AU12 reaches peak intensity
         for frame, intensity in analyzer.detect_apex(results, au_id=12):
             print(f"AU12 apex at frame {frame}: {intensity:.3f}")

         # Per-frame sequence for one AU, and its rate of change
         sequence = analyzer.extract_au_sequence(results, au_id=12, use_intensity=True)
         velocity = analyzer.compute_velocity(sequence)

         # Shape of the activation, at the material's frame rate
         pattern = analyzer.classify_temporal_pattern(results, au_id=12, fps=30.0)
         print(f"AU12 pattern: {pattern.pattern_type}")

   .. tab-item:: Command line

      To run the same analysis over the derivatives of a dataset, run
      ``facet analyze temporal``:

      .. code-block:: bash

         facet analyze temporal --bids-dir ./data/ds-facet --detector openface2 \
             --aus 6 12 --fps 30 --offset-threshold 0.3 --plot

      Here's what's in this call:

      - ``--bids-dir`` names the root of the BIDS dataset.
      - ``--detector openface2`` analyzes the OpenFace 2.x derivatives.
      - ``--aus 6 12`` limits the analysis to AU6 and AU12.
      - ``--fps 30`` sets the frame rate for classifying activation
        durations.
      - ``--offset-threshold 0.3`` ends an activation when the sequence
        falls to 0.3 or below.
      - ``--plot`` saves a figure per analyzed AU.

The Python calls analyze one video and return result objects. The command
analyzes every video of a dataset and saves the files that
:ref:`temporal_cli_output` lists. Use the command for a whole dataset. Use
Python when you need the result objects of one video, or the
cross-correlation and synchrony values, which only Python provides.
``--onset-threshold``, ``--offset-threshold``, ``--use-intensity`` and
``--fps`` correspond to the Python arguments of the same name.

To analyze derivatives already on disk, load a clip with
:func:`~facet.au_detection.bids_processing.read_au_results`. It builds one
``AUResult`` per frame from the clip's ``desc-intensity`` and
``desc-presence`` TSVs, paired by ``frame_id``, and sets each frame's
``timestamp`` from the ``fps`` you pass. The command loads its input the same
way. Neither route needs a detector installed.

In the gallery,
:ref:`sphx_glr_auto_examples_python_plot_temporal_dynamics.py` runs each
analysis on one publication clip, and
:ref:`sphx_glr_auto_examples_cli_plot_cli_temporal.py` runs
``facet analyze temporal`` over the dataset.

Activations
-----------

An activation starts when the sequence rises above ``onset_threshold`` and
ends when it falls to or below ``offset_threshold``. Both default to 0.5, a
single threshold. If your sequence hovers around the onset
level, set ``offset_threshold`` below the onset threshold. With this
hysteresis, such a stretch stays one activation. An ``offset_threshold``
above ``onset_threshold`` raises ``ValueError`` naming both thresholds.

facet leaves out activations observed for fewer than ``min_duration``
frames, 3 by default. To discard more brief activations, raise it. The offset
frame is the first frame after the observed activation, and the duration is
``offset - onset``.

By default, the thresholds apply to the AU's **presence** sequence. To
threshold intensity, pass ``use_intensity=True`` to ``compute_onset_offset``
or ``classify_temporal_pattern``. Which signal suits you depends on the
detector. OpenFace 2.x reports binary presence. Its presence sequence takes
intermediate values only from the Gaussian smoothing that
``extract_au_sequence`` applies with ``smoothing_sigma``, turning its steps
into ramps for the thresholds to cross. With ``smoothing_sigma=0``, the
thresholds find only the frames where presence flips. py-feat and OpenFace
3.0 derive presence by thresholding intensity. Their intensity sequence
contains the values presence was derived from.

.. important::

   The thresholds apply on the scale of the signal you threshold. Presence
   lies between 0 and 1 for every detector, and intensity follows the
   detector's own scale: FACS 0-5 for OpenFace 2.x and PyAFAR, 0 to 1 for
   py-feat and OpenFace 3.0. With ``use_intensity=True``, choose thresholds
   that fit your detector's scale.

The onset and offset velocities come from the AU's intensity whenever at
least one frame reports an intensity for it, even when the activations come
from presence. An AU that a detector reports as presence alone, such as
OpenFace 2.x's AU28, gets its velocities from presence. The result's
``velocity_signal`` names the signal, ``"intensity"`` or ``"presence"``, and
the velocities are in that signal's units per frame. We recommend checking
it before you compare velocities across AUs. A boundary frame without an
intensity has a NaN velocity. To get the sequence the velocities come from,
with its name, call ``extract_velocity_sequence``:

.. code-block:: python

   sequence, velocity_signal = analyzer.extract_velocity_sequence(results, au_id=12)
   velocity = analyzer.compute_velocity(sequence)

``compute_velocity`` and ``compute_acceleration`` return the first and second
derivatives of the sequence you pass, in its units per frame and per frame
squared. The velocity peaks during the rise of an activation and troughs
during its relaxation. Its height tells a fast twitch from a slow build.

``detect_apex`` finds the peaks of the smoothed intensity sequence, with
``onset_threshold`` as the minimum peak height and ``min_duration`` as the
minimum distance between peaks.

The gallery example
:ref:`sphx_glr_auto_examples_python_plot_temporal_dynamics.py` detects the
activation and apex of one clip on both signals.

Gaps and truncated activations
------------------------------

A frame without a value for an AU is NaN in its sequence, and smoothing and
velocity leave NaN frames NaN. Smoothing averages the reported frames around
each reported frame. An AU with one value in every frame it reports, such as
0.3 with a few NaN frames, keeps exactly that value after smoothing. In
cross-correlation and synchrony, it counts as constant.
``extract_au_sequence``, and every method that works from a sequence, raises
``ValueError`` for an AU that no frame reports in the chosen signal.

Keep these rules in mind when you interpret the results of a clip with
frames without a value:

- A NaN frame is never active. A gap inside an activation splits it in two.
- An activation that reaches the first or last frame of the video, or the edge
  of a gap, is reported with the frames in which it was observed. It is
  flagged in ``truncated_start`` or ``truncated_end``, and the velocity at
  its unobserved boundary is NaN.
- ``mean_duration`` is NaN for an AU without an activation, and the mean
  onset and offset velocities of a pattern's ``velocity_profile`` are NaN
  when no boundary was observed.
- A NaN frame, and a frame next to one, is never an apex.
- ``transition_probabilities`` applies its ``threshold`` to the presence
  sequence smoothed with ``smoothing_sigma`` and counts a NaN frame as
  inactive. The row of an AU without any counted transition is NaN.

Patterns
--------

``classify_temporal_pattern`` sorts an AU by its mean activation duration:

- ``micro``: under 0.5 s
- ``macro``: 0.5 s to under 4 s
- ``sustained``: 4 s or more
- ``inactive``: an AU without an activation

The class boundaries are in seconds and the durations in frames. Pass your
material's real frame rate as ``fps``. The default is 30 fps, the rate of the
publication stimuli. A truncated activation counts the frames in which it was
observed. The pattern's ``duration`` is the unrounded mean activation
duration in frames, a float, and NaN for an ``inactive`` AU.

The class depends on the durations alone. The durations and
``intensity_range`` describe the sequence ``use_intensity`` selects. The
``velocity_profile`` comes from the same signal as the velocities of
``compute_onset_offset``, which the pattern's ``velocity_signal`` names.
With ``use_intensity=True``, the activations, the durations, the range and
the ``velocity_profile`` all describe the intensity sequence.

The gallery example
:ref:`sphx_glr_auto_examples_python_plot_temporal_dynamics.py` classifies the
activation of one clip and plots its velocity and acceleration.

.. _temporal_cli_output:

Command-line output
-------------------

``facet analyze temporal`` works from the ``desc-presence`` and
``desc-intensity`` derivatives of ``--detector`` under ``sub-<label>/beh/``
and ``sub-<label>/ses-<label>/beh/``, with each session's video as a separate
entry. Without ``--aus``, the command analyzes every AU in a video's presence
file, or in its intensity file with ``--use-intensity``. To analyze some AUs
only, pass ``--aus``. The command leaves out the following, with a
``UserWarning`` naming each:

- an AU whose column has no value in a video, for that video
- a video without a value for any AU, such as a clip the detector lost
  entirely

An AU you name with ``--aus`` that a video has no values for raises
``ValueError``. The command saves its output in
``<bids-dir>/derivatives/facet-temporal-<detector>/``, or in ``--output``,
mirroring each video's ``sub-<label>[/ses-<label>]/beh/`` path:

``<stem>_desc-temporal_beh.tsv``
   One row per activation with ``au_id``, ``onset_frame``, ``offset_frame``,
   ``duration_frames``, ``onset_velocity``, ``offset_velocity``,
   ``velocity_signal``, ``truncated_start``, ``truncated_end`` and
   ``pattern_type``. The velocities come from the signal
   ``extract_velocity_sequence`` selects, and ``velocity_signal`` names it.
   With ``--use-intensity``, the activations and velocities both come from
   intensity.

``<stem>_desc-apex_beh.tsv``
   One row per apex with ``au_id``, ``frame`` and ``intensity``. The apex
   search skips AUs that no frame reports an intensity for, such as
   presence-only AUs.

``<stem>_desc-temporal_au<NN>.png``
   With ``--plot``, each analyzed AU's sequence with the velocity of its
   ``velocity_signal``.

``group_summary.json``
   Activations, mean duration in frames and pattern counts per AU over the
   videos analyzed. ``clips`` is the number of these videos, next to the
   ``detector``, the ``fps`` and the ``signal`` the activations come from.
   The counts show whether the detector finds an AU in most videos or in a
   few: ``inactive`` counts the videos in which the AU never activates.

The TSVs store NaN as ``n/a``, and the summary stores an undefined value as
``null``. A detector without derivatives under the dataset ends the command
with a non-zero status. A ``--fps`` that is not positive raises
``ValueError``, and an ``--offset-threshold`` above ``--onset-threshold`` is
a usage error naming both values.

.. warning::

   Without ``--overwrite``, the command keeps an existing file and warns
   you. A rerun analyzes every clip again and saves only the files that are
   missing. When you rerun the analysis with other settings, pass
   ``--overwrite`` to replace the earlier files.

The gallery example :ref:`sphx_glr_auto_examples_cli_plot_cli_temporal.py`
runs the command and opens one clip's activations and apexes and the group
summary.

Cross-correlation
-----------------

:meth:`~facet.au_detection.temporal.TemporalAUAnalyzer.cross_correlate_aus`
correlates the per-frame sequences of two AUs within one set of results, as
:meth:`~facet.au_detection.temporal.TemporalAUAnalyzer.extract_au_sequence`
builds them. Use it to find out whether one AU leads or follows another. It
works on the shared frames, the frames in which both AUs report a value.

Each sequence is centered by its mean over the shared frames and set to 0 in
every other frame. The result is scaled by the number of shared frames and the
population standard deviations of the two sequences over the shared frames.
With this scaling, the ``correlation`` attribute contains correlation
coefficients as a function of lag. Its value at lag 0 matches
:func:`scipy.stats.pearsonr` on the shared frames of the two sequences. To
check this on your results, compare the two values:

.. code-block:: python

   import numpy as np
   from scipy import stats

   corr = analyzer.cross_correlate_aus(results, au1_id=6, au2_id=12)
   seq1 = analyzer.extract_au_sequence(results, au_id=6)
   seq2 = analyzer.extract_au_sequence(results, au_id=12)
   shared = ~np.isnan(seq1) & ~np.isnan(seq2)

   assert np.isclose(
       corr.correlation[corr.lags == 0][0],
       stats.pearsonr(seq1[shared], seq2[shared])[0],
   )

Lags are restricted to ``max_lag`` frames, a quarter of the number of frames
by default, and a ``max_lag`` below 0 raises ``ValueError`` naming it. At a
positive lag ``k``, the first AU's frame ``t + k`` is paired with the second
AU's frame ``t``. A positive ``optimal_lag`` means that ``au1_id`` follows
``au2_id`` by ``k`` frames, and a negative one means it leads. At lag ``k``,
only pairs of shared frames ``k`` apart contribute to the sum, and at every
lag the sum is scaled by the number of shared frames. This draws values
toward zero as ``|k|`` grows. A coupling at a long lag appears weaker than
the same coupling at a short one.

``max_correlation`` is the correlation, with its sign, at the lag of largest
absolute value, and ``optimal_lag`` is that lag. The reported ``p_value`` and
``confidence_interval`` describe that peak with the formulas for a single
correlation over the shared frames.

.. important::

   ``p_value`` and ``confidence_interval`` are not corrected for the search
   across lags and overstate the evidence for the selected peak. Account for
   the search when you report them.

Three cases raise ``ValueError``: fewer than 4 shared frames, a sequence that
is constant over the shared frames, and a peak correlation with an absolute
value of 1. The message states the shared-frame count or names the constant
AU.

The gallery example
:ref:`sphx_glr_auto_examples_python_plot_temporal_dynamics.py` correlates two
action units of one clip across lags.

Synchrony
---------

:meth:`~facet.au_detection.temporal.TemporalAUAnalyzer.temporal_synchrony`
summarizes how closely several AUs move together, over the whole clip and in
half-overlapping windows of ``window_size`` frames. The windows show you
whether the coupling changes over the clip. Each pair of AUs is correlated
over the frames in which both AUs of the pair report a value. To compute the
synchrony of AU6 and AU12 in 30-frame windows, pass both AUs and the window
size:

.. code-block:: python

   synchrony = analyzer.temporal_synchrony(results, au_ids=[6, 12], window_size=30)
   print(f"global synchrony: {synchrony['global_synchrony']:.3f}")
   print(f"computed from {synchrony['n_pairs']} pairs, {synchrony['n_windows']} windows")

Each AU enters as its presence sequence, smoothed with ``smoothing_sigma``.
``global_synchrony`` is the mean, over all AU pairs, of the Pearson
correlation over the frames both AUs report. In each window, a pair uses the
window's frames that both AUs report. The pair is skipped when either AU is
constant over those frames, which includes fewer than 2 such frames. The
window's local synchrony is the mean over the remaining pairs, and a window
with no pair left is skipped.

The result contains:

- ``global_synchrony``
- the mean, standard deviation, maximum and minimum local synchrony
- ``n_pairs`` and ``n_windows``, the number of AU pairs and of windows the
  averages are computed from

``n_windows`` counts the windows with at least one pair. It can be lower than
the number of windows the video allows. ``temporal_synchrony`` raises
``ValueError`` for:

- fewer than two AUs
- an AU that does not vary over the frames it reports
- a pair with no defined correlation over the frames both AUs report
- a ``window_size`` below 2 or longer than the clip

To analyze every AU of a video in one call, use ``analyze_temporal_dynamics``
in :mod:`facet.au_detection.api`. It runs the activation, apex and pattern
analyses for every AU and correlates the pairs you list in ``au_pairs``.
Synchrony covers the AUs that vary over the frames they report, with a
10-frame window. When fewer than two AUs vary, or the video is shorter than
the window, ``synchrony`` is None, and a ``UserWarning`` says which of the two
applies. An AU whose presence is NaN in every frame is left out of the
analyses that pick their AUs, of ``analyze_all``'s pairs, of synchrony and of
the report's ``analyzed_aus``. A ``UserWarning`` names it. A pair in
``au_pairs`` naming such an AU raises ``ValueError``. With ``save_path``, the
call saves a JSON summary that stores NaN values as ``null``.

The gallery example
:ref:`sphx_glr_auto_examples_python_plot_temporal_dynamics.py` computes the
synchrony of the action units that vary in one clip.
