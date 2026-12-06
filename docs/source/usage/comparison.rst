.. _cross_detector_validation:

Cross-detector comparison
=========================

This page shows you how to compare two detectors in Python and on the command
line, and how to read the representational dissimilarity matrices (RDMs) the
comparison returns.

Two detectors run over the same videos report different sets of action units,
on different scales, from different models. Before you treat the output of
one as a substitute for the other, check how well they agree.
:class:`~facet.au_detection.metrics.DetectorComparison` measures their
agreement on the action units both report: a correlation per AU, a pooled
correlation, and an RDM per AU. Two detectors can agree closely and both be
wrong. If you know which AUs your videos animate, we recommend that you look
at their agreement next to their accuracy against that ground truth, as
:ref:`au_metrics` shows.

Detector agreement
------------------

You pass ``compare_detectors`` one array per AU from each detector, keyed by
AU id. Each array has one value per compared condition. Here a condition is a
video, and its value is the peak intensity the detector assigned to the AU in
that video. To get these peaks, run py-feat and OpenFace 2.x over the same
videos, turn each video's results into a table of AU columns with
:func:`~facet.au_detection.bids_processing.au_results_to_dataframe`, and take
each column's maximum as the video's peak. Then compare the peaks:

.. tab-set::

   .. tab-item:: Python

      .. code-block:: python

         from pathlib import Path

         import numpy as np

         from facet.au_detection.bids_processing import au_results_to_dataframe
         from facet.au_detection.detectors import OpenFace2Detector, PyFeatDetector
         from facet.au_detection.metrics import DetectorComparison

         videos = sorted(Path("./videos").glob("*.mp4"))
         aus = [1, 2, 4, 6, 12, 15, 17]  # AUs both detectors report with intensity

         # Each AU's peak intensity per video, one dictionary per detector
         peaks = {}
         for name, detector_class in (("py-feat", PyFeatDetector), ("OpenFace 2.x", OpenFace2Detector)):
             detector = detector_class()
             tables = [au_results_to_dataframe(detector.detect_video(video), mode="intensity") for video in videos]
             peaks[name] = {au: np.array([table[f"AU{au:02d}"].max() for table in tables]) for au in aus}

         comparator = DetectorComparison()
         comparison = comparator.compare_detectors(
             peaks["py-feat"],
             peaks["OpenFace 2.x"],
             detector1_name="py-feat",
             detector2_name="OpenFace 2.x",
         )

         print(f"Pooled correlation: {comparison['correlation_full']:.3f}")
         for au_id, corr in comparison["correlation_au_wise"].items():
             print(f"AU{au_id:02d} correlation: {corr:.3f}")

   .. tab-item:: Command line

      The first two commands run both detectors over the dataset, and the
      third compares them:

      .. code-block:: bash

         facet detect bids --bids-dir ./data/ds-facet --detector openface2
         facet detect bids --bids-dir ./data/ds-facet --detector pyfeat

         facet analyze compare --bids-dir ./data/ds-facet \
             --detectors openface2 pyfeat --plot

      Here's what's in the last call:

      - ``--bids-dir`` points to the dataset whose derivatives you compare.
      - ``--detectors`` names the two detectors and accepts exactly two
        names.
      - ``--plot`` adds the comparison figure to the output.

      The command works from the derivatives. You don't need either detector
      installed on the machine where you compare them. It compares the
      videos both detectors processed, each summarized by its peak value, and
      saves its results in ``derivatives/facet-compare-openface2-pyfeat/``:

      - ``au_correlations.tsv``, with the number of videos compared
        (``n_clips``) and the correlation per AU;
      - ``summary.json``, recording the two detectors, the mode, the
        number of videos compared, the shared AUs, the AUs each detector
        has alone and the pooled correlation;
      - under ``--plot``, the comparison figure.

The correlations are Spearman correlations. Each per-AU correlation compares
the rank order of the values and does not depend on either detector's scale.

A NaN in the arrays you pass to ``compare_detectors`` stands for a value the
detector lost, such as the peak of a video in which no frame has a face. Each
AU is correlated over the values both detectors report. For an AU with fewer
than 3 such values, ``correlation_au_wise`` is NaN and a warning names the
AU. It is NaN as well when one detector's shared values for the AU have no
variance. The pooled correlation uses every pair both detectors report. It
raises ``ValueError`` when fewer than 3 pairs remain, or when the shared
values of one detector have no variance. Look at the per-AU correlations next
to the pooled one, because the pooled value can hide an AU the two detectors
disagree on completely. The summary statistics of each detector leave out its
NaN values.

On the command line, ``facet analyze compare`` pairs the videos by name and
correlates each AU over the videos in which both detectors report it. A video
counts as not reporting an AU when the AU's column is missing or has no value
in any frame, and a warning names the video and the AUs it is left out for.
An AU with fewer than 3 such videos gets a NaN correlation. The pooled
correlation uses the pairs of every compared AU.

Each detector's AUs come from its derivatives in the chosen mode. If one
detector reports an AU as presence only, the command counts that AU as the
other detector's alone. For OpenFace 2.x and py-feat, the summary lists AU45
under OpenFace 2.x alone and AU28, which OpenFace 2.x reports without
intensity, under py-feat alone, and the comparison leaves both out.

By default, the command compares the ``desc-intensityRescaled`` derivatives,
which put both detectors on 0-1. Pass ``--mode intensity`` to compare the
native scales, and ``--subjects`` to restrict the comparison to some
subjects. The command exits with a non-zero status in three cases:

- A detector has no derivatives. The command prints the detector and the
  directory it searched.
- The two detectors have no video in common.
- They report no AU in a video they share.

If one video name has derivatives in two directories, the command raises
``ValueError``. The command saves the comparison figure. The per-AU RDMs
themselves are available in Python only.

Which AUs two detectors share depends on the pair, as :ref:`au_coverage`
shows. If they share none, ``compare_detectors`` raises ``ValueError`` and
names the AUs each one reports. To see the shared AUs and the AUs each
detector has alone before you compare, call
:meth:`~facet.au_detection.metrics.DetectorComparison.find_overlapping_aus`.
It works on the AU lists you pass, such as those in
:data:`~facet.au_detection.config.STANDARD_AU_SETS`. These lists name AU28
for both OpenFace 2.x and py-feat, but OpenFace 2.x reports AU28 as presence
only. An intensity comparison of the two has no OpenFace 2.x value for it.

With ``normalize=True``, ``compare_detectors`` rescales OpenFace intensities
from 0-5 to 0-1 and checks AFAR values against 0-1. This applies when
``detector1_name`` is ``"openface"`` and ``detector2_name`` is ``"afar"``. A
value outside its detector's scale then raises ``ValueError``, naming the AU
and the value.

.. important::

   For any other pair, ``normalize=True`` warns and compares the values on
   their own scales. To put such a pair on a common scale, use rescaled
   intensities.

For arrays of length ``n``, ``compare_detectors`` builds an RDM of shape
``(2n, 2n)`` per AU. Comparing 70 videos gives a 140 by 140 matrix per AU.

.. warning::

   The array length sets the cost. Compared frame by frame, those 70 videos
   give ``n`` of 4200 and a matrix of 8400 by 8400, around half a gigabyte
   per AU.

In the gallery,
:ref:`sphx_glr_auto_examples_python_plot_cross_detector_comparison.py`
compares OpenFace 2.x and py-feat over the publication stimuli, RDMs
included, and :ref:`sphx_glr_auto_examples_cli_plot_cli_compare.py` runs
``facet analyze compare`` on the same pair.

.. _cross_detector_rdms:

Representational dissimilarity matrices
---------------------------------------

Besides the correlations, the comparison returns one RDM per shared AU under
``rdms``. Each RDM stacks the first detector's ``n`` values above the second
detector's and contains the Euclidean distance between every pair of values.
The two diagonal quadrants compare the conditions within each detector. The
off-diagonal quadrants compare them across detectors, and their diagonal
shows the distance between the two detectors' values for the same condition.
A NaN value keeps its row and column, with NaN at every distance to another
value.

Where a correlation measures agreement on one AU's values, an RDM shows
whether the two detectors agree on which conditions are alike, even where
they disagree on absolute intensity. If a block structure repeats across the
quadrants, both detectors separate the conditions the same way.

To plot the comparison, call ``plot_comparison``. It draws the per-AU
correlations next to the RDM of the first shared AU. The RDM's axes are
labeled ``Frame`` unless you name what its rows and columns stand for with
``rdm_axis_label``, and ``facet analyze compare --plot`` labels them
``Clip``. Here you pick out the RDM of AU12 and save the comparison figure
with its RDM axes labeled ``Clip``:

.. code-block:: python

   rdm_au12 = comparison["rdms"][12]  # (2n, 2n)

   comparator.plot_comparison(
       comparison,
       "py-feat",
       "OpenFace 2.x",
       save_path="detector_comparison.png",
       rdm_axis_label="Clip",
   )

With ``save_path``, the figure is saved at 300 dpi. Without it, Matplotlib
shows the figure.
