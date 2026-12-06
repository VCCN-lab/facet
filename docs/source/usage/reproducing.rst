.. _reproducing_publication:

Reproducing the publication
===========================

This page shows you how to reproduce the analyses of Nizamoğlu, Herholz and
Dobs (2026), `Benchmarking and Quantifying Facial Motion With Controlled
Photorealistic Avatars <https://doi.org/10.31234/osf.io/jpa6v_v2>`_, with
facet. It follows the paper's order: frame-wise classification, temporal
alignment, landmark displacement, cross-avatar consistency and the
expected-motion ratio.

The study's analysis code, `AU_detection_MH_project
<https://github.com/VCCN-lab/AU_detection_MH_project>`_, publishes its inputs
and results in the dataset ``ds-au_detection_mh``: the rig ground truth of
every clip, the predictions of OpenFace 2.2.0, AFAR and py-feat, the landmark
displacement matrices, and the result tables. Starting from these inputs,
facet reproduces every result table of the study.
:data:`~facet.au_detection.config.NIZAMOGLU2026` holds the paper's settings.

.. note::

   The statistical tests run with pingouin, as in the study. Install it with
   the ``paper`` extra, ``uv pip install -e ".[paper]"``. pingouin is licensed
   under GPL-3.0 and installs with this extra alone.

Reference data
--------------

Fetch ``ds-au_detection_mh`` at the commit the paper's results come from. Every
file is checked against its git blob SHA-1 before anything is written:

.. tab-set::

   .. tab-item:: Python

      .. code-block:: python

         from facet.data.reference import (
             fetch_reference_analysis,
             load_reference_displacements,
             load_reference_matrices,
         )

         reference = fetch_reference_analysis("./data/AU_detection_MH_project")
         rig = load_reference_matrices(reference, "rig")
         openface = load_reference_matrices(reference, "openface")
         displacements = load_reference_displacements(reference)

   .. tab-item:: Command line

      .. code-block:: bash

         facet dataset reference --output ./data/AU_detection_MH_project \
             --bids-dir ./data/ds-facet

Each matrix is keyed by the subject, task and variant of its stimulus video,
for example ``("Pia", "AU10", "brows")`` for Pia's browsAU10 clip, and holds
60 frames of the 11 AUs on 0-1. The OpenFace predictions are divided by 5.
With ``--bids-dir``, the command also writes the rig ground truth into a BIDS
dataset, as ``derivatives/groundtruth/sub-<label>/beh/<stem>_desc-rig_beh.tsv``
for each clip. The command-line analyses below use this table to score facet's
own detector runs.

Frame-wise classification
-------------------------

The paper scores one video at a time, over all 60 x 11 cells of its frames
and AUs. A cell counts as active when the rig value is above 0.2, and as
detected when the prediction is above 0.2. The AUC compares the binarized
ground truth with the continuous prediction:

.. tab-set::

   .. tab-item:: Python

      .. code-block:: python

         from facet.au_detection.config import NIZAMOGLU2026
         from facet.au_detection.metrics import frame_classification_metrics

         key = ("Ada", "AU12", None)
         scores = frame_classification_metrics(
             rig[key],
             openface[key],
             truth_threshold=NIZAMOGLU2026["truth_threshold"],
             prediction_threshold=NIZAMOGLU2026["prediction_threshold"],
         )
         print(scores)  # TP, FP, TN, FN, TPR, FPR, F1, AUC

   .. tab-item:: Command line

      .. code-block:: bash

         facet analyze metrics --bids-dir ./data/ds-facet --detector openface2 \
             --truth rig --unit frame

Here's what's in this call:

- ``--truth rig`` takes the ground truth from ``derivatives/groundtruth``.
- ``--unit frame`` makes each cell of a video one observation.
- ``--truth-threshold`` and ``--prediction-threshold`` default to 0.2.

The command writes ``frame_metrics.tsv``, one row per video, and
``summary.json`` with the means, under
``derivatives/facet-metrics-<detector>/``. With ``per_au=True``, the Python
function also scores each AU column on its own.

On the study's inputs, facet's counts match the study's tables exactly, and
its rates and AUCs agree to 1e-16:

.. list-table::
   :header-rows: 1

   * - Measure, M (SD)
     - facet
     - Paper
   * - AUC, OpenFace / AFAR
     - 0.71 (0.19) / 0.67 (0.21)
     - 0.71 (0.19) / 0.67 (0.21)
   * - TPR, OpenFace / AFAR
     - 0.30 (0.29) / 0.33 (0.30)
     - 0.30 (0.29) / 0.33 (0.30)
   * - FPR, OpenFace / AFAR
     - 0.06 (0.07) / 0.13 (0.12)
     - 0.06 (0.07) / 0.13 (0.12)

Temporal alignment
------------------

The paper correlates each video's prediction with its rig ground truth at lag
0. Both 60 x 11 matrices are flattened column by column, keeping each AU's
time course together, and the correlation at lag 0 is Pearson's r of the two
traces:

.. tab-set::

   .. tab-item:: Python

      .. code-block:: python

         from facet.au_detection.temporal import (
             cross_correlation_with_truth,
             zero_lag_correlation_with_truth,
         )

         r = zero_lag_correlation_with_truth(rig[key], openface[key])
         lags, profile = cross_correlation_with_truth(rig[key], openface[key])

   .. tab-item:: Command line

      .. code-block:: bash

         facet analyze alignment --bids-dir ./data/ds-facet --detector openface2

The lag profile covers a quarter of the trace in each direction by default, 165
cells for a 60 x 11 clip. The command writes ``alignment.tsv`` with each
video's zero-lag r, ``lag_profiles.tsv`` and ``summary.json`` under
``derivatives/facet-alignment-<detector>/``. On the study's inputs, facet's
values agree with the study's table to 1.3e-7, with means of 0.36 (0.29) for
OpenFace and 0.26 (0.32) for AFAR, as in the paper.

Landmark displacement
---------------------

The paper corrects OpenFace's 3D landmarks for head pose with
:func:`~facet.au_detection.landmarks.inverse_affine_transform` and measures
each within-face landmark's distance from frame 0, as
:ref:`displacement_analysis` describes. facet builds the head rotation as
OpenFace does, ``R = Rx @ Ry @ Rz``, and leaves the landmarks uncentred, as
the study's MATLAB script does.

The study's displacement files order the 51 landmarks as brows, eyes, nose and
mouth: OpenFace points 17-26, 36-47, 27-35 and 48-67. facet orders them by
index. For the single-AU animations of the Zenodo clips, facet's OpenFace 2.x
derivatives give displacement matrices that correlate with the study's at a
median r of 0.998 per clip, once the columns are aligned.

Cross-avatar consistency
------------------------

To correlate the displacement of every avatar pair for each animation, call
:func:`~facet.au_detection.displacement_analysis.compute_pairwise_displacement_correlations`.
On the study's matrices, the mean over the 108 avatar pairs is 0.87 (0.13), as
in the paper, and the Friedman test across animations gives the paper's
χ²(17) = 94.41 and W = 0.93.

Expected-motion ratio
---------------------

The paper divides the displacement of the landmarks an animation moves by that
of the other landmarks, with its own region map: the 10 brow landmarks for
AU1, AU2, AU4, AU6 and AU7, and the 20 mouth landmarks for AU10 to AU23.

.. tab-set::

   .. tab-item:: Python

      .. code-block:: python

         from facet.au_detection.displacement_analysis import (
             compute_expected_motion_ratios,
         )

         ratios = compute_expected_motion_ratios(
             displacements, mapping=NIZAMOGLU2026["landmark_mapping"]
         )

   .. tab-item:: Command line

      .. code-block:: bash

         facet analyze displacement --bids-dir ./data/ds-facet --mapping region

Each recording is scored over the AUs its animation moves, as
:func:`~facet.au_detection.displacement_analysis.animation_au_ids` gives them:
browsAU12 counts AU1, AU2, AU4 and AU12. The command writes
``expected_motion_ratios.tsv`` beside the displacement matrices. The default
map, ``"facs"``, takes the landmarks each AU moves in FACS.

On the study's matrices, facet's ratios agree with the study's table to 5e-10:

.. list-table::
   :header-rows: 1

   * - Ratio, M (SD)
     - facet
     - Paper
   * - All recordings
     - 1.94 (0.70)
     - 1.94 (0.70)
   * - AU02
     - 3.72 (0.31)
     - 3.72 (0.31)
   * - AU01
     - 2.93 (0.14)
     - 2.92 (0.14)
   * - browsAll
     - 1.04 (0.09)
     - 1.04 (0.09)

The study's notebook gives 2.93 for AU01 as well.

Statistics
----------

The paper's tests run in pingouin on the tables above: a one-sample and a
paired t-test of the AUC, a repeated-measures ANOVA with the detector as its
subject, Wilcoxon tests of the two rates, and Friedman tests with Kendall's W
across avatars and animations. facet's tables reproduce each test statistic of
the paper. With pingouin 0.5.5, the newest release that installs beside
facet's NumPy, the Wilcoxon W of the two rates is 753.0 and 305.5. The paper's
752.0 and 304.5 come from pingouin 0.7.0, and the p-values agree.

In the gallery,
:ref:`sphx_glr_auto_examples_python_plot_reproduce_nizamoglu2026.py` reproduces
every number and figure of the paper from the study's inputs and compares each
with the study's results.
:ref:`sphx_glr_auto_examples_cli_plot_cli_reproduce_nizamoglu2026.py` runs the
whole pipeline from the command line: it downloads the stimuli, runs OpenFace
2.x and py-feat, and compares the analyses of facet's own detector runs with
the paper.
