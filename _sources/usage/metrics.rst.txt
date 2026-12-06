.. _au_metrics:

Detection metrics
=================

This page shows you how to score detector output against a known ground
truth. :class:`~facet.au_detection.metrics.AUMetrics` computes binary scores
per AU, multi-label scores across AUs, and the agreement between intensity
series. With the publication stimuli, the clip name is the ground truth: the
task label of each clip is the action unit that was animated. A clip named
``task-AU12`` is a positive example for AU12 and a negative one for every
other AU. An eyebrow variant (``variant-brows``) adds AU1, AU2 and AU4 as
positive AUs, and a clip named ``task-AUall`` is a positive example for AU1,
AU2 and AU4 only. The number of positive clips differs between AUs, because
each eyebrow variant pairs AU1, AU2 and AU4 with one lower-face AU and two
single-AU animations are missing from the deposit. The page covers the
scores, their undefined cases, and scoring a dataset from the command line.

Scores
------

To score predictions per AU and across AUs, and to compare two intensity
series, use ``AUMetrics`` in Python or ``facet analyze metrics`` on the
command line:

.. tab-set::

   .. tab-item:: Python

      .. code-block:: python

         import numpy as np

         from facet.au_detection.metrics import AUMetrics

         metrics = AUMetrics()

         # One binary ground-truth vector and one predicted vector per AU
         truth = {12: np.array([0, 0, 1, 1, 1, 0]), 6: np.array([0, 1, 1, 1, 0, 0])}
         predicted = {12: np.array([0, 1, 1, 1, 0, 0]), 6: np.array([0, 1, 1, 0, 0, 0])}

         # Per-AU scores take one pair of vectors
         print(metrics.compute_f1_score(truth[12], predicted[12]))
         print(metrics.compute_precision_recall(truth[12], predicted[12]))

         # The multi-label scores take (n_samples, n_aus) matrices
         aus = sorted(truth)
         truth_matrix = np.column_stack([truth[au] for au in aus])
         predicted_matrix = np.column_stack([predicted[au] for au in aus])
         print(metrics.subset_accuracy(truth_matrix, predicted_matrix))
         print(metrics.compute_hamming_loss(truth_matrix, predicted_matrix))

         # Per-AU discrimination from continuous scores, keyed by AU id
         scores = {12: np.array([0.1, 0.4, 0.9, 0.8, 0.7, 0.2])}
         print(metrics.auc_roc_per_au({12: truth[12]}, scores))

         # Precision, recall, F1, AUC and support per AU as a DataFrame
         print(metrics.generate_classification_report(truth, predicted))

         # Agreement between two intensity series for the same AU
         rater = np.array([0.2, 0.5, 1.1, 0.9, 0.6, 0.1])
         print(metrics.compute_intensity_icc(scores[12], rater))

   .. tab-item:: Command line

      To score the OpenFace 2.x derivatives of a dataset against its task
      labels, run:

      .. code-block:: bash

         facet analyze metrics --bids-dir ./data/ds-facet --detector openface2 \
             --truth task-labels

      Here's what's in this call:

      - ``--bids-dir`` points to the dataset.
      - ``--detector openface2`` selects the OpenFace 2.x derivatives to
        score.
      - ``--truth task-labels`` derives the ground truth from the task label
        of each clip.

      The command scores a detector's derivatives against the action unit
      each clip animated, which it finds in the clip's ``task`` entity. An
      eyebrow variant (``variant-brows``) adds AU1, AU2 and AU4, and a
      ``task-AUall`` clip counts as animating AU1, AU2 and AU4 only. Every
      clip needs a ``task-AU<n>`` or ``task-AUall`` label. If a clip has
      another task label, such as the ``task-happy`` that ``dataset
      convert`` creates for an expression directory, the command ends with
      exit code 1, names the clip in its message and saves no output.

      .. note::

         ``task-labels`` is the only ground-truth source, and only the
         publication stimuli encode it. For a ground truth of your own, use
         ``AUMetrics`` from Python.

      When every clip has such a label, the command saves two files in
      ``derivatives/facet-metrics-openface2/``:

      - ``au_metrics.tsv``, with the action unit's name (``au_name``), the
        number of clips scored (``n_clips``), the number of positive clips,
        F1, precision, recall and ROC AUC per action unit;
      - ``summary.json``, with the multi-label subset accuracy and Hamming
        loss and the action units it could not score.

Because the clip name says which AUs a clip animates and leaves open in which
frames they are active, the command treats each clip as one sample. An AU
counts as predicted in a clip when its presence reaches 0.5 in at least
``--min-frames`` frames, 1 by default. To keep a few stray frames from
counting as a prediction, raise the value. A ``--min-frames`` below 1 is a usage
error naming the value.

For the ROC curve, the command ranks clips by the AU's peak intensity, or by
its peak presence for an AU the detector reports without intensity. The ROC
AUC is then the probability that a clip animating the AU ranks above one that
does not. Action units the dataset never animates have no positive case. The
command lists them as unscorable in ``summary.json``. To score some subjects
only, pass ``--subjects``.

If a clip's presence column for an AU is missing, or has no value in any
frame, the clip is left out of that AU's scores and a warning names it. A
clip the detector lost entirely is left out of every AU's scores. Each AU's
``n_clips`` counts the clips it was scored over. Check it when you compare
scores across AUs. In ``summary.json``, ``n_clips`` counts the
clips with a value for at least one AU, and ``n_clips_complete`` counts those
with a value for every scored AU. The subset accuracy and Hamming loss are
computed over these complete clips, and both are ``null`` when no clip is
complete. Subset accuracy counts a clip only when every AU in it is
classified correctly. It falls quickly as false positives accumulate. The
Hamming loss is the fraction of wrong AU labels over all clips and AUs.

To compare intensity series, for example a detector's with a rater's, use
``compute_intensity_icc`` for ICC(1,1), the one-way random-effects form, and
``compute_intensity_mae`` for the mean absolute error. ICC(1,1) treats the
two series as interchangeable ratings of the same items. A systematic offset
between them counts as disagreement.

.. important::

   Put two detectors on one scale before you compare their intensities.
   OpenFace 2.x reports intensity on the FACS 0-5 scale and py-feat on 0-1.
   Their ``desc-intensityRescaled`` derivatives put both on 0-1.

``confusion_matrix_per_au`` returns one confusion matrix per AU, with the
ground truth in rows and the prediction in columns. Flattened, a two-by-two
matrix lists true negatives, false positives, false negatives and true
positives, in that order. ``compute_temporal_consistency`` returns the
agreement between two sequences in sliding windows, and a window longer than
the sequence raises ``ValueError``.

In the gallery, :ref:`sphx_glr_auto_examples_python_plot_au_metrics.py`
scores OpenFace 2.x derivatives against the task labels of the publication
stimuli, and :ref:`sphx_glr_auto_examples_cli_plot_cli_metrics.py` runs
``facet analyze metrics`` on the same dataset.

.. _au_metrics_undefined:

Undefined scores
----------------

A score that is undefined for the given vectors is NaN. You meet these cases
when you score an AU that no clip animates, or one the detector never
predicts:

- Precision is NaN when nothing is predicted positive.
- Recall is NaN when the ground truth has no positive.
- F1 is NaN when neither the ground truth nor the prediction has a positive.

To see the NaN values, score two vectors without a positive:

.. code-block:: python

   no_positive = np.zeros(6, dtype=int)
   print(metrics.compute_precision_recall(no_positive, no_positive))  # (nan, nan)
   print(metrics.compute_f1_score(no_positive, no_positive))          # nan

ROC AUC needs both classes in the ground truth. For a single class:

- ``compute_auc_roc`` raises ``ValueError``;
- ``auc_roc_per_au`` leaves the AU out of its result, with a warning naming
  the AUs;
- ``generate_classification_report`` reports the AU's AUC as NaN, with a
  warning naming the AUs.

.. note::

   In the TSV that ``facet analyze metrics`` saves, NaN appears as ``n/a``.

``auc_roc_per_au``, ``confusion_matrix_per_au`` and
``generate_classification_report`` score every AU in the ground truth. If an
AU has ground truth but no prediction, they raise ``ValueError`` and name it.
AUs present only in the predictions are ignored.
