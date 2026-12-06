"""Tests for AU detection metrics and cross-detector comparison.

Covers ``AUMetrics``, ``DetectorComparison``,
``normalize_au_name_for_comparison``, ``frame_classification_metrics`` and the
module-level ``normalize_detector_outputs`` in ``facet.au_detection.metrics``.
"""

import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.spatial.distance import squareform
from sklearn.metrics import average_precision_score, roc_auc_score

from facet.au_detection.metrics import (
    AUMetrics,
    DetectorComparison,
    frame_classification_metrics,
    normalize_au_name_for_comparison,
    normalize_detector_outputs,
)


@pytest.fixture
def metrics():
    """Return an AUMetrics calculator."""
    return AUMetrics()


@pytest.fixture
def comparison():
    """Return a DetectorComparison analyzer."""
    return DetectorComparison()


@pytest.fixture
def per_au_binary():
    """Return per-AU ground truth and prediction dicts over three AUs."""
    truth = {
        1: np.array([0, 1, 1, 0, 1, 0]),
        6: np.array([1, 1, 0, 0, 1, 1]),
        12: np.array([0, 0, 0, 0, 0, 0]),
    }
    pred = {
        1: np.array([0, 1, 1, 0, 1, 0]),
        6: np.array([1, 0, 0, 1, 1, 1]),
        12: np.array([0, 0, 0, 0, 0, 0]),
    }
    return truth, pred


@pytest.fixture
def detector_pair():
    """Return two detectors' per-AU outputs over 20 frames, sharing AUs 6 and 12."""
    rng = np.random.default_rng(11)
    shared = {au: rng.random(20) * 5 for au in (6, 12)}
    detector1 = dict(shared)
    detector1[1] = rng.random(20) * 5
    detector2 = {au: values + rng.normal(0, 0.1, 20) for au, values in shared.items()}
    detector2[17] = rng.random(20) * 5
    return detector1, detector2


@pytest.fixture
def openface_afar_pair():
    """Return OpenFace intensities on 0-5 and AFAR scores on 0-1 over 20 frames, for AUs 6 and 12."""
    rng = np.random.default_rng(12)
    afar = {au: rng.random(20) for au in (6, 12)}
    openface = {au: np.clip(values * 5 + rng.normal(0, 0.1, 20), 0, 5) for au, values in afar.items()}
    openface[6][0] = 5.0
    return openface, afar


GAPPED_AUS = (6, 12, 25)


@pytest.fixture
def gapped_detector_pair():
    """Return two detectors' outputs for AUs 6, 12 and 25 over 20 frames, NaN in the frames each one lost.

    AU 6 is NaN in frames 2 and 7 of detector 1 and frame 11 of detector 2,
    so both report 17 frames. AU 12 is reported by both in frames 10 and 11
    alone, and AU 25 in frames 10-12 alone.
    """
    rng = np.random.default_rng(23)
    detector1 = {au: rng.random(20) * 5 for au in GAPPED_AUS}
    detector2 = {au: values + rng.normal(0, 0.5, 20) for au, values in detector1.items()}
    detector1[6][[2, 7]] = np.nan
    detector2[6][11] = np.nan
    for au, last_shared in ((12, 11), (25, 12)):
        detector1[au][:10] = np.nan
        detector2[au][last_shared + 1 :] = np.nan
    return detector1, detector2


def _both_report(values1, values2):
    """Return the mask of the entries that hold a value in both arrays."""
    return ~np.isnan(values1) & ~np.isnan(values2)


def _stacked(detector, au_ids=GAPPED_AUS):
    """Stack a detector's per-AU outputs into a ``(n_frames, n_aus)`` matrix in the order of ``au_ids``."""
    return np.column_stack([detector[au] for au in au_ids])


@pytest.fixture
def saved_rdm_labels(monkeypatch):
    """Record the x and y labels of the RDM panel of each figure passed to ``plt.savefig``; nothing is written.

    The panel is the axis whose title starts with ``RDM``.
    """
    plt.switch_backend("Agg")
    labels = []

    def record(*args, **kwargs):
        """Store the axis labels of the RDM panel of the current figure."""
        panels = [axis for axis in plt.gcf().axes if axis.get_title().startswith("RDM")]
        labels.extend((axis.get_xlabel(), axis.get_ylabel()) for axis in panels)

    monkeypatch.setattr(plt, "savefig", record)
    return labels


# ---------------------------------------------------------------------------
# AUMetrics - binary classification
# ---------------------------------------------------------------------------


def test_f1_score_follows_its_count_form(metrics):
    """Verify F1 is ``2 * tp / (2 * tp + fp + fn)``, NaN where that denominator is 0.

    An exact prediction scores 1 under binary and macro averaging. With
    positives in the truth and none predicted, tp is 0 and fn is 2, so the
    denominator is positive and F1 is 0, although precision is undefined.
    Without a positive in truth or prediction the denominator is 0.
    """
    truth = np.array([0, 1, 1, 0, 1, 0, 0, 1])
    none = np.zeros(4, dtype=int)

    assert metrics.compute_f1_score(truth, truth.copy()) == pytest.approx(1.0), "exact, binary"
    assert metrics.compute_f1_score(truth, truth.copy(), average="macro") == pytest.approx(1.0), "exact, macro"
    assert metrics.compute_f1_score(np.array([1, 1, 0, 0]), none) == pytest.approx(0.0), "never predicted"
    assert np.isnan(metrics.compute_f1_score(none, none)), "no positive anywhere"


def test_precision_recall_follow_the_confusion_counts(metrics):
    """Verify precision and recall from the counts, each NaN when its denominator is 0.

    Two of three positives are recovered and one negative is predicted
    positive, giving 2/3 for both. With nothing predicted positive, precision
    is undefined and recall is 0; with no positive in the truth recall is
    undefined and precision is 0.
    """
    truth = np.array([1, 1, 1, 0, 0, 0])
    pred = np.array([1, 1, 0, 1, 0, 0])
    some = np.array([1, 1, 0, 0])
    none = np.zeros(4, dtype=int)

    assert metrics.compute_precision_recall(truth, pred) == pytest.approx((2 / 3, 2 / 3))

    precision, recall = metrics.compute_precision_recall(some, none)
    assert np.isnan(precision), "nothing predicted positive"
    assert recall == pytest.approx(0.0)

    precision, recall = metrics.compute_precision_recall(none, some)
    assert np.isnan(recall), "no positive in the truth"
    assert precision == pytest.approx(0.0)


def test_auc_roc_is_one_for_perfectly_ranked_scores(metrics):
    """Verify perfectly separable scores give an AUC of 1."""
    truth = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    assert metrics.compute_auc_roc(truth, scores) == pytest.approx(1.0)


def test_auc_roc_raises_for_single_class_truth(metrics):
    """Verify a single-class ground truth raises ValueError.

    ROC AUC is undefined without both classes.
    """
    truth = np.zeros(6)

    with pytest.raises(ValueError, match="one class"):
        metrics.compute_auc_roc(truth, np.random.default_rng(0).random(6))


# ---------------------------------------------------------------------------
# AUMetrics - intensity
# ---------------------------------------------------------------------------


def test_intensity_mae_equals_mean_absolute_difference(metrics):
    """Verify MAE is the mean of the absolute per-element differences."""
    truth = np.array([1.0, 2.0, 3.0])
    pred = np.array([2.0, 4.0, 3.0])
    assert metrics.compute_intensity_mae(truth, pred) == pytest.approx(1.0)


def test_intensity_icc_matches_a_worked_icc_1_1_example(metrics):
    """Verify the ICC against a hand-computable two-rater example.

    Four subjects, two ratings each, give a between-subjects mean square of
    3.125 and a within-subjects mean square of 0.125, so
    ICC(1,1) = (3.125 - 0.125) / (3.125 + 0.125) = 3.0 / 3.25.

    Dropping the factor k = 2 from the between-subjects term yields 0.8519 on
    the same data.
    """
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.5, 2.5, 2.5, 4.5])

    assert metrics.compute_intensity_icc(y_true, y_pred) == pytest.approx(3.0 / 3.25)


# ---------------------------------------------------------------------------
# AUMetrics - multi-label
# ---------------------------------------------------------------------------


def test_multilabel_metrics_count_label_and_row_disagreements(metrics):
    """Verify the Hamming loss is the fraction of disagreeing labels and subset accuracy of exact rows.

    One of six labels differs, in the first of two rows.
    """
    truth = np.array([[1, 0, 1], [0, 1, 0]])
    pred = np.array([[1, 0, 0], [0, 1, 0]])
    assert metrics.compute_hamming_loss(truth, pred) == pytest.approx(1 / 6)
    assert metrics.subset_accuracy(truth, pred) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# AUMetrics - per-AU reporting
# ---------------------------------------------------------------------------


def test_per_au_methods_raise_for_an_au_absent_from_predictions(metrics, per_au_binary):
    """Verify each per-AU method raises a ValueError naming an AU with ground truth but no prediction."""
    truth, pred = per_au_binary
    partial_truth, partial_pred = {1: truth[1], 6: truth[6]}, {1: pred[1]}

    with pytest.raises(ValueError, match=r"\b6\b"):
        metrics.auc_roc_per_au(partial_truth, partial_pred)
    with pytest.raises(ValueError, match=r"\b6\b"):
        metrics.confusion_matrix_per_au(partial_truth, partial_pred)
    with pytest.raises(ValueError, match=r"\b6\b"):
        metrics.generate_classification_report(partial_truth, partial_pred)


def test_auc_roc_per_au_scores_roc_auc_and_omits_an_unscorable_au(metrics, per_au_binary):
    """Verify each scorable AU gets its ROC AUC and a single-class AU is left out, with a warning.

    ROC AUC and average precision differ on AU 6; the expected value is the
    ROC AUC.
    """
    truth, pred = per_au_binary

    with pytest.warns(UserWarning, match="one class"):
        scores = metrics.auc_roc_per_au(truth, pred)

    assert set(scores) == {1, 6}
    assert scores[6] == pytest.approx(roc_auc_score(truth[6], pred[6]))
    assert scores[6] != pytest.approx(average_precision_score(truth[6], pred[6]))


def test_confusion_matrix_per_au_counts_every_sample(metrics, per_au_binary):
    """Verify each AU's confusion matrix is square and totals the sample count."""
    truth, pred = per_au_binary
    matrices = metrics.confusion_matrix_per_au(truth, pred)
    assert set(matrices) == {1, 6, 12}
    for au_id, matrix in matrices.items():
        assert matrix.shape[0] == matrix.shape[1], au_id
        assert matrix.sum() == 6, au_id


def test_classification_report_tabulates_each_au(metrics, per_au_binary):
    """Verify the report has one row per AU with the documented columns, names and scores.

    AU 12 never occurs and is never predicted, so precision, recall, F1 and
    AUC are undefined and NaN; AU 1 is predicted exactly and scores 1.
    Support counts the positive ground-truth frames, and an AU missing from
    the name mapping keeps its default label.
    """
    truth, pred = per_au_binary

    with pytest.warns(UserWarning, match="one class"):
        report = metrics.generate_classification_report(truth, pred, au_names={1: "Inner Brow Raiser"})

    assert isinstance(report, pd.DataFrame)
    assert list(report.columns) == ["AU_ID", "AU_Name", "Precision", "Recall", "F1", "AUC", "Support"]
    assert report["AU_ID"].tolist() == [1, 6, 12]
    report = report.set_index("AU_ID")
    assert report.loc[1, "AU_Name"] == "Inner Brow Raiser"
    assert report.loc[6, "AU_Name"] == "AU6"
    assert report.loc[1, "Support"] == 3
    assert report.loc[12, ["Precision", "Recall", "F1", "AUC"]].isna().all()
    assert report.loc[1, ["Precision", "Recall", "F1"]].tolist() == pytest.approx([1.0, 1.0, 1.0])


# ---------------------------------------------------------------------------
# AUMetrics - temporal consistency
# ---------------------------------------------------------------------------


def test_temporal_consistency_measures_windowed_agreement(metrics):
    """Verify identical sequences give a consistency of 1 and fully disagreeing ones 0."""
    sequence = np.array([0, 1, 1, 0, 1, 1, 0, 0])
    assert metrics.compute_temporal_consistency(sequence, sequence.copy()) == pytest.approx(1.0)
    assert metrics.compute_temporal_consistency(sequence, 1 - sequence) == pytest.approx(0.0)


def test_temporal_consistency_raises_when_window_exceeds_length(metrics):
    """Verify a window longer than the sequence raises ValueError.

    No window fits, and no agreement is measured.
    """
    sequence = np.array([0, 1, 1])

    with pytest.raises(ValueError, match="window"):
        metrics.compute_temporal_consistency(sequence, sequence.copy(), window_size=10)


# ---------------------------------------------------------------------------
# DetectorComparison - AU overlap
# ---------------------------------------------------------------------------


def test_find_overlapping_aus_partitions_the_two_sets_sorted(comparison):
    """Verify shared and detector-specific AUs are reported separately, each sorted ascending."""
    shared, only1, only2 = comparison.find_overlapping_aus([12, 1, 6], [17, 6, 12])
    assert shared == [6, 12]
    assert only1 == [1]
    assert only2 == [17]


# ---------------------------------------------------------------------------
# DetectorComparison - correlation
# ---------------------------------------------------------------------------


def test_spearman_correlation_au_wise_reports_nan_for_a_constant_column(comparison):
    """Verify one AU-wise correlation per AU, NaN where it is undefined.

    The array keeps one entry per AU, and NaN marks the undefined entries.
    """
    rng = np.random.default_rng(4)
    left = rng.random((20, 2))
    right = left.copy()
    right[:, 1] = 1.0

    correlations = comparison.compute_spearman_correlation(left, right, au_wise=True)

    assert correlations.shape == (2,)
    assert correlations[0] == pytest.approx(1.0)
    assert np.isnan(correlations[1])


def test_spearman_correlation_overall_returns_a_scalar(comparison):
    """Verify the pooled correlation is a single float."""
    rng = np.random.default_rng(15)
    data = rng.random((20, 3))
    correlation = comparison.compute_spearman_correlation(data, data.copy(), au_wise=False)
    assert isinstance(correlation, float)
    assert correlation == pytest.approx(1.0)


def test_spearman_correlation_raises_on_a_constant_column_overall(comparison):
    """Verify a constant input raises a no-variance ValueError.

    Spearman is undefined when one input has no variance, and scipy returns
    NaN for it.
    """
    rng = np.random.default_rng(3)
    varying = rng.random((20, 2))
    constant = np.ones((20, 2))

    with pytest.raises(ValueError, match="no variance"):
        comparison.compute_spearman_correlation(varying, constant, au_wise=False)


# ---------------------------------------------------------------------------
# DetectorComparison - RDMs
# ---------------------------------------------------------------------------


def test_compute_rdm_of_one_dimensional_outputs(comparison):
    """Verify the RDM stacks both detectors' frames into a symmetric distance matrix.

    Every frame is at zero distance from itself, and euclidean distances
    between 1-D points are absolute gaps.
    """
    rdm = comparison.compute_rdm(np.array([0.0, 1.0]), np.array([3.0, 7.0]))

    assert rdm.shape == (4, 4)
    assert np.diag(rdm) == pytest.approx(np.zeros(4))
    assert rdm == pytest.approx(rdm.T)
    assert rdm[0, 1] == pytest.approx(1.0)
    assert rdm[0, 3] == pytest.approx(7.0)


def test_compute_rdm_accepts_a_different_metric(comparison):
    """Verify an alternative distance metric is applied to multi-feature outputs."""
    rng = np.random.default_rng(18)
    data1 = rng.random((6, 4))
    data2 = rng.random((6, 4))
    rdm = comparison.compute_rdm(data1, data2, metric="cityblock")
    assert rdm.shape == (12, 12)
    assert squareform(rdm).shape == (66,)
    assert rdm[0, 6] == pytest.approx(np.abs(data1[0] - data2[0]).sum())


# ---------------------------------------------------------------------------
# DetectorComparison - normalization
# ---------------------------------------------------------------------------


def test_normalize_detector_outputs_maps_openface_scale_to_unit(comparison):
    """Verify a 0-5 OpenFace scale is rescaled onto 0-1."""
    openface = np.array([0.0, 2.5, 5.0])
    normalized_openface, _ = comparison.normalize_detector_outputs(openface, np.zeros(3))
    assert normalized_openface == pytest.approx([0.0, 0.5, 1.0])


def test_normalize_detector_outputs_rejects_out_of_range_values(comparison):
    """Verify a value above or below either detector's scale raises a ValueError naming it."""
    with pytest.raises(ValueError) as openface:
        comparison.normalize_detector_outputs(np.array([-0.5, 2.5, 7.5]), np.zeros(3))
    with pytest.raises(ValueError) as afar:
        comparison.normalize_detector_outputs(np.zeros(3), np.array([-0.2, 0.4, 1.3]))

    for excinfo, values in ((openface, ("-0.5", "7.5")), (afar, ("-0.2", "1.3"))):
        for value in values:
            assert value in str(excinfo.value), str(excinfo.value)


# ---------------------------------------------------------------------------
# DetectorComparison - full comparison
# ---------------------------------------------------------------------------


def test_compare_detectors_reports_the_shared_aus(comparison, detector_pair):
    """Verify a default comparison over the shared AUs, run on the detectors' own scales without a warning.

    The comparison is restricted to AUs both detectors report, lists the AUs
    unique to each under its name, and gives per-detector summary
    statistics of the unscaled values, an AU-wise correlation and an RDM per
    shared AU. The rescaling applies only to OpenFace against AFAR and is
    off by default, so this pair is compared without a warning.
    """
    detector1, detector2 = detector_pair

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        results = comparison.compare_detectors(detector1, detector2, "py-feat", "OpenFace 2.x")

    assert results["overlapping_aus"] == [6, 12]
    assert results["py-feat_only"] == [1]
    assert results["OpenFace 2.x_only"] == [17]
    for name, detector in (("py-feat", detector1), ("OpenFace 2.x", detector2)):
        shared = _stacked(detector, (6, 12))
        assert results[f"{name}_stats"] == pytest.approx(
            {"mean": shared.mean(), "std": shared.std(), "min": shared.min(), "max": shared.max()}
        )
    assert set(results["correlation_au_wise"]) == {6, 12}
    assert results["correlation_au_wise"][6] > 0.9, "small noise keeps the correlation high"
    assert set(results["rdms"]) == {6, 12}
    assert results["rdms"][6].shape == (40, 40)


def test_compare_detectors_rescales_openface_against_afar_only_when_asked(comparison, openface_afar_pair):
    """Verify the OpenFace/AFAR rescaling is applied on request and not by default."""
    openface, afar = openface_afar_pair

    default = comparison.compare_detectors(openface, afar, "OpenFace", "AFAR")
    rescaled = comparison.compare_detectors(openface, afar, "OpenFace", "AFAR", normalize=True)

    assert default["OpenFace_stats"]["max"] > 1.0
    assert rescaled["OpenFace_stats"]["max"] <= 1.0


def test_compare_detectors_rejects_an_out_of_range_value_naming_the_au(comparison, openface_afar_pair):
    """Verify rescaling raises a ValueError naming the AU and the value outside the AFAR scale."""
    openface, afar = openface_afar_pair
    afar[12][3] = 1.7

    with pytest.raises(ValueError) as excinfo:
        comparison.compare_detectors(openface, afar, "OpenFace", "AFAR", normalize=True)

    assert re.search(r"\b12\b", str(excinfo.value))
    assert "1.7" in str(excinfo.value)


def test_compare_detectors_warns_when_rescaling_is_asked_for_another_pair(comparison, detector_pair):
    """Verify requesting the OpenFace/AFAR rescaling for another pair warns."""
    detector1, detector2 = detector_pair

    with pytest.warns(UserWarning, match="normalize=True has no effect"):
        comparison.compare_detectors(detector1, detector2, "py-feat", "OpenFace 2.x", normalize=True)


def test_compare_detectors_raises_without_shared_aus(comparison):
    """Verify disjoint detectors raise a ValueError naming the AUs each one reports."""
    with pytest.raises(ValueError) as excinfo:
        comparison.compare_detectors({4: np.zeros(5)}, {17: np.zeros(5)})

    assert re.search(r"\b4\b", str(excinfo.value))
    assert re.search(r"\b17\b", str(excinfo.value))


# ---------------------------------------------------------------------------
# DetectorComparison - frames a detector lost
#
# A frame one detector lost is NaN in its output. Each AU is correlated over
# the frames both detectors report, the pooled correlation over the pairs
# both report, the summary statistics over the values each detector reports,
# and an RDM keeps a lost frame as a NaN row and column.
# ---------------------------------------------------------------------------


def test_compare_detectors_correlates_each_au_over_the_frames_both_report(comparison, gapped_detector_pair):
    """Verify each AU's Spearman correlation uses the frames neither detector lost.

    AU 6 shares 17 frames and AU 25 shares 3, and each correlation equals
    the Spearman correlation over those frames.
    """
    detector1, detector2 = gapped_detector_pair

    with pytest.warns(UserWarning):
        results = comparison.compare_detectors(detector1, detector2, "py-feat", "OpenFace 2.x")

    for au in (6, 25):
        shared = _both_report(detector1[au], detector2[au])
        expected = stats.spearmanr(detector1[au][shared], detector2[au][shared])[0]
        assert results["correlation_au_wise"][au] == pytest.approx(expected), au


def test_compare_detectors_gives_nan_with_a_warning_for_an_au_sharing_fewer_than_3_frames(
    comparison, gapped_detector_pair
):
    """Verify an AU both detectors report in 2 frames gets a NaN correlation and a warning naming it.

    AU 12 shares 2 frames. AU 25 shares 3, which is enough, so no warning
    names it.
    """
    detector1, detector2 = gapped_detector_pair

    with pytest.warns(UserWarning) as record:
        results = comparison.compare_detectors(detector1, detector2, "py-feat", "OpenFace 2.x")

    messages = [str(warning.message) for warning in record if issubclass(warning.category, UserWarning)]
    assert np.isnan(results["correlation_au_wise"][12])
    assert np.isfinite(results["correlation_au_wise"][25])
    assert any(re.search(r"\b12\b", message) for message in messages), messages
    assert not any(re.search(r"\b25\b", message) for message in messages), messages


def test_compare_detectors_pools_the_pairs_both_detectors_report(comparison, gapped_detector_pair):
    """Verify the pooled correlation uses every AU and frame both detectors report, and needs variance there.

    The pooled correlation is the Spearman correlation over those pairs. In
    the second comparison detector 1 varies only in frames 4 and 5, which
    detector 2 lost, so the shared values have no variance and a ValueError
    says so.
    """
    detector1, detector2 = gapped_detector_pair
    pooled1, pooled2 = _stacked(detector1).ravel(), _stacked(detector2).ravel()
    shared = _both_report(pooled1, pooled2)
    flat_where_shared = {6: np.array([1.0, 1.0, 1.0, 1.0, 5.0, 6.0])}
    lost_where_varying = {6: np.array([0.1, 0.2, 0.3, 0.4, np.nan, np.nan])}

    with pytest.warns(UserWarning):
        results = comparison.compare_detectors(detector1, detector2, "py-feat", "OpenFace 2.x")

    assert results["correlation_full"] == pytest.approx(stats.spearmanr(pooled1[shared], pooled2[shared])[0])
    with pytest.raises(ValueError, match="no variance"):
        comparison.compare_detectors(flat_where_shared, lost_where_varying)


def test_compare_detectors_summarizes_the_values_each_detector_reports(comparison, gapped_detector_pair):
    """Verify each detector's summary statistics leave out its NaN frames."""
    detector1, detector2 = gapped_detector_pair

    with pytest.warns(UserWarning):
        results = comparison.compare_detectors(detector1, detector2, "py-feat", "OpenFace 2.x")

    for name, detector in (("py-feat", detector1), ("OpenFace 2.x", detector2)):
        values = _stacked(detector)
        expected = {
            "mean": np.nanmean(values),
            "std": np.nanstd(values),
            "min": np.nanmin(values),
            "max": np.nanmax(values),
        }
        assert results[f"{name}_stats"] == pytest.approx(expected), name


def test_compare_detectors_keeps_a_lost_frame_as_a_nan_row_of_the_rdm(comparison, gapped_detector_pair):
    """Verify AU 6's RDM keeps all 40 frames, a lost frame as a NaN row and column.

    Rows 0-19 are detector 1's frames and rows 20-39 detector 2's. Frames 2
    and 7 of detector 1 and frame 11 of detector 2, row 31, were lost. Every
    distance from a lost frame to another frame is NaN, and the distances
    between reported frames are their absolute differences.
    """
    detector1, detector2 = gapped_detector_pair
    values = np.concatenate([detector1[6], detector2[6]])
    lost = np.flatnonzero(np.isnan(values))
    reported = np.flatnonzero(~np.isnan(values))

    with pytest.warns(UserWarning):
        rdm = comparison.compare_detectors(detector1, detector2, "py-feat", "OpenFace 2.x")["rdms"][6]

    assert lost.tolist() == [2, 7, 31]
    assert rdm.shape == (40, 40)
    for row in lost:
        others = np.arange(40) != row
        assert np.isnan(rdm[row, others]).all(), row
        assert np.isnan(rdm[others, row]).all(), row
    np.testing.assert_allclose(
        rdm[np.ix_(reported, reported)], np.abs(values[reported, None] - values[None, reported])
    )


# ---------------------------------------------------------------------------
# DetectorComparison - plot
# ---------------------------------------------------------------------------


def test_plot_comparison_labels_the_rdm_axes(comparison, detector_pair, saved_rdm_labels, tmp_path):
    """Verify the RDM panel's axes read ``Frame`` by default and the label passed as ``rdm_axis_label``."""
    results = comparison.compare_detectors(*detector_pair, "py-feat", "OpenFace 2.x")

    comparison.plot_comparison(results, "py-feat", "OpenFace 2.x", save_path=str(tmp_path / "frames.png"))
    comparison.plot_comparison(
        results, "py-feat", "OpenFace 2.x", save_path=str(tmp_path / "clips.png"), rdm_axis_label="Clip"
    )

    assert saved_rdm_labels == [("Frame", "Frame"), ("Clip", "Clip")]


# ---------------------------------------------------------------------------
# module-level helper
# ---------------------------------------------------------------------------


def test_normalize_au_name_for_comparison_standardizes_spellings():
    """Verify every accepted spelling maps onto the AU01 form."""
    spellings = ["AU1", "AU01", "AU_01", "au1", "1"]
    assert [normalize_au_name_for_comparison(raw) for raw in spellings] == ["AU01"] * len(spellings)


# ---------------------------------------------------------------------------
# False positive rate, frame-wise classification and the module-level normalization
# ---------------------------------------------------------------------------


def test_false_positive_rate_counts_detections_among_the_negatives(metrics):
    """Verify FPR is FP / (FP + TN): one detection among four negatives gives 0.25."""
    y_true = np.array([1, 1, 0, 0, 0, 0])
    y_pred = np.array([1, 0, 1, 0, 0, 0])

    assert metrics.compute_false_positive_rate(y_true, y_pred) == 0.25


def test_false_positive_rate_without_negatives_is_nan_with_a_warning(metrics):
    """Verify ground truth with no negative gives NaN and a warning, since FP + TN is 0."""
    with pytest.warns(UserWarning, match="negative"):
        rate = metrics.compute_false_positive_rate(np.ones(4), np.array([1, 0, 1, 0]))
    assert np.isnan(rate)


@pytest.fixture
def frame_pair():
    """Return a 4-frame, 2-AU truth and prediction with values on both sides of 0.2."""
    truth = pd.DataFrame({"AU01": [0.0, 0.2, 0.5, 0.9], "AU12": [0.0, 0.0, 0.3, 0.1]})
    prediction = pd.DataFrame({"AU01": [0.1, 0.3, 0.2, 0.8], "AU12": [0.25, 0.0, 0.6, 0.05]})
    return truth, prediction


def test_frame_classification_counts_every_cell_with_strict_thresholds(frame_pair):
    """Verify cells above 0.2 count as active and a value of exactly 0.2 as inactive, over all 8 cells.

    Truth is active in AU01 frames 2-3 and AU12 frame 2. The prediction is
    active in AU01 frames 1 and 3 and AU12 frames 0 and 2.
    """
    truth, prediction = frame_pair

    result = frame_classification_metrics(truth, prediction)

    assert (result["TP"], result["FP"], result["TN"], result["FN"]) == (2, 2, 3, 1)
    assert result["TPR"] == pytest.approx(2 / 3)
    assert result["FPR"] == pytest.approx(2 / 5)
    assert result["F1"] == pytest.approx(2 * 2 / (2 * 2 + 2 + 1))
    labels = (truth.to_numpy() > 0.2).ravel()
    assert result["AUC"] == pytest.approx(roc_auc_score(labels, prediction.to_numpy().ravel()))


def test_frame_classification_takes_separate_thresholds(frame_pair):
    """Verify the truth and the prediction are cut at their own thresholds."""
    truth, prediction = frame_pair

    result = frame_classification_metrics(truth, prediction, truth_threshold=0.2, prediction_threshold=0.5)

    assert (result["TP"], result["FP"], result["TN"], result["FN"]) == (2, 0, 5, 1)


def test_frame_classification_per_au_scores_each_column(frame_pair):
    """Verify per_au gives one row per AU column, each scored over that column's frames."""
    truth, prediction = frame_pair

    table = frame_classification_metrics(truth, prediction, per_au=True)

    assert list(table.index) == ["AU01", "AU12"]
    assert table.loc["AU01", ["TP", "FP", "TN", "FN"]].tolist() == [1, 1, 1, 1]
    assert table.loc["AU12", ["TP", "FP", "TN", "FN"]].tolist() == [1, 1, 2, 0]
    assert table.loc["AU12", "FPR"] == pytest.approx(1 / 3)


def test_frame_classification_selects_the_named_aus(frame_pair):
    """Verify ``aus`` restricts the score to those columns of both tables."""
    truth, prediction = frame_pair

    result = frame_classification_metrics(truth, prediction, aus=["AU12"])

    assert (result["TP"], result["FP"], result["TN"], result["FN"]) == (1, 1, 2, 0)


def test_frame_classification_accepts_arrays():
    """Verify two arrays of frames by AUs score the same as the tables they hold."""
    truth = np.array([[0.0, 0.5], [0.9, 0.0]])
    prediction = np.array([[0.3, 0.6], [0.1, 0.0]])

    result = frame_classification_metrics(truth, prediction)

    assert (result["TP"], result["FP"], result["TN"], result["FN"]) == (1, 1, 1, 1)


def test_frame_classification_rejects_tables_of_different_aus(frame_pair):
    """Verify tables whose AU columns differ raise ValueError naming the AUs one of them lacks."""
    truth, prediction = frame_pair

    with pytest.raises(ValueError, match="AU12"):
        frame_classification_metrics(truth, prediction.drop(columns="AU12"))


def test_frame_classification_rejects_arrays_of_different_shapes(message_numbers):
    """Verify arrays of shapes (3, 2) and (2, 2) raise ValueError naming both shapes."""
    with pytest.raises(ValueError) as error:
        frame_classification_metrics(np.zeros((3, 2)), np.zeros((2, 2)))
    assert {3, 2} <= message_numbers(error.value)


def test_frame_classification_leaves_out_cells_without_a_value(frame_pair):
    """Verify a NaN cell is left out of every count, with a warning naming how many cells were left out."""
    truth, prediction = frame_pair
    prediction.loc[2, "AU01"] = np.nan

    with pytest.warns(UserWarning, match="1 of 8"):
        result = frame_classification_metrics(truth, prediction)

    assert result["TP"] + result["FP"] + result["TN"] + result["FN"] == 7
    assert result["FN"] == 0


def test_frame_classification_auc_is_nan_when_the_truth_has_one_class():
    """Verify ground truth with no active cell gives an AUC of NaN with a warning; the counts stay defined."""
    truth = np.zeros((3, 2))
    prediction = np.array([[0.3, 0.0], [0.0, 0.1], [0.5, 0.0]])

    with pytest.warns(UserWarning, match="one class"):
        result = frame_classification_metrics(truth, prediction)

    assert np.isnan(result["AUC"])
    assert (result["FP"], result["TN"]) == (2, 4)


def test_module_normalize_detector_outputs_matches_the_comparison_method(comparison):
    """Verify the module-level function the paper cites returns what DetectorComparison's method returns."""
    openface, afar = np.array([0.0, 2.5, 5.0]), np.array([0.1, 0.4, 0.9])

    module_result = normalize_detector_outputs(openface, afar)
    method_result = comparison.normalize_detector_outputs(openface, afar)

    for left, right in zip(module_result, method_result):
        np.testing.assert_array_equal(left, right)
