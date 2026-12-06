"""
AU-specific metrics for evaluation and classification.

:class:`AUMetrics` scores AU predictions against ground truth,
:func:`frame_classification_metrics` scores every frame and AU of a recording
against its ground truth, and :class:`DetectorComparison` compares the outputs
of two detectors.
"""

from typing import Dict, List, Tuple, Optional, Union
import warnings

import numpy as np
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import (
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix,
    hamming_loss,
)
import pandas as pd

from ..utils.au_io import normalize_au_name

# Scales of OpenFace 2.x intensities and AFAR occurrence scores
_OPENFACE_SCALE = (0, 5)
_AFAR_SCALE = (0, 1)

# Frames both detectors must report for a Spearman correlation
_MIN_SHARED_FRAMES = 3


def _summary_stats(matrix):
    """Summarize a detector output matrix over the entries that hold a value.

    Parameters
    ----------
    matrix : numpy.ndarray
        Detector outputs of shape ``(n_frames, n_aus)``, NaN in a frame the
        detector lost.

    Returns
    -------
    dict
        ``mean``, ``std``, ``min`` and ``max`` over the non-NaN entries.
    """
    return {
        "mean": float(np.nanmean(matrix)),
        "std": float(np.nanstd(matrix)),
        "min": float(np.nanmin(matrix)),
        "max": float(np.nanmax(matrix)),
    }


def _both_reported(values1, values2):
    """Return the mask of the entries that hold a value in both arrays.

    Parameters
    ----------
    values1, values2 : numpy.ndarray
        Arrays of the same shape, NaN where a detector reports no value.

    Returns
    -------
    numpy.ndarray of bool
        True where neither array is NaN.
    """
    return ~np.isnan(values1) & ~np.isnan(values2)


def _shared_frame_spearman(values1, values2):
    """Correlate two detectors' values of one AU over the frames both report.

    Parameters
    ----------
    values1, values2 : numpy.ndarray
        Values per frame of the two detectors, NaN in a lost frame.

    Returns
    -------
    tuple of (float, int)
        The Spearman correlation over the shared frames and their number.
        The correlation is NaN when fewer than 3 frames are shared, or when
        either detector's shared values have no variance.
    """
    shared = _both_reported(values1, values2)
    n_shared = int(shared.sum())
    if n_shared < _MIN_SHARED_FRAMES:
        return np.nan, n_shared
    return float(stats.spearmanr(values1[shared], values2[shared])[0]), n_shared


def _warn_sparse_aus(sparse):
    """Warn that AUs sharing fewer than 3 frames get a NaN correlation.

    Parameters
    ----------
    sparse : list of tuple of (object, int)
        Each AU, or column index, with the number of frames both detectors
        report for it.

    Warns
    -----
    UserWarning
        Naming each AU and its number of shared frames, when ``sparse`` is
        not empty.
    """
    if not sparse:
        return
    listed = ", ".join(f"{label} ({count} shared frames)" for label, count in sparse)
    warnings.warn(
        f"The Spearman correlation needs at least {_MIN_SHARED_FRAMES} frames both detectors report; "
        f"it is NaN for {listed}.",
        UserWarning,
    )


def _pooled_spearman(detector1_data, detector2_data):
    """Correlate two detectors' pooled values over the entries both report.

    Parameters
    ----------
    detector1_data, detector2_data : numpy.ndarray
        Outputs of shape ``(n_frames, n_aus)``, NaN in a lost frame.

    Returns
    -------
    float
        Spearman correlation of the flattened outputs over the shared
        entries.

    Raises
    ------
    ValueError
        If fewer than 3 entries hold a value in both outputs, naming the
        number, or if either detector's shared values have no variance.
    """
    values1, values2 = detector1_data.ravel(), detector2_data.ravel()
    shared = _both_reported(values1, values2)
    if shared.sum() < _MIN_SHARED_FRAMES:
        raise ValueError(
            f"The detectors both report {int(shared.sum())} values; the pooled Spearman correlation "
            f"needs at least {_MIN_SHARED_FRAMES}."
        )
    corr = stats.spearmanr(values1[shared], values2[shared])[0]
    if np.isnan(corr):
        raise ValueError(
            "The pooled Spearman correlation is undefined because the values of one detector have "
            "no variance over the entries both detectors report."
        )
    return float(corr)


def _require_predictions(y_true, y_pred):
    """Raise unless every AU with ground truth has a prediction.

    Parameters
    ----------
    y_true : dict of {int: numpy.ndarray}
        Ground truth per AU.
    y_pred : dict of {int: numpy.ndarray}
        Predictions per AU.

    Raises
    ------
    ValueError
        If an AU in ``y_true`` is missing from ``y_pred``, naming those AUs.
    """
    missing = sorted(set(y_true) - set(y_pred))
    if missing:
        raise ValueError(
            f"AU(s) {', '.join(str(au) for au in missing)} have ground truth but no prediction, "
            f"so they cannot be scored."
        )


def _check_scale(values, scale, label):
    """Raise if any value lies outside a closed range.

    NaN values pass the check.

    Parameters
    ----------
    values : numpy.ndarray
        Values to check.
    scale : tuple of float
        ``(min, max)`` of the range.
    label : str
        What the values are, used in the error message.

    Raises
    ------
    ValueError
        If a value lies below ``min`` or above ``max``, naming the values
        found there.
    """
    values = np.asarray(values, dtype=float)
    outside = values[(values < scale[0]) | (values > scale[1])]
    if outside.size:
        found = ", ".join(str(float(value)) for value in np.unique(outside))
        raise ValueError(f"{label} has values outside its scale {tuple(scale)}: {found}.")


def _rate(numerator, denominator, name, cause):
    """Divide two counts, giving NaN with a warning when the denominator is 0.

    Parameters
    ----------
    numerator, denominator : int
        The counts.
    name : str
        The rate, used in the warning.
    cause : str
        What a zero denominator means, used in the warning.

    Returns
    -------
    float
        ``numerator / denominator``, or NaN.

    Warns
    -----
    UserWarning
        When the denominator is 0.
    """
    if denominator == 0:
        warnings.warn(f"{name} is undefined: the {cause}.", UserWarning, stacklevel=3)
        return float("nan")
    return numerator / denominator


def _aligned_cells(truth, prediction, aus):
    """Return the truth and prediction as matching float arrays of frames by AUs, with their column labels.

    Parameters
    ----------
    truth, prediction : pandas.DataFrame or array_like
        Frames by AUs. Two DataFrames are matched by column name.
    aus : list or None
        Columns of both DataFrames to keep; None keeps the columns of
        ``truth``.

    Returns
    -------
    tuple
        ``(truth, prediction, labels)``: two arrays of one shape and one label
        per column, the column names of DataFrames or the column positions
        of arrays.

    Raises
    ------
    ValueError
        If DataFrames lack a column of ``aus`` or of ``truth``, naming it; if
        ``aus`` is given for arrays; or if the arrays differ in shape or are
        not 2-D, naming the shapes.
    """
    if isinstance(truth, pd.DataFrame) and isinstance(prediction, pd.DataFrame):
        labels = list(truth.columns) if aus is None else list(aus)
        for name, table in (("truth", truth), ("prediction", prediction)):
            missing = [label for label in labels if label not in table.columns]
            if missing:
                raise ValueError(f"The {name} has no column for {missing}.")
        return truth[labels].to_numpy(dtype=float), prediction[labels].to_numpy(dtype=float), labels
    if aus is not None:
        raise ValueError("aus selects columns by name, which needs truth and prediction as DataFrames.")
    truth, prediction = np.asarray(truth, dtype=float), np.asarray(prediction, dtype=float)
    if truth.shape != prediction.shape or truth.ndim != 2:
        raise ValueError(
            f"Truth {truth.shape} and prediction {prediction.shape} must be matrices of frames by AUs "
            f"of the same shape."
        )
    return truth, prediction, list(range(truth.shape[1]))


def _reported_cells(truth, prediction):
    """Return the mask of cells that hold a value in both matrices, warning about the others.

    Parameters
    ----------
    truth, prediction : numpy.ndarray
        Matrices of one shape, NaN where a value is missing.

    Returns
    -------
    numpy.ndarray
        Boolean mask of the cells to score.

    Warns
    -----
    UserWarning
        When some cells hold NaN, naming how many of all cells are left out.
    """
    reported = ~np.isnan(truth) & ~np.isnan(prediction)
    if not reported.all():
        warnings.warn(
            f"{int((~reported).sum())} of {reported.size} cells hold no value in the truth or the prediction "
            f"and are left out.",
            UserWarning,
            stacklevel=3,
        )
    return reported


def _cell_scores(truth, prediction, truth_threshold, prediction_threshold, label):
    """Score flattened cells of a truth and a prediction.

    Parameters
    ----------
    truth, prediction : numpy.ndarray
        The cells to score, 1-D, without NaN.
    truth_threshold, prediction_threshold : float
        Values above these count as active.
    label : str
        What is scored, used in warnings.

    Returns
    -------
    dict
        ``TP``, ``FP``, ``TN``, ``FN``, ``TPR``, ``FPR``, ``F1`` and ``AUC``.
    """
    active = truth > truth_threshold
    detected = prediction > prediction_threshold
    tp, fp = int(np.sum(active & detected)), int(np.sum(~active & detected))
    tn, fn = int(np.sum(~active & ~detected)), int(np.sum(active & ~detected))
    return {
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "TPR": _rate(tp, tp + fn, f"TPR of {label}", "ground truth has no active cell"),
        "FPR": _rate(fp, fp + tn, f"FPR of {label}", "ground truth has no inactive cell"),
        "F1": _rate(2 * tp, 2 * tp + fp + fn, f"F1 of {label}", "truth and prediction have no active cell"),
        "AUC": _cell_auc(active, prediction, label),
    }


def _cell_auc(active, scores, label):
    """Return the ROC AUC of continuous scores against binary labels, NaN with a warning for one class.

    Parameters
    ----------
    active : numpy.ndarray
        Binary ground truth labels.
    scores : numpy.ndarray
        Continuous prediction scores.
    label : str
        What is scored, used in the warning.

    Returns
    -------
    float
        The area under the ROC curve, or NaN.

    Warns
    -----
    UserWarning
        When the labels hold one class, which leaves the curve undefined.
    """
    if np.unique(active).size < 2:
        warnings.warn(
            f"ROC AUC of {label} is undefined: the ground truth holds one class.", UserWarning, stacklevel=3
        )
        return float("nan")
    return float(roc_auc_score(active, scores))


def frame_classification_metrics(
    truth: Union[pd.DataFrame, np.ndarray],
    prediction: Union[pd.DataFrame, np.ndarray],
    truth_threshold: float = 0.2,
    prediction_threshold: float = 0.2,
    aus: Optional[List] = None,
    per_au: bool = False,
) -> Union[Dict[str, float], pd.DataFrame]:
    """
    Score a prediction against its ground truth over every frame and AU of a recording.

    Each cell of the frames x AUs matrices is one observation. A cell is
    active in the ground truth when its value is above ``truth_threshold``
    and detected when the prediction is above ``prediction_threshold``; a
    value equal to a threshold counts as inactive. The ROC AUC compares the
    binarized ground truth with the continuous prediction. This is the
    scoring of Nizamoğlu, Herholz & Dobs (2026), where both inputs lie on
    0-1, both thresholds are 0.2, and one video gives one score over its
    60 x 11 cells.

    A cell that is NaN in either matrix, such as a frame the detector lost,
    is left out with a warning.

    Parameters
    ----------
    truth : pandas.DataFrame or array_like
        Ground truth, frames by AUs, such as the rig activation on 0-1.
    prediction : pandas.DataFrame or array_like
        Detector output on the same frames and AUs, on the scale the
        thresholds refer to. Two DataFrames are matched by column name.
    truth_threshold : float
        Ground truth value above which a cell is active.
    prediction_threshold : float
        Prediction value above which a cell is detected.
    aus : list, optional
        Columns to score, for DataFrames. None scores every column of
        ``truth``.
    per_au : bool
        Score each AU column on its own.

    Returns
    -------
    dict or pandas.DataFrame
        ``TP``, ``FP``, ``TN`` and ``FN`` as integers, and ``TPR``, ``FPR``,
        ``F1`` and ``AUC``. With ``per_au``, a DataFrame with these columns
        and one row per AU, indexed by column name (or position, for
        arrays). A rate whose denominator is 0, and the AUC of a ground truth
        with one class, are NaN with a warning.

    Raises
    ------
    ValueError
        If the two inputs do not match: DataFrames lacking a column, naming
        it, or arrays of different shapes, naming both.
    """
    truth, prediction, labels = _aligned_cells(truth, prediction, aus)
    reported = _reported_cells(truth, prediction)
    if not per_au:
        return _cell_scores(
            truth[reported], prediction[reported], truth_threshold, prediction_threshold, "all cells"
        )
    rows = [
        _cell_scores(
            truth[reported[:, column], column],
            prediction[reported[:, column], column],
            truth_threshold,
            prediction_threshold,
            str(label),
        )
        for column, label in enumerate(labels)
    ]
    return pd.DataFrame(rows, index=labels)


class AUMetrics:
    """
    Metrics for evaluating AU detection performance.

    Provides binary classification metrics, multi-label metrics,
    intensity metrics, and temporal metrics.
    """

    def __init__(self):
        """Initialize AU metrics calculator."""
        pass

    def compute_f1_score(
        self, y_true: np.ndarray, y_pred: np.ndarray, au_id: Optional[int] = None, average: str = "binary"
    ) -> float:
        """
        Compute F1 score for AU detection.

        Parameters
        ----------
        y_true : np.ndarray
            Ground truth labels.
        y_pred : np.ndarray
            Predicted labels.
        au_id : Optional[int]
            AU identifier; not used in the computation.
        average : str
            Averaging strategy ('binary', 'micro', 'macro').

        Returns
        -------
        float
            F1 score, ``2 * tp / (2 * tp + fp + fn)`` for binary labels. NaN
            when that denominator is 0, which is when neither ``y_true`` nor
            ``y_pred`` has a positive.
        """
        return float(f1_score(y_true, y_pred, average=average, zero_division=np.nan))

    def compute_precision_recall(
        self, y_true: np.ndarray, y_pred: np.ndarray, average: str = "binary"
    ) -> Tuple[float, float]:
        """
        Compute precision and recall.

        Parameters
        ----------
        y_true : np.ndarray
            Ground truth labels.
        y_pred : np.ndarray
            Predicted labels.
        average : str
            Averaging strategy ('binary', 'micro', 'macro').

        Returns
        -------
        Tuple[float, float]
            Tuple of (precision, recall). Precision is NaN when nothing is
            predicted positive, and recall is NaN when the ground truth has
            no positive.
        """
        precision, recall, _, _ = precision_recall_fscore_support(
            y_true, y_pred, average=average, zero_division=np.nan
        )
        return float(precision), float(recall)

    def compute_false_positive_rate(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Compute the false positive rate, the share of the negatives predicted positive.

        Parameters
        ----------
        y_true : np.ndarray
            Ground truth binary labels.
        y_pred : np.ndarray
            Predicted binary labels.

        Returns
        -------
        float
            ``fp / (fp + tn)``. NaN when the ground truth has no negative.

        Warns
        -----
        UserWarning
            When the ground truth has no negative, which leaves the rate
            undefined.
        """
        negatives = np.asarray(y_true) == 0
        detected = np.asarray(y_pred) != 0
        return _rate(
            int(np.sum(negatives & detected)), int(np.sum(negatives)), "FPR", "ground truth has no negative"
        )

    def compute_auc_roc(self, y_true: np.ndarray, y_score: np.ndarray, au_id: Optional[int] = None) -> float:
        """
        Compute AUC-ROC for AU detection.

        Parameters
        ----------
        y_true : np.ndarray
            Ground truth binary labels.
        y_score : np.ndarray
            Predicted scores/probabilities.
        au_id : Optional[int]
            AU identifier; not used in the computation.

        Returns
        -------
        float
            AUC-ROC score.

        Raises
        ------
        ValueError
            If ``y_true`` contains only one class.
        """
        if len(np.unique(y_true)) < 2:
            raise ValueError(
                "ROC AUC is undefined because the ground truth contains only "
                "one class; both a positive and a negative example are needed."
            )
        return float(roc_auc_score(y_true, y_score))

    def compute_intensity_mae(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Compute the mean absolute error of intensity predictions.

        Parameters
        ----------
        y_true : np.ndarray
            Ground truth intensities.
        y_pred : np.ndarray
            Predicted intensities.

        Returns
        -------
        float
            Mean absolute error.
        """
        return float(np.mean(np.abs(y_true - y_pred)))

    def compute_intensity_icc(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Compute the ICC(1,1) agreement between two sets of intensities.

        One-way random effects, single measurement: ``y_true`` and ``y_pred``
        are treated as two interchangeable ratings of the same item.

        Shrout and Fleiss (1979) define it as
        ``(BMS - WMS) / (BMS + (k - 1) * WMS)`` for ``k`` ratings per item,
        where ``BMS`` carries a factor ``k``. Here ``k`` is 2.

        Parameters
        ----------
        y_true : np.ndarray
            Ground truth intensities.
        y_pred : np.ndarray
            Predicted intensities.

        Returns
        -------
        float
            ICC(1,1), clipped to ``[-1, 1]``.

        References
        ----------
        Shrout, P. E., & Fleiss, J. L. (1979). Intraclass correlations: uses in
        assessing rater reliability. *Psychological Bulletin*, 86(2), 420-428.
        """
        n = len(y_true)
        k = 2

        ratings = np.column_stack([y_true, y_pred])
        item_means = ratings.mean(axis=1)
        grand_mean = ratings.mean()

        # Between-items mean square. The factor k scales the item-mean
        # deviations back to the per-rating scale that WMS is on.
        bms = k * np.sum((item_means - grand_mean) ** 2) / (n - 1)

        # Within-items mean square, over n * (k - 1) degrees of freedom.
        wms = np.sum((ratings - item_means[:, np.newaxis]) ** 2) / (n * (k - 1))

        icc = (bms - wms) / (bms + (k - 1) * wms)

        return float(np.clip(icc, -1, 1))

    def compute_hamming_loss(self, y_true_multi: np.ndarray, y_pred_multi: np.ndarray) -> float:
        """
        Compute Hamming loss for multi-label AU prediction.

        Parameters
        ----------
        y_true_multi : np.ndarray
            Ground truth multi-label (n_samples, n_aus).
        y_pred_multi : np.ndarray
            Predicted multi-label (n_samples, n_aus).

        Returns
        -------
        float
            Hamming loss.
        """
        return float(hamming_loss(y_true_multi, y_pred_multi))

    def subset_accuracy(self, y_true_multi: np.ndarray, y_pred_multi: np.ndarray) -> float:
        """
        Compute subset accuracy (exact match ratio) for multi-label.

        Parameters
        ----------
        y_true_multi : np.ndarray
            Ground truth multi-label.
        y_pred_multi : np.ndarray
            Predicted multi-label.

        Returns
        -------
        float
            Subset accuracy.
        """
        exact_match = np.all(y_true_multi == y_pred_multi, axis=1)
        return float(np.mean(exact_match))

    def auc_roc_per_au(self, y_true: Dict[int, np.ndarray], y_pred: Dict[int, np.ndarray]) -> Dict[int, float]:
        """
        Compute the ROC AUC for each AU separately.

        Every AU in ``y_true`` is scored against its entry in ``y_pred``;
        AUs only in ``y_pred`` are ignored. An AU whose ground truth contains
        a single class is left out of the result with a warning.

        Parameters
        ----------
        y_true : Dict[int, np.ndarray]
            Dictionary mapping AU ID to ground truth.
        y_pred : Dict[int, np.ndarray]
            Dictionary mapping AU ID to predictions.

        Returns
        -------
        Dict[int, float]
            Dictionary mapping AU ID to ROC AUC, covering only the AUs that
            could be scored.

        Raises
        ------
        ValueError
            If an AU in ``y_true`` has no entry in ``y_pred``.

        Warns
        -----
        UserWarning
            If an AU's ground truth contains only one class, naming the AUs
            left out.
        """
        _require_predictions(y_true, y_pred)
        auc_scores = {}
        unscorable = []

        for au_id in y_true.keys():
            if len(np.unique(y_true[au_id])) < 2:
                unscorable.append(au_id)
                continue
            auc_scores[au_id] = float(roc_auc_score(y_true[au_id], y_pred[au_id]))

        if unscorable:
            warnings.warn(
                f"ROC AUC is undefined for AU(s) {sorted(unscorable)} because "
                f"their ground truth contains only one class; they are left out "
                f"of the result.",
                UserWarning,
            )

        return auc_scores

    def confusion_matrix_per_au(
        self, y_true: Dict[int, np.ndarray], y_pred: Dict[int, np.ndarray]
    ) -> Dict[int, np.ndarray]:
        """
        Compute confusion matrix for each AU.

        Every AU in ``y_true`` is counted against its entry in ``y_pred``;
        AUs only in ``y_pred`` are ignored.

        Parameters
        ----------
        y_true : Dict[int, np.ndarray]
            Dictionary mapping AU ID to ground truth.
        y_pred : Dict[int, np.ndarray]
            Dictionary mapping AU ID to predictions.

        Returns
        -------
        Dict[int, np.ndarray]
            Dictionary mapping AU ID to confusion matrix.

        Raises
        ------
        ValueError
            If an AU in ``y_true`` has no entry in ``y_pred``.
        """
        _require_predictions(y_true, y_pred)
        return {au_id: confusion_matrix(y_true[au_id], y_pred[au_id]) for au_id in y_true}

    def generate_classification_report(
        self,
        y_true: Dict[int, np.ndarray],
        y_pred: Dict[int, np.ndarray],
        au_names: Optional[Dict[int, str]] = None,
    ) -> pd.DataFrame:
        """
        Tabulate precision, recall, F1, AUC and support per AU.

        Every AU in ``y_true`` gets a row; AUs only in ``y_pred`` are
        ignored. Precision, recall and F1 are NaN where undefined, as
        :meth:`compute_precision_recall` and :meth:`compute_f1_score`
        report them, and AUC is NaN for an AU whose ground truth contains a
        single class.

        Parameters
        ----------
        y_true : Dict[int, np.ndarray]
            Dictionary mapping AU ID to ground truth.
        y_pred : Dict[int, np.ndarray]
            Dictionary mapping AU ID to predictions.
        au_names : Optional[Dict[int, str]]
            Optional mapping of AU ID to name.

        Returns
        -------
        pd.DataFrame
            DataFrame with metrics per AU.

        Raises
        ------
        ValueError
            If an AU in ``y_true`` has no entry in ``y_pred``.

        Warns
        -----
        UserWarning
            If an AU's ground truth contains only one class, naming the AUs
            whose AUC is NaN.
        """
        _require_predictions(y_true, y_pred)
        results = []
        unscorable = []

        for au_id in sorted(y_true.keys()):
            precision, recall = self.compute_precision_recall(y_true[au_id], y_pred[au_id])
            f1 = self.compute_f1_score(y_true[au_id], y_pred[au_id])

            # An AU whose ground truth holds one class gets a NaN AUC
            if len(np.unique(y_true[au_id])) < 2:
                auc = np.nan
                unscorable.append(au_id)
            else:
                auc = roc_auc_score(y_true[au_id], y_pred[au_id])

            au_name = au_names.get(au_id, f"AU{au_id}") if au_names else f"AU{au_id}"

            results.append(
                {
                    "AU_ID": au_id,
                    "AU_Name": au_name,
                    "Precision": precision,
                    "Recall": recall,
                    "F1": f1,
                    "AUC": auc,
                    "Support": int(np.sum(y_true[au_id])),
                }
            )

        if unscorable:
            warnings.warn(
                f"AUC is NaN for AU(s) {sorted(unscorable)} because their "
                f"ground truth contains only one class.",
                UserWarning,
            )

        return pd.DataFrame(results)

    def compute_temporal_consistency(
        self, predictions: np.ndarray, ground_truth: np.ndarray, window_size: int = 5
    ) -> float:
        """
        Compute temporal consistency of predictions.

        The score is the share of frames in which prediction and ground
        truth agree, computed in each sliding window of ``window_size``
        frames and averaged across windows.

        Parameters
        ----------
        predictions : np.ndarray
            Predicted sequence.
        ground_truth : np.ndarray
            Ground truth sequence.
        window_size : int
            Length of the sliding window, in frames.

        Returns
        -------
        float
            Temporal consistency score.

        Raises
        ------
        ValueError
            If ``window_size`` exceeds the sequence length.
        """
        # Agreement in sliding windows
        n_frames = len(predictions)
        consistencies = []

        for i in range(n_frames - window_size + 1):
            window_pred = predictions[i : i + window_size]
            window_true = ground_truth[i : i + window_size]
            agreement = np.mean(window_pred == window_true)
            consistencies.append(agreement)

        if not consistencies:
            raise ValueError(
                f"window_size {window_size} exceeds the sequence length {n_frames}, so no window was measured."
            )

        return float(np.mean(consistencies))


class DetectorComparison:
    """
    Compare the outputs of two AU detectors.

    Implements cross-detector analysis from
    ``matlab/OFvsAFAR_output_and_plot.m`` in the study's analysis code,
    https://github.com/VCCN-lab/AU_detection_MH_project.
    Computes correlations, RDMs, and overlap statistics. A frame a detector
    lost is NaN in its output; correlations use the frames both detectors
    report, and RDMs keep a lost frame as a NaN row and column.
    """

    def __init__(self):
        """Initialize detector comparison analyzer."""
        pass

    def find_overlapping_aus(
        self, detector1_aus: List[int], detector2_aus: List[int]
    ) -> Tuple[List[int], List[int], List[int]]:
        """
        Find overlapping AUs between two detectors.

        Parameters
        ----------
        detector1_aus : List[int]
            AU IDs from detector 1.
        detector2_aus : List[int]
            AU IDs from detector 2.

        Returns
        -------
        Tuple[List[int], List[int], List[int]]
            Tuple of (overlapping_aus, detector1_only, detector2_only).
        """
        set1 = set(detector1_aus)
        set2 = set(detector2_aus)

        overlapping = sorted(list(set1 & set2))
        only1 = sorted(list(set1 - set2))
        only2 = sorted(list(set2 - set1))

        return overlapping, only1, only2

    def compute_spearman_correlation(
        self,
        detector1_data: np.ndarray,
        detector2_data: np.ndarray,
        au_wise: bool = True,
        au_ids: Optional[List[int]] = None,
    ) -> Union[float, np.ndarray]:
        """
        Compute Spearman correlation between detector outputs.

        A NaN entry is a frame the detector lost. Each correlation uses the
        entries that hold a value in both outputs.

        Parameters
        ----------
        detector1_data : np.ndarray
            Output from detector 1 (n_frames, n_aus).
        detector2_data : np.ndarray
            Output from detector 2 (n_frames, n_aus).
        au_wise : bool
            If True, compute per-AU correlations; if False, compute one
            correlation over all AUs and frames.
        au_ids : list of int or None, optional
            AU of each column, used to name the AUs in the warning. None
            names the column indices.

        Returns
        -------
        Union[float, np.ndarray]
            Correlation coefficient (float) or per-AU correlations (array).
            An AU is NaN in the per-AU array when both detectors report
            fewer than 3 of its frames, or when either detector's values
            over those frames have no variance.

        Raises
        ------
        ValueError
            If ``au_wise`` is False and fewer than 3 entries hold a value in
            both outputs, or the values of either detector over those entries
            have no variance, leaving the correlation undefined.

        Warns
        -----
        UserWarning
            If ``au_wise`` is True and an AU has fewer than 3 frames both
            detectors report, naming the AU and its number of shared frames.
        """
        if not au_wise:
            return _pooled_spearman(detector1_data, detector2_data)

        n_aus = detector1_data.shape[1]
        labels = [f"AU {au}" for au in au_ids] if au_ids is not None else [f"column {i}" for i in range(n_aus)]
        correlations = np.full(n_aus, np.nan)
        sparse = []
        for au_idx in range(n_aus):
            correlations[au_idx], n_shared = _shared_frame_spearman(
                detector1_data[:, au_idx], detector2_data[:, au_idx]
            )
            if n_shared < _MIN_SHARED_FRAMES:
                sparse.append((labels[au_idx], n_shared))
        _warn_sparse_aus(sparse)
        return correlations

    def compute_rdm(
        self, detector1_data: np.ndarray, detector2_data: np.ndarray, metric: str = "euclidean"
    ) -> np.ndarray:
        """
        Compute Representational Dissimilarity Matrix (RDM) for detector comparison.

        Stacks the outputs of both detectors, the frames of detector 1 first,
        and computes the pairwise distances between all frames. A frame
        holding NaN, such as one a detector lost, keeps its row and column:
        its distance to every other frame is NaN, and its diagonal entry 0.

        Parameters
        ----------
        detector1_data : np.ndarray
            Output from detector 1 (n_frames,) or (n_frames, n_features).
        detector2_data : np.ndarray
            Output from detector 2 (n_frames,) or (n_frames, n_features).
        metric : str
            Distance metric ('euclidean', 'correlation', etc.).

        Returns
        -------
        np.ndarray
            RDM as square matrix (2*n_frames, 2*n_frames), NaN in the rows
            and columns of a frame holding NaN.
        """
        # Ensure 2D arrays
        if detector1_data.ndim == 1:
            detector1_data = detector1_data.reshape(-1, 1)
        if detector2_data.ndim == 1:
            detector2_data = detector2_data.reshape(-1, 1)

        combined_data = np.vstack([detector1_data, detector2_data])
        distances = pdist(combined_data, metric=metric)
        rdm = squareform(distances)

        return rdm

    def compute_au_wise_rdm(
        self, detector1_data: np.ndarray, detector2_data: np.ndarray, metric: str = "euclidean"
    ) -> List[np.ndarray]:
        """
        Compute RDM for each AU separately.

        Each RDM is computed by :meth:`compute_rdm`, so a lost frame is a NaN
        row and column.

        Parameters
        ----------
        detector1_data : np.ndarray
            Output from detector 1 (n_frames, n_aus).
        detector2_data : np.ndarray
            Output from detector 2 (n_frames, n_aus).
        metric : str
            Distance metric.

        Returns
        -------
        List[np.ndarray]
            List of RDMs, one per AU.
        """
        n_aus = detector1_data.shape[1]
        rdms = []

        for au_idx in range(n_aus):
            rdm = self.compute_rdm(detector1_data[:, au_idx], detector2_data[:, au_idx], metric=metric)
            rdms.append(rdm)

        return rdms

    def normalize_detector_outputs(
        self,
        openface_data: np.ndarray,
        afar_data: np.ndarray,
        openface_scale: Tuple[float, float] = _OPENFACE_SCALE,
        afar_scale: Tuple[float, float] = _AFAR_SCALE,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Rescale OpenFace intensities to 0-1 and check AFAR scores against their range.

        OpenFace intensities are min-max scaled by ``openface_scale``. AFAR
        scores are returned as given, so they lie in 0-1 when ``afar_scale``
        is ``(0, 1)``, the default. NaN values stay NaN.

        Parameters
        ----------
        openface_data : np.ndarray
            OpenFace output data.
        afar_data : np.ndarray
            AFAR output data.
        openface_scale : Tuple[float, float]
            (min, max) for OpenFace scale.
        afar_scale : Tuple[float, float]
            (min, max) for AFAR scale.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            ``(normalized_openface, afar)``.

        Raises
        ------
        ValueError
            If an OpenFace value lies outside ``openface_scale`` or an AFAR
            value outside ``afar_scale``, naming the values.
        """
        _check_scale(openface_data, openface_scale, "The OpenFace data")
        _check_scale(afar_data, afar_scale, "The AFAR data")

        openface_min, openface_max = openface_scale
        normalized_openface = (np.asarray(openface_data, dtype=float) - openface_min) / (
            openface_max - openface_min
        )
        return normalized_openface, np.array(afar_data, dtype=float)

    def compare_detectors(
        self,
        detector1_data: Dict[int, np.ndarray],
        detector2_data: Dict[int, np.ndarray],
        detector1_name: str = "Detector1",
        detector2_name: str = "Detector2",
        normalize: bool = False,
    ) -> Dict:
        """
        Compare two detectors over the AUs they share.

        Reports the AUs each detector has alone, per-detector summary
        statistics, AU-wise and full-matrix correlations, and RDMs. A frame
        a detector lost is NaN in its arrays. Each AU's Spearman correlation
        uses the frames both detectors report, and is NaN with a warning
        when they share fewer than 3. The full-matrix correlation uses every
        AU and frame both detectors report. The summary statistics leave out
        each detector's NaN values, and each RDM keeps a lost frame as a NaN
        row and column.

        Parameters
        ----------
        detector1_data : Dict[int, np.ndarray]
            Dictionary mapping AU ID to intensity array, NaN in a lost frame.
        detector2_data : Dict[int, np.ndarray]
            Dictionary mapping AU ID to intensity array, NaN in a lost frame.
        detector1_name : str
            Name of first detector.
        detector2_name : str
            Name of second detector.
        normalize : bool, optional
            Rescale both detectors to 0-1 with
            :meth:`normalize_detector_outputs` before comparing. Default
            False. The rescaling applies when ``detector1_name`` is
            ``"openface"`` and ``detector2_name`` is ``"afar"``, in any
            case. Every OpenFace value must then lie in 0-5 and every AFAR
            value in 0-1. For any other pair, ``normalize=True`` warns and
            leaves the data unscaled. Such a pair is compared on a common
            scale when the intensities passed in already share one.

        Returns
        -------
        Dict
            Keyed by ``overlapping_aus``, ``<name>_only`` and
            ``<name>_stats`` for each detector, ``correlation_au_wise``,
            ``correlation_full`` and ``rdms``.

        Raises
        ------
        ValueError
            If the detectors share no AU, naming the AUs each one reports, if
            ``normalize`` meets a value outside its detector's scale, naming
            the AU and the value, if fewer than 3 values of the shared AUs
            are reported by both detectors, or if the values of either
            detector over those entries have no variance.

        Warns
        -----
        UserWarning
            If ``normalize`` is True for any pair other than OpenFace and
            AFAR, and for the AUs both detectors report in fewer than 3
            frames, naming each AU.
        """
        overlapping_aus, only1, only2 = self.find_overlapping_aus(
            list(detector1_data.keys()), list(detector2_data.keys())
        )

        if not overlapping_aus:
            raise ValueError(
                f"{detector1_name} reports AU(s) {only1} and {detector2_name} reports AU(s) {only2}; "
                f"they share no AU to compare."
            )

        data1_matrix = np.column_stack([detector1_data[au_id] for au_id in overlapping_aus])
        data2_matrix = np.column_stack([detector2_data[au_id] for au_id in overlapping_aus])

        # The 0-5 to 0-1 rescaling only applies to the OpenFace/AFAR pairing
        applicable = detector1_name.lower() == "openface" and detector2_name.lower() == "afar"
        if normalize and applicable:
            _check_scales_per_au(detector1_data, detector2_data, overlapping_aus, (detector1_name, detector2_name))
            data1_matrix, data2_matrix = self.normalize_detector_outputs(data1_matrix, data2_matrix)
        elif normalize:
            warnings.warn(
                f"normalize=True has no effect for {detector1_name!r} versus "
                f"{detector2_name!r}: the rescaling applies to OpenFace against "
                f"AFAR only. The comparison uses each detector's own scale, and "
                f"the two scales may differ.",
                UserWarning,
            )

        correlation_full = self.compute_spearman_correlation(data1_matrix, data2_matrix, au_wise=False)
        au_wise = self.compute_spearman_correlation(
            data1_matrix, data2_matrix, au_wise=True, au_ids=overlapping_aus
        )
        rdms = self.compute_au_wise_rdm(data1_matrix, data2_matrix)

        return {
            "overlapping_aus": overlapping_aus,
            f"{detector1_name}_only": only1,
            f"{detector2_name}_only": only2,
            f"{detector1_name}_stats": _summary_stats(data1_matrix),
            f"{detector2_name}_stats": _summary_stats(data2_matrix),
            "correlation_full": correlation_full,
            "correlation_au_wise": dict(zip(overlapping_aus, au_wise)),
            "rdms": dict(zip(overlapping_aus, rdms)),
        }

    def plot_comparison(
        self,
        comparison_results: Dict,
        detector1_name: str = "Detector1",
        detector2_name: str = "Detector2",
        save_path: Optional[str] = None,
        rdm_axis_label: str = "Frame",
    ):
        """
        Plot the AU-wise correlations and the RDM of the first shared AU.

        Parameters
        ----------
        comparison_results : Dict
            Results from :meth:`compare_detectors`.
        detector1_name : str
            Name of first detector.
        detector2_name : str
            Name of second detector.
        save_path : Optional[str]
            Path to save the plot; None shows it.
        rdm_axis_label : str, optional
            Label of both axes of the RDM panel, naming what its rows and
            columns are (default ``"Frame"``). ``facet analyze compare``
            passes ``"Clip"`` for its RDMs over the clips' peaks.
        """
        import matplotlib.pyplot as plt
        import seaborn as sns

        overlapping_aus = comparison_results["overlapping_aus"]
        correlations = [comparison_results["correlation_au_wise"][au] for au in overlapping_aus]

        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        # Plot 1: AU-wise correlations
        axes[0].bar(range(len(overlapping_aus)), correlations)
        axes[0].set_xlabel("AU Index")
        axes[0].set_ylabel("Spearman Correlation")
        axes[0].set_title(f"{detector1_name} vs {detector2_name} - AU-wise Correlations")
        axes[0].set_xticks(range(len(overlapping_aus)))
        axes[0].set_xticklabels([f"AU{au:02d}" for au in overlapping_aus], rotation=45)
        axes[0].axhline(y=0, color="k", linestyle="--", alpha=0.3)
        axes[0].grid(True, alpha=0.3)

        # Plot 2: First AU's RDM as example
        if overlapping_aus and "rdms" in comparison_results:
            first_au = overlapping_aus[0]
            rdm = comparison_results["rdms"][first_au]

            sns.heatmap(rdm, ax=axes[1], cmap="viridis", cbar_kws={"label": "Distance"})
            axes[1].set_title(f"RDM for AU{first_au:02d}\n({detector1_name} vs {detector2_name})")
            axes[1].set_xlabel(rdm_axis_label)
            axes[1].set_ylabel(rdm_axis_label)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            plt.close()
        else:
            plt.show()


def _check_scales_per_au(openface_data, afar_data, au_ids, names):
    """Check each shared AU's OpenFace and AFAR values against their scales.

    Parameters
    ----------
    openface_data, afar_data : dict of {int: numpy.ndarray}
        Values per AU of the OpenFace and the AFAR detector.
    au_ids : list of int
        AUs to check.
    names : tuple of str
        Names of the two detectors, used in the error message.

    Raises
    ------
    ValueError
        If a value lies outside 0-5 for OpenFace or 0-1 for AFAR, naming the
        AU and the value.
    """
    for au_id in au_ids:
        _check_scale(openface_data[au_id], _OPENFACE_SCALE, f"AU {au_id} of {names[0]}")
        _check_scale(afar_data[au_id], _AFAR_SCALE, f"AU {au_id} of {names[1]}")


def normalize_au_name_for_comparison(au_name: str) -> str:
    """
    Normalize AU naming conventions for detector comparison.

    Accepts spellings such as ``AU01``, ``AU1``, ``AU_01`` and ``au01``.

    Parameters
    ----------
    au_name : str
        AU name string.

    Returns
    -------
    str
        Normalized AU name (AU01 format).
    """
    return normalize_au_name(au_name, format="standard")


def normalize_detector_outputs(
    openface_data: np.ndarray,
    afar_data: np.ndarray,
    openface_scale: Tuple[float, float] = _OPENFACE_SCALE,
    afar_scale: Tuple[float, float] = _AFAR_SCALE,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Rescale OpenFace intensities to 0-1 and check AFAR scores against their range.

    This is the path ``facet.au_detection.metrics.normalize_detector_outputs``
    that Nizamoğlu, Herholz & Dobs (2026) cite. It returns what
    :meth:`DetectorComparison.normalize_detector_outputs` returns.

    Parameters
    ----------
    openface_data : np.ndarray
        OpenFace output data.
    afar_data : np.ndarray
        AFAR output data.
    openface_scale : Tuple[float, float]
        (min, max) for OpenFace scale.
    afar_scale : Tuple[float, float]
        (min, max) for AFAR scale.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        ``(normalized_openface, afar)``.

    Raises
    ------
    ValueError
        If an OpenFace value lies outside ``openface_scale`` or an AFAR value
        outside ``afar_scale``, naming the values.
    """
    return DetectorComparison().normalize_detector_outputs(openface_data, afar_data, openface_scale, afar_scale)
