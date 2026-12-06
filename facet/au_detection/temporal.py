"""
Temporal dynamics analysis for Action Units.

:class:`TemporalAUAnalyzer` detects onsets, offsets and apexes,
cross-correlates AU pairs over a range of lags, measures synchrony across
AUs, classifies activation patterns and computes transition matrices between
AU states. :func:`cross_correlation_with_truth` and
:func:`zero_lag_correlation_with_truth` correlate a prediction with its
ground truth.

A frame that does not report an AU, or reports it as NaN, is NaN in the
extracted sequence. Such a frame is never active. An activation that reaches
it, or the first or last frame of the video, is marked truncated on that
side. Cross-correlation and synchrony use, for each AU pair, the frames both
AUs report.

Onset and offset velocities, and the velocity profile of a temporal pattern,
are read from an AU's intensity whenever at least one frame reports a
non-NaN intensity for it, and from presence for an AU reported as presence
alone. Each result records the signal in ``velocity_signal``.
"""

import warnings
from dataclasses import dataclass, field
from itertools import combinations
from typing import List, Dict, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.ndimage import gaussian_filter1d

from .detectors import AUResult
from .metrics import _aligned_cells, _reported_cells


@dataclass
class OnsetOffsetResult:
    """
    Result of onset/offset detection for an AU.

    Attributes
    ----------
    au_id : int
        AU identifier.
    onset_frames : list of int
        First observed active frame of each activation.
    offset_frames : list of int
        First frame after the observed part of each activation: the frame
        in which the AU became inactive, the first frame of a gap it ran
        into, or the video length for one active in the last frame.
    onset_velocities : list of float
        Rate of change of the ``velocity_signal`` sequence at each onset;
        NaN for an activation truncated at the start, or where that
        sequence has no value.
    offset_velocities : list of float
        Rate of change of the ``velocity_signal`` sequence at each offset;
        NaN for an activation truncated at the end, or where that sequence
        has no value.
    durations : list of int
        Observed frames of each activation, ``offset - onset``.
    mean_duration : float
        Average duration across all activations; NaN without activations.
    truncated_start : list of bool
        One flag per activation, True when its start was not observed: it
        was active in the first frame of the video or in the first frame
        after a gap.
    truncated_end : list of bool
        One flag per activation, True when its end was not observed: it was
        active in the last frame of the video or in the last frame before a
        gap.
    velocity_signal : str
        Signal the velocities are read from, ``"intensity"`` or
        ``"presence"``. Default is ``"presence"``.
    """

    au_id: int
    onset_frames: List[int] = field(default_factory=list)
    offset_frames: List[int] = field(default_factory=list)
    onset_velocities: List[float] = field(default_factory=list)
    offset_velocities: List[float] = field(default_factory=list)
    durations: List[int] = field(default_factory=list)
    mean_duration: float = float("nan")
    truncated_start: List[bool] = field(default_factory=list)
    truncated_end: List[bool] = field(default_factory=list)
    velocity_signal: str = "presence"

    def __post_init__(self):
        """Calculate durations and their mean if onsets and offsets are available."""
        if self.onset_frames and self.offset_frames:
            self.durations = [off - on for on, off in zip(self.onset_frames, self.offset_frames)]
            if self.durations:
                self.mean_duration = float(np.mean(self.durations))


@dataclass
class CorrelationResult:
    """
    Result of cross-correlation analysis between two AU sequences.

    Attributes
    ----------
    au1_id : int
        First AU identifier.
    au2_id : int
        Second AU identifier.
    correlation : numpy.ndarray
        Cross-correlation at each lag.
    lags : numpy.ndarray
        Lags, in frames. At a positive lag ``k`` the first AU's frame
        ``t + k`` is paired with the second AU's frame ``t``, so a positive
        lag means the first AU follows the second by ``k`` frames, and a
        negative lag means it leads.
    max_correlation : float
        Correlation, with its sign, at the lag of largest absolute value.
    optimal_lag : int
        Lag at ``max_correlation``, in frames, with the sign of ``lags``.
    p_value : float
        Two-tailed p-value for ``max_correlation``, uncorrected for the
        search over lags.
    confidence_interval : tuple of float
        95% confidence interval for ``max_correlation``, uncorrected for
        the search over lags.
    """

    au1_id: int
    au2_id: int
    correlation: np.ndarray = field(default_factory=lambda: np.array([]))
    lags: np.ndarray = field(default_factory=lambda: np.array([]))
    max_correlation: float = 0.0
    optimal_lag: int = 0
    p_value: float = 1.0
    confidence_interval: Tuple[float, float] = (0.0, 0.0)

    def __post_init__(self):
        """Calculate max correlation and optimal lag if correlation is available."""
        if len(self.correlation) > 0:
            max_idx = np.argmax(np.abs(self.correlation))
            self.max_correlation = self.correlation[max_idx]
            self.optimal_lag = int(self.lags[max_idx]) if len(self.lags) > 0 else 0


@dataclass
class TemporalPattern:
    """
    Temporal pattern class of an AU sequence.

    Attributes
    ----------
    pattern_type : str
        Type of pattern ('micro', 'macro', 'sustained', 'inactive').
    duration : float
        Mean activation duration, in frames, unrounded; NaN for an
        inactive AU.
    intensity_range : tuple of float
        Min and max of the sequence that was classified.
    velocity_profile : dict
        Mean onset and offset velocities and the largest absolute velocity
        and acceleration of the ``velocity_signal`` sequence. Empty when no
        activation was found.
    velocity_signal : str
        Signal ``velocity_profile`` is read from, ``"intensity"`` or
        ``"presence"``.
    """

    pattern_type: str
    duration: float
    intensity_range: Tuple[float, float]
    velocity_profile: Dict[str, float]
    velocity_signal: str


def _shared_frames(seq1, seq2):
    """Mark the frames in which both sequences hold a value.

    Parameters
    ----------
    seq1, seq2 : numpy.ndarray
        Per-frame AU sequences of equal length; NaN marks a frame without a
        value.

    Returns
    -------
    numpy.ndarray
        Boolean mask, True where neither sequence is NaN.
    """
    return ~np.isnan(seq1) & ~np.isnan(seq2)


def _is_constant(values):
    """Return whether an array holds fewer than two distinct values.

    Parameters
    ----------
    values : numpy.ndarray
        Values without NaN.

    Returns
    -------
    bool
        True for an empty array, a single value, or repeats of one value.
    """
    return values.size == 0 or values.max() == values.min()


def _validate_correlation_inputs(seq1, seq2, au1_id, au2_id):
    """Check that two AU sequences admit a defined correlation over the frames both report.

    Parameters
    ----------
    seq1, seq2 : numpy.ndarray
        Per-frame AU sequences of equal length; NaN marks a frame that does
        not report the AU.
    au1_id, au2_id : int
        AU identifiers, used in the error messages.

    Returns
    -------
    numpy.ndarray
        Boolean mask of the frames in which both sequences hold a value.

    Raises
    ------
    ValueError
        If fewer than 4 frames hold a value in both sequences, giving that
        count, or if either sequence is constant over those frames, naming
        the AU.
    """
    shared = _shared_frames(seq1, seq2)
    n_shared = int(shared.sum())

    # The Fisher standard error, 1 / sqrt(n - 3), and the t-test's n - 2
    # degrees of freedom are defined for n > 3.
    if n_shared < 4:
        raise ValueError(
            f"Cross-correlation requires at least 4 frames in which both AU {au1_id} and "
            f"AU {au2_id} report a value, got {n_shared}. The confidence interval and "
            f"p-value are undefined below this count."
        )

    flat = [str(au) for au, seq in ((au1_id, seq1), (au2_id, seq2)) if _is_constant(seq[shared])]
    if flat:
        raise ValueError(
            f"Cross-correlation is undefined for AU(s) {', '.join(flat)}: the sequence has "
            f"zero variance over the {n_shared} frames both AUs report. An AU that never "
            f"fires is extracted as a constant zero sequence."
        )

    return shared


def _shared_frame_cross_correlation(seq1, seq2, shared):
    """Cross-correlate two sequences at every lag over the frames both report.

    Each sequence is centered by its mean over the shared frames and set to
    0 outside them, so at each lag only pairs of shared frames contribute.
    The sums are divided by the shared-frame count and the population
    standard deviations over the shared frames.

    Parameters
    ----------
    seq1, seq2 : numpy.ndarray
        Per-frame AU sequences of equal length.
    shared : numpy.ndarray
        Boolean mask of the frames both sequences report.

    Returns
    -------
    tuple of numpy.ndarray
        ``(correlation, lags)`` for every lag of mode ``"full"``.
    """
    values1, values2 = seq1[shared], seq2[shared]
    centered1 = np.where(shared, seq1 - values1.mean(), 0.0)
    centered2 = np.where(shared, seq2 - values2.mean(), 0.0)
    scale = shared.sum() * values1.std() * values2.std()
    correlation = signal.correlate(centered1, centered2, mode="full") / scale
    lags = signal.correlation_lags(len(seq1), len(seq2), mode="full")
    return correlation, lags


def _peak_significance(max_corr, n, au1_id, au2_id):
    """Compute the p-value and Fisher confidence interval for a peak correlation.

    The interval and p-value describe ``max_corr`` using formulas for a single
    correlation chosen in advance; they are not adjusted for the search across
    lags that selected it.

    Parameters
    ----------
    max_corr : float
        Peak correlation across the searched lags.
    n : int
        Number of frames both AUs report.
    au1_id, au2_id : int
        AU identifiers, used in the error message.

    Returns
    -------
    tuple
        ``(p_value, (ci_low, ci_high))``.

    Raises
    ------
    ValueError
        If the absolute peak correlation reaches 1.
    """
    # arctanh(r) and sqrt(1 - r**2) are both undefined at |r| == 1, which
    # identical sequences (including an AU against itself) produce exactly.
    if abs(max_corr) >= 1:
        raise ValueError(
            f"Peak correlation between AU {au1_id} and AU {au2_id} is "
            f"degenerate (r = {max_corr:.6g}); the confidence interval and "
            f"p-value are undefined at an absolute correlation of 1."
        )

    # Fisher z-transformation for the 95% confidence interval:
    # 1. Map r -> z = arctanh(r), which is approximately normal
    # 2. SE of z is 1/sqrt(n-3)
    # 3. Map z +/- 1.96*SE back to r-space via tanh
    z = np.arctanh(max_corr)
    se = 1.0 / np.sqrt(n - 3)
    ci = (np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se))

    # Two-tailed t-test of the peak correlation against 0
    t_stat = max_corr * np.sqrt(n - 2) / np.sqrt(1 - max_corr**2)
    p_value = 2 * (1 - stats.t.cdf(np.abs(t_stat), n - 2))

    return p_value, ci


def _validate_synchrony_inputs(sequences, au_ids, window_size):
    """Raise ValueError unless the window fits the video and every AU varies over the frames it reports.

    Parameters
    ----------
    sequences : numpy.ndarray
        One row per AU, shaped ``(n_aus, n_frames)``; NaN marks a frame that
        does not report the AU.
    au_ids : list of int
        The AU of each row.
    window_size : int
        Window size for local synchrony, in frames.

    Raises
    ------
    ValueError
        If ``window_size`` is below 2 or longer than the video, or if any
        sequence is constant over the frames that report it.
    """
    n_frames = sequences.shape[1]
    if window_size < 2:
        raise ValueError(f"window_size must be at least 2 to correlate within a window, got {window_size}.")
    if window_size > n_frames:
        raise ValueError(
            f"window_size {window_size} exceeds the {n_frames} frames available, "
            f"so no window fits and no local synchrony can be computed."
        )

    flat = [au_id for au_id, sequence in zip(au_ids, sequences) if _is_constant(sequence[~np.isnan(sequence)])]
    if flat:
        raise ValueError(
            f"AU(s) {flat} do not vary over the frames that report them, so their "
            f"correlation with any other AU is undefined. Drop them from "
            f"au_ids, or check that the AUs asked for are ones the detector "
            f"reported."
        )


def _pair_correlation(seq1, seq2):
    """Compute the Pearson correlation of two sequences over the frames both report.

    Parameters
    ----------
    seq1, seq2 : numpy.ndarray
        Per-frame AU sequences of equal length; NaN marks a frame without a
        value.

    Returns
    -------
    float or None
        The correlation, or None when either sequence is constant over the
        shared frames. Fewer than 2 shared frames count as constant.
    """
    shared = _shared_frames(seq1, seq2)
    values1, values2 = seq1[shared], seq2[shared]
    if _is_constant(values1) or _is_constant(values2):
        return None
    return np.corrcoef(values1, values2)[0, 1]


def _varying_pair_correlations(sequences):
    """Correlate every pair of rows over the frames both report, skipping undefined pairs.

    A pair in which either row is constant over the frames both rows report,
    or which shares fewer than 2 frames, has no defined correlation and is
    skipped.

    Parameters
    ----------
    sequences : numpy.ndarray
        One row per AU, shaped ``(n_aus, n_frames)``; NaN marks a frame that
        does not report the AU.

    Returns
    -------
    list of float
        Pearson correlations of the defined pairs, pair ``(i, j)`` with
        ``i < j`` in row order.
    """
    pairs = combinations(range(len(sequences)), 2)
    correlations = [_pair_correlation(sequences[i], sequences[j]) for i, j in pairs]
    return [value for value in correlations if value is not None]


def _global_synchrony(sequences, au_ids):
    """Average the Pearson correlations of every AU pair, each over the frames both AUs report.

    Parameters
    ----------
    sequences : numpy.ndarray
        One row per AU, shaped ``(n_aus, n_frames)``; NaN marks a frame that
        does not report the AU.
    au_ids : list of int
        The AU of each row, used in the error message.

    Returns
    -------
    float
        Mean of the pairwise correlations.

    Raises
    ------
    ValueError
        If a pair has no defined correlation over the frames both AUs report,
        naming the two AUs.
    """
    correlations = []
    for i, j in combinations(range(len(sequences)), 2):
        value = _pair_correlation(sequences[i], sequences[j])
        if value is None:
            raise ValueError(
                f"AU {au_ids[i]} and AU {au_ids[j]} have no defined correlation: one of them "
                f"is constant over the frames both report, or they share fewer than 2 frames."
            )
        correlations.append(value)
    return np.mean(correlations)


def _local_synchrony(sequences, window_size):
    """Average the pairwise correlations in each half-overlapping window.

    In each window a pair uses the frames of the window that both AUs
    report. The pair is skipped when either AU is constant over them, and
    fewer than 2 such frames count as constant. A window without a remaining
    pair is skipped.

    Parameters
    ----------
    sequences : numpy.ndarray
        One row per AU, shaped ``(n_aus, n_frames)``; NaN marks a frame that
        does not report the AU.
    window_size : int
        Window length in frames; windows start every ``window_size // 2``.

    Returns
    -------
    list of float
        One mean correlation per window with at least one defined pair.

    Raises
    ------
    ValueError
        If no window had a defined pair.
    """
    n_frames = sequences.shape[1]
    local_syncs = []
    for start in range(0, n_frames - window_size + 1, window_size // 2):
        window_corrs = _varying_pair_correlations(sequences[:, start : start + window_size])
        if window_corrs:
            local_syncs.append(np.mean(window_corrs))

    if not local_syncs:
        raise ValueError(
            f"No window of {window_size} frames holds an AU pair that varies over the "
            f"frames both AUs report, so local synchrony is undefined in every window. "
            f"Use a longer window or AUs that move within one."
        )
    return local_syncs


def _au_values(results, au_id, use_intensity):
    """Read one AU's per-frame values, NaN in a frame that does not report it.

    Parameters
    ----------
    results : list of AUResult
        Per-frame detection results.
    au_id : int
        AU identifier.
    use_intensity : bool
        Read intensity if True, presence if False.

    Returns
    -------
    numpy.ndarray
        One float per frame.

    Raises
    ------
    ValueError
        If no frame reports a value for the AU.
    """
    kind = "intensity" if use_intensity else "presence"
    values = np.array([getattr(r, f"au_{kind}").get(au_id, np.nan) for r in results], dtype=float)
    if np.isnan(values).all():
        raise ValueError(f"No frame reports {kind} for AU {au_id}, so there is no sequence to analyze.")
    return values


def _reports_intensity(results, au_id):
    """Return whether any frame reports an intensity for an AU.

    Parameters
    ----------
    results : list of AUResult
        Per-frame detection results.
    au_id : int
        AU identifier.

    Returns
    -------
    bool
        True if at least one frame holds a non-NaN intensity for ``au_id``.
        False for an AU a detector reports as presence only, such as
        OpenFace 2.x's AU28 or seven of PyAFAR's AUs.
    """
    return any(not np.isnan(r.au_intensity.get(au_id, np.nan)) for r in results)


def _smooth_with_gaps(sequence, sigma):
    """Gaussian-smooth the reported frames of a sequence, keeping NaN frames NaN.

    Each reported frame becomes the Gaussian-weighted mean of the reported
    frames around it, so a gap neither spreads into its neighbors nor is
    filled. The values are smoothed as differences from the first reported
    value, so a sequence that holds one value in every reported frame keeps
    exactly that value.

    Parameters
    ----------
    sequence : numpy.ndarray
        Per-frame values, NaN in a frame without a value.
    sigma : float
        Standard deviation of the Gaussian kernel, in frames.

    Returns
    -------
    numpy.ndarray
        Smoothed sequence, NaN exactly where ``sequence`` is NaN.
    """
    reported = ~np.isnan(sequence)
    if not reported.any():
        return sequence.copy()

    offset = sequence[reported][0]
    centered = np.where(reported, sequence - offset, 0.0)
    if reported.all():
        return gaussian_filter1d(centered, sigma=sigma) + offset

    weighted = gaussian_filter1d(centered, sigma=sigma)
    weights = gaussian_filter1d(reported.astype(float), sigma=sigma)
    smoothed = np.full_like(sequence, np.nan)
    smoothed[reported] = weighted[reported] / weights[reported] + offset
    return smoothed


def _gradient_with_gaps(sequence):
    """Differentiate a sequence using the reported neighbors of each frame.

    A frame with reported neighbors on both sides takes the central
    difference. A frame with one reported neighbor takes the one-sided
    difference toward it. On a sequence without NaN the result equals
    ``numpy.gradient``. A NaN frame, and a frame without a reported
    neighbor, is NaN.

    Parameters
    ----------
    sequence : numpy.ndarray
        One-dimensional per-frame values, NaN in a frame without a value.

    Returns
    -------
    numpy.ndarray
        Per-frame rate of change, in units of the sequence per frame.
    """
    sequence = np.asarray(sequence, dtype=float)
    previous = np.concatenate([[np.nan], sequence[:-1]])
    following = np.concatenate([sequence[1:], [np.nan]])

    central = (following - previous) / 2
    one_sided = np.where(np.isnan(following), sequence - previous, following - sequence)
    gradient = np.where(np.isnan(central), one_sided, central)
    return np.where(np.isnan(sequence), np.nan, gradient)


def _active_frames(sequence, onset_threshold, offset_threshold):
    """Mark the frames in which the AU is active, with hysteresis.

    The AU becomes active above ``onset_threshold`` and inactive once it
    falls to ``offset_threshold``. A NaN frame is inactive, and the frame
    after it is judged against ``onset_threshold``, as the first frame is.

    Parameters
    ----------
    sequence : numpy.ndarray
        Per-frame values, NaN in a frame without a value.
    onset_threshold, offset_threshold : float
        Thresholds for becoming active and becoming inactive.

    Returns
    -------
    numpy.ndarray of bool
        One flag per frame.
    """
    active = np.zeros(len(sequence), dtype=bool)
    state = False
    for index, value in enumerate(sequence):
        if np.isnan(value):
            state = False
        else:
            state = bool(value > (offset_threshold if state else onset_threshold))
        active[index] = state
    return active


def _activation_runs(active):
    """Find each run of consecutive active frames.

    Parameters
    ----------
    active : numpy.ndarray of bool
        One flag per frame.

    Returns
    -------
    list of tuple of int
        ``(start, end)`` per run, ``end`` being the first frame after it.
    """
    edges = np.diff(np.concatenate([[0], active.astype(int), [0]]))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def _truncation_flags(sequence, onsets, offsets):
    """Flag the activation boundaries that lie outside the observed frames.

    Parameters
    ----------
    sequence : numpy.ndarray
        Per-frame values, NaN in a frame without a value.
    onsets, offsets : list of int
        First active frame and first frame after each activation.

    Returns
    -------
    tuple of list of bool
        ``(truncated_start, truncated_end)``. A start is truncated at the
        first frame of the video or after a NaN frame, an end at the last
        frame of the video or before a NaN frame.
    """
    truncated_start = [start == 0 or bool(np.isnan(sequence[start - 1])) for start in onsets]
    truncated_end = [end == len(sequence) or bool(np.isnan(sequence[end])) for end in offsets]
    return truncated_start, truncated_end


def _boundary_velocities(velocity, frames, truncated):
    """Read the velocity at each boundary frame, NaN where the boundary was not observed.

    Parameters
    ----------
    velocity : numpy.ndarray
        Per-frame velocity.
    frames : list of int
        Boundary frame of each activation.
    truncated : list of bool
        Whether each boundary lies outside what was observed.

    Returns
    -------
    list of float
        One velocity per activation.
    """
    return [np.nan if cut else float(velocity[frame]) for frame, cut in zip(frames, truncated)]


def _mean_observed(values):
    """Average the non-NaN values, NaN when there is none.

    Parameters
    ----------
    values : sequence of float
        Values, NaN where undefined.

    Returns
    -------
    float
        Mean of the defined values.
    """
    observed = [value for value in values if not np.isnan(value)]
    return float(np.mean(observed)) if observed else np.nan


def _max_abs_observed(values):
    """Find the largest absolute non-NaN value, NaN when there is none.

    Parameters
    ----------
    values : numpy.ndarray
        Values, NaN where undefined.

    Returns
    -------
    float
        Largest absolute defined value.
    """
    observed = np.abs(values[~np.isnan(values)])
    return float(observed.max()) if observed.size else np.nan


class TemporalAUAnalyzer:
    """
    Analyzer for temporal dynamics of AU activations.

    Detects onsets, offsets and apexes, cross-correlates AU pairs, measures
    synchrony across AUs, classifies activation patterns and computes
    transitions between AUs.
    """

    def __init__(
        self,
        onset_threshold: float = 0.5,
        offset_threshold: float = 0.5,
        min_duration: int = 3,
        smoothing_sigma: float = 1.0,
    ):
        """
        Initialize the temporal analyzer.

        Parameters
        ----------
        onset_threshold : float
            Level the sequence must exceed for the AU to become active.
        offset_threshold : float
            Level the sequence must fall to for the AU to become inactive.
            A value below ``onset_threshold`` gives hysteresis: a decaying
            activation stays active until it falls to this level. The
            default, 0.5, equals the default ``onset_threshold``.
        min_duration : int
            Fewest frames an activation must span to be reported; also the
            minimum distance between apexes, in frames.
        smoothing_sigma : float
            Standard deviation of the Gaussian kernel that smooths each AU
            sequence, in frames. A value of 0 or below leaves the sequence
            unsmoothed.

        Raises
        ------
        ValueError
            If ``offset_threshold`` is above ``onset_threshold``, naming
            both.
        """
        if offset_threshold > onset_threshold:
            raise ValueError(
                f"offset_threshold {offset_threshold} is above onset_threshold {onset_threshold}; "
                f"an AU becomes inactive at or below the level at which it becomes active."
            )
        self.onset_threshold = onset_threshold
        self.offset_threshold = offset_threshold
        self.min_duration = min_duration
        self.smoothing_sigma = smoothing_sigma

    def extract_au_sequence(self, results: List[AUResult], au_id: int, use_intensity: bool = False) -> np.ndarray:
        """
        Extract one AU's per-frame sequence from detection results.

        Parameters
        ----------
        results : list of AUResult
            Per-frame detection results.
        au_id : int
            AU identifier.
        use_intensity : bool
            Use intensity if True, presence if False.

        Returns
        -------
        numpy.ndarray
            Array of AU values over time, NaN in a frame that does not
            report the AU or reports it as NaN. With a positive
            ``smoothing_sigma`` each reported frame is the Gaussian-weighted
            mean of the reported frames around it, and the NaN frames stay
            NaN.

        Raises
        ------
        ValueError
            If no frame reports a value for ``au_id`` in the chosen signal.
        """
        sequence = _au_values(results, au_id, use_intensity)

        if self.smoothing_sigma > 0:
            sequence = _smooth_with_gaps(sequence, self.smoothing_sigma)

        return sequence

    def extract_velocity_sequence(
        self, results: List[AUResult], au_id: int, use_intensity: bool = False
    ) -> Tuple[np.ndarray, str]:
        """
        Extract the sequence an AU's velocities are computed from.

        This is the AU's intensity sequence when at least one frame reports
        a non-NaN intensity for it, or when ``use_intensity`` is True. For
        an AU reported as presence alone, such as OpenFace 2.x's AU28, it is
        the presence sequence.

        Parameters
        ----------
        results : list of AUResult
            Per-frame detection results.
        au_id : int
            AU identifier.
        use_intensity : bool, optional
            Signal the activations are detected on. True always selects
            intensity. Default is False.

        Returns
        -------
        tuple
            ``(sequence, velocity_signal)``: the sequence as
            ``extract_au_sequence`` returns it, and its signal,
            ``"intensity"`` or ``"presence"``.

        Raises
        ------
        ValueError
            If no frame reports a value for ``au_id`` in the selected
            signal.
        """
        from_intensity = use_intensity or _reports_intensity(results, au_id)
        sequence = self.extract_au_sequence(results, au_id, use_intensity=from_intensity)
        return sequence, "intensity" if from_intensity else "presence"

    def compute_onset_offset(
        self, results: List[AUResult], au_id: int, use_intensity: bool = False
    ) -> OnsetOffsetResult:
        """
        Detect onset and offset frames for an AU.

        Parameters
        ----------
        results : list of AUResult
            Per-frame detection results.
        au_id : int
            AU identifier.
        use_intensity : bool, optional
            Detect on the intensity sequence if True.
            Default is False, which reads presence.

            The signal sets what the thresholds mean. A detector reporting
            binary presence, as OpenFace 2.x does, gives a sequence whose
            only intermediate values come from the Gaussian smoothing in
            ``extract_au_sequence``. With ``smoothing_sigma=0`` the
            thresholds then locate the frames where presence flips.
            Intensity carries the finer signal. py-feat and OpenFace 3.0
            derive presence from it by thresholding.

        Returns
        -------
        OnsetOffsetResult
            Onset and offset frames, durations and boundary velocities of
            each activation. The activations come from the signal
            ``use_intensity`` selects. The velocities come from the sequence
            :meth:`extract_velocity_sequence` returns: the AU's intensity
            when at least one frame reports a non-NaN intensity for it,
            else presence. They are in units of that sequence per frame,
            ``velocity_signal`` names it, and a boundary frame without an
            intensity has a NaN velocity.

            The AU becomes active above ``onset_threshold`` and inactive
            once it falls to ``offset_threshold``. A NaN frame is never
            active, so a gap inside an activation splits it in two. An
            activation that reaches the first or last frame of the video,
            or a gap, is reported with the frames in which it was observed.
            It is flagged in ``truncated_start`` or ``truncated_end``, and
            its unobserved boundary has a NaN velocity. Activations observed
            for fewer than ``min_duration`` frames are left out.

        Raises
        ------
        ValueError
            If no frame reports a value for ``au_id`` in the chosen signal.
        """
        sequence = self.extract_au_sequence(results, au_id, use_intensity=use_intensity)
        velocity_sequence, velocity_signal = self.extract_velocity_sequence(results, au_id, use_intensity)
        velocity = self.compute_velocity(velocity_sequence)

        onsets, offsets = self._activation_bounds(sequence)
        truncated_start, truncated_end = _truncation_flags(sequence, onsets, offsets)

        return OnsetOffsetResult(
            au_id=au_id,
            onset_frames=onsets,
            offset_frames=offsets,
            onset_velocities=_boundary_velocities(velocity, onsets, truncated_start),
            offset_velocities=_boundary_velocities(velocity, offsets, truncated_end),
            truncated_start=truncated_start,
            truncated_end=truncated_end,
            velocity_signal=velocity_signal,
        )

    def _activation_bounds(self, sequence):
        """Find the activations of a sequence that last at least ``min_duration`` frames.

        Parameters
        ----------
        sequence : numpy.ndarray
            Per-frame values, NaN in a frame without a value.

        Returns
        -------
        tuple of list of int
            ``(onsets, offsets)``: the first active frame of each
            activation and the first frame after it.
        """
        active = _active_frames(sequence, self.onset_threshold, self.offset_threshold)
        runs = [(start, end) for start, end in _activation_runs(active) if end - start >= self.min_duration]
        return [start for start, _ in runs], [end for _, end in runs]

    def detect_apex(self, results: List[AUResult], au_id: int) -> List[Tuple[int, float]]:
        """
        Detect apex (peak intensity) frames for an AU.

        Peaks are found in the smoothed intensity sequence, with
        ``onset_threshold`` as the minimum peak height and ``min_duration``
        as the minimum distance between peaks, in frames.

        Parameters
        ----------
        results : list of AUResult
            Per-frame detection results.
        au_id : int
            AU identifier.

        Returns
        -------
        list of tuple
            ``(frame_index, intensity)`` of each apex. A NaN frame, and a
            frame next to one, is never an apex.

        Raises
        ------
        ValueError
            If no frame reports an intensity for ``au_id``.
        """
        sequence = self.extract_au_sequence(results, au_id, use_intensity=True)

        peaks, properties = signal.find_peaks(sequence, height=self.onset_threshold, distance=self.min_duration)

        return [(int(peak), float(sequence[peak])) for peak in peaks]

    def cross_correlate_aus(
        self,
        results: List[AUResult],
        au1_id: int,
        au2_id: int,
        max_lag: Optional[int] = None,
        use_intensity: bool = False,
    ) -> CorrelationResult:
        """
        Compute cross-correlation between two AU sequences over the frames both report.

        Only frames in which both AUs hold a value enter the statistic. Each
        sequence is centered by its mean over these shared frames and set to
        0 outside them, so at each lag only pairs of shared frames
        contribute. Every lag is divided by the shared-frame count and the
        population standard deviations over the shared frames, so the
        lag-0 value equals the Pearson correlation over the shared frames.

        Parameters
        ----------
        results : list of AUResult
            Per-frame detection results.
        au1_id : int
            First AU identifier.
        au2_id : int
            Second AU identifier.
        max_lag : int or None
            Largest absolute lag, in frames, at least 0. None uses a quarter
            of the video length, ``len(results) // 4``.
        use_intensity : bool
            Use intensity if True, presence if False.

        Returns
        -------
        CorrelationResult
            Correlation at each lag, and the p-value and confidence interval
            of the peak, computed from the shared-frame count. A positive
            lag means ``au1_id`` follows ``au2_id`` by that many frames.

        Raises
        ------
        ValueError
            If ``max_lag`` is below 0, naming it. If no frame reports a
            value for one of the AUs, if fewer than 4 frames report a value
            for both AUs, if either sequence is constant over those frames,
            or if the absolute peak correlation reaches 1. The p-value and
            confidence interval are undefined in each of these cases. The
            message gives the shared-frame count or names the constant AU.
        """
        if max_lag is not None and max_lag < 0:
            raise ValueError(f"max_lag must be at least 0, got {max_lag}.")
        seq1 = self.extract_au_sequence(results, au1_id, use_intensity)
        seq2 = self.extract_au_sequence(results, au2_id, use_intensity)
        shared = _validate_correlation_inputs(seq1, seq2, au1_id, au2_id)

        if max_lag is None:
            max_lag = len(seq1) // 4

        correlation, lags = _shared_frame_cross_correlation(seq1, seq2, shared)

        # Restrict to max_lag
        mask = np.abs(lags) <= max_lag
        correlation = correlation[mask]
        lags = lags[mask]

        max_corr = correlation[np.argmax(np.abs(correlation))]
        p_value, confidence_interval = _peak_significance(max_corr, int(shared.sum()), au1_id, au2_id)

        return CorrelationResult(
            au1_id=au1_id,
            au2_id=au2_id,
            correlation=correlation,
            lags=lags,
            p_value=p_value,
            confidence_interval=confidence_interval,
        )

    def temporal_synchrony(
        self, results: List[AUResult], au_ids: List[int], window_size: int = 10
    ) -> Dict[str, float]:
        """
        Compute temporal synchrony metrics across multiple AUs.

        Each AU pair is correlated over the frames both AUs report, on the
        presence sequences from ``extract_au_sequence``, which are Gaussian
        smoothed when ``smoothing_sigma`` is positive. An AU that holds one
        value in every frame it reports keeps that value after smoothing,
        so it counts as constant. ``global_synchrony`` is the mean of the
        pairwise Pearson correlations over the whole video. The local
        metrics summarize the mean pairwise correlation in half-overlapping
        windows.
        In a window, a pair uses the window's frames both AUs report. The
        pair is skipped when either AU is constant over them, and fewer than
        2 such frames count as constant.

        Parameters
        ----------
        results : list of AUResult
            Per-frame detection results.
        au_ids : list of int
            List of AU identifiers, each of which must vary over the frames
            it reports.
        window_size : int
            Window size for local synchrony, in frames. At least 2, and no
            longer than the video.

        Returns
        -------
        dict
            ``global_synchrony``; the mean, standard deviation, maximum and
            minimum of the local synchrony, as ``mean_local_synchrony``,
            ``std_local_synchrony``, ``max_local_synchrony`` and
            ``min_local_synchrony``; ``n_pairs``, the number of AU pairs;
            and ``n_windows``, the number of windows with at least one pair
            left. ``n_windows`` can be lower than the number of windows that
            fit the video.

        Raises
        ------
        ValueError
            If fewer than two AUs are given, if no frame reports a value for
            one of them, if any AU is constant over the frames it reports, if
            a pair has no defined correlation over the frames both AUs
            report, if no window has a pair left, or if ``window_size`` is
            below 2 or longer than the video.
        """
        if len(au_ids) < 2:
            raise ValueError(f"Synchrony needs at least two AUs to correlate, got {au_ids}.")

        # Shape: (n_aus, n_frames)
        sequences = np.array([self.extract_au_sequence(results, au_id) for au_id in au_ids])
        _validate_synchrony_inputs(sequences, au_ids, window_size)

        global_synchrony = _global_synchrony(sequences, au_ids)
        local_syncs = _local_synchrony(sequences, window_size)
        n_aus = len(au_ids)
        return {
            "global_synchrony": global_synchrony,
            "mean_local_synchrony": np.mean(local_syncs),
            "std_local_synchrony": np.std(local_syncs),
            "max_local_synchrony": np.max(local_syncs),
            "min_local_synchrony": np.min(local_syncs),
            "n_pairs": n_aus * (n_aus - 1) // 2,
            "n_windows": len(local_syncs),
        }

    def compute_velocity(self, au_sequence: np.ndarray) -> np.ndarray:
        """
        Compute temporal velocity (first derivative).

        Takes central differences inside the sequence and one-sided
        differences at its ends, as ``numpy.gradient`` does. Next to a NaN
        frame the one-sided difference toward the reported neighbor is
        used, and a NaN frame has a NaN velocity.

        Parameters
        ----------
        au_sequence : numpy.ndarray
            One-dimensional AU activation sequence, NaN in a frame without
            a value.

        Returns
        -------
        numpy.ndarray
            Per-frame velocity, in units of the sequence per frame.
        """
        return _gradient_with_gaps(au_sequence)

    def compute_acceleration(self, au_sequence: np.ndarray) -> np.ndarray:
        """
        Compute temporal acceleration (second derivative).

        Applies ``compute_velocity`` twice, so NaN frames are handled as
        there.

        Parameters
        ----------
        au_sequence : numpy.ndarray
            One-dimensional AU activation sequence, NaN in a frame without
            a value.

        Returns
        -------
        numpy.ndarray
            Per-frame acceleration, in units of the sequence per frame
            squared.
        """
        velocity = self.compute_velocity(au_sequence)
        return self.compute_velocity(velocity)

    def classify_temporal_pattern(
        self,
        results: List[AUResult],
        au_id: int,
        fps: float = 30.0,
        use_intensity: bool = False,
    ) -> TemporalPattern:
        """
        Classify the temporal pattern of an AU's activations.

        The mean activation duration sets the class: micro under 0.5 s,
        macro from 0.5 s to under 4 s, and sustained from 4 s. An AU without
        activations is inactive. Each duration counts the observed frames of
        an activation, so an activation truncated by the start or end of the
        video or by a gap counts the frames in which it was seen. ``fps``
        converts frames to seconds; its default of 30 matches the
        publication clips. ``duration`` is the unrounded mean in frames
        and NaN for an inactive AU.

        Parameters
        ----------
        results : list of AUResult
            Per-frame detection results.
        au_id : int
            AU identifier.
        fps : float, optional
            Frames per second of the recording, used to convert the frame
            durations into the second-based class boundaries. Default is 30.
        use_intensity : bool, optional
            Classify the intensity sequence if True.
            Default is False, which reads presence. The class, duration and
            value range describe the classified sequence.

        Returns
        -------
        TemporalPattern
            Pattern class, mean duration in frames (NaN when inactive),
            value range and velocity profile. ``intensity_range`` spans the
            frames of the classified sequence with a value. The class
            depends on the durations alone. ``velocity_profile`` is read
            from the sequence :meth:`extract_velocity_sequence` returns, as
            the velocities of :meth:`compute_onset_offset` are, and
            ``velocity_signal`` names it. In ``velocity_profile`` the mean
            onset and offset velocities average the observed boundaries and
            are NaN when none was observed.

        Raises
        ------
        ValueError
            If ``fps`` is not positive, or if no frame reports a value for
            ``au_id`` in the chosen signal.
        """
        if fps <= 0:
            raise ValueError(f"fps must be positive to convert frame durations to seconds, got {fps}.")
        sequence = self.extract_au_sequence(results, au_id, use_intensity=use_intensity)
        velocity_sequence, velocity_signal = self.extract_velocity_sequence(results, au_id, use_intensity)
        onset_offset = self.compute_onset_offset(results, au_id, use_intensity=use_intensity)
        intensity_range = (float(np.nanmin(sequence)), float(np.nanmax(sequence)))

        if not onset_offset.durations:
            return TemporalPattern(
                pattern_type="inactive",
                duration=float("nan"),
                intensity_range=intensity_range,
                velocity_profile={},
                velocity_signal=velocity_signal,
            )

        avg_duration = onset_offset.mean_duration
        return TemporalPattern(
            pattern_type=_duration_class(avg_duration, fps),
            duration=float(avg_duration),
            intensity_range=intensity_range,
            velocity_profile=self._velocity_profile(velocity_sequence, onset_offset),
            velocity_signal=velocity_signal,
        )

    def _velocity_profile(self, sequence, onset_offset):
        """Summarize the velocities of a sequence and its activation boundaries.

        Parameters
        ----------
        sequence : numpy.ndarray
            The sequence the velocities are read from, NaN in a frame
            without a value.
        onset_offset : OnsetOffsetResult
            Activations, with boundary velocities read from ``sequence``.

        Returns
        -------
        dict
            ``mean_onset_velocity`` and ``mean_offset_velocity`` over the
            observed boundaries, NaN when there is none, and
            ``max_velocity`` and ``max_acceleration`` as the largest
            absolute values over the frames where they are defined.
        """
        return {
            "mean_onset_velocity": _mean_observed(onset_offset.onset_velocities),
            "mean_offset_velocity": _mean_observed(onset_offset.offset_velocities),
            "max_velocity": _max_abs_observed(self.compute_velocity(sequence)),
            "max_acceleration": _max_abs_observed(self.compute_acceleration(sequence)),
        }

    def transition_probabilities(
        self, results: List[AUResult], au_ids: List[int], threshold: float = 0.5
    ) -> np.ndarray:
        """
        Compute row-normalized transitions from each active AU to the AUs active in the next frame.

        Entry ``[i, j]`` counts the frame pairs in which AU ``i`` is active at
        ``t`` and AU ``j`` at ``t + 1``, divided by the row's total, so each
        row with a counted transition sums to 1. With several AUs active
        at ``t + 1`` an entry is a share of the row's counts and is not a
        conditional probability. ``threshold`` is applied to the presence
        sequences from ``extract_au_sequence``, which are Gaussian smoothed
        when ``smoothing_sigma`` is positive, so a binary presence counts
        as active where its smoothed value exceeds ``threshold``. A frame in
        which an AU is NaN counts as inactive for that AU.

        Parameters
        ----------
        results : list of AUResult
            Per-frame detection results.
        au_ids : list of int
            List of AU identifiers.
        threshold : float
            Smoothed presence above this value counts as active.

        Returns
        -------
        numpy.ndarray
            Row-normalized matrix of shape (n_aus, n_aus). A row without
            any counted transition, such as that of an AU that is never
            active, is undefined and all NaN.

        Raises
        ------
        ValueError
            If no frame reports a presence value for one of ``au_ids``.
        """
        # Shape: (n_aus, n_frames); NaN compares as False, so it is inactive
        active = np.array([self.extract_au_sequence(results, au_id) > threshold for au_id in au_ids], dtype=float)

        # Entry [i, j] sums over t the frames with AU i active at t and AU j
        # active at t + 1; the diagonal holds self-persistence.
        transitions = active[:, :-1] @ active[:, 1:].T

        row_sums = transitions.sum(axis=1, keepdims=True)
        normalized = np.full_like(transitions, np.nan)
        np.divide(transitions, row_sums, out=normalized, where=row_sums > 0)
        return normalized


def _duration_class(avg_duration, fps):
    """Name the class of a mean activation duration.

    Parameters
    ----------
    avg_duration : float
        Mean activation duration, in frames.
    fps : float
        Frames per second, to convert the duration to seconds.

    Returns
    -------
    str
        ``"micro"`` under 0.5 s, ``"macro"`` under 4 s, else ``"sustained"``.
    """
    if avg_duration < 0.5 * fps:
        return "micro"
    if avg_duration < 4 * fps:
        return "macro"
    return "sustained"


def _truth_lag_profile(truth, prediction, max_lag, label):
    """Cross-correlate one truth trace with its prediction over the cells both hold a value for.

    Parameters
    ----------
    truth, prediction : numpy.ndarray
        1-D traces of equal length, NaN where a value is missing.
    max_lag : int or None
        Largest absolute lag; None uses a quarter of the trace length.
    label : str
        What is correlated, used in the error message.

    Returns
    -------
    tuple of numpy.ndarray
        ``(lags, correlation)`` for every lag up to ``max_lag``.

    Raises
    ------
    ValueError
        If either trace has no variance over the shared cells, naming
        ``label``.
    """
    shared = ~np.isnan(truth) & ~np.isnan(prediction)
    if _is_constant(truth[shared]) or _is_constant(prediction[shared]):
        raise ValueError(
            f"The correlation of {label} is undefined: the truth or the prediction has no variance over the "
            f"{int(shared.sum())} cells both hold a value for."
        )
    correlation, lags = _shared_frame_cross_correlation(truth, prediction, shared)
    max_lag = truth.size // 4 if max_lag is None else max_lag
    keep = np.abs(lags) <= max_lag
    return lags[keep], correlation[keep]


def _per_au_profiles(truth, prediction, labels, max_lag):
    """Cross-correlate each AU column of a truth with its prediction.

    Parameters
    ----------
    truth, prediction : numpy.ndarray
        Frames by AUs, NaN where a value is missing.
    labels : list
        One label per column.
    max_lag : int or None
        Largest absolute lag; None uses a quarter of the frame count.

    Returns
    -------
    tuple
        ``(lags, profiles)``: the lags and a DataFrame of one column per AU,
        indexed by lag. A column whose truth or prediction has no variance
        is NaN.

    Warns
    -----
    UserWarning
        For each AU whose correlation is undefined, naming it.
    """
    max_lag = truth.shape[0] // 4 if max_lag is None else max_lag
    lags = np.arange(-max_lag, max_lag + 1)
    profiles = pd.DataFrame(np.nan, index=lags, columns=labels)
    for column, label in enumerate(labels):
        shared = ~np.isnan(truth[:, column]) & ~np.isnan(prediction[:, column])
        if _is_constant(truth[shared, column]) or _is_constant(prediction[shared, column]):
            warnings.warn(
                f"The correlation of {label} is undefined, as the truth or the prediction has no variance. "
                f"It is NaN.",
                UserWarning,
                stacklevel=3,
            )
            continue
        column_lags, correlation = _truth_lag_profile(truth[:, column], prediction[:, column], max_lag, label)
        profiles[label] = pd.Series(correlation, index=column_lags)
    return lags, profiles


def cross_correlation_with_truth(
    truth: Union[pd.DataFrame, np.ndarray],
    prediction: Union[pd.DataFrame, np.ndarray],
    max_lag: Optional[int] = None,
    per_au: bool = False,
) -> Tuple[np.ndarray, Union[np.ndarray, pd.DataFrame]]:
    """
    Cross-correlate a prediction with its ground truth over a range of lags.

    Both frames x AUs matrices are flattened column by column, keeping each
    AU's time course contiguous in the trace. Each trace is centred on its
    mean, and the correlation at each lag is divided by the trace length and
    the two population standard deviations. The value at lag 0 is Pearson's
    r of the two traces. This is the temporal alignment of
    Nizamoğlu, Herholz & Dobs (2026), with a default lag range of a quarter
    of the trace. A positive lag means the prediction leads the truth.

    A cell that is NaN in either matrix, such as a frame the detector lost,
    is left out of every lag with a warning.

    Parameters
    ----------
    truth : pandas.DataFrame or array_like
        Ground truth, frames by AUs.
    prediction : pandas.DataFrame or array_like
        Detector output on the same frames and AUs. Two DataFrames are
        matched by column name.
    max_lag : int, optional
        Largest absolute lag, at least 0. None uses a quarter of the trace
        length, or of the frame count with ``per_au``.
    per_au : bool
        Correlate each AU column on its own.

    Returns
    -------
    tuple
        ``(lags, correlation)``: the lags from ``-max_lag`` to ``max_lag``,
        and the correlation at each, an array, or with ``per_au`` a
        DataFrame indexed by lag with one column per AU. An AU whose truth
        or prediction has no variance is NaN with a warning.

    Raises
    ------
    ValueError
        If ``max_lag`` is negative, naming it; if the inputs do not match,
        naming them; or, for the whole trace, if the truth or the prediction
        has no variance.
    """
    if max_lag is not None and max_lag < 0:
        raise ValueError(f"max_lag must be at least 0, got {max_lag}.")
    truth, prediction, labels = _aligned_cells(truth, prediction, None)
    _reported_cells(truth, prediction)
    if per_au:
        return _per_au_profiles(truth, prediction, labels, max_lag)
    return _truth_lag_profile(
        truth.flatten(order="F"), prediction.flatten(order="F"), max_lag, "the prediction with the truth"
    )


def zero_lag_correlation_with_truth(
    truth: Union[pd.DataFrame, np.ndarray],
    prediction: Union[pd.DataFrame, np.ndarray],
    per_au: bool = False,
) -> Union[float, pd.Series]:
    """
    Correlate a prediction with its ground truth at lag 0.

    The value is Pearson's r of the two column-major traces, as in
    :func:`cross_correlation_with_truth`; it is the zero-lag
    cross-correlation of Nizamoğlu, Herholz & Dobs (2026).

    Parameters
    ----------
    truth : pandas.DataFrame or array_like
        Ground truth, frames by AUs.
    prediction : pandas.DataFrame or array_like
        Detector output on the same frames and AUs.
    per_au : bool
        Correlate each AU column on its own.

    Returns
    -------
    float or pandas.Series
        The correlation, or with ``per_au`` one value per AU, NaN with a
        warning for an AU whose truth or prediction has no variance.

    Raises
    ------
    ValueError
        As :func:`cross_correlation_with_truth`.
    """
    _, correlation = cross_correlation_with_truth(truth, prediction, max_lag=0, per_au=per_au)
    if per_au:
        return correlation.loc[0]
    return float(correlation[0])
