"""Tests for temporal dynamics analysis of Action Units.

Covers ``TemporalAUAnalyzer``, the result dataclasses and the correlation of a
prediction with its ground truth, ``cross_correlation_with_truth`` and
``zero_lag_correlation_with_truth``, in ``facet.au_detection.temporal``.
"""

import re

import numpy as np
import pandas as pd
import pytest
from scipy import signal, stats

from facet.au_detection.detectors import AUResult
from facet.au_detection.temporal import (
    CorrelationResult,
    OnsetOffsetResult,
    TemporalAUAnalyzer,
    cross_correlation_with_truth,
    zero_lag_correlation_with_truth,
)


def _make_results(sequences):
    """Build a list of AUResult from a mapping of AU id to per-frame values.

    Parameters
    ----------
    sequences : dict of {int: sequence of float}
        Per-AU value sequences. Every sequence must have the same length.

    Returns
    -------
    list of AUResult
        One AUResult per frame, with identical presence and intensity values.
    """
    lengths = {len(v) for v in sequences.values()}
    assert len(lengths) == 1, "all sequences must share one length"
    n_frames = lengths.pop()
    return [
        AUResult(
            au_presence={au: float(v[i]) for au, v in sequences.items()},
            au_intensity={au: float(v[i]) for au, v in sequences.items()},
            frame_id=i,
        )
        for i in range(n_frames)
    ]


def _make_split_results(presence, intensity, au_id=6):
    """Build AUResult frames whose presence and intensity sequences differ."""
    assert len(presence) == len(intensity), "both sequences must share one length"
    return [
        AUResult(
            au_presence={au_id: float(presence[i])},
            au_intensity={au_id: float(intensity[i])},
            frame_id=i,
        )
        for i in range(len(presence))
    ]


def _gapped_results(values, au_id=6):
    """Build one AUResult per value, leaving the AU out of each NaN frame.

    Parameters
    ----------
    values : sequence of float
        Per-frame value of the AU; NaN marks a frame that does not report it.
    au_id : int
        AU identifier.

    Returns
    -------
    list of AUResult
        Frames with identical presence and intensity.
    """
    frames = []
    for index, value in enumerate(values):
        reported = {} if np.isnan(value) else {au_id: float(value)}
        frames.append(AUResult(au_presence=dict(reported), au_intensity=dict(reported), frame_id=index))
    return frames


def _nan_valued_results(values):
    """Build one AUResult per value, reporting AU 6 in every frame, NaN included."""
    return _make_results({6: values})


def _sparse_results(sequences):
    """Build one AUResult per frame from per-AU values, leaving an AU out of each frame where it is NaN.

    Parameters
    ----------
    sequences : dict of {int: sequence of float}
        Per-AU value sequences of one length; NaN marks a frame that does not
        report the AU.

    Returns
    -------
    list of AUResult
        Frames with identical presence and intensity.
    """
    n_frames = len(next(iter(sequences.values())))
    frames = []
    for index in range(n_frames):
        reported = {au: float(v[index]) for au, v in sequences.items() if not np.isnan(v[index])}
        frames.append(AUResult(au_presence=dict(reported), au_intensity=dict(reported), frame_id=index))
    return frames


def _shared_frames(*sequences):
    """Return the mask of frames in which every given sequence holds a value."""
    return np.logical_and.reduce([~np.isnan(sequence) for sequence in sequences])


def _expected_cross_correlation(seq1, seq2):
    """Cross-correlate two sequences over the frames both report, at every lag of mode "full".

    Each sequence is centered by its mean over the shared frames, frames
    outside them are set to 0, and the correlation is scaled by the number of
    shared frames and the population standard deviations over them.

    Returns
    -------
    tuple
        ``(correlation, lags, n_shared)``.
    """
    shared = _shared_frames(seq1, seq2)
    n_shared = int(shared.sum())
    centered1 = np.where(shared, seq1 - seq1[shared].mean(), 0.0)
    centered2 = np.where(shared, seq2 - seq2[shared].mean(), 0.0)
    scale = n_shared * seq1[shared].std() * seq2[shared].std()
    correlation = signal.correlate(centered1, centered2, mode="full") / scale
    lags = signal.correlation_lags(len(seq1), len(seq2), mode="full")
    return correlation, lags, n_shared


def _shared_frame_pearson(seq1, seq2):
    """Return the Pearson correlation over the frames both sequences report; None if either is constant there."""
    shared = _shared_frames(seq1, seq2)
    values1, values2 = seq1[shared], seq2[shared]
    if len(values1) < 2 or values1.std() == 0 or values2.std() == 0:
        return None
    return stats.pearsonr(values1, values2)[0]


def _expected_local_synchrony(sequences, window_size):
    """Return the mean shared-frame correlation over the defined AU pairs of each half-overlapping window.

    A window without a defined pair contributes no value.
    """
    n_frames = len(sequences[0])
    local = []
    for start in range(0, n_frames - window_size + 1, window_size // 2):
        window = [sequence[start : start + window_size] for sequence in sequences]
        correlations = [
            _shared_frame_pearson(window[i], window[j])
            for i in range(len(window))
            for j in range(i + 1, len(window))
        ]
        defined = [value for value in correlations if value is not None]
        if defined:
            local.append(np.mean(defined))
    return local


@pytest.fixture
def analyzer():
    """Return an analyzer with smoothing disabled; inputs map to sequences exactly."""
    return TemporalAUAnalyzer(smoothing_sigma=0.0)


@pytest.fixture
def smoothing_analyzer():
    """Return an analyzer with the default Gaussian smoothing enabled."""
    return TemporalAUAnalyzer(smoothing_sigma=1.0)


@pytest.fixture
def random_pair():
    """Return two uncorrelated 40-frame AU sequences under AU ids 6 and 12."""
    rng = np.random.default_rng(0)
    return _make_results({6: rng.random(40), 12: rng.random(40)})


@pytest.fixture
def silent_pair():
    """Return a varying AU 6 and an AU 99 that every frame reports as 0, over 40 frames."""
    rng = np.random.default_rng(0)
    return _make_results({6: rng.random(40), 99: np.zeros(40)})


@pytest.fixture
def square_pulse():
    """Return a 20-frame sequence with a single 10-frame activation of AU 6."""
    pulse = np.concatenate([np.zeros(5), np.ones(10), np.zeros(5)])
    return _make_results({6: pulse})


@pytest.fixture
def presence_only_pulse():
    """Return a pulse in presence with a flat intensity; the two signals disagree."""
    pulse = np.concatenate([np.zeros(5), np.ones(10), np.zeros(5)])
    return _make_split_results(pulse, np.zeros(20))


@pytest.fixture
def intensity_only_pulse():
    """Return a pulse in intensity with a flat presence; the two signals disagree."""
    pulse = np.concatenate([np.zeros(5), np.ones(10), np.zeros(5)])
    return _make_split_results(np.zeros(20), pulse)


@pytest.fixture
def presence_with_graded_intensity():
    """Return 25 frames of AU 6 whose binary presence and graded intensity give different activations.

    Presence is active over frames 5-14 and from frame 20 to the last frame.
    Intensity is 0.4 in frames 5 and 14, 4.0 in frames 6-13 and 2.0 from
    frame 20, and 0 elsewhere, so at an onset threshold of 0.5 it would be
    active over frames 6-13 alone. Its velocity is 2.0 at frame 5, -0.2 at
    frame 15 and 1.0 at frame 20, where the presence velocity is 0.5, -0.5
    and 0.5. Its largest absolute velocity is 2.0 and acceleration 1.0,
    where those of presence are 0.5 and 0.25.
    """
    presence = np.concatenate([np.zeros(5), np.ones(10), np.zeros(5), np.ones(5)])
    intensity = np.concatenate([np.zeros(5), [0.4], np.full(8, 4.0), [0.4], np.zeros(5), np.full(5, 2.0)])
    return _make_split_results(presence, intensity)


def _presence_only_au_results(intensity_kind):
    """Build 20 frames reporting AU 6 in both signals and AU 28 in presence alone.

    Both AUs pulse in presence over frames 5-14. AU 6 carries the graded
    intensity of ``presence_with_graded_intensity`` over its first 20
    frames. AU 28 is left out of ``au_intensity`` when ``intensity_kind`` is
    ``"absent"``, as OpenFace 2.x reports it, and is NaN there in every
    frame when it is ``"nan"``.
    """
    pulse = np.concatenate([np.zeros(5), np.ones(10), np.zeros(5)])
    graded = np.concatenate([np.zeros(5), [0.4], np.full(8, 4.0), [0.4], np.zeros(5)])
    frames = []
    for index in range(20):
        intensity = {6: float(graded[index])}
        if intensity_kind == "nan":
            intensity[28] = np.nan
        presence = {6: float(pulse[index]), 28: float(pulse[index])}
        frames.append(AUResult(au_presence=presence, au_intensity=intensity, frame_id=index))
    return frames


# ---------------------------------------------------------------------------
# extract_au_sequence
# ---------------------------------------------------------------------------


def test_extract_au_sequence_reads_the_chosen_signal_with_nan_gaps(analyzer):
    """Verify presence is read by default, intensity on request, and an unreported frame is NaN.

    The sequence has one entry per frame, and the frame that does not report
    the AU is NaN in either signal while the others keep their values.
    """
    results = [
        AUResult(au_presence={6: 1.0}, au_intensity={6: 4.0}),
        AUResult(au_presence={}, au_intensity={}),
        AUResult(au_presence={6: 0.0}, au_intensity={6: 2.0}),
    ]

    presence = analyzer.extract_au_sequence(results, 6)
    intensity = analyzer.extract_au_sequence(results, 6, use_intensity=True)

    np.testing.assert_array_equal(presence, [1.0, np.nan, 0.0], err_msg="default signal is presence")
    np.testing.assert_array_equal(intensity, [4.0, np.nan, 2.0], err_msg="use_intensity reads intensity")


def test_extract_au_sequence_raises_for_an_au_no_frame_reports(analyzer, random_pair):
    """Verify an AU without a value in any frame of the chosen signal raises a ValueError naming it.

    AU 99 is absent from every frame. OpenFace 2.x reports AU 28 as presence
    alone, so no frame has an intensity for it. Each message names the AU and
    says that no frame reports it.
    """
    presence_only = [AUResult(au_presence={28: float(index % 2)}, au_intensity={}) for index in range(6)]

    with pytest.raises(ValueError) as absent:
        analyzer.extract_au_sequence(random_pair, 99)
    with pytest.raises(ValueError) as no_intensity:
        analyzer.extract_au_sequence(presence_only, 28, use_intensity=True)

    for au_id, excinfo in ((99, absent), (28, no_intensity)):
        message = str(excinfo.value)
        assert re.search(rf"\b{au_id}\b", message), message
        assert "report" in message.lower(), message


def test_extract_au_sequence_smoothing_changes_a_step_edge(smoothing_analyzer, analyzer):
    """Verify Gaussian smoothing is applied when smoothing_sigma is positive."""
    results = _make_results({6: np.concatenate([np.zeros(10), np.ones(10)])})
    raw = analyzer.extract_au_sequence(results, 6)
    smoothed = smoothing_analyzer.extract_au_sequence(results, 6)
    assert not np.allclose(raw, smoothed)
    assert smoothed.shape == raw.shape


def test_smoothing_keeps_the_gap_nan_and_the_reported_frames_finite(smoothing_analyzer):
    """Verify smoothing neither fills a gap nor spreads it to frames that reported a value."""
    values = np.linspace(0.0, 1.0, 20)
    values[10] = np.nan

    sequence = smoothing_analyzer.extract_au_sequence(_gapped_results(values), 6)

    assert np.isnan(sequence[10])
    assert np.isfinite(np.delete(sequence, 10)).all()


def test_smoothing_keeps_a_constant_au_with_gaps_constant(smoothing_analyzer):
    """Verify a constant AU with NaN frames stays constant after smoothing and counts as not varying.

    AU 25 is 0.3 in every frame it reports. Its smoothed frames hold one
    value, so cross_correlate_aus raises for zero variance and
    temporal_synchrony raises naming AU 25.
    """
    rng = np.random.default_rng(0)
    flat = np.full(60, 0.3)
    flat[[5, 17, 18, 40]] = np.nan
    results = _sparse_results({25: flat, 6: rng.random(60), 12: rng.random(60)})

    sequence = smoothing_analyzer.extract_au_sequence(results, 25)

    assert np.isnan(sequence[[5, 17, 18, 40]]).all()
    assert np.unique(sequence[~np.isnan(flat)]).size == 1
    with pytest.raises(ValueError, match="zero variance"):
        smoothing_analyzer.cross_correlate_aus(results, au1_id=25, au2_id=6)
    with pytest.raises(ValueError, match="25"):
        smoothing_analyzer.temporal_synchrony(results, au_ids=[6, 12, 25], window_size=10)


# ---------------------------------------------------------------------------
# cross_correlate_aus - guards against degenerate statistics
# ---------------------------------------------------------------------------


def test_cross_correlate_raises_when_an_au_never_fires(analyzer, silent_pair):
    """Verify a zero-variance sequence raises ValueError in either position.

    An AU reported as 0 in every frame gives a constant sequence, and the
    ``len * std1 * std2`` normalizer is zero.
    """
    for au1_id, au2_id in ((6, 99), (99, 6)):
        with pytest.raises(ValueError, match="zero variance"):
            analyzer.cross_correlate_aus(silent_pair, au1_id=au1_id, au2_id=au2_id)


def test_cross_correlate_raises_when_only_three_frames(analyzer):
    """Verify n == 3 raises; the Fisher standard error needs n > 3.

    ``1 / sqrt(n - 3)`` divides by zero at n == 3, making the confidence
    interval NaN, and the t-test needs n - 2 degrees of freedom.
    """
    results = _make_results({6: [0.0, 1.0, 0.0], 12: [1.0, 0.0, 1.0]})
    with pytest.raises(ValueError, match="at least 4 frames"):
        analyzer.cross_correlate_aus(results, au1_id=6, au2_id=12)


def test_cross_correlate_raises_on_a_degenerate_peak(analyzer, random_pair):
    """Verify a peak of |r| == 1 raises ValueError, an AU against itself included.

    ``sqrt(1 - r ** 2)`` is zero at |r| == 1, which makes the t-statistic
    infinite and the p-value exactly zero. Passing the same AU id twice gives
    |r| == 1 through the public API.
    """
    seq = np.tile([0.0, 1.0], 10)
    identical = _make_results({6: seq, 12: seq})

    with pytest.raises(ValueError, match="degenerate"):
        analyzer.cross_correlate_aus(identical, au1_id=6, au2_id=12)
    with pytest.raises(ValueError, match="degenerate"):
        analyzer.cross_correlate_aus(random_pair, au1_id=6, au2_id=6)


def test_cross_correlate_reports_finite_statistics_at_the_searched_peak(analyzer, random_pair):
    """Verify a valid call over the default lag window reports finite statistics for its peak.

    The default window spans +/- len(sequence) // 4, the lag-zero value is
    the Pearson correlation, max_correlation and optimal_lag identify the
    same entry, and the confidence interval brackets that peak.
    """
    result = analyzer.cross_correlate_aus(random_pair, au1_id=6, au2_id=12)
    sequence1 = analyzer.extract_au_sequence(random_pair, 6)
    sequence2 = analyzer.extract_au_sequence(random_pair, 12)
    peak_index = int(np.argmax(np.abs(result.correlation)))
    low, high = result.confidence_interval

    assert np.all(np.isfinite(result.correlation)), "correlation"
    assert np.isfinite(result.p_value), "p_value"
    assert np.isfinite(low) and np.isfinite(high), "confidence interval"
    assert result.lags.tolist() == list(range(-10, 11)), "default lag window"
    assert result.correlation[result.lags == 0][0] == pytest.approx(stats.pearsonr(sequence1, sequence2)[0])
    assert result.max_correlation == pytest.approx(result.correlation[peak_index])
    assert result.optimal_lag == result.lags[peak_index]
    assert low <= result.max_correlation <= high, "interval brackets the peak"


def test_cross_correlate_recovers_a_known_lag_within_max_lag(analyzer):
    """Verify an explicit max_lag restricts the lags and a shifted sequence peaks at its shift."""
    rng = np.random.default_rng(1)
    base = rng.random(60)
    shift = 5
    shifted = np.concatenate([np.zeros(shift), base[:-shift]])
    results = _make_results({6: base, 12: shifted})

    result = analyzer.cross_correlate_aus(results, au1_id=6, au2_id=12, max_lag=6)

    assert result.lags.tolist() == list(range(-6, 7)), "lags restricted to max_lag"
    assert len(result.correlation) == len(result.lags)
    assert abs(result.optimal_lag) == shift


def test_cross_correlate_raises_for_a_negative_max_lag(analyzer, random_pair):
    """Verify a max_lag below 0 raises ValueError naming it."""
    with pytest.raises(ValueError) as raised:
        analyzer.cross_correlate_aus(random_pair, au1_id=6, au2_id=12, max_lag=-3)

    assert "-3" in str(raised.value)


@pytest.mark.parametrize(
    "gaps",
    [{}, {6: [3, 4, 17], 12: [10, 25, 26, 33]}],
    ids=["every_frame_reported", "frames_reported_by_one_au"],
)
def test_cross_correlate_uses_the_frames_both_aus_report(analyzer, gaps):
    """Verify the correlation, its lags and the peak statistics come from the frames both AUs report.

    Each sequence is centered by its mean over the shared frames and is 0
    outside them, and every lag is scaled by the number of shared frames and
    the standard deviations over them, so no lag is NaN. The lag-zero value
    is the Pearson correlation over the shared frames, the lags span a
    quarter of the sequence length, and the p-value and Fisher interval of the
    peak use the shared-frame count. Without gaps the shared frames are the
    whole sequence.
    """
    rng = np.random.default_rng(7)
    values = {6: rng.random(40), 12: rng.random(40)}
    for au_id, frames in gaps.items():
        values[au_id][frames] = np.nan

    result = analyzer.cross_correlate_aus(_sparse_results(values), au1_id=6, au2_id=12)

    expected, lags, n_shared = _expected_cross_correlation(values[6], values[12])
    expected = expected[np.abs(lags) <= 10]
    shared = _shared_frames(values[6], values[12])
    peak = expected[np.argmax(np.abs(expected))]
    t_stat = peak * np.sqrt(n_shared - 2) / np.sqrt(1 - peak**2)
    half_width = 1.96 / np.sqrt(n_shared - 3)

    assert result.lags.tolist() == list(range(-10, 11)), "lags span a quarter of the sequence"
    assert np.isfinite(result.correlation).all()
    np.testing.assert_allclose(result.correlation, expected)
    assert result.correlation[result.lags == 0][0] == pytest.approx(
        stats.pearsonr(values[6][shared], values[12][shared])[0]
    )
    assert result.p_value == pytest.approx(2 * stats.t.sf(abs(t_stat), n_shared - 2))
    assert result.confidence_interval == pytest.approx(
        (np.tanh(np.arctanh(peak) - half_width), np.tanh(np.arctanh(peak) + half_width))
    )


@pytest.mark.parametrize(
    "values,message",
    [
        (
            {
                6: [0.1, 0.9, 0.3, 0.8, 0.2, np.nan, np.nan, np.nan],
                12: [np.nan, np.nan, 0.5, 0.1, 0.7, 0.4, 0.9, 0.2],
            },
            r"\b3\b",
        ),
        (
            {
                6: [0.2, 0.9, 0.2, 0.4, 0.2, 0.7, 0.2, 0.1, 0.2, 0.6],
                12: [0.1, np.nan, 0.5, np.nan, 0.3, np.nan, 0.9, np.nan, 0.7, np.nan],
            },
            r"\b6\b",
        ),
    ],
    ids=["three_shared_frames", "constant_over_shared_frames"],
)
def test_cross_correlate_raises_on_degenerate_shared_frames(analyzer, values, message):
    """Verify the frames both AUs report decide whether the correlation is defined.

    AU 6 reports 5 frames and AU 12 reports 6, of which 3 are shared, and the
    ValueError gives that count. In the second case AU 6 varies over the
    frames it reports and is constant over those AU 12 reports, and the
    ValueError names AU 6.
    """
    results = _sparse_results({au_id: np.array(sequence) for au_id, sequence in values.items()})

    with pytest.raises(ValueError, match=message):
        analyzer.cross_correlate_aus(results, au1_id=6, au2_id=12)


# ---------------------------------------------------------------------------
# compute_onset_offset
# ---------------------------------------------------------------------------


def test_compute_onset_offset_reports_a_complete_activation_from_presence(analyzer, presence_only_pulse):
    """Verify one activation inside the sequence is read from presence, with velocities from intensity.

    Presence pulses over frames 5-14 while intensity stays flat at 0, so the
    default call finds the activation in presence alone. Every frame reports
    an intensity, so both boundary velocities are read from the flat
    intensity and are 0. Both boundaries lie inside the sequence, so neither
    is truncated and both velocities are observed.
    """
    result = analyzer.compute_onset_offset(presence_only_pulse, au_id=6)

    assert result.onset_frames == [5]
    assert result.offset_frames == [15]
    assert result.durations == [10]
    assert result.mean_duration == pytest.approx(10.0)
    assert result.onset_velocities == pytest.approx([0.0])
    assert result.offset_velocities == pytest.approx([0.0])
    assert result.truncated_start == [False]
    assert result.truncated_end == [False]
    assert result.velocity_signal == "intensity"


def test_compute_onset_offset_reads_velocities_from_intensity_when_a_frame_reports_one(
    analyzer, presence_with_graded_intensity
):
    """Verify the activations come from presence and their boundary velocities from intensity.

    The onsets, offsets, durations and truncation flags are those of the
    presence sequence. Each observed boundary takes the intensity velocity
    of that frame, and the offset of the activation open at the last frame
    stays NaN. The result records ``velocity_signal`` as ``"intensity"``.
    """
    result = analyzer.compute_onset_offset(presence_with_graded_intensity, au_id=6)

    assert result.onset_frames == [5, 20]
    assert result.offset_frames == [15, 25]
    assert result.durations == [10, 5]
    assert result.truncated_start == [False, False]
    assert result.truncated_end == [False, True]
    np.testing.assert_allclose(result.onset_velocities, [2.0, 1.0])
    np.testing.assert_allclose(result.offset_velocities, [-0.2, np.nan])
    assert result.velocity_signal == "intensity"


def test_compute_onset_offset_reads_intensity_velocities_when_a_few_frames_report_intensity(analyzer):
    """Verify intensity reported in some frames is enough to read the velocities from it.

    Presence pulses over frames 5-14, and only frames 4-6 report an
    intensity, of 0, 2 and 4. The onset velocity at frame 5 is the intensity
    velocity there, 2.0. Frame 15 reports no intensity, so the offset
    velocity is NaN, while the offset itself, observed in presence, is not
    truncated.
    """
    pulse = np.concatenate([np.zeros(5), np.ones(10), np.zeros(5)])
    intensity = {4: 0.0, 5: 2.0, 6: 4.0}
    results = [
        AUResult(
            au_presence={6: float(pulse[index])},
            au_intensity={6: intensity[index]} if index in intensity else {},
            frame_id=index,
        )
        for index in range(20)
    ]

    result = analyzer.compute_onset_offset(results, au_id=6)

    assert result.onset_frames == [5]
    assert result.offset_frames == [15]
    assert result.truncated_end == [False]
    np.testing.assert_allclose(result.onset_velocities, [2.0])
    np.testing.assert_allclose(result.offset_velocities, [np.nan])
    assert result.velocity_signal == "intensity"


@pytest.mark.parametrize("intensity_kind", ["absent", "nan"])
def test_a_presence_only_au_keeps_presence_velocities(analyzer, intensity_kind):
    """Verify an AU without an intensity in any frame takes its velocities from presence, recorded as such.

    AU 28 reports presence alone, as OpenFace 2.x and PyAFAR report some
    AUs, either by leaving it out of the intensities or by giving NaN there.
    Its onset and offset velocities, and the velocity profile of its
    pattern, are those of presence, and both results record
    ``velocity_signal`` as ``"presence"``. AU 6 of the same frames reports
    an intensity and records ``"intensity"``.
    """
    results = _presence_only_au_results(intensity_kind)

    result = analyzer.compute_onset_offset(results, au_id=28)
    pattern = analyzer.classify_temporal_pattern(results, au_id=28)

    assert result.onset_velocities == pytest.approx([0.5])
    assert result.offset_velocities == pytest.approx([-0.5])
    assert result.velocity_signal == "presence"
    assert pattern.velocity_profile == pytest.approx(
        {
            "mean_onset_velocity": 0.5,
            "mean_offset_velocity": -0.5,
            "max_velocity": 0.5,
            "max_acceleration": 0.25,
        }
    )
    assert pattern.velocity_signal == "presence"
    assert analyzer.compute_onset_offset(results, au_id=6).velocity_signal == "intensity"


def test_compute_onset_offset_with_use_intensity_records_intensity(analyzer, intensity_only_pulse):
    """Verify ``use_intensity=True`` reads the activations and velocities from intensity and records it."""
    result = analyzer.compute_onset_offset(intensity_only_pulse, au_id=6, use_intensity=True)

    assert result.onset_frames == [5]
    assert result.onset_velocities == pytest.approx([0.5])
    assert result.offset_velocities == pytest.approx([-0.5])
    assert result.velocity_signal == "intensity"


def test_compute_onset_offset_reads_intensity_on_request(analyzer, intensity_only_pulse):
    """Verify an intensity-only activation is found with use_intensity and missed by default."""
    default = analyzer.compute_onset_offset(intensity_only_pulse, au_id=6)
    result = analyzer.compute_onset_offset(intensity_only_pulse, au_id=6, use_intensity=True)

    assert default.onset_frames == [], "default reads presence, which is flat"
    assert result.onset_frames == [5]
    assert result.offset_frames == [15]


def test_compute_onset_offset_drops_activations_below_min_duration(square_pulse):
    """Verify activations shorter than min_duration are discarded, leaving a NaN mean duration.

    The mean over no activations is NaN.
    """
    analyzer = TemporalAUAnalyzer(smoothing_sigma=0.0, min_duration=20)
    result = analyzer.compute_onset_offset(square_pulse, au_id=6)
    assert result.onset_frames == []
    assert result.offset_frames == []
    assert result.durations == []
    assert np.isnan(result.mean_duration)


def test_offset_threshold_extends_an_activation_below_the_onset_level():
    """Verify a lower offset threshold keeps an AU active while it decays.

    Two thresholds exist for hysteresis: the AU becomes active above
    onset_threshold and inactive only once it falls to offset_threshold.
    """
    sequence = np.array([0.0, 0.9, 0.9, 0.6, 0.6, 0.1, 0.0])
    results = _make_results({6: sequence})

    # min_duration=1 keeps the shorter symmetric activation, which the default
    # three-frame minimum discards.
    hysteresis = TemporalAUAnalyzer(onset_threshold=0.8, offset_threshold=0.5, smoothing_sigma=0.0, min_duration=1)
    symmetric = TemporalAUAnalyzer(onset_threshold=0.8, offset_threshold=0.8, smoothing_sigma=0.0, min_duration=1)

    long_run = hysteresis.compute_onset_offset(results, au_id=6)
    short_run = symmetric.compute_onset_offset(results, au_id=6)

    assert long_run.durations[0] > short_run.durations[0]


def test_an_offset_threshold_above_the_onset_threshold_raises():
    """Verify an offset_threshold above onset_threshold raises ValueError naming both thresholds."""
    with pytest.raises(ValueError) as raised:
        TemporalAUAnalyzer(onset_threshold=0.4, offset_threshold=0.6)

    assert "0.4" in str(raised.value)
    assert "0.6" in str(raised.value)


# ---------------------------------------------------------------------------
# detect_apex
# ---------------------------------------------------------------------------


def test_detect_apex_reports_peaks_above_the_threshold(analyzer):
    """Verify the apex frame and its intensity are reported, and none below threshold."""
    sequence = np.concatenate([np.linspace(0, 1, 10), np.linspace(1, 0, 10)[1:]])

    apexes = analyzer.detect_apex(_make_results({6: sequence}), au_id=6)

    assert len(apexes) == 1
    frame, intensity = apexes[0]
    assert frame == 9
    assert intensity == pytest.approx(1.0)
    assert analyzer.detect_apex(_make_results({6: np.zeros(20)}), au_id=6) == []


# ---------------------------------------------------------------------------
# temporal_synchrony
# ---------------------------------------------------------------------------


def test_temporal_synchrony_reports_the_metrics_and_their_support(analyzer):
    """Verify every synchrony metric, and how many pairs and windows it was computed from.

    Identical sequences give a synchrony of 1 and an inverted one gives -1.
    A 40-frame sequence holds seven half-overlapping 10-frame windows.
    """
    rng = np.random.default_rng(2)
    sequence = rng.random(40)

    metrics = analyzer.temporal_synchrony(
        _make_results({6: sequence, 12: sequence}), au_ids=[6, 12], window_size=10
    )
    opposed = analyzer.temporal_synchrony(
        _make_results({6: sequence, 12: 1.0 - sequence}), au_ids=[6, 12], window_size=10
    )

    assert set(metrics) == {
        "global_synchrony",
        "mean_local_synchrony",
        "std_local_synchrony",
        "max_local_synchrony",
        "min_local_synchrony",
        "n_pairs",
        "n_windows",
    }
    assert all(np.isfinite(value) for value in metrics.values())
    assert metrics["global_synchrony"] == pytest.approx(1.0)
    assert metrics["mean_local_synchrony"] == pytest.approx(1.0)
    assert metrics["n_pairs"] == 1
    assert metrics["n_windows"] == 7
    assert opposed["global_synchrony"] == pytest.approx(-1.0)


def test_temporal_synchrony_correlates_each_pair_over_the_frames_both_report(analyzer):
    """Verify global and local synchrony use, for each AU pair, the frames both AUs report.

    AUs 6 and 25 report none of frames 20-29, and each AU misses frames the
    others report. ``global_synchrony`` is the mean of the shared-frame
    Pearson correlations of the three pairs. In each 10-frame window a pair
    is skipped when either AU is constant over the shared frames there:
    AU 12 is constant over frames 0-9, and the window over frames 20-29 has
    no pair left, so 6 of the 7 windows count.
    """
    rng = np.random.default_rng(8)
    values = {6: rng.random(40), 12: rng.random(40), 25: rng.random(40)}
    values[6][20:30] = np.nan
    values[25][20:30] = np.nan
    values[6][3] = np.nan
    values[12][12] = np.nan
    values[25][36] = np.nan
    values[12][0:10] = 0.5
    sequences = [values[6], values[12], values[25]]

    metrics = analyzer.temporal_synchrony(_sparse_results(values), au_ids=[6, 12, 25], window_size=10)

    expected_global = np.mean(
        [_shared_frame_pearson(sequences[i], sequences[j]) for i, j in ((0, 1), (0, 2), (1, 2))]
    )
    local = _expected_local_synchrony(sequences, window_size=10)
    assert all(np.isfinite(value) for value in metrics.values())
    assert metrics["global_synchrony"] == pytest.approx(expected_global)
    assert metrics["mean_local_synchrony"] == pytest.approx(np.mean(local))
    assert metrics["std_local_synchrony"] == pytest.approx(np.std(local))
    assert metrics["max_local_synchrony"] == pytest.approx(np.max(local))
    assert metrics["min_local_synchrony"] == pytest.approx(np.min(local))
    assert metrics["n_pairs"] == 3
    assert metrics["n_windows"] == len(local) == 6


@pytest.mark.parametrize("gap_frames", [[], [4, 22]], ids=["every_frame_reported", "nan_frames"])
def test_temporal_synchrony_raises_when_an_au_never_varies(analyzer, gap_frames):
    """Verify an AU constant over the frames it reports raises a ValueError naming that AU.

    A correlation with a constant sequence is undefined. NaN frames of the
    flat AU leave it flat.
    """
    rng = np.random.default_rng(5)
    flat = np.zeros(40)
    flat[gap_frames] = np.nan
    results = _make_results({6: rng.random(40), 12: rng.random(40), 25: flat})

    with pytest.raises(ValueError, match="25"):
        analyzer.temporal_synchrony(results, au_ids=[6, 12, 25], window_size=10)


def test_temporal_synchrony_raises_when_the_window_exceeds_the_clip(analyzer):
    """Verify a window longer than the sequence raises ValueError.

    No window fits, and no local metric can be computed.
    """
    rng = np.random.default_rng(6)
    results = _make_results({6: rng.random(8), 12: rng.random(8)})

    with pytest.raises(ValueError, match="window"):
        analyzer.temporal_synchrony(results, au_ids=[6, 12], window_size=20)


def test_temporal_synchrony_raises_on_a_window_of_one(analyzer, random_pair):
    """Verify a window of one frame is refused with an explanation.

    The sliding step is ``window_size // 2``, which is zero here, and
    ``range`` fails on it with "arg 3 must not be zero".
    """
    with pytest.raises(ValueError, match="window"):
        analyzer.temporal_synchrony(random_pair, au_ids=[6, 12], window_size=1)


# ---------------------------------------------------------------------------
# velocity and acceleration
# ---------------------------------------------------------------------------


def test_compute_velocity_of_a_linear_ramp_is_constant(analyzer):
    """Verify the first derivative of a unit ramp is one everywhere."""
    velocity = analyzer.compute_velocity(np.arange(10, dtype=float))
    assert velocity == pytest.approx(np.ones(10))


def test_compute_acceleration_of_a_quadratic_follows_one_sided_edges(analyzer):
    """Verify the second derivative of t ** 2 is two inside and biased at the edges.

    ``np.gradient`` falls back to one-sided differences at each end, and
    applying it twice carries that bias two samples into the array, so the
    exact value of 2 holds over ``[2:-2]``.
    """
    acceleration = analyzer.compute_acceleration(np.arange(10, dtype=float) ** 2)
    expected = [1.0, 1.5, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.5, 1.0]
    assert acceleration == pytest.approx(expected)


# ---------------------------------------------------------------------------
# classify_temporal_pattern
# ---------------------------------------------------------------------------


def test_classify_temporal_pattern_converts_durations_with_the_frame_rate(analyzer):
    """Verify the micro, macro and sustained classes follow the duration in seconds.

    The class boundaries are stated in seconds, so they depend on the frame
    rate, which defaults to 30 fps: a 40-frame burst is 1.3 s at 30 fps,
    0.33 s at 120, exactly 0.5 s at 80 and exactly 4 s at 10. ``duration``
    stays in frames and ``intensity_range`` spans the classified sequence.
    """
    sequence = np.concatenate([np.zeros(5), np.ones(40), np.zeros(5)])
    results = _make_results({6: sequence})

    pattern = analyzer.classify_temporal_pattern(results, au_id=6)

    assert pattern.pattern_type == "macro", "1.3 s at the default 30 fps"
    assert pattern.duration == 40
    assert pattern.intensity_range == (0.0, 1.0)
    assert analyzer.classify_temporal_pattern(results, au_id=6, fps=120).pattern_type == "micro"
    assert analyzer.classify_temporal_pattern(results, au_id=6, fps=80).pattern_type == "macro"
    assert analyzer.classify_temporal_pattern(results, au_id=6, fps=10).pattern_type == "sustained"


def test_classify_temporal_pattern_reports_the_unrounded_mean_duration(analyzer):
    """Verify ``duration`` is the mean activation length in frames as a float, kept fractional.

    Activations of 3 and 4 frames average 3.5 frames.
    """
    sequence = np.array([0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0], dtype=float)

    pattern = analyzer.classify_temporal_pattern(_make_results({6: sequence}), au_id=6)

    assert isinstance(pattern.duration, float)
    assert pattern.duration == pytest.approx(3.5)


def test_classify_temporal_pattern_rejects_a_non_positive_frame_rate(analyzer, square_pulse):
    """Verify a frame rate of zero raises ValueError."""
    with pytest.raises(ValueError, match="fps"):
        analyzer.classify_temporal_pattern(square_pulse, au_id=6, fps=0)


def test_classify_temporal_pattern_reads_one_signal_throughout(analyzer, intensity_only_pulse):
    """Verify that with ``use_intensity`` the returned velocities come from the intensity that was classified.

    The onset and offset velocities and ``max_velocity`` in
    ``velocity_profile`` come from one signal, recorded in
    ``velocity_signal``. Presence is flat here, so classifying it
    finds no activation and labels the AU inactive with a NaN duration and an empty profile.
    """
    pattern = analyzer.classify_temporal_pattern(intensity_only_pulse, au_id=6, use_intensity=True)
    presence_pattern = analyzer.classify_temporal_pattern(intensity_only_pulse, au_id=6)

    intensity_sequence = analyzer.extract_au_sequence(intensity_only_pulse, au_id=6, use_intensity=True)
    expected = float(np.max(np.abs(analyzer.compute_velocity(intensity_sequence))))

    assert set(pattern.velocity_profile) == {
        "mean_onset_velocity",
        "mean_offset_velocity",
        "max_velocity",
        "max_acceleration",
    }
    assert pattern.velocity_profile["max_velocity"] == pytest.approx(expected)
    assert pattern.velocity_signal == "intensity"
    assert pattern.duration == 10
    assert presence_pattern.pattern_type == "inactive"
    assert np.isnan(presence_pattern.duration)
    assert presence_pattern.velocity_profile == {}


def test_classify_temporal_pattern_reads_the_velocity_profile_from_intensity(
    analyzer, presence_with_graded_intensity
):
    """Verify the default classification takes its class from presence and its velocity profile from intensity.

    The activations of 10 and 5 frames come from presence, so the mean
    duration is 7.5 frames, micro at 30 fps, and the value range is that of
    presence. Every velocity in the profile is read from intensity: the
    observed onsets average (2.0 + 1.0) / 2, the one observed offset is
    -0.2, and the largest absolute velocity and acceleration are 2.0 and
    1.0. The pattern records ``velocity_signal`` as ``"intensity"``.
    """
    pattern = analyzer.classify_temporal_pattern(presence_with_graded_intensity, au_id=6)

    assert pattern.pattern_type == "micro"
    assert pattern.duration == pytest.approx(7.5)
    assert pattern.intensity_range == (0.0, 1.0)
    assert pattern.velocity_profile == pytest.approx(
        {
            "mean_onset_velocity": 1.5,
            "mean_offset_velocity": -0.2,
            "max_velocity": 2.0,
            "max_acceleration": 1.0,
        }
    )
    assert pattern.velocity_signal == "intensity"


# ---------------------------------------------------------------------------
# transition_probabilities
# ---------------------------------------------------------------------------


def test_transition_probabilities_rows_are_normalized(analyzer, random_pair):
    """Verify the transition matrix is n_aus by n_aus and each row sums to one."""
    matrix = analyzer.transition_probabilities(random_pair, au_ids=[6, 12])
    assert matrix.shape == (2, 2)
    assert matrix.sum(axis=1) == pytest.approx(np.ones(2))


def test_transition_probabilities_row_of_inactive_au_is_nan(analyzer):
    """Verify an AU that never activates contributes an all-NaN row.

    The row is normalized by how often its AU is active, which is never, so
    every entry is undefined. AU 6 is followed only by itself, so its row
    holds all of its transitions in the self-persistence entry.
    """
    results = _make_results({6: np.tile([1.0, 1.0, 0.0, 0.0], 5), 12: np.zeros(20)})
    matrix = analyzer.transition_probabilities(results, au_ids=[6, 12])
    assert np.isnan(matrix[1]).all()
    assert matrix[0] == pytest.approx([1.0, 0.0])


# ---------------------------------------------------------------------------
# result dataclasses
# ---------------------------------------------------------------------------


def test_onset_offset_result_derives_durations_on_construction():
    """Verify OnsetOffsetResult pairs onsets with offsets in __post_init__."""
    result = OnsetOffsetResult(au_id=6, onset_frames=[2, 10], offset_frames=[6, 18])
    assert result.durations == [4, 8]
    assert result.mean_duration == pytest.approx(6.0)


def test_onset_offset_result_without_frames_has_no_durations():
    """Verify an OnsetOffsetResult without activations has no durations, flags or mean duration."""
    result = OnsetOffsetResult(au_id=6)
    assert result.durations == []
    assert np.isnan(result.mean_duration)
    assert result.truncated_start == []
    assert result.truncated_end == []


def test_correlation_result_derives_peak_on_construction():
    """Verify CorrelationResult picks the largest absolute correlation, keeping its sign."""
    result = CorrelationResult(
        au1_id=6,
        au2_id=12,
        correlation=np.array([0.1, -0.8, 0.3]),
        lags=np.array([-1, 0, 1]),
    )
    assert result.max_correlation == pytest.approx(-0.8)
    assert result.optimal_lag == 0


def test_correlation_result_without_values_keeps_defaults():
    """Verify an empty CorrelationResult retains its default statistics."""
    result = CorrelationResult(au1_id=6, au2_id=12)
    assert result.max_correlation == pytest.approx(0.0)
    assert result.optimal_lag == 0
    assert result.p_value == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# frames without a value and activations cut off by the sequence
#
# * A frame that does not report the AU, or reports it as NaN, is NaN in the
#   extracted sequence. Smoothing leaves every frame that reported a value
#   finite.
# * A NaN frame is never counted as active, and is never an observed onset
#   or offset. An activation that reaches a NaN run, or the first or last
#   frame of the sequence, is reported with the boundary it was last observed at
#   and is marked truncated on that side. A NaN run inside an activation
#   splits it into two, each truncated on the side facing the gap.
# * ``OnsetOffsetResult.truncated_start`` and ``truncated_end`` are lists of
#   bool, one per activation, parallel to ``onset_frames``.
# * ``offset_frames`` holds the first frame after the observed activation, so
#   ``offset - onset`` counts its observed frames: the sequence length for an
#   activation active through the last frame, the first NaN frame for one
#   that runs into a gap.
# * The onset velocity of an activation truncated at the start, and the offset
#   velocity of one truncated at the end, are NaN. Mean onset and offset
#   velocities average the observed boundaries and are NaN when there is none.
# ---------------------------------------------------------------------------


def test_activations_open_at_the_clip_edges_are_truncated(analyzer):
    """Verify activations reaching the first or last frame are kept, truncated, without that velocity.

    Three five-frame activations: the first is open at frame 0, the last is
    open at the final frame. Onsets are observed at frames 10 and 20, with
    velocities 0.5 and 0.4; offsets at frames 5 and 15, with velocities -0.3
    and -0.5. The mean onset and offset velocities average only these.
    """
    values = np.concatenate([np.full(5, 0.6), np.zeros(5), np.ones(5), np.zeros(5), np.full(5, 0.8)])
    results = _make_results({6: values})

    result = analyzer.compute_onset_offset(results, 6)
    profile = analyzer.classify_temporal_pattern(results, 6).velocity_profile

    assert result.onset_frames == [0, 10, 20]
    assert result.offset_frames == [5, 15, 25]
    assert result.durations == [5, 5, 5]
    assert result.truncated_start == [True, False, False]
    assert result.truncated_end == [False, False, True]
    np.testing.assert_allclose(result.onset_velocities, [np.nan, 0.5, 0.4])
    np.testing.assert_allclose(result.offset_velocities, [-0.3, -0.5, np.nan])
    assert profile["mean_onset_velocity"] == pytest.approx(0.45)
    assert profile["mean_offset_velocity"] == pytest.approx(-0.4)


def test_an_activation_spanning_the_clip_is_truncated_at_both_ends(analyzer):
    """Verify an AU active in every frame is one activation over the whole sequence, classified by it.

    Twenty observed frames at 30 fps is 0.67 s, which is macro. No onset or
    offset was observed, so both mean velocities are NaN.
    """
    results = _make_results({6: np.ones(20)})

    result = analyzer.compute_onset_offset(results, 6)
    pattern = analyzer.classify_temporal_pattern(results, 6)

    assert result.onset_frames == [0]
    assert result.offset_frames == [20]
    assert result.truncated_start == [True]
    assert result.truncated_end == [True]
    assert pattern.pattern_type == "macro"
    assert pattern.duration == 20
    assert np.isnan(pattern.velocity_profile["mean_onset_velocity"])
    assert np.isnan(pattern.velocity_profile["mean_offset_velocity"])


@pytest.mark.parametrize("build", [_gapped_results, _nan_valued_results])
def test_a_gap_inside_an_activation_splits_it(analyzer, build):
    """Verify a NaN run inside an activation gives two activations truncated at the gap.

    Whether the AU stayed active during the gap is not known, so the gap
    frames are counted in neither activation and neither side is joined
    across them. The offset running into the gap and the onset first seen
    after it are not observed, so their velocities are NaN.
    """
    values = np.array([0, 0, 1, 1, 1, 1, np.nan, np.nan, 1, 1, 1, 1, 0, 0], dtype=float)

    result = analyzer.compute_onset_offset(build(values), 6)

    assert result.onset_frames == [2, 8]
    assert result.offset_frames == [6, 12]
    assert result.durations == [4, 4]
    assert result.truncated_start == [False, True]
    assert result.truncated_end == [True, False]
    np.testing.assert_allclose(result.onset_velocities, [0.5, np.nan])
    np.testing.assert_allclose(result.offset_velocities, [np.nan, -0.5])


# ---------------------------------------------------------------------------
# Correlation of a prediction with its ground truth
# ---------------------------------------------------------------------------


@pytest.fixture
def truth_and_prediction():
    """Return a 12-frame, 3-AU ground truth and a noisy prediction of it."""
    rng = np.random.default_rng(3)
    truth = np.zeros((12, 3))
    truth[2:8, 0] = [0.2, 0.5, 1.0, 1.0, 0.5, 0.2]
    truth[4:10, 2] = [0.1, 0.4, 0.8, 0.8, 0.4, 0.1]
    prediction = truth + rng.normal(0.0, 0.1, size=truth.shape)
    return truth, prediction


def _reference_profile(truth, prediction):
    """Cross-correlate the column-major traces as the paper does: mean-centred, divided by n * sd1 * sd2."""
    first, second = truth.flatten(order="F"), prediction.flatten(order="F")
    correlation = signal.correlate(first - first.mean(), second - second.mean(), mode="full")
    correlation = correlation / (first.size * first.std() * second.std())
    return signal.correlation_lags(first.size, second.size, mode="full"), correlation


def test_cross_correlation_with_truth_follows_the_column_major_trace(truth_and_prediction):
    """Verify every lag matches the correlation of the traces that keep each AU's time course together.

    The default lag range is a quarter of the trace, 36 // 4 = 9 cells.
    """
    truth, prediction = truth_and_prediction
    expected_lags, expected = _reference_profile(truth, prediction)

    lags, correlation = cross_correlation_with_truth(truth, prediction)

    keep = np.abs(expected_lags) <= 9
    np.testing.assert_array_equal(lags, expected_lags[keep])
    np.testing.assert_allclose(correlation, expected[keep], rtol=0, atol=1e-12)


def test_cross_correlation_with_truth_takes_a_lag_limit(truth_and_prediction):
    """Verify ``max_lag`` sets the lag range, and a negative limit raises ValueError."""
    truth, prediction = truth_and_prediction

    lags, _ = cross_correlation_with_truth(truth, prediction, max_lag=2)

    assert lags.tolist() == [-2, -1, 0, 1, 2]
    with pytest.raises(ValueError, match="-1"):
        cross_correlation_with_truth(truth, prediction, max_lag=-1)


def test_zero_lag_correlation_with_truth_is_pearson_r_of_the_traces(truth_and_prediction):
    """Verify the lag-0 value equals Pearson's r of the two flattened matrices."""
    truth, prediction = truth_and_prediction

    value = zero_lag_correlation_with_truth(truth, prediction)

    assert value == pytest.approx(stats.pearsonr(truth.ravel(), prediction.ravel())[0], abs=1e-12)


def test_zero_lag_correlation_with_truth_per_au_correlates_each_column(truth_and_prediction):
    """Verify per_au gives Pearson's r per AU column, and NaN with a warning for a column with constant truth."""
    truth, prediction = truth_and_prediction
    truth_table = pd.DataFrame(truth, columns=["AU01", "AU02", "AU12"])
    prediction_table = pd.DataFrame(prediction, columns=["AU01", "AU02", "AU12"])

    with pytest.warns(UserWarning, match="AU02"):
        values = zero_lag_correlation_with_truth(truth_table, prediction_table, per_au=True)

    assert list(values.index) == ["AU01", "AU02", "AU12"]
    assert values["AU01"] == pytest.approx(stats.pearsonr(truth[:, 0], prediction[:, 0])[0], abs=1e-12)
    assert np.isnan(values["AU02"])


def test_cross_correlation_with_truth_per_au_profiles_each_column(truth_and_prediction):
    """Verify per_au returns one lag profile per AU over a quarter of the frames, 12 // 4 = 3 lags each way."""
    truth, prediction = truth_and_prediction

    with pytest.warns(UserWarning):
        lags, profiles = cross_correlation_with_truth(truth, prediction, per_au=True)

    assert lags.tolist() == [-3, -2, -1, 0, 1, 2, 3]
    assert profiles.shape == (7, 3)
    assert profiles.loc[0, 0] == pytest.approx(stats.pearsonr(truth[:, 0], prediction[:, 0])[0], abs=1e-12)


def test_correlation_with_truth_leaves_out_cells_without_a_value(truth_and_prediction):
    """Verify NaN cells of the prediction are left out with a warning, and lag 0 is r over the remaining cells."""
    truth, prediction = truth_and_prediction
    prediction[5, :] = np.nan
    keep = ~np.isnan(prediction.ravel())

    with pytest.warns(UserWarning, match="3 of 36"):
        value = zero_lag_correlation_with_truth(truth, prediction)

    assert value == pytest.approx(stats.pearsonr(truth.ravel()[keep], prediction.ravel()[keep])[0], abs=1e-12)


def test_correlation_with_truth_rejects_a_constant_trace(truth_and_prediction):
    """Verify a ground truth without variance raises ValueError, since the correlation is undefined."""
    _, prediction = truth_and_prediction

    with pytest.raises(ValueError, match="variance"):
        zero_lag_correlation_with_truth(np.zeros((12, 3)), prediction)


def test_correlation_with_truth_rejects_matrices_of_different_shapes(message_numbers):
    """Verify shapes (12, 3) and (12, 2) raise ValueError naming both."""
    with pytest.raises(ValueError) as error:
        zero_lag_correlation_with_truth(np.ones((12, 3)), np.ones((12, 2)))
    assert {12, 3, 2} <= message_numbers(error.value)
