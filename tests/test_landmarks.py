"""
Tests of ``facet.au_detection.landmarks``.

Covers LandmarkAnalyzer (landmark extraction, AU displacement, acceleration,
regional displacement, asymmetry, correlation with AU activation), the
active-inactive ratio, the inverse affine transform, the within-face
displacement matrix and the peak-frame displacement. Each expected value follows by hand from the constructed
landmark sequence.
"""

import re
import warnings

import numpy as np
import pytest

from facet.au_detection.detectors import AUResult
from facet.au_detection.landmarks import (
    AU_LANDMARK_MAPPING,
    FACIAL_REGIONS,
    LandmarkAnalyzer,
    _inverse_affine_cpu,
    compute_active_inactive_ratio,
    compute_peak_frame_displacement,
    compute_pose_corrected_displacement,
    compute_within_face_displacement,
    inverse_affine_transform,
)

N_FRAMES = 4
UNMAPPED_AU = 28


@pytest.fixture
def analyzer():
    """Return a LandmarkAnalyzer with default settings."""
    return LandmarkAnalyzer()


def _face(seed=5):
    """Return 68 landmarks at reproducible positions."""
    return np.random.default_rng(seed).uniform(0, 200, size=(68, 2))


def _shifted_sequence(indices, step):
    """Return frames in which ``indices`` move by ``frame * step`` and the rest stay put."""
    face = _face()
    frames = []
    for frame in range(N_FRAMES):
        moved = face.copy()
        moved[indices] += frame * np.asarray(step, dtype=float)
        frames.append(moved)
    return np.stack(frames)


def _results(sequence, missing=()):
    """Return one AUResult per frame of ``sequence``, with no landmarks on the frames in ``missing``."""
    return [
        AUResult(landmarks=None if frame in missing else landmarks, frame_id=frame)
        for frame, landmarks in enumerate(sequence)
    ]


# ---------------------------------------------------------------------------
# LandmarkAnalyzer: landmark extraction and AU displacement
# ---------------------------------------------------------------------------


def test_displacement_is_the_second_set_minus_the_first(analyzer):
    """Verify compute_displacement returns per-landmark t1 - t0 vectors."""
    t0, t1 = _face(1), _face(2)

    displacement = analyzer.compute_displacement(t0, t1)

    assert displacement.shape == (68, 2)
    np.testing.assert_allclose(displacement, t1 - t0)


def test_au_displacement_is_measured_from_the_reference_frame(analyzer):
    """Verify vectors, magnitude, direction, velocity, acceleration and the AU summary.

    The AU's landmarks move steadily by (3, 4) per frame, so the magnitude
    grows by 5 per frame, the velocity is 5 and the acceleration 0; the
    summary uses the AU's landmarks only.
    """
    indices = AU_LANDMARK_MAPPING[12]
    sequence = _shifted_sequence(indices, (3.0, 4.0))

    result = analyzer.compute_au_displacement(_results(sequence), au_id=12)

    np.testing.assert_allclose(result.displacement_vectors, sequence - sequence[0])
    expected_magnitude = np.zeros((N_FRAMES, 68))
    expected_magnitude[:, indices] = 5.0 * np.arange(N_FRAMES)[:, np.newaxis]
    np.testing.assert_allclose(result.magnitude, expected_magnitude)
    np.testing.assert_allclose(result.direction[1:, indices], np.arctan2(4.0, 3.0))
    np.testing.assert_allclose(result.velocity[:, indices], 5.0)
    np.testing.assert_allclose(result.velocity[:, [0, 1, 2]], 0.0)
    np.testing.assert_allclose(result.acceleration, 0.0, atol=1e-12)
    magnitudes = 5.0 * np.arange(N_FRAMES)
    assert result.au_region_summary == {
        12: pytest.approx(
            {
                "mean_displacement": magnitudes.mean(),
                "max_displacement": magnitudes.max(),
                "std_displacement": magnitudes.std(),
                "mean_velocity": 5.0,
                "max_velocity": 5.0,
            }
        )
    }


def test_au_displacement_reference_frame_defaults_to_the_analyzers():
    """Verify the frame given at construction is the default and an explicit frame replaces it."""
    sequence = _shifted_sequence(AU_LANDMARK_MAPPING[12], (3.0, 4.0))
    analyzer = LandmarkAnalyzer(reference_frame=3)

    default = analyzer.compute_au_displacement(_results(sequence), au_id=12)
    explicit = analyzer.compute_au_displacement(_results(sequence), au_id=12, reference_frame=2)

    np.testing.assert_allclose(default.displacement_vectors, sequence - sequence[3])
    np.testing.assert_allclose(explicit.displacement_vectors, sequence - sequence[2])


def test_extract_landmarks_leaves_a_missing_frame_nan_or_fills_it(analyzer):
    """Verify extract_landmarks keeps one row per result and fills frames without landmarks.

    The landmarks have 98 points, so a frame without landmarks takes the
    detector's point count. Without ``fill_missing`` such a frame is NaN;
    with it, the frame copies the previous frame with landmarks, and a
    leading frame without landmarks stays NaN.
    """
    points = np.random.default_rng(3).uniform(0, 200, size=(N_FRAMES, 98, 2))
    results = _results(points, missing={0, 2})

    landmarks = analyzer.extract_landmarks(results)
    filled = analyzer.extract_landmarks(results, fill_missing=True)

    assert landmarks.shape == (N_FRAMES, 98, 2)
    assert np.isnan(landmarks[[0, 2]]).all()
    np.testing.assert_allclose(landmarks[[1, 3]], points[[1, 3]])
    assert np.isnan(filled[0]).all()
    np.testing.assert_allclose(filled[2], points[1])
    np.testing.assert_allclose(filled[[1, 3]], points[[1, 3]])


def test_results_without_any_landmarks_raise(analyzer):
    """Verify results carrying no landmarks, or no results, raise ValueError."""
    with pytest.raises(ValueError, match="no landmarks"):
        analyzer.extract_landmarks([AUResult(), AUResult()])
    with pytest.raises(ValueError, match="No landmarks"):
        analyzer.compute_au_displacement([], au_id=12)


def test_au_displacement_summary_skips_a_frame_without_landmarks(analyzer):
    """Verify the missing frame's magnitude is NaN and the summary uses the other frames."""
    sequence = _shifted_sequence(AU_LANDMARK_MAPPING[12], (3.0, 4.0))

    result = analyzer.compute_au_displacement(_results(sequence, missing={2}), au_id=12)

    assert np.isnan(result.magnitude[2]).all()
    present = np.array([0.0, 5.0, 15.0])
    assert result.au_region_summary[12] == pytest.approx(
        {
            "mean_displacement": present.mean(),
            "max_displacement": present.max(),
            "std_displacement": present.std(),
            "mean_velocity": 5.0,
            "max_velocity": 5.0,
        }
    )


def test_a_reference_frame_without_landmarks_raises(analyzer):
    """Verify displacement from a frame with no landmarks raises ValueError naming the frame."""
    sequence = _shifted_sequence(AU_LANDMARK_MAPPING[12], (3.0, 4.0))

    with pytest.raises(ValueError, match="reference frame 1"):
        analyzer.compute_au_displacement(_results(sequence, missing={1}), au_id=12, reference_frame=1)


def test_au_displacement_of_fewer_than_two_frames_raises(analyzer, message_numbers):
    """Verify a single frame raises ValueError naming the frame count."""
    sequence = _shifted_sequence(AU_LANDMARK_MAPPING[12], (3.0, 4.0))

    with pytest.raises(ValueError, match="frame") as raised:
        analyzer.compute_au_displacement(_results(sequence[:1]), au_id=12)

    assert 1 in message_numbers(raised.value)


def test_a_negative_reference_frame_raises(analyzer):
    """Verify AU and regional displacement raise ValueError naming a negative reference frame."""
    sequence = _shifted_sequence(AU_LANDMARK_MAPPING[12], (3.0, 4.0))

    with pytest.raises(ValueError) as au_raised:
        analyzer.compute_au_displacement(_results(sequence), au_id=12, reference_frame=-2)
    with pytest.raises(ValueError) as region_raised:
        analyzer.compute_regional_displacement(sequence, "nose", reference_frame=-2)

    assert "-2" in str(au_raised.value)
    assert "-2" in str(region_raised.value)


def test_acceleration_is_the_second_derivative_of_the_trajectory(analyzer):
    """Verify x = t**2 gives acceleration 2 inside the sequence and y = 3t gives 0 throughout."""
    times = np.arange(6, dtype=float)
    sequence = np.zeros((6, 68, 2))
    sequence[:, :, 0] = (times**2)[:, np.newaxis]
    sequence[:, :, 1] = (3.0 * times)[:, np.newaxis]

    acceleration = analyzer.landmark_acceleration(sequence)

    assert acceleration.shape == sequence.shape
    np.testing.assert_allclose(acceleration[2:4, :, 0], 2.0)
    np.testing.assert_allclose(acceleration[:, :, 1], 0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# LandmarkAnalyzer: regions, AU landmark indices and asymmetry
# ---------------------------------------------------------------------------


def test_regional_displacement_averages_the_regions_magnitudes(analyzer):
    """Verify the mean distance moved by the region's landmarks, from frame 0 or a given frame.

    The jaw moves far more than the nose, and the nose's score holds the
    nose's movement alone.
    """
    sequence = _shifted_sequence(FACIAL_REGIONS["nose"], (3.0, 4.0))
    sequence[:, FACIAL_REGIONS["jaw"], 0] += 100.0 * np.arange(N_FRAMES)[:, np.newaxis]
    frames = np.arange(N_FRAMES)

    from_first = analyzer.compute_regional_displacement(sequence, "nose")
    from_last = analyzer.compute_regional_displacement(sequence, "nose", reference_frame=3)

    assert from_first == pytest.approx(np.mean(5.0 * frames))
    assert from_last == pytest.approx(np.mean(5.0 * np.abs(frames - 3)))


def test_an_unknown_region_raises_and_names_the_known_ones(analyzer):
    """Verify a region name outside FACIAL_REGIONS is rejected with the options."""
    with pytest.raises(ValueError, match="Unknown region: forehead.*nose"):
        analyzer.compute_regional_displacement(_shifted_sequence([0], (1.0, 0.0)), "forehead")


def test_au_landmark_indices_are_a_copy_of_the_mapping(analyzer, monkeypatch):
    """Verify an AU's indices are its mapped landmarks, and editing them leaves the mapping intact.

    The test edits a monkeypatched copy of the entry, which pytest restores
    afterwards.
    """
    expected = list(AU_LANDMARK_MAPPING[12])
    monkeypatch.setitem(AU_LANDMARK_MAPPING, 12, list(expected))

    indices = analyzer.get_au_landmark_indices(12)
    assert indices == expected
    indices.append(0)

    assert AU_LANDMARK_MAPPING[12] == expected
    assert analyzer.get_au_landmark_indices(12) == expected


def test_an_unmapped_au_raises_for_indices_displacement_and_correlation(analyzer):
    """Verify an AU outside the mapping raises a ValueError naming it and the mapped AUs."""
    mapped = re.escape(str(sorted(AU_LANDMARK_MAPPING)))
    message = rf"AU{UNMAPPED_AU} has no landmark mapping.*Mapped AUs are {mapped}"
    results = _results(_shifted_sequence(AU_LANDMARK_MAPPING[12], (3.0, 4.0)))
    for frame, result in enumerate(results):
        result.au_presence[UNMAPPED_AU] = float(frame % 2)

    with pytest.raises(ValueError, match=message):
        analyzer.get_au_landmark_indices(UNMAPPED_AU)
    with pytest.raises(ValueError, match=message):
        analyzer.compute_au_displacement(results, au_id=UNMAPPED_AU)
    with pytest.raises(ValueError, match=message):
        analyzer.correlate_displacement_with_au(results, au_id=UNMAPPED_AU)


# Mirror counterparts in the 68-point model; points on the midline mirror
# onto themselves.
_PAIRS = (
    [(i, 16 - i) for i in range(8)]
    + [(17 + k, 26 - k) for k in range(5)]
    + [(31, 35), (32, 34)]
    + [(36, 45), (37, 44), (38, 43), (39, 42), (40, 47), (41, 46)]
    + [(48, 54), (49, 53), (50, 52), (55, 59), (56, 58), (60, 64), (61, 63), (65, 67)]
)
_MIDLINE = [8, 27, 28, 29, 30, 33, 51, 57, 62, 66]


def _symmetric_face(seed=3, midline_x=100.0):
    """Return 68 landmarks mirror-symmetric about ``x = midline_x``."""
    rng = np.random.default_rng(seed)
    face = np.zeros((68, 2))
    for left, right in _PAIRS:
        offset, y = rng.uniform(5, 60), rng.uniform(0, 120)
        face[left] = (midline_x - offset, y)
        face[right] = (midline_x + offset, y)
    for index in _MIDLINE:
        face[index] = (midline_x, rng.uniform(0, 120))
    return face


def test_asymmetry_compares_each_landmark_with_its_mirror_image(analyzer):
    """Verify a mirror-symmetric face scores zero and raising one brow scores on the brow only."""
    symmetric = analyzer.asymmetry_analysis(_symmetric_face())
    raised_face = _symmetric_face()
    raised_face[22:27, 1] -= 10.0
    raised = analyzer.asymmetry_analysis(raised_face)

    assert symmetric.left_right_asymmetry == pytest.approx(0.0, abs=1e-9)
    assert symmetric.region_asymmetries, "no region was scored"
    for region, value in symmetric.region_asymmetries.items():
        assert value == pytest.approx(0.0, abs=1e-9), region
    assert raised.region_asymmetries["left_eyebrow"] == pytest.approx(10.0)
    assert raised.region_asymmetries["left_eye"] == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# LandmarkAnalyzer.correlate_displacement_with_au
# ---------------------------------------------------------------------------

_AU_VALUES = np.array([0.2, 0.9, 0.4, 0.7, 0.1, 0.8, 0.3, 0.6, 0.5, 1.0])


def _correlation_frames(au_values=_AU_VALUES, missing_au=(), missing_landmarks=(), au_id=12):
    """Build frames whose landmarks drift steadily while ``au_id`` takes ``au_values``.

    Parameters
    ----------
    au_values : sequence of float
        Per-frame value of ``au_id``, used for both presence and intensity.
    missing_au : collection of int
        Frames that do not report ``au_id``.
    missing_landmarks : collection of int
        Frames that carry no landmarks.
    au_id : int
        AU identifier.

    Returns
    -------
    list of AUResult
        One frame per value; every landmark of frame ``i`` sits at ``(i, i)``.
    """
    results = []
    for index, value in enumerate(au_values):
        reported = {} if index in missing_au else {au_id: float(value)}
        landmarks = None if index in missing_landmarks else np.full((68, 2), float(index))
        results.append(
            AUResult(au_presence=dict(reported), au_intensity=dict(reported), landmarks=landmarks, frame_id=index)
        )
    return results


def _complete_frame_correlation(keep):
    """Return the Pearson correlation of ``_AU_VALUES`` with the frame displacement over the frames in ``keep``."""
    keep = np.asarray(sorted(keep))
    displacement = np.sqrt(2.0) * np.arange(len(_AU_VALUES), dtype=float)
    return np.corrcoef(_AU_VALUES[keep], displacement[keep])[0, 1]


def test_correlation_uses_only_frames_complete_in_both_series(analyzer):
    """Verify frames without the AU, with a NaN AU value or without landmarks are left out.

    Presence and intensity carry the same values here, so both give the
    same correlation.
    """
    values = _AU_VALUES.copy()
    values[3] = np.nan
    results = _correlation_frames(au_values=values, missing_au={7}, missing_landmarks={5})
    expected = _complete_frame_correlation(set(range(10)) - {3, 5, 7})

    presence = analyzer.correlate_displacement_with_au(results, au_id=12)
    intensity = analyzer.correlate_displacement_with_au(results, au_id=12, use_intensity=True)

    assert presence == pytest.approx(expected)
    assert intensity == pytest.approx(expected)


def test_correlation_over_three_complete_frames_is_defined(analyzer):
    """Verify three complete frames are enough for a correlation."""
    results = _correlation_frames(au_values=_AU_VALUES[:4], missing_landmarks={2})

    correlation = analyzer.correlate_displacement_with_au(results, au_id=12)

    assert correlation == pytest.approx(_complete_frame_correlation({0, 1, 3}))


def test_correlation_over_fewer_than_three_complete_frames_raises(analyzer):
    """Verify two complete frames raise ValueError.

    Frame 1 lacks the AU and frame 2 its landmarks, which leaves frames 0
    and 3.
    """
    results = _correlation_frames(au_values=_AU_VALUES[:4], missing_au={1}, missing_landmarks={2})

    with pytest.raises(ValueError, match="frames"):
        analyzer.correlate_displacement_with_au(results, au_id=12)


def test_correlation_with_a_motionless_sequence_raises(analyzer):
    """Verify a constant displacement raises a no-variance ValueError."""
    results = [
        AUResult(au_presence={12: float(index % 2)}, landmarks=np.zeros((68, 2)), frame_id=index)
        for index in range(10)
    ]

    with pytest.raises(ValueError, match="no variance"):
        analyzer.correlate_displacement_with_au(results, au_id=12)


def test_correlation_of_no_frames_raises(analyzer):
    """Verify an empty result list raises a ValueError that says there are no frames."""
    with pytest.raises(ValueError, match="no frames"):
        analyzer.correlate_displacement_with_au([], au_id=12)


def test_correlation_with_an_au_no_frame_reports_raises(analyzer):
    """Verify an AU absent from every frame raises a ValueError naming it and saying no frame reports it."""
    results = _correlation_frames(au_id=1)

    with pytest.raises(ValueError) as excinfo:
        analyzer.correlate_displacement_with_au(results, au_id=12)

    assert "12" in str(excinfo.value)
    assert "report" in str(excinfo.value).lower()


@pytest.mark.parametrize("reference_frame", [-1, 12], ids=["negative", "past_the_end"])
def test_correlation_from_a_reference_frame_outside_the_sequence_raises(reference_frame):
    """Verify an analyzer reference frame outside the ten frames raises ValueError naming it."""
    analyzer = LandmarkAnalyzer(reference_frame=reference_frame)

    with pytest.raises(ValueError) as raised:
        analyzer.correlate_displacement_with_au(_correlation_frames(), au_id=12)

    assert str(reference_frame) in str(raised.value)


# ---------------------------------------------------------------------------
# compute_active_inactive_ratio
# ---------------------------------------------------------------------------


def test_active_inactive_ratio_compares_the_aus_landmarks_with_the_rest():
    """Verify a ratio above 1 when the AU's landmarks move most, with a matching percent."""
    rng = np.random.default_rng(0)
    displacement = np.abs(rng.normal(size=(68, 60))) + 0.1
    displacement[AU_LANDMARK_MAPPING[1], :] += 5.0

    result = compute_active_inactive_ratio(displacement, au_id=1)

    assert result["ratio"] > 1.0
    assert result["percent_ratio"] == pytest.approx(result["ratio"] * 100.0)
    assert set(result) >= {"mean_active", "mean_inactive", "ratio", "percent_ratio"}


def test_active_inactive_ratio_raises_without_inactive_displacement():
    """Verify a zero mean over the landmarks outside the AU raises ValueError."""
    displacement = np.zeros((68, 60))
    displacement[AU_LANDMARK_MAPPING[1], :] = 3.0

    with pytest.raises(ValueError, match="no displacement"):
        compute_active_inactive_ratio(displacement, au_id=1)


def test_active_inactive_ratio_raises_for_an_unmapped_au():
    """Verify an AU with no landmark mapping raises ValueError."""
    with pytest.raises(ValueError, match="no landmark mapping"):
        compute_active_inactive_ratio(np.ones((68, 60)), au_id=999)


@pytest.mark.parametrize("shape", [(60, 68), (51, 60)], ids=["frames_first", "51_landmarks"])
def test_active_inactive_ratio_raises_unless_the_68_landmarks_are_on_the_first_axis(shape):
    """Verify the default mapping refuses data without 68 rows of landmarks, naming the shape it got.

    The message also names the (68, n_frames) or (68,) layout the default
    68-point mapping expects.
    """
    with pytest.raises(ValueError, match=re.escape(str(shape))) as raised:
        compute_active_inactive_ratio(np.ones(shape), au_id=1)

    assert "(68," in str(raised.value)


def test_active_inactive_ratio_checks_a_custom_mapping_against_the_rows(message_numbers):
    """Verify a custom mapping is read against the rows given, raising for an index past them.

    With 10 landmark rows, index 9 is accepted and index 12 raises
    ValueError naming 12.
    """
    displacement = np.ones((10, 5))
    displacement[9] = 3.0

    assert compute_active_inactive_ratio(displacement, au_id=1, au_landmark_mapping={1: [9]})["ratio"] == 3.0
    with pytest.raises(ValueError) as raised:
        compute_active_inactive_ratio(displacement, au_id=1, au_landmark_mapping={1: [3, 12]})

    assert 12 in message_numbers(raised.value)


# ---------------------------------------------------------------------------
# inverse_affine_transform and compute_within_face_displacement
# ---------------------------------------------------------------------------


@pytest.fixture
def no_cuda(monkeypatch):
    """Report CUDA as unavailable to PyTorch for one test."""
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.fixture
def pose_inputs():
    """Return landmarks far from the origin with small offsets, and a rotation and translation per frame."""
    rng = np.random.default_rng(0)
    landmarks = 1.0e4 + rng.uniform(0.0, 1.0e-3, size=(3, 5, 3))
    rotation = np.array([[0.1, -0.2, 0.3], [0.0, 0.05, -0.15], [-0.3, 0.2, 0.1]])
    translation = np.array([[1.0e4, 1.0e4, 1.0e4], [9.999e3, 1.0e4, 1.0001e4], [1.0e4, 9.9995e3, 1.0e4]])
    return landmarks, rotation, translation


def _openface_rotation(angles):
    """Return OpenFace's rotation matrix of Euler angles (Rx, Ry, Rz), R = Rx @ Ry @ Rz.

    The entries are those of ``Euler2RotationMatrix`` in OpenFace's
    ``RotationHelpers.h``.
    """
    s1, s2, s3 = np.sin(angles)
    c1, c2, c3 = np.cos(angles)
    return np.array(
        [
            [c2 * c3, -c2 * s3, s2],
            [c1 * s3 + c3 * s1 * s2, c1 * c3 - s1 * s2 * s3, -c2 * s1],
            [s1 * s3 - c1 * c3 * s2, c3 * s1 + c1 * s2 * s3, c1 * c2],
        ]
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_inverse_affine_transform_undoes_openfaces_head_pose(device, pose_inputs):
    """Verify landmarks rotated and translated by an OpenFace pose come back to their head-centred positions.

    OpenFace reports the head pose as the angles of R = Rx @ Ry @ Rz and a
    translation t. A head-centred landmark x lies at R @ x + t in camera space.
    """
    if device == "cuda":
        pytest.importorskip("torch")
    head = np.random.default_rng(1).uniform(-50.0, 50.0, size=(3, 5, 3))
    _, rotation, translation = pose_inputs
    camera = np.stack(
        [head[frame] @ _openface_rotation(rotation[frame]).T + translation[frame] for frame in range(3)]
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        corrected = inverse_affine_transform(camera, rotation, translation, device=device)

    np.testing.assert_allclose(corrected, head, rtol=0, atol=1e-9)


def test_the_pytorch_route_without_cuda_warns_and_computes_in_float64(no_cuda, pose_inputs):
    """Verify ``device="cuda"`` with no CUDA device warns about the CPU and matches NumPy in float64."""
    with pytest.warns(UserWarning, match="CPU"):
        corrected = inverse_affine_transform(*pose_inputs, device="cuda")

    assert corrected.dtype == np.float64
    np.testing.assert_allclose(corrected, _inverse_affine_cpu(*pose_inputs), rtol=0, atol=1e-9)


def test_within_face_displacement_is_measured_from_the_reference_frame():
    """Verify the (n_frames, 51) matrix of landmarks 17-67 and its scaling by the global mean.

    Without head motion, each entry is the distance of a within-face
    landmark from its reference-frame position. Mean scaling divides that
    matrix by its global mean, leaving it non-negative with a mean of 1.
    """
    n_frames, reference = 10, 2
    landmarks = np.random.default_rng(7).normal(size=(n_frames, 68, 3))
    rotation = np.zeros((n_frames, 3))
    translation = np.zeros((n_frames, 3))
    expected = np.linalg.norm(landmarks[:, 17:68] - landmarks[reference, 17:68], axis=-1)

    raw = compute_within_face_displacement(
        landmarks, rotation, translation, reference_frame=reference, mean_scale=False
    )
    scaled = compute_within_face_displacement(landmarks, rotation, translation, reference_frame=reference)

    assert raw.shape == (n_frames, 51)
    np.testing.assert_allclose(raw, expected, atol=1e-10)
    np.testing.assert_allclose(raw[reference], 0.0, atol=1e-10)
    np.testing.assert_allclose(scaled, expected / expected.mean(), atol=1e-10)
    assert scaled.mean() == pytest.approx(1.0, abs=1e-10)
    assert np.all(scaled >= 0)


def test_within_face_displacement_keeps_a_lost_frame_nan_and_scales_by_the_reported_mean():
    """Verify a lost frame stays NaN and mean scaling divides by the mean over the other frames.

    Frame 4 has NaN landmarks and pose. Its row is NaN in the raw and the
    scaled matrix, the other rows hold their distances from the reference
    frame, and the scaled matrix has a mean of 1 over the frames with values.
    """
    n_frames, lost = 10, 4
    landmarks = np.random.default_rng(8).normal(size=(n_frames, 68, 3))
    rotation = np.zeros((n_frames, 3))
    translation = np.zeros((n_frames, 3))
    landmarks[lost], rotation[lost], translation[lost] = np.nan, np.nan, np.nan
    kept = np.delete(np.arange(n_frames), lost)
    expected = np.linalg.norm(landmarks[kept, 17:68] - landmarks[0, 17:68], axis=-1)

    raw = compute_within_face_displacement(landmarks, rotation, translation, mean_scale=False)
    scaled = compute_within_face_displacement(landmarks, rotation, translation)

    assert np.isnan(raw[lost]).all()
    assert np.isnan(scaled[lost]).all()
    np.testing.assert_allclose(raw[kept], expected, atol=1e-10)
    np.testing.assert_allclose(scaled[kept], expected / expected.mean(), atol=1e-10)
    assert np.nanmean(scaled) == pytest.approx(1.0, abs=1e-10)


def test_within_face_displacement_from_a_lost_reference_frame_raises(message_numbers):
    """Verify a reference frame with NaN landmarks and pose raises ValueError naming the frame."""
    n_frames, reference = 10, 7
    landmarks = np.random.default_rng(9).normal(size=(n_frames, 68, 3))
    rotation = np.zeros((n_frames, 3))
    translation = np.zeros((n_frames, 3))
    landmarks[reference], rotation[reference], translation[reference] = np.nan, np.nan, np.nan

    with pytest.raises(ValueError) as raised:
        compute_within_face_displacement(landmarks, rotation, translation, reference_frame=reference)

    assert reference in message_numbers(raised.value)


@pytest.mark.parametrize(
    "displacement",
    [compute_pose_corrected_displacement, compute_within_face_displacement],
    ids=["pose_corrected", "within_face"],
)
@pytest.mark.parametrize("reference_frame", [-1, 9], ids=["negative", "past_the_end"])
def test_displacement_from_a_reference_frame_outside_the_sequence_raises(displacement, reference_frame):
    """Verify a reference frame outside the six frames raises ValueError naming it."""
    n_frames = 6
    landmarks = np.random.default_rng(11).normal(size=(n_frames, 68, 3))
    rotation = np.zeros((n_frames, 3))
    translation = np.zeros((n_frames, 3))

    with pytest.raises(ValueError) as raised:
        displacement(landmarks, rotation, translation, reference_frame=reference_frame)

    assert str(reference_frame) in str(raised.value)


# ---------------------------------------------------------------------------
# compute_peak_frame_displacement
# ---------------------------------------------------------------------------


@pytest.fixture
def peaked_displacement():
    """Return a (20, 51) displacement sequence whose frame 6 has the greatest total displacement."""
    displacement = np.random.default_rng(10).uniform(0.0, 1.0, size=(20, 51))
    displacement[6] += 5.0
    return displacement


def test_peak_frames_outside_the_sequence_raise(peaked_displacement, message_numbers):
    """Verify given peak frames outside the 20 frames raise ValueError naming them."""
    with pytest.raises(ValueError) as raised:
        compute_peak_frame_displacement(peaked_displacement, peak_frames=[5, -2, 45])

    assert 45 in message_numbers(raised.value)
    assert "-2" in str(raised.value)


def test_the_peak_search_skips_lost_frames_and_raises_when_every_frame_is_lost(peaked_displacement):
    """Verify the default peak is the frame of greatest total displacement among frames with values.

    Frame 0 is NaN and frame 6 moves most, so the peak is frame 6. A
    sequence of NaN frames only raises ValueError.
    """
    peaked_displacement[0] = np.nan

    result = compute_peak_frame_displacement(peaked_displacement)

    assert result["peak_frames"] == [6]
    np.testing.assert_allclose(result["peak_displacement"], peaked_displacement[[6]])
    assert result["mean_peak_displacement"] == pytest.approx(peaked_displacement[6].mean())
    with pytest.raises(ValueError):
        compute_peak_frame_displacement(np.full((20, 51), np.nan))
