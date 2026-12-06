"""Tests for the high-level AU detection API.

Covers ``_create_detector``, ``_apply_config_overrides``,
``detect_aus_from_video``, ``detect_aus_from_images`` and
``analyze_temporal_dynamics`` in ``facet.au_detection.api``.
"""

import json
import re

import cv2
import numpy as np
import pytest
from scipy import stats
from scipy.io import loadmat

from facet.au_detection.api import (
    _apply_config_overrides,
    _create_detector,
    _synchrony,
    analyze_temporal_dynamics,
    detect_aus_from_images,
    detect_aus_from_video,
    reports_intensity,
)
from facet.au_detection.config import DetectorConfig
from facet.au_detection.temporal import TemporalAUAnalyzer
from facet.au_detection.detectors import (
    AFARMatlabDetector,
    AUResult,
    OpenFace2Detector,
    OpenFace3Detector,
    PyAFARDetector,
    PyFeatDetector,
)


def _make_results(sequences):
    """Build AUResult frames from a mapping of AU id to per-frame values.

    Parameters
    ----------
    sequences : dict of {int: sequence of float}
        Per-AU value sequences, all of the same length.

    Returns
    -------
    list of AUResult
        One AUResult per frame, presence and intensity set alike.
    """
    lengths = {len(v) for v in sequences.values()}
    assert len(lengths) == 1, "all sequences must share one length"
    return [
        AUResult(
            au_presence={au: float(v[i]) for au, v in sequences.items()},
            au_intensity={au: float(v[i]) for au, v in sequences.items()},
            frame_id=i,
        )
        for i in range(lengths.pop())
    ]


@pytest.fixture
def pulsed_results():
    """Return two AUs over 40 frames, each with one square activation."""
    au6 = np.concatenate([np.zeros(5), np.ones(12), np.zeros(23)])
    au12 = np.concatenate([np.zeros(9), np.ones(12), np.zeros(19)])
    return _make_results({6: au6, 12: au12})


@pytest.fixture
def noisy_results():
    """Return two uncorrelated AUs over 40 frames."""
    rng = np.random.default_rng(31)
    return _make_results({6: rng.random(40), 12: rng.random(40)})


# ---------------------------------------------------------------------------
# _create_detector
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "names,expected",
    [
        (("openface", "openface2"), OpenFace2Detector),
        (("OpenFace3",), OpenFace3Detector),
        (("pyafar",), PyAFARDetector),
        (("pyfeat",), PyFeatDetector),
        (("afar_matlab", "AFAR_Matlab"), AFARMatlabDetector),
    ],
)
def test_create_detector_maps_each_name(tmp_path, names, expected):
    """Verify every documented detector name maps to its class, matched case-insensitively.

    The OpenFace 2.x detector is given an output directory under tmp_path.
    """
    config = None
    if expected is OpenFace2Detector:
        config = DetectorConfig(model_name="openface2", extra_params={"output_dir": str(tmp_path / "openface2")})
    for name in names:
        assert isinstance(_create_detector(name, config), expected), name


def test_create_detector_rejects_unknown_names():
    """Verify an unrecognized name, including those of detectors facet does not implement, raises ValueError."""
    for name in ("afar", "jaar", "not-a-detector"):
        with pytest.raises(ValueError, match="Unknown detector"):
            _create_detector(name, None)


# ---------------------------------------------------------------------------
# _apply_config_overrides
# ---------------------------------------------------------------------------


def test_apply_config_overrides_replaces_fields_and_merges_extra_params():
    """Verify field overrides apply to the config passed in, and extra_params overrides merge into its entries.

    An override replaces an existing extra_params entry of the same name.
    """
    config = DetectorConfig(model_name="probe", intensity_threshold=0.5, extra_params={"keep": 1, "shared": 1})
    detector = _create_detector("pyfeat", config)

    _apply_config_overrides(
        detector, {"intensity_threshold": 0.9}, extra_params_overrides={"added": 2, "shared": 99}
    )

    assert detector.config.intensity_threshold == pytest.approx(0.9)
    assert detector.config.extra_params == {"keep": 1, "shared": 99, "added": 2}


def test_apply_config_overrides_with_nothing_to_apply():
    """Verify empty overrides leave the config untouched."""
    detector = _create_detector("pyfeat", DetectorConfig(model_name="probe", intensity_threshold=0.5))
    before = detector.config
    _apply_config_overrides(detector, {}, None)
    assert detector.config == before


# ---------------------------------------------------------------------------
# analyze_temporal_dynamics - structure
# ---------------------------------------------------------------------------


def test_analyze_reports_every_documented_section(monkeypatch, pulsed_results, tmp_path):
    """Verify the analysis of two pulsed AUs.

    It carries all five sections, a pattern and the onset frame for each AU,
    and synchrony; it runs no cross-correlation unless asked and, run from
    tmp_path, writes no file there without a save_path.
    """
    monkeypatch.chdir(tmp_path)
    analysis = analyze_temporal_dynamics(pulsed_results, smoothing_sigma=0.0)

    assert set(analysis) == {"onset_offset", "apexes", "correlations", "patterns", "synchrony"}
    assert set(analysis["patterns"]) == {6, 12}
    assert analysis["onset_offset"][6].onset_frames == [5]
    assert analysis["onset_offset"][12].onset_frames == [9]
    assert analysis["synchrony"] is not None
    assert "global_synchrony" in analysis["synchrony"]
    assert analysis["correlations"] == []
    assert list(tmp_path.iterdir()) == []


def test_analyze_omits_synchrony_when_only_one_au_varies():
    """Verify no synchrony is reported, with a warning saying why, when nothing can be correlated.

    The flat AU has no onset and is classified per-AU.
    """
    results = _make_results(
        {
            6: np.concatenate([np.zeros(5), np.ones(12), np.zeros(23)]),
            12: np.zeros(40),
        }
    )

    with pytest.warns(UserWarning, match="vary"):
        analysis = analyze_temporal_dynamics(results, smoothing_sigma=0.0)

    assert analysis["synchrony"] is None
    assert 6 in analysis["onset_offset"]
    assert 12 not in analysis["onset_offset"]
    assert 12 in analysis["patterns"], "the flat AU is classified per-AU"


def test_analyze_omits_synchrony_for_a_clip_shorter_than_the_window():
    """Verify a sequence shorter than the window reports synchrony as None and warns why.

    The local window defaults to 10 frames, and a window longer than the sequence
    leaves local synchrony undefined everywhere.
    """
    results = _make_results({6: np.array([0.0, 1.0, 1.0, 0.0]), 12: np.array([0.0, 0.0, 1.0, 1.0])})

    with pytest.warns(UserWarning, match="window"):
        analysis = analyze_temporal_dynamics(results, smoothing_sigma=0.0)
    assert analysis["synchrony"] is None


def test_synchrony_counts_an_au_that_varies_around_a_missing_frame():
    """Verify synchrony is computed over the AUs that vary, judged with NaN frames ignored.

    A frame in which the detector lost the face carries NaN, and the spread of
    the remaining frames decides whether the AU varies; a flat AU stays out.
    ``temporal_synchrony`` raises for a constant AU, whose correlation is
    undefined; the selection runs before it.
    """
    au6 = np.concatenate([np.zeros(5), np.ones(12), np.zeros(23)])
    au12 = np.concatenate([np.zeros(9), np.ones(12), np.zeros(19)])
    au25 = np.zeros(40)
    for sequence in (au6, au12, au25):
        sequence[30] = np.nan
    results = _make_results({6: au6, 12: au12, 25: au25})

    synchrony = _synchrony(TemporalAUAnalyzer(smoothing_sigma=0.0), results, [6, 12, 25])

    assert synchrony is not None
    assert synchrony["n_pairs"] == 1


def test_analyze_correlates_aus_over_the_frames_both_report():
    """Verify AUs with NaN frames take part in synchrony and correlation over the frames both report.

    Each AU varies over the frames it reports and misses frames the other
    reports. Synchrony holds only finite values, its global value and the
    lag-zero cross-correlation are the Pearson correlation over the shared
    frames, and no lag of the correlation is NaN.
    """
    rng = np.random.default_rng(33)
    au6, au12 = rng.random(40), rng.random(40)
    au6[[3, 17]] = np.nan
    au12[[8, 30, 31]] = np.nan
    shared = ~np.isnan(au6) & ~np.isnan(au12)
    expected = stats.pearsonr(au6[shared], au12[shared])[0]

    analysis = analyze_temporal_dynamics(_make_results({6: au6, 12: au12}), analyze_all=True, smoothing_sigma=0.0)

    synchrony = analysis["synchrony"]
    correlation = analysis["correlations"][0]
    assert synchrony["n_pairs"] == 1
    assert all(np.isfinite(value) for value in synchrony.values())
    assert synchrony["global_synchrony"] == pytest.approx(expected)
    assert np.isfinite(correlation.correlation).all()
    assert correlation.correlation[correlation.lags == 0][0] == pytest.approx(expected)


def test_apexes_are_searched_only_for_aus_with_an_intensity():
    """Verify a presence-only AU gets activations and no apex entry, and an AU with an intensity gets apexes.

    AU 12 reports an intensity in frames 5-25 and peaks at frame 15. AU 28
    reports presence alone, as OpenFace 2.x does, and is analyzed without
    raising.
    """
    frames = np.arange(40)
    presence12 = ((frames >= 10) & (frames <= 20)).astype(float)
    presence28 = ((frames >= 5) & (frames <= 16)).astype(float)
    intensity12 = np.maximum(0.0, 3.0 - 0.5 * np.abs(frames - 15))
    results = [
        AUResult(
            au_presence={12: presence12[i], 28: presence28[i]},
            au_intensity={12: intensity12[i]} if 5 <= i <= 25 else {},
            frame_id=i,
        )
        for i in range(40)
    ]

    analysis = analyze_temporal_dynamics(results, smoothing_sigma=0.0)

    assert reports_intensity(results, 12) is True
    assert reports_intensity(results, 28) is False
    assert set(analysis["apexes"]) == {12}
    assert analysis["apexes"][12] == [(15, 3.0)]
    assert analysis["onset_offset"][28].onset_frames == [5]


def test_velocities_come_from_intensity_for_an_au_that_reports_one():
    """Verify onset and offset velocities and the velocity profile use intensity where an AU reports one.

    AU 12 is present in frames 10-20 and reports an intensity of three times
    its presence, so its activation runs from frame 10 to frame 21, as
    presence gives it, with velocities of 1.5 and -1.5 from the intensity
    sequence. AU 28 reports presence alone, present in frames 5-16, and
    keeps its presence velocities of 0.5 and -0.5. Each result and pattern
    records the signal its velocities come from in ``velocity_signal``.
    """
    frames = np.arange(40)
    presence12 = ((frames >= 10) & (frames <= 20)).astype(float)
    presence28 = ((frames >= 5) & (frames <= 16)).astype(float)
    results = [
        AUResult(
            au_presence={12: presence12[i], 28: presence28[i]},
            au_intensity={12: 3.0 * presence12[i]},
            frame_id=i,
        )
        for i in range(40)
    ]

    analysis = analyze_temporal_dynamics(results, smoothing_sigma=0.0)

    expected = {12: ("intensity", 10, 21, 1.5, 0.75), 28: ("presence", 5, 17, 0.5, 0.25)}
    for au_id, (signal, onset, offset, speed, acceleration) in expected.items():
        dynamics = analysis["onset_offset"][au_id]
        pattern = analysis["patterns"][au_id]
        assert (dynamics.onset_frames, dynamics.offset_frames) == ([onset], [offset]), au_id
        assert dynamics.onset_velocities == pytest.approx([speed]), au_id
        assert dynamics.offset_velocities == pytest.approx([-speed]), au_id
        assert dynamics.velocity_signal == signal, au_id
        assert pattern.velocity_signal == signal, au_id
        assert pattern.velocity_profile == pytest.approx(
            {
                "mean_onset_velocity": speed,
                "mean_offset_velocity": -speed,
                "max_velocity": speed,
                "max_acceleration": acceleration,
            }
        ), au_id


def test_analyze_leaves_out_an_au_without_values_unless_it_is_requested(tmp_path):
    """Verify an AU at NaN in every frame is left out with a warning naming it, and raises when requested.

    AU 6 and AU 12 vary and AU 25 has no value in any frame. Every analysis
    that picks its AUs itself, analyze_all among them, covers AU 6 and AU 12,
    and the saved report lists those two. A pair naming AU 25 raises.
    """
    rng = np.random.default_rng(34)
    results = _make_results({6: rng.random(40), 12: rng.random(40), 25: np.full(40, np.nan)})
    target = tmp_path / "report.json"

    with pytest.warns(UserWarning, match=r"AU ?25\b"):
        analysis = analyze_temporal_dynamics(results, analyze_all=True, save_path=target, smoothing_sigma=0.0)

    assert set(analysis["patterns"]) == {6, 12}
    assert [(c.au1_id, c.au2_id) for c in analysis["correlations"]] == [(6, 12)]
    assert analysis["synchrony"]["n_pairs"] == 1
    assert json.loads(target.read_text())["analyzed_aus"] == [6, 12]
    with pytest.raises(ValueError, match=r"AU 25\b"):
        analyze_temporal_dynamics(results, au_pairs=[(6, 25)], smoothing_sigma=0.0)


def test_synchrony_leaves_out_an_au_constant_around_missing_frames():
    """Verify an AU constant at 0.3 with NaN frames is left out of synchrony with the default smoothing.

    AU 6 and AU 12 vary over 60 frames; AU 25 holds 0.3 in every frame it
    reports, so smoothing must keep it constant and only the AU 6 and AU 12
    pair contributes.
    """
    rng = np.random.default_rng(35)
    au25 = np.full(60, 0.3)
    au25[[5, 17, 18, 40]] = np.nan
    results = _make_results({6: rng.random(60), 12: rng.random(60), 25: au25})

    analysis = analyze_temporal_dynamics(results)

    assert analysis["synchrony"]["n_pairs"] == 1


def test_analyze_passes_kwargs_to_the_analyzer():
    """Verify analyzer keyword arguments change the detected activations.

    A min_duration longer than the pulse suppresses it.
    """
    results = _make_results({6: np.concatenate([np.zeros(5), np.ones(6), np.zeros(29)])})
    permissive = analyze_temporal_dynamics(results, smoothing_sigma=0.0, min_duration=3)
    strict = analyze_temporal_dynamics(results, smoothing_sigma=0.0, min_duration=30)
    assert permissive["onset_offset"]
    assert not strict["onset_offset"]


# ---------------------------------------------------------------------------
# analyze_temporal_dynamics - cross-correlation
# ---------------------------------------------------------------------------


def test_analyze_correlates_requested_pairs(noisy_results):
    """Verify one correlation result is returned per requested pair."""
    analysis = analyze_temporal_dynamics(noisy_results, au_pairs=[(6, 12)], smoothing_sigma=0.0)
    assert len(analysis["correlations"]) == 1
    assert analysis["correlations"][0].au1_id == 6
    assert analysis["correlations"][0].au2_id == 12


def test_analyze_all_correlates_every_pair(noisy_results):
    """Verify analyze_all produces one result per unordered AU pair."""
    analysis = analyze_temporal_dynamics(noisy_results, analyze_all=True, smoothing_sigma=0.0)
    assert len(analysis["correlations"]) == 1


def test_analyze_propagates_degenerate_correlation_errors(noisy_results):
    """Verify a requested pair with an AU no frame reports raises ValueError naming it."""
    with pytest.raises(ValueError, match=r"AU 99\b"):
        analyze_temporal_dynamics(noisy_results, au_pairs=[(6, 99)], smoothing_sigma=0.0)


def test_analyze_all_aborts_on_a_flat_au():
    """Verify the all-pairs sweep raises when an AU never fires.

    ``all_aus`` is built from the presence keys, so an AU present as a key
    but flat across the sequence reaches cross-correlation and is undefined
    there.
    """
    rng = np.random.default_rng(32)
    results = _make_results({6: rng.random(40), 12: np.zeros(40)})
    with pytest.raises(ValueError, match="zero variance"):
        analyze_temporal_dynamics(results, analyze_all=True, smoothing_sigma=0.0)


# ---------------------------------------------------------------------------
# analyze_temporal_dynamics - report file
# ---------------------------------------------------------------------------


def test_analyze_saves_a_json_report(pulsed_results, tmp_path):
    """Verify the saved report carries the documented summary keys and reduces each AU to counts and durations.

    The report's parent directory is created when absent.
    """
    target = tmp_path / "nested" / "deeper" / "report.json"
    analyze_temporal_dynamics(pulsed_results, save_path=target, smoothing_sigma=0.0)
    report = json.loads(target.read_text())

    assert set(report) == {"n_frames", "analyzed_aus", "onset_offset", "apexes", "patterns", "synchrony"}
    assert report["n_frames"] == 40
    assert report["analyzed_aus"] == [6, 12]
    assert report["onset_offset"]["6"]["n_activations"] == 1
    assert report["onset_offset"]["6"]["mean_duration"] == pytest.approx(12.0)


def _raise_on_constant(constant):
    """Fail JSON parsing on a NaN or infinity literal, which strict JSON does not allow."""
    raise ValueError(f"non-standard JSON constant {constant}")


def _nan_synchrony(self, results, au_ids, window_size=10):
    """Return synchrony metrics whose global value is NaN, for any input."""
    return {"global_synchrony": float("nan"), "n_pairs": 1, "n_windows": 3}


def test_analyze_report_writes_nan_as_null(pulsed_results, tmp_path, monkeypatch):
    """Verify a NaN value in the analysis is written as null and the report is strict JSON."""
    monkeypatch.setattr(TemporalAUAnalyzer, "temporal_synchrony", _nan_synchrony)
    target = tmp_path / "report.json"

    analyze_temporal_dynamics(pulsed_results, save_path=target, smoothing_sigma=0.0)
    report = json.loads(target.read_text(), parse_constant=_raise_on_constant)

    assert report["synchrony"] == {"global_synchrony": None, "n_pairs": 1, "n_windows": 3}


# ---------------------------------------------------------------------------
# detect_aus_from_video and detect_aus_from_images - inputs and output files
# ---------------------------------------------------------------------------

N_DETECTED = 3


def _detected_frames(n_frames):
    """Return ``n_frames`` AU12 frames as a detector returns them."""
    return [
        AUResult(au_presence={12: 1.0}, au_intensity={12: 2.0 + i}, frame_id=i, timestamp=i / 30.0)
        for i in range(n_frames)
    ]


class _FakeDetector:
    """Detector stand-in that returns fixed frames without loading a model."""

    def __init__(self):
        """Start initialized, with a configuration of its own."""
        self.config = DetectorConfig(model_name="fake")
        self.is_initialized = True

    def initialize(self):
        """Mark the detector ready."""
        self.is_initialized = True

    def detect_video(self, video_path, start_frame=0, end_frame=None, stride=1):
        """Return ``N_DETECTED`` frames for any video."""
        return _detected_frames(N_DETECTED)

    def detect_batch(self, images):
        """Return one frame per image."""
        return _detected_frames(len(images))


@pytest.fixture
def image_paths(tmp_path):
    """Write three small PNG images and return their paths."""
    paths = []
    for index in range(N_DETECTED):
        path = tmp_path / f"face{index}.png"
        cv2.imwrite(str(path), np.full((16, 16, 3), 40 * index, dtype=np.uint8))
        paths.append(path)
    return paths


def test_detection_refuses_a_config_beside_a_detector_instance(tmp_path):
    """Verify a config passed with a ready detector raises ValueError."""
    with pytest.raises(ValueError, match="config"):
        detect_aus_from_video(
            tmp_path / "clip.mp4", detector=_FakeDetector(), config=DetectorConfig(model_name="x")
        )


def test_video_results_are_written_as_json_for_a_json_path(tmp_path):
    """Verify a ``.json`` output path receives JSON with one entry per frame."""
    target = tmp_path / "aus.json"

    detect_aus_from_video(tmp_path / "clip.mp4", detector=_FakeDetector(), output_path=target)

    frames = json.loads(target.read_text())
    assert [frame["frame_id"] for frame in frames] == list(range(N_DETECTED))


def test_video_results_are_written_as_mat_for_a_mat_path(tmp_path):
    """Verify a ``.mat`` output path receives a MATLAB file holding the results."""
    target = tmp_path / "aus.mat"

    detect_aus_from_video(tmp_path / "clip.mp4", detector=_FakeDetector(), output_path=target)

    assert "results" in loadmat(str(target))


def test_video_results_are_written_as_hdf5_for_an_hdf5_path(tmp_path):
    """Verify an ``.h5`` or ``.hdf5`` output path receives one group per frame."""
    h5py = pytest.importorskip("h5py")

    for suffix in (".h5", ".hdf5"):
        target = tmp_path / f"aus{suffix}"

        detect_aus_from_video(tmp_path / "clip.mp4", detector=_FakeDetector(), output_path=target)

        with h5py.File(target, "r") as handle:
            assert sorted(handle) == [f"frame_{index}" for index in range(N_DETECTED)], suffix


def test_image_results_are_written_as_json_for_a_json_path(image_paths, tmp_path):
    """Verify the image API also writes the format its output suffix names."""
    target = tmp_path / "aus.json"

    detect_aus_from_images(image_paths, detector=_FakeDetector(), output_path=target)

    assert len(json.loads(target.read_text())) == N_DETECTED


class _UnnumberedImageDetector(_FakeDetector):
    """Detector stand-in whose image results carry no frame id, as single-image detection returns them."""

    def detect_batch(self, images):
        """Return one AU12 frame per image, its frame_id None."""
        return [AUResult(au_presence={12: 1.0}, au_intensity={12: 2.0}) for _ in images]


@pytest.mark.parametrize("batch_size", [None, 2])
def test_image_results_are_numbered_by_their_position(image_paths, tmp_path, batch_size):
    """Verify each result and written frame has the image's position in the input list as frame_id, from 0.

    With a batch size of 2 the three images run in two batches, and the
    numbering continues across them.
    """
    target = tmp_path / "aus.json"

    results = detect_aus_from_images(
        image_paths, detector=_UnnumberedImageDetector(), batch_size=batch_size, output_path=target
    )

    assert [result.frame_id for result in results] == list(range(N_DETECTED))
    assert [frame["frame_id"] for frame in json.loads(target.read_text())] == list(range(N_DETECTED))


def test_output_with_an_unknown_suffix_raises(tmp_path):
    """Verify an output suffix no writer handles raises ValueError naming it."""
    for name in ("aus.txt", "aus.xlsx"):
        target = tmp_path / name

        with pytest.raises(ValueError, match=re.escape(target.suffix)):
            detect_aus_from_video(tmp_path / "clip.mp4", detector=_FakeDetector(), output_path=target)
