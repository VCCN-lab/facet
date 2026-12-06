"""
Tests that OpenFace2Detector runs FeatureExtraction and reads its CSV back.

The binary is replaced by a stub that records each command and writes a
CSV the way FeatureExtraction does, named after the input file's stem in
the output directory. Like FeatureExtraction, the stub writes the tracking
columns and the columns of each output flag in its command.
"""

import re
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from facet.au_detection.config import OPENFACE2_CONFIG, DetectorConfig
from facet.au_detection.detectors import OpenFace2Detector

N_FRAMES = 6
INTENSITY_IDS = (1, 12)
PRESENCE_IDS = (1, 12, 28)
LOST_FRAME = 2
TRACKING_COLUMNS = ("frame", "face_id", "timestamp", "confidence", "success")
FLAG_COLUMNS = {
    "-2Dfp": re.compile(r"[xy]_\d+$"),
    "-3Dfp": re.compile(r"[XYZ]_\d+$"),
    "-pose": re.compile(r"pose_"),
    "-aus": re.compile(r"AU\d+_[rc]$"),
}


def _openface_columns(n_frames):
    """Return synthetic FeatureExtraction columns whose values encode frame and position."""
    frames = np.arange(n_frames, dtype=float)
    columns = {
        "frame": frames + 1,
        "face_id": np.zeros(n_frames, dtype=int),
        "timestamp": frames / 30,
        "confidence": 0.9 - frames / 100,
        "success": np.ones(n_frames, dtype=int),
    }
    for i in range(68):
        columns[f"x_{i}"] = frames * 100 + i
        columns[f"y_{i}"] = frames * 100 + i + 0.5
        columns[f"X_{i}"] = frames * 10 + i
        columns[f"Y_{i}"] = frames * 10 + i + 0.25
        columns[f"Z_{i}"] = frames * 10 + i + 0.75
    for offset, axis in enumerate(("Rx", "Ry", "Rz", "Tx", "Ty", "Tz")):
        columns[f"pose_{axis}"] = frames + offset / 10
    for au_id in INTENSITY_IDS:
        columns[f"AU{au_id:02d}_r"] = frames + au_id / 100
    for au_id in PRESENCE_IDS:
        columns[f"AU{au_id:02d}_c"] = (frames + au_id) % 2
    return columns


def _written_columns(columns, command):
    """Return the columns FeatureExtraction writes for ``command``: the tracking columns and its output flags'."""
    patterns = [pattern for flag, pattern in FLAG_COLUMNS.items() if flag in command]
    return {
        name: values
        for name, values in columns.items()
        if name in TRACKING_COLUMNS or any(pattern.match(name) for pattern in patterns)
    }


@pytest.fixture
def binary(monkeypatch, write_video):
    """Replace FeatureExtraction with a stub and return its state.

    ``calls`` records every command, and ``columns`` holds the CSV the stub can write.

    Each CSV holds the tracking columns and the ``columns`` of the output
    flags in the command. ``video`` is an ``N_FRAMES``-frame video at
    ``tmp_path / "clip.avi"``, the same frame count as the CSV.
    ``subprocess.run`` is replaced for the whole process; any other command,
    such as the ``lscpu`` that ``numpy.testing`` runs on import, goes to the
    real function.
    """
    state = SimpleNamespace(calls=[], columns=_openface_columns(N_FRAMES), video=write_video(N_FRAMES))
    real_run = subprocess.run

    def run(command, **kwargs):
        """Answer -help and write a CSV per FeatureExtraction call; pass other commands to subprocess.run."""
        if not isinstance(command, list) or command[0] != "FeatureExtraction":
            return real_run(command, **kwargs)
        state.calls.append(command)
        if "-help" in command:
            return subprocess.CompletedProcess(command, 0, b"", b"")
        stem = Path(command[command.index("-f") + 1]).stem
        out_dir = Path(command[command.index("-out_dir") + 1])
        pd.DataFrame(_written_columns(state.columns, command)).to_csv(out_dir / f"{stem}.csv", index=False)
        return subprocess.CompletedProcess(command, 0, b"", b"")

    monkeypatch.setattr("facet.au_detection.detectors.subprocess.run", run)
    return state


def _detector(tmp_path, **extra_params):
    """Return an OpenFace2Detector pointed at the stub binary and ``tmp_path/out``."""
    params = {**extra_params, "binary_path": "FeatureExtraction", "output_dir": str(tmp_path / "out")}
    return OpenFace2Detector(DetectorConfig(model_name="openface2", extra_params=params))


def _expected(frame):
    """Return the values the stub CSV holds for ``frame``."""
    return {
        "presence": {au_id: float((frame + au_id) % 2) for au_id in PRESENCE_IDS},
        "intensity": {au_id: frame + au_id / 100 for au_id in INTENSITY_IDS},
        "landmarks": np.stack([frame * 100 + np.arange(68), frame * 100 + np.arange(68) + 0.5], axis=-1),
        "head_pose": {"pitch": frame, "yaw": frame + 0.1, "roll": frame + 0.2},
        "translation": np.array([frame + 0.3, frame + 0.4, frame + 0.5]),
        "confidence": 0.9 - frame / 100,
    }


def _assert_frame(result, frame):
    """Check one AUResult against the stub CSV's ``frame``."""
    expected = _expected(frame)
    assert result.au_presence == pytest.approx(expected["presence"])
    assert result.au_intensity == pytest.approx(expected["intensity"])
    np.testing.assert_allclose(result.landmarks, expected["landmarks"])
    assert result.head_pose == pytest.approx(expected["head_pose"])
    assert result.confidence == pytest.approx(expected["confidence"])
    assert result.metadata["detector"] == "openface2"
    assert result.metadata["landmarks_3d"].shape == (68, 3)
    np.testing.assert_allclose(result.metadata["pose_translation"], expected["translation"])


def test_the_video_command_carries_the_default_flags_in_order(tmp_path, binary):
    """Verify a video is run with -2Dfp -3Dfp -pose -aus and no -wild by default."""
    _detector(tmp_path).detect_video(binary.video)

    assert binary.calls[-1] == [
        "FeatureExtraction",
        "-f",
        str(binary.video),
        "-out_dir",
        str(tmp_path / "out"),
        "-2Dfp",
        "-3Dfp",
        "-pose",
        "-aus",
    ]


def _flags(tmp_path, binary, extra_params):
    """Return the flags of the command OpenFace2Detector runs for a video under ``extra_params``."""
    _detector(tmp_path, **extra_params)._run_openface_on_video(tmp_path / "clip.avi")
    return binary.calls[-1][5:]


def test_every_switch_changes_the_command(tmp_path, binary):
    """Verify -wild precedes the output flags, a False switch drops its flag, and each preset switch counts."""
    assert _flags(tmp_path, binary, {"wild": True, "pose": False}) == ["-wild", "-2Dfp", "-3Dfp", "-aus"]

    preset = {key: value for key, value in OPENFACE2_CONFIG.extra_params.items() if isinstance(value, bool)}
    preset_flags = _flags(tmp_path, binary, preset)
    for switch, value in preset.items():
        flipped = _flags(tmp_path, binary, {**preset, switch: not value})
        assert flipped != preset_flags, f"flipping {switch!r} leaves the command unchanged"


def test_an_image_gives_the_first_csv_frame_with_the_video_flags(tmp_path, binary):
    """Verify detect initializes, uses the video's flags and returns frame 0's values without a frame index."""
    detector = _detector(tmp_path, wild=True)

    result = detector.detect(np.zeros((24, 32, 3), dtype=np.uint8))
    image_flags = binary.calls[-1][5:]
    detector.detect_video(binary.video)

    assert binary.calls[0] == ["FeatureExtraction", "-help"]
    assert image_flags == binary.calls[-1][5:]
    _assert_frame(result, 0)
    assert result.frame_id is None


def test_every_video_frame_becomes_a_result_and_a_lost_frame_is_nan(tmp_path, binary):
    """Verify each CSV frame keeps its place, and a success=0 frame has NaN values and its own confidence."""
    binary.columns["success"][LOST_FRAME] = 0
    binary.columns["confidence"][LOST_FRAME] = 0.03

    results = _detector(tmp_path).detect_video(binary.video)

    assert [result.frame_id for result in results] == list(range(N_FRAMES))
    lost = results[LOST_FRAME]
    assert lost.confidence == pytest.approx(0.03)
    assert all(np.isnan(value) for value in lost.au_presence.values())
    assert all(np.isnan(value) for value in lost.au_intensity.values())
    assert np.isnan(lost.landmarks).all()
    assert all(np.isnan(value) for value in lost.head_pose.values())
    assert np.isnan(lost.metadata["landmarks_3d"]).all()
    for frame, result in enumerate(results):
        if frame != LOST_FRAME:
            _assert_frame(result, frame)


def test_start_end_and_stride_select_frames(tmp_path, binary):
    """Verify the frame window and stride pick frames 1 and 3 of six."""
    results = _detector(tmp_path).detect_video(binary.video, start_frame=1, end_frame=5, stride=2)

    assert [result.frame_id for result in results] == [1, 3]
    _assert_frame(results[1], 3)


@pytest.mark.parametrize("start_frame, end_frame", [(0, 0), (4, 2)])
def test_an_empty_frame_window_raises(tmp_path, binary, start_frame, end_frame):
    """Verify a window with ``end_frame`` at or before ``start_frame`` raises ValueError naming end_frame.

    ``end_frame=0`` is a window of no frames; ``None`` is the value that
    selects every frame.
    """
    with pytest.raises(ValueError, match="end_frame"):
        _detector(tmp_path).detect_video(binary.video, start_frame=start_frame, end_frame=end_frame)


@pytest.mark.parametrize(
    "window, named",
    [
        ({"end_frame": N_FRAMES + 1}, {N_FRAMES + 1, N_FRAMES}),
        ({"start_frame": N_FRAMES}, {N_FRAMES}),
        ({"start_frame": N_FRAMES + 3}, {N_FRAMES + 3, N_FRAMES}),
    ],
    ids=["end_past_the_video", "start_at_the_end", "start_past_the_video"],
)
def test_a_window_past_the_video_raises_naming_the_frame_and_the_count(
    tmp_path, binary, message_numbers, window, named
):
    """Verify an end_frame past the video, or a start_frame at or past its end, raises ValueError.

    The message names the offending frame and the video's frame count.
    """
    with pytest.raises(ValueError) as raised:
        _detector(tmp_path).detect_video(binary.video, **window)

    assert named <= message_numbers(raised.value)


def test_a_window_ending_at_the_frame_count_reaches_the_last_frame(tmp_path, binary):
    """Verify end_frame equal to the frame count is accepted and the stride reaches the last frame."""
    results = _detector(tmp_path).detect_video(binary.video, start_frame=1, end_frame=N_FRAMES, stride=2)

    assert [result.frame_id for result in results] == list(range(1, N_FRAMES, 2))
    _assert_frame(results[-1], N_FRAMES - 1)


@pytest.mark.parametrize("csv_frames", [N_FRAMES - 2, N_FRAMES + 2], ids=["fewer_rows", "more_rows"])
def test_a_csv_with_a_different_frame_count_than_the_video_raises_naming_both(
    tmp_path, binary, message_numbers, csv_frames
):
    """Verify a CSV holding fewer or more frames than the six-frame video raises ValueError naming both counts."""
    binary.columns = _openface_columns(csv_frames)

    with pytest.raises(ValueError) as raised:
        _detector(tmp_path).detect_video(binary.video)

    assert {csv_frames, N_FRAMES} <= message_numbers(raised.value)


SWITCHED_OFF = {
    "2Dfp": {"landmarks": None},
    "3Dfp": {"landmarks_3d": None},
    "pose": {"head_pose": None, "pose_translation": None},
    "aus": {"au_intensity": {}, "au_presence": {}},
}


def _fields(result):
    """Return every field of an AUResult and every entry of its metadata in one flat dict."""
    fields = {name: value for name, value in vars(result).items() if name != "metadata"}
    return {**fields, **result.metadata}


@pytest.mark.parametrize("switch", list(SWITCHED_OFF))
def test_a_switched_off_output_leaves_its_fields_empty(tmp_path, binary, switch):
    """Verify a False output switch empties its fields in detect and detect_video and keeps every other field.

    Without its flag FeatureExtraction writes none of the switch's columns.
    """
    image = np.zeros((24, 32, 3), dtype=np.uint8)
    full, off = _detector(tmp_path), _detector(tmp_path, **{switch: False})
    full_results = [full.detect(image), *full.detect_video(binary.video)]
    off_results = [off.detect(image), *off.detect_video(binary.video)]

    expected = [{**_fields(result), **SWITCHED_OFF[switch]} for result in full_results]
    np.testing.assert_equal([_fields(result) for result in off_results], expected)


def test_a_failing_binary_raises_with_its_stderr(tmp_path, monkeypatch):
    """Verify a non-zero exit raises RuntimeError carrying FeatureExtraction's stderr."""

    def run(command, **kwargs):
        """Return exit status 2 with a missing-face-model message."""
        return subprocess.CompletedProcess(command, 2, b"", b"no face model")

    monkeypatch.setattr("facet.au_detection.detectors.subprocess.run", run)

    with pytest.raises(RuntimeError, match="OpenFace failed: no face model"):
        _detector(tmp_path)._run_openface_on_video(tmp_path / "clip.avi")


def test_a_run_that_writes_no_csv_raises(tmp_path, monkeypatch):
    """Verify a successful exit without the expected CSV raises RuntimeError."""

    def run(command, **kwargs):
        """Return exit status 0 without writing a CSV."""
        return subprocess.CompletedProcess(command, 0, b"", b"")

    monkeypatch.setattr("facet.au_detection.detectors.subprocess.run", run)

    with pytest.raises(RuntimeError, match="CSV not found"):
        _detector(tmp_path)._run_openface_on_video(tmp_path / "clip.avi")


@pytest.fixture
def temp_root(tmp_path, monkeypatch):
    """Point ``tempfile`` at an empty directory under ``tmp_path`` and return that directory."""
    root = tmp_path / "temp"
    root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    return root


def _output_dirs(binary):
    """Return the ``-out_dir`` of every FeatureExtraction run the stub recorded."""
    return [Path(command[command.index("-out_dir") + 1]) for command in binary.calls if "-out_dir" in command]


def test_without_an_output_dir_each_run_leaves_nothing_in_the_temp_directory(binary, temp_root):
    """Verify detect and detect_video without ``output_dir`` read OpenFace's output and leave no file behind.

    Each run writes into a directory inside the one ``tempfile`` uses, and
    that directory is empty once both runs have returned their values.
    """
    detector = OpenFace2Detector(
        DetectorConfig(model_name="openface2", extra_params={"binary_path": "FeatureExtraction"})
    )

    image_result = detector.detect(np.zeros((24, 32, 3), dtype=np.uint8))
    video_results = detector.detect_video(binary.video)

    _assert_frame(image_result, 0)
    for frame, result in enumerate(video_results):
        _assert_frame(result, frame)
    temp = Path(tempfile.gettempdir())
    output_dirs = _output_dirs(binary)
    assert len(output_dirs) == 2
    assert all(temp in output_dir.parents for output_dir in output_dirs), output_dirs
    assert sorted(path.name for path in temp.iterdir()) == []


def test_with_an_output_dir_the_csvs_stay_there(tmp_path, binary, temp_root):
    """Verify detect and detect_video with ``output_dir`` keep their CSVs there.

    Nothing is left in the directory ``tempfile`` uses.
    """
    detector = _detector(tmp_path)

    detector.detect(np.zeros((24, 32, 3), dtype=np.uint8))
    detector.detect_video(binary.video)

    csvs = sorted(path.name for path in (tmp_path / "out").iterdir())
    assert len(csvs) == 2 and "clip.csv" in csvs, csvs
    assert _output_dirs(binary) == [tmp_path / "out"] * 2
    assert sorted(path.name for path in Path(tempfile.gettempdir()).iterdir()) == []
