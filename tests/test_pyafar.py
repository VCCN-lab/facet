"""
Tests that PyAFARDetector turns ``adult_afar``'s table into AUResults and reads each model file once.

``PyAFAR_GUI`` is replaced by stand-in modules, so these run without PyAFAR
installed. ``adult_afar`` calls ``load_model`` for every AU of every video,
resolving it from its module at call time; the detector memoizes that
loader so each model file is read once per process. Each run reads a written
video with as many frames as the stand-in table covers.
"""

import sys
import tempfile
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from facet.au_detection.config import DetectorConfig
from facet.au_detection.detectors import PyAFARDetector

N_FRAMES = 6
N_POINTS = 3
OCCURRENCE_KEYS = PyAFARDetector._OCC_AU_KEYS
INTENSITY_KEYS = PyAFARDetector._INT_AU_KEYS
# Occurrence and intensity models live in separate directories, so au_6 appears
# as two distinct files.
DISTINCT_FILES = len(OCCURRENCE_KEYS) + len(INTENSITY_KEYS)
VIDEOS = 3
CACHE_FRAMES = 3
SHIFTED_VIDEO_FRAMES = 16


def _install_module(monkeypatch, name, **attributes):
    """Place a module carrying ``attributes`` into ``sys.modules`` for one test."""
    module = ModuleType(name)
    module.__spec__ = ModuleSpec(name, loader=None)
    for attribute, value in attributes.items():
        setattr(module, attribute, value)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def _models_dir(tmp_path):
    """Create a PyAFAR models directory holding one occurrence model file and return its path."""
    models = tmp_path / "models"
    (models / "adult" / "occ").mkdir(parents=True)
    (models / "adult" / "int").mkdir(parents=True)
    (models / "adult" / "occ" / "au_1.h5").write_bytes(b"")
    return models


def _full_table():
    """Return an ``adult_afar`` table with presence, intensity, pose and landmarks."""
    frames = list(range(N_FRAMES))
    table = {"Frame": frames}
    table["Occ_au_1"] = [frame / 10 for frame in frames]
    table["Occ_au_12"] = [1 - frame / 10 for frame in frames]
    table["Int_au_12"] = [frame + 0.5 for frame in frames]
    table["Pitch"] = [frame + 0.1 for frame in frames]
    table["Yaw"] = [frame + 0.2 for frame in frames]
    table["Roll"] = [frame + 0.3 for frame in frames]
    for i in range(N_POINTS):
        table[f"x_{i}"] = [frame * 100 + i for frame in frames]
        table[f"y_{i}"] = [frame * 100 + i + 0.5 for frame in frames]
    return table


@pytest.fixture
def pyafar(tmp_path, monkeypatch, write_video):
    """Install a PyAFAR stub and return its state; ``pyafar["table"]`` sets what ``adult_afar`` returns.

    ``pyafar["video"]`` is an ``N_FRAMES``-frame video at ``tmp_path / "clip.avi"``,
    the frames of the default table.
    """
    models = _models_dir(tmp_path)
    state = {"table": _full_table(), "video": write_video(N_FRAMES)}

    def adult_afar(**kwargs):
        """Return the table the test placed in ``state``."""
        return state["table"]

    afar = _install_module(
        monkeypatch, "PyAFAR_GUI.adult_afar", adult_afar=adult_afar, load_model=lambda *a, **k: None
    )
    _install_module(monkeypatch, "PyAFAR_GUI", models_dir=str(models), adult_afar=afar)
    return state


def _detect(tmp_path, **window):
    """Run a CPU PyAFARDetector over the video at ``tmp_path / "clip.avi"``."""
    detector = PyAFARDetector(DetectorConfig(model_name="pyafar", device="cpu"))
    return detector.detect_video(tmp_path / "clip.avi", **window)


def test_every_row_becomes_a_result_with_its_values(pyafar, tmp_path):
    """Verify presence, intensity, head pose and landmarks come from each row."""
    results = _detect(tmp_path)

    assert [result.frame_id for result in results] == list(range(N_FRAMES))
    result = results[2]
    assert result.au_presence == pytest.approx({1: 0.2, 12: 0.8})
    assert result.au_intensity == pytest.approx({12: 2.5})
    assert result.head_pose == pytest.approx({"pitch": 2.1, "yaw": 2.2, "roll": 2.3})
    np.testing.assert_allclose(result.landmarks, [[200, 200.5], [201, 201.5], [202, 202.5]])
    assert result.confidence == 1.0
    assert result.metadata == {"detector": "pyafar", "version": "4.0"}


def test_the_window_and_stride_select_frames_by_the_frame_column(pyafar, tmp_path, write_video):
    """Verify the Frame column gives each frame_id, and the window and a stride counted from start select on it."""
    pyafar["table"] = {**_full_table(), "Frame": [10, 11, 12, 13, 14, 15]}
    write_video(SHIFTED_VIDEO_FRAMES)

    results = _detect(tmp_path, start_frame=11, end_frame=15, stride=2)

    assert [result.frame_id for result in results] == [11, 13]
    assert results[0].au_presence[1] == pytest.approx(0.1)


def test_without_a_frame_column_the_row_position_is_used(pyafar, tmp_path):
    """Verify rows are numbered from zero when the table has no Frame column."""
    table = _full_table()
    del table["Frame"]
    pyafar["table"] = table

    assert [result.frame_id for result in _detect(tmp_path)] == list(range(N_FRAMES))


def test_a_table_without_pose_or_landmarks_leaves_them_unset(pyafar, tmp_path, write_video):
    """Verify missing Pitch/Yaw/Roll and x_/y_ columns leave pose and landmarks unset."""
    pyafar["table"] = {"Frame": [0, 1], "Occ_au_1": [0.0, 1.0]}
    write_video(2)

    results = _detect(tmp_path)

    assert all(result.head_pose is None for result in results)
    assert all(result.landmarks is None for result in results)
    assert all(result.au_intensity == {} for result in results)


FACE_FRAMES = [0, 1, 2, 4]


def _assert_lost(result, reported):
    """Check ``result`` is a frame without a face: NaN for every AU in ``reported``, no landmarks, no pose."""
    for field, au_ids in (("au_presence", reported.au_presence), ("au_intensity", reported.au_intensity)):
        values = getattr(result, field)
        assert set(au_ids) <= set(values), f"{field} lacks AUs the other frames report"
        assert all(np.isnan(value) for value in values.values()), field
    assert result.landmarks is None
    assert result.head_pose is None


@pytest.mark.parametrize(
    "window, frames, lost",
    [({}, list(range(N_FRAMES)), [3, 5]), ({"start_frame": 1, "stride": 2}, [1, 3, 5], [3, 5])],
    ids=["whole_video", "start_1_stride_2"],
)
def test_a_frame_the_table_leaves_out_is_a_nan_result(pyafar, tmp_path, window, frames, lost):
    """Verify every frame of the window has a result, and a frame missing from the table is NaN.

    The table holds frames 0, 1, 2 and 4 of a six-frame video, as
    ``adult_afar`` leaves out frames without a face. Frames 3 and 5 keep
    their frame_id with NaN for every AU, and no landmarks or head pose.
    """
    table = _full_table()
    pyafar["table"] = {column: [values[frame] for frame in FACE_FRAMES] for column, values in table.items()}

    results = _detect(tmp_path, **window)

    assert [result.frame_id for result in results] == frames
    by_frame = {result.frame_id: result for result in results}
    for frame in lost:
        _assert_lost(by_frame[frame], by_frame[1])
    assert by_frame[1].au_presence == pytest.approx({1: 0.1, 12: 0.9})


def test_an_image_without_a_face_is_a_nan_result(pyafar, tmp_path, monkeypatch):
    """Verify detect on an image ``adult_afar`` finds no face in gives one NaN result for frame 0.

    Every AU of the adult occurrence models is NaN, the confidence is NaN,
    and the result has no landmarks or head pose. The temporary video is
    written under ``tmp_path``.
    """
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    pyafar["table"] = {column: [] for column in _full_table()}
    detector = PyAFARDetector(DetectorConfig(model_name="pyafar", device="cpu"))

    with pytest.warns(UserWarning, match="one-frame video"):
        result = detector.detect(np.zeros((32, 32, 3), dtype=np.uint8))

    assert set(result.au_presence) == {PyAFARDetector._au_key_to_id(key) for key in OCCURRENCE_KEYS}
    assert all(np.isnan(value) for value in result.au_presence.values())
    assert all(np.isnan(value) for value in result.au_intensity.values())
    assert np.isnan(result.confidence)
    assert result.landmarks is None
    assert result.head_pose is None
    assert result.frame_id == 0


def test_a_landmark_missing_a_coordinate_is_skipped(pyafar, tmp_path):
    """Verify a point with only an x column is skipped and the others kept."""
    table = _full_table()
    del table["y_1"]
    pyafar["table"] = table

    landmarks = _detect(tmp_path)[0].landmarks

    np.testing.assert_allclose(landmarks, [[0, 0.5], [2, 2.5]])


def test_an_empty_frame_window_raises(pyafar, tmp_path):
    """Verify a window with ``end_frame`` at ``start_frame`` raises ValueError naming end_frame."""
    with pytest.raises(ValueError, match="end_frame"):
        _detect(tmp_path, start_frame=0, end_frame=0)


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
    pyafar, tmp_path, message_numbers, window, named
):
    """Verify an end_frame past the video, or a start_frame at or past its end, raises ValueError.

    The message names the offending frame and the video's frame count.
    """
    with pytest.raises(ValueError) as raised:
        _detect(tmp_path, **window)

    assert named <= message_numbers(raised.value)


def test_a_window_ending_at_the_frame_count_reaches_the_last_frame(pyafar, tmp_path):
    """Verify end_frame equal to the frame count is accepted and the stride reaches the last frame."""
    results = _detect(tmp_path, start_frame=1, end_frame=N_FRAMES, stride=2)

    assert [result.frame_id for result in results] == list(range(1, N_FRAMES, 2))


def _cache_table():
    """Return one PyAFAR result table with occurrence, intensity and head pose for every requested AU."""
    table = {"Frame": list(range(CACHE_FRAMES))}
    for key in OCCURRENCE_KEYS:
        table[f"Occ_{key}"] = [1.0] * CACHE_FRAMES
    for key in INTENSITY_KEYS:
        table[f"Int_{key}"] = [2.5] * CACHE_FRAMES
    table["Pitch"] = [0.1] * CACHE_FRAMES
    table["Yaw"] = [0.2] * CACHE_FRAMES
    table["Roll"] = [0.3] * CACHE_FRAMES
    return table


@pytest.fixture
def loading_pyafar(tmp_path, monkeypatch):
    """Stand in for PyAFAR, counting every model file read that reaches the loader."""
    models = _models_dir(tmp_path)
    state = SimpleNamespace(loads=[])

    def load_model(model_path, **kwargs):
        """Record ``model_path`` and return a stand-in model."""
        state.loads.append(str(model_path))
        return SimpleNamespace(path=str(model_path))

    def adult_afar(**kwargs):
        """Load each requested AU's model through the module's ``load_model``, as PyAFAR does."""
        loader = sys.modules["PyAFAR_GUI.adult_afar"].load_model
        for key in kwargs["AUs"]:
            loader(models / "adult" / "occ" / f"{key}.h5", compile=False)
        for key in kwargs["AU_Int"]:
            loader(models / "adult" / "int" / f"{key}.h5", compile=False)
        return _cache_table()

    afar = _install_module(monkeypatch, "PyAFAR_GUI.adult_afar", adult_afar=adult_afar, load_model=load_model)
    _install_module(monkeypatch, "PyAFAR_GUI", models_dir=str(models), adult_afar=afar)
    return state


def test_each_model_file_is_read_once_per_process(loading_pyafar, write_video):
    """Verify three videos read each requested AU's model file once between them, with unchanged results."""
    detector = PyAFARDetector()

    results = [detector.detect_video(write_video(CACHE_FRAMES, f"clip{index}.avi")) for index in range(VIDEOS)]

    assert len(loading_pyafar.loads) == DISTINCT_FILES, (
        f"{len(loading_pyafar.loads)} model reads reached the loader for {VIDEOS} videos, where "
        f"{DISTINCT_FILES} distinct files exist."
    )
    read = {"/".join(Path(load).parts[-2:]) for load in loading_pyafar.loads}
    expected = {f"occ/{key}.h5" for key in OCCURRENCE_KEYS} | {f"int/{key}.h5" for key in INTENSITY_KEYS}
    assert read == expected, "every requested AU's model is loaded"
    first = results[0]
    assert len(first) == CACHE_FRAMES
    assert set(first[0].au_presence) == {int(key.split("_")[1]) for key in OCCURRENCE_KEYS}
    assert set(first[0].au_intensity) == {int(key.split("_")[1]) for key in INTENSITY_KEYS}
    assert first[0].head_pose == {"pitch": 0.1, "yaw": 0.2, "roll": 0.3}
    for later in results[1:]:
        assert [result.au_presence for result in later] == [result.au_presence for result in first]
        assert [result.au_intensity for result in later] == [result.au_intensity for result in first]
