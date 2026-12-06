"""
Tests that PyFeatDetector calls py-feat and reads its tables.

The py-feat ``Detector`` is replaced by stand-ins, so these run without
py-feat's models. Like py-feat's own video table, the stand-in table holds
one row per detected face, labeled and indexed by a ``frame`` column carrying
the video frame number. Each video run reads a written video long enough to
hold every frame of its table. py-feat's ``detect_image`` takes file paths and
opens each one, so ``detect`` writes the array it is given to a temporary file.
"""

import re
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from facet.au_detection.config import STANDARD_AU_SETS, DetectorConfig
from facet.au_detection.detectors import PyFeatDetector

N_ROWS = 6
STRIDE_2_FRAMES = [0, 2, 4, 6, 8, 10]
STRIDE_2_VIDEO_FRAMES = 12
EMOTIONS = ("anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral")


def _frame_indexed(table):
    """Index a py-feat-shaped table by its ``frame`` column, keeping the column, as py-feat does."""
    return pd.DataFrame(table).set_index("frame", drop=False)


def _table(n_rows=N_ROWS, frames=None):
    """Return a py-feat result table with frames, AUs, landmarks, pose, emotions and face scores.

    ``frames`` gives the ``frame`` column, one entry per row; by default the
    rows are frames 0 to ``n_rows - 1``.
    """
    rows = np.arange(n_rows, dtype=float)
    table = {
        "frame": list(range(n_rows)) if frames is None else list(frames),
        "FaceScore": 0.9 - rows / 100,
        "AU01": rows / 10,
        "AU12": 1 - rows / 10,
    }
    for i in range(68):
        table[f"x_{i}"] = rows * 100 + i
        table[f"y_{i}"] = rows * 100 + i + 0.5
    table.update({"Pitch": rows + 0.1, "Yaw": rows + 0.2, "Roll": rows + 0.3})
    for offset, emotion in enumerate(EMOTIONS):
        table[emotion] = rows / 100 + offset / 10
    return _frame_indexed(table)


class _Feat:
    """Stands in for ``feat.Detector``, recording each ``detect_video`` call."""

    def __init__(self, table):
        """Hold the table :meth:`detect_video` returns."""
        self.table = table
        self.calls = []

    def detect_video(self, path, **kwargs):
        """Record the call and return the table."""
        self.calls.append((path, kwargs))
        return self.table


def _detector(table=None, **config):
    """Return a PyFeatDetector holding a stand-in py-feat model."""
    detector = PyFeatDetector(DetectorConfig(model_name="pyfeat", intensity_threshold=0.5, **config))
    detector.detector_model = _Feat(_table() if table is None else table)
    detector.is_initialized = True
    return detector


def test_py_feat_is_called_with_the_configured_settings(write_video):
    """Verify batch size, workers, pinning and output size reach py-feat."""
    detector = _detector(device="cuda", batch_size=8, num_workers=2)
    video = write_video(N_ROWS)

    detector.detect_video(video)

    assert detector.detector_model.calls == [
        (
            str(video),
            {"skip_frames": None, "batch_size": 8, "num_workers": 2, "pin_memory": True, "output_size": 700},
        )
    ]


def test_every_row_of_a_strided_run_becomes_a_result_with_its_values(write_video):
    """Verify a stride reaches py-feat as skip_frames and each row's frame number and values are read.

    A CPU run sets no pinning. Each frame_id is the frame py-feat reports for
    skip_frames=2, and AUs, presence, landmarks, pose, emotions and
    confidence come from the row.
    """
    detector = _detector(_table(frames=STRIDE_2_FRAMES), device="cpu", extra_params={"output_size": 320})

    results = detector.detect_video(write_video(STRIDE_2_VIDEO_FRAMES), stride=2)

    kwargs = detector.detector_model.calls[0][1]
    assert (kwargs["skip_frames"], kwargs["pin_memory"], kwargs["output_size"]) == (2, False, 320)
    assert [result.frame_id for result in results] == STRIDE_2_FRAMES
    result = results[2]
    assert result.au_intensity == pytest.approx({1: 0.2, 12: 0.8})
    assert result.au_presence == {1: 0.0, 12: 1.0}
    assert result.landmarks.shape == (68, 2)
    np.testing.assert_allclose(result.landmarks[3], [203, 203.5])
    assert result.head_pose == pytest.approx({"pitch": 2.1, "yaw": 2.2, "roll": 2.3})
    assert result.confidence == pytest.approx(0.88)
    assert result.metadata["detector"] == "pyfeat"
    assert result.metadata["emotions"] == pytest.approx(
        {emotion: 0.02 + offset / 10 for offset, emotion in enumerate(EMOTIONS)}
    )


def test_start_and_end_select_frames_by_their_frame_number(write_video):
    """Verify frames before start and from end on are left out, by the frame number of each row."""
    detector = _detector(_table(frames=STRIDE_2_FRAMES))

    results = detector.detect_video(write_video(STRIDE_2_VIDEO_FRAMES), start_frame=2, end_frame=8, stride=2)

    assert [result.frame_id for result in results] == [2, 4, 6]
    assert results[0].au_intensity[1] == pytest.approx(0.1)


def test_a_table_without_optional_columns_gives_defaults(write_video):
    """Verify no landmarks, pose, emotions or face score give None, None, {} and a NaN confidence."""
    results = _detector(table=_frame_indexed({"frame": [0], "AU01": [0.7]})).detect_video(write_video(1))

    (result,) = results
    assert result.landmarks is None
    assert result.head_pose is None
    assert result.metadata["emotions"] == {}
    assert np.isnan(result.confidence)
    assert result.au_presence == {1: 1.0}


def test_several_faces_in_a_frame_warn_once_and_keep_the_first(write_video):
    """Verify frames 1 and 3, with two and three faces, give one warning naming 2 and their first faces."""
    table = _table(n_rows=7, frames=[0, 1, 1, 2, 3, 3, 3])

    with pytest.warns(UserWarning) as record:
        results = _detector(table).detect_video(write_video(4))

    face_warnings = [str(warning.message) for warning in record if "face" in str(warning.message)]
    assert len(face_warnings) == 1
    assert re.search(r"\b2\b", face_warnings[0])
    assert [result.frame_id for result in results] == [0, 1, 2, 3]
    assert [result.au_intensity[1] for result in results] == pytest.approx([0.0, 0.1, 0.3, 0.4])


def test_an_empty_frame_window_raises(tmp_path):
    """Verify a window with ``end_frame`` at ``start_frame`` raises ValueError naming end_frame."""
    with pytest.raises(ValueError, match="end_frame"):
        _detector().detect_video(tmp_path / "clip.avi", start_frame=0, end_frame=0)


def _strided_detector(stride):
    """Return a PyFeatDetector holding the frames py-feat reports for an N_ROWS-frame video at ``stride``."""
    frames = list(range(0, N_ROWS, stride))
    return _detector(_table(n_rows=len(frames), frames=frames))


@pytest.mark.parametrize(
    "stride, window, named",
    [
        (1, {"end_frame": N_ROWS + 1}, {N_ROWS + 1, N_ROWS}),
        (1, {"start_frame": N_ROWS}, {N_ROWS}),
        (1, {"start_frame": N_ROWS + 3}, {N_ROWS + 3, N_ROWS}),
        (2, {"end_frame": N_ROWS + 1}, {N_ROWS + 1, N_ROWS}),
    ],
    ids=["end_past_the_video", "start_at_the_end", "start_past_the_video", "end_past_the_video_at_stride_2"],
)
def test_a_window_past_the_video_raises_naming_the_frame_and_the_count(
    write_video, message_numbers, stride, window, named
):
    """Verify an end_frame past the video, or a start_frame at or past its end, raises ValueError.

    The message names the offending frame and the video's frame count. At
    stride 2 the table holds frames 0, 2 and 4 of six, so the count is the
    video's.
    """
    video = write_video(N_ROWS)

    with pytest.raises(ValueError) as raised:
        _strided_detector(stride).detect_video(video, stride=stride, **window)

    assert named <= message_numbers(raised.value)


class _SkippingFeat(_Feat):
    """Stands in for ``feat.Detector`` on a video, reporting the frames py-feat reads at its ``skip_frames``.

    py-feat steps from frame 0 by ``skip_frames``, or reads every frame when
    it is None. Each row's AU01 is its frame number divided by ten.
    """

    def __init__(self, n_frames):
        """Hold the frame count of the video."""
        super().__init__(None)
        self.n_frames = n_frames

    def detect_video(self, path, **kwargs):
        """Record the call and return one row per frame py-feat reads at ``skip_frames``."""
        self.calls.append((path, kwargs))
        frames = list(range(0, self.n_frames, kwargs["skip_frames"] or 1))
        return _frame_indexed({"frame": frames, "AU01": [frame / 10 for frame in frames]})


def test_the_stride_counts_from_the_start_frame(write_video):
    """Verify a stride of 2 from frame 1 of a six-frame video gives frames 1, 3 and 5 with their own values."""
    detector = _detector()
    detector.detector_model = _SkippingFeat(N_ROWS)

    results = detector.detect_video(write_video(N_ROWS), start_frame=1, stride=2)

    assert [result.frame_id for result in results] == [1, 3, 5]
    assert [result.au_intensity[1] for result in results] == pytest.approx([0.1, 0.3, 0.5])


@pytest.mark.parametrize("stride, start_frame", [(1, 1), (2, 0)])
def test_a_window_ending_at_the_frame_count_reaches_the_last_frame(write_video, stride, start_frame):
    """Verify end_frame equal to the video's frame count is accepted and keeps the frames py-feat reports.

    At stride 2 the table holds frames 0, 2 and 4 of six, so the count is the
    video's.
    """
    results = _strided_detector(stride).detect_video(
        write_video(N_ROWS), start_frame=start_frame, end_frame=N_ROWS, stride=stride
    )

    assert [result.frame_id for result in results] == list(range(start_frame, N_ROWS, stride))


@pytest.fixture
def cpu_config():
    """Return a CPU config with a threshold on py-feat's 0-1 scale; no device warning is involved."""
    return DetectorConfig(model_name="probe", device="cpu", intensity_threshold=0.5)


@pytest.fixture
def recording_feat(monkeypatch):
    """Install a py-feat stub and return what its ``detect_image`` is given while it runs."""
    seen = {}

    class StubDetector:
        """Stands in for ``feat.Detector``, recording what ``detect_image`` receives."""

        def __init__(self, **kwargs):
            """Accept any constructor arguments."""

        def detect_image(self, image, *args, **kwargs):
            """Record the argument's type and whether it names an existing file; return no results."""
            seen["argument"] = image
            seen["is_array"] = isinstance(image, np.ndarray)
            seen["existing_file"] = Path(str(image)).is_file() if not isinstance(image, np.ndarray) else False
            return []

    module = types.ModuleType("feat")
    module.Detector = StubDetector
    monkeypatch.setitem(sys.modules, "feat", module)
    return seen


@pytest.fixture
def image():
    """Return a small RGB image, as a detector receives one."""
    return np.zeros((32, 32, 3), dtype=np.uint8)


def test_an_image_reaches_py_feat_as_a_file_that_is_removed_afterwards(cpu_config, recording_feat, image):
    """Verify py-feat is given an existing file and the file is removed after the call."""
    PyFeatDetector(cpu_config).detect(image)

    assert not recording_feat["is_array"], "py-feat cannot open a numpy array"
    assert recording_feat["existing_file"], "the path handed to py-feat must exist while it reads it"
    assert not Path(str(recording_feat["argument"])).exists(), "the temporary file must be removed"


def test_detect_aus_from_images_reaches_pyfeat(recording_feat, image, tmp_path):
    """Verify the high-level route reaches py-feat with a file that exists while py-feat reads it.

    ``detect_aus_from_images`` is what both the Python API and
    ``facet detect images`` call.
    """
    import skimage.io as skio

    from facet.au_detection.api import detect_aus_from_images

    path = tmp_path / "frame.png"
    skio.imsave(str(path), image)

    results = detect_aus_from_images([path], detector="pyfeat")

    assert len(results) == 1
    assert not recording_feat["is_array"]
    assert recording_feat["existing_file"], "the path handed to py-feat must exist while it reads it"


def _no_face_row():
    """Return the one-row table py-feat's ``detect_image`` gives for an image without a face.

    Every face box, landmark, pose, AU and emotion column is NaN; the
    ``input`` and ``frame`` columns name the image.
    """
    columns = ["FaceRectX", "FaceRectY", "FaceRectWidth", "FaceRectHeight", "FaceScore"]
    columns += [f"x_{i}" for i in range(68)] + [f"y_{i}" for i in range(68)]
    columns += ["Pitch", "Roll", "Yaw"]
    columns += [f"AU{au_id:02d}" for au_id in STANDARD_AU_SETS["pyfeat"]]
    columns += list(EMOTIONS)
    table = pd.DataFrame({column: [np.nan] for column in columns})
    return table.assign(input=["image.png"], frame=[0])


class _NoFace:
    """Stands in for ``feat.Detector`` on an image without a face, returning the table it is built with."""

    def __init__(self, table):
        """Hold the table :meth:`detect_image` returns."""
        self.table = table

    def detect_image(self, image, *args, **kwargs):
        """Return the held table."""
        return self.table


@pytest.mark.parametrize("table", [_no_face_row(), pd.DataFrame()], ids=["row_of_nan", "empty_table"])
def test_an_image_without_a_face_gives_the_lost_frame_result(cpu_config, image, table):
    """Verify an image without a face, as a row of NaN or an empty table, gives the result of a lost frame.

    Presence and intensity are NaN for every AU of the pyfeat set, the
    confidence is NaN, and there are no landmarks or head pose.
    """
    detector = PyFeatDetector(cpu_config)
    detector.detector_model = _NoFace(table)
    detector.is_initialized = True

    result = detector.detect(image)

    for values in (result.au_presence, result.au_intensity):
        assert set(values) == set(STANDARD_AU_SETS["pyfeat"])
        assert all(np.isnan(value) for value in values.values())
    assert np.isnan(result.confidence)
    assert result.landmarks is None
    assert result.head_pose is None
    assert result.metadata["detector"] == "pyfeat"


class _TwoFaces:
    """Stands in for ``feat.Detector``, finding two faces in every image."""

    def detect_image(self, image, *args, **kwargs):
        """Return a two-row result table whose AU01 tells the faces apart."""
        return pd.DataFrame({"AU01": [0.2, 0.8], "FaceScore": [0.9, 0.7]})


def test_pyfeat_warns_about_several_faces_and_reads_the_first(cpu_config, image):
    """Verify an image with two faces warns with the face count and returns the first face."""
    detector = PyFeatDetector(cpu_config)
    detector.detector_model = _TwoFaces()
    detector.is_initialized = True

    with pytest.warns(UserWarning, match=r"\b2\b.*face|face.*\b2\b"):
        result = detector.detect(image)

    assert result.au_intensity == pytest.approx({1: 0.2})
    assert result.confidence == pytest.approx(0.9)
