"""
Tests that OpenFace3Detector loads its three models and reads their outputs.

``initialize`` runs against stand-in ``openface`` modules placed in
``sys.modules``. ``detect`` runs against injected face, landmark and
multitask models, whose outputs have values that tell their positions apart.

``detect_landmarks`` of the ``openface-test`` wheel returns one ``(98, 2)``
array per detected face, and ``FaceDetector.get_face`` crops ``dets[0]`` for
the AU and emotion heads, so the landmarks of the first face are kept. The
emotion head returns eight unnamed logits, written unchanged under indexed
names with their argmax.
"""

import os
import sys
import warnings
from dataclasses import replace
from importlib.machinery import ModuleSpec
from types import ModuleType

import cv2
import numpy as np
import pytest

from facet.au_detection.bids_processing import emotions_to_dataframe
from facet.au_detection.config import OPENFACE3_CONFIG, STANDARD_AU_SETS
from facet.au_detection.detectors import OpenFace3Detector

AU_VALUES = np.array([[0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6]])
GAZE = np.array([[0.25, -0.5]])
POINTS = [[float(x), float(x) + 1.0] for x in range(98)]
FIRST_FACE = np.asarray(POINTS)
SECOND_FACE = FIRST_FACE + 1000.0
# Distinct values with negatives and the largest at index 5. A reordering, a
# softmax or a first/last argmax changes the written values.
EMOTION_LOGITS = np.array([[-1.5, 0.25, 2.0, -0.75, 1.25, 3.5, 0.0, -2.25]])
EXPECTED_ARGMAX = 5
N_FRAMES = 6
UNREADABLE_FRAME = 2
_OPENCV_CAPTURE = cv2.VideoCapture


def _install_module(monkeypatch, name, **attributes):
    """Place a module carrying ``attributes`` into ``sys.modules`` for one test."""
    module = ModuleType(name)
    module.__spec__ = ModuleSpec(name, loader=None)
    for attribute, value in attributes.items():
        setattr(module, attribute, value)
    monkeypatch.setitem(sys.modules, name, module)
    return module


class _Base:
    """Stands in for STAR's config base, whose init_instance must not run."""

    def init_instance(self):
        """Stand in for STAR's training-only setup."""


def _recorder(name, calls, check=None):
    """Return a model class that records its keyword arguments and the working directory."""

    def build(**kwargs):
        """Run ``check``, record the call with its working directory, and return ``name``."""
        if check is not None:
            check()
        calls.append((name, kwargs, os.getcwd()))
        return name

    return build


@pytest.fixture
def loaded(tmp_path, monkeypatch):
    """Install stand-in openface modules and return the list of model constructions."""
    calls = []
    original = _Base.init_instance
    monkeypatch.setattr(_Base, "init_instance", original)

    def init_instance_is_disabled():
        """Assert that ``init_instance`` is patched while the landmark model is built."""
        assert _Base.init_instance is not original

    _install_module(monkeypatch, "openface")
    _install_module(monkeypatch, "openface.face_detection", FaceDetector=_recorder("face", calls))
    _install_module(
        monkeypatch,
        "openface.landmark_detection",
        LandmarkDetector=_recorder("landmark", calls, init_instance_is_disabled),
    )
    _install_module(monkeypatch, "openface.multitask_model", MultitaskPredictor=_recorder("multitask", calls))
    _install_module(monkeypatch, "openface.STAR")
    _install_module(monkeypatch, "openface.STAR.conf")
    _install_module(monkeypatch, "openface.STAR.conf.base", Base=_Base)
    monkeypatch.setattr("facet.au_detection.detectors.resolve_device", lambda device: device)
    monkeypatch.chdir(tmp_path)
    return calls


@pytest.mark.parametrize(
    "device, extra_params, model_device, device_ids",
    [
        ("cpu", {}, "cpu", [-1]),
        ("cpu", {"device": "cuda"}, "cuda", [0]),
        ("cuda", {"device": "cuda:1"}, "cuda", [1]),
    ],
    ids=["config_device", "extra_params_device_first", "indexed_cuda"],
)
def test_initialize_loads_each_model_on_the_configured_device(
    loaded, tmp_path, device, extra_params, model_device, device_ids
):
    """Verify the models load from the weights directory on the configured device.

    The device is ``DetectorConfig.device`` unless ``extra_params`` names one,
    and ``cuda:<n>`` reaches the models as ``cuda`` with ids ``[n]``. Loading
    runs in the weights directory's parent, and the working directory and
    STAR's ``init_instance`` are restored afterwards.
    """
    weights = tmp_path / "w" / "weights"
    weights.mkdir(parents=True)
    original = _Base.init_instance
    config = replace(OPENFACE3_CONFIG, device=device, extra_params={"weights_path": str(weights), **extra_params})
    detector = OpenFace3Detector(config)

    with pytest.warns(UserWarning, match="in development"):
        detector.initialize()

    assert {name: kwargs["model_path"] for name, kwargs, _ in loaded} == {
        "face": str(weights / "Alignment_RetinaFace.pth"),
        "landmark": str(weights / "Landmark_98.pkl"),
        "multitask": str(weights / "MTL_backbone.pth"),
    }
    assert {cwd for _, _, cwd in loaded} == {str((tmp_path / "w").resolve())}, "models load in the weights parent"
    assert os.getcwd() == str(tmp_path.resolve()), "the working directory is restored"
    assert _Base.init_instance is original, "STAR's init_instance is restored"
    assert {kwargs["device"] for _, kwargs, _ in loaded} == {model_device}
    assert {name: kwargs for name, kwargs, _ in loaded}["landmark"]["device_ids"] == device_ids
    assert detector._device_ids == device_ids
    assert detector.is_initialized


def test_without_torch_initialize_raises(monkeypatch):
    """Verify a missing PyTorch raises ImportError before anything loads."""
    monkeypatch.setattr("facet.au_detection.detectors._TORCH_SPEC", None)

    with pytest.raises(ImportError, match="PyTorch"):
        OpenFace3Detector().initialize()


class _Tensorish:
    """Stands in for a torch tensor: convertible only through ``.cpu()``."""

    def __init__(self, array):
        """Hold ``array`` as a NumPy array."""
        self._array = np.asarray(array)

    def cpu(self):
        """Return this object, as a tensor's ``.cpu()`` does."""
        return self

    def numpy(self):
        """Return the held array."""
        return self._array


class _Face:
    """Returns a crop and a box, or no face when built with ``found=False``."""

    def __init__(self, found):
        """Set whether :meth:`get_face` finds a face."""
        self.found = found

    def get_face(self, path):
        """Return a 112x112 crop and a box, or ``(None, None)`` when no face is found."""
        if not self.found:
            return None, None
        return np.zeros((112, 112, 3), dtype=np.uint8), [0, 0, 64, 64]


class _Heads:
    """Returns the emotion, gaze and AU outputs a test sets."""

    def __init__(self, emotion, gaze, aus):
        """Hold the outputs :meth:`predict` returns."""
        self.outputs = (emotion, gaze, aus)

    def predict(self, cropped_face):
        """Return the emotion, gaze and AU outputs, in the multitask model's order."""
        return self.outputs


class _Landmarks:
    """Returns the landmark value a test sets."""

    def __init__(self, value):
        """Hold the value :meth:`detect_landmarks` returns."""
        self.value = value

    def detect_landmarks(self, image_bgr, dets):
        """Return the configured landmark value."""
        return self.value


def _tensor_heads():
    """Return batched emotion, gaze and AU outputs as tensor stand-ins, as the multitask model returns them."""
    return _Heads(_Tensorish(EMOTION_LOGITS), _Tensorish(GAZE), _Tensorish(AU_VALUES))


def _injected(heads, landmarks, found=True):
    """Return a detector with injected models; ``initialize`` never runs."""
    detector = OpenFace3Detector()
    detector.face_detector = _Face(found)
    detector.landmark_detector = _Landmarks(landmarks)
    detector.multitask_model = heads
    detector.is_initialized = True
    return detector


@pytest.fixture
def image():
    """Return one RGB frame."""
    return np.zeros((64, 64, 3), dtype=np.uint8)


def test_detect_reads_every_head_of_the_cropped_face(image):
    """Verify AUs, presence, gaze pose, landmarks, metadata and emotions of one detection.

    Output position k is the k-th AU of the openface3 set, presence is
    intensity above 0.5, the gaze gives yaw then pitch with roll 0, the
    landmarks are the first face's, and the eight emotion logits are kept
    unchanged with their argmax, through to a desc-emotions table.
    """
    result = _injected(_tensor_heads(), [FIRST_FACE, SECOND_FACE]).detect(image)

    assert result.au_intensity == pytest.approx(dict(zip(STANDARD_AU_SETS["openface3"], AU_VALUES[0])))
    assert list(result.au_presence.values()) == [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    assert result.head_pose == pytest.approx({"yaw": 0.25, "pitch": -0.5, "roll": 0.0})
    np.testing.assert_allclose(result.landmarks, FIRST_FACE, err_msg="landmarks must be those of dets[0]")
    assert result.confidence == 1.0
    metadata = dict(result.metadata)
    emotions = metadata.pop("emotions")
    assert metadata == {"detector": "openface3", "version": "3.0 (test)", "face_bbox": [0, 0, 64, 64]}
    logits = {f"emotion_logit_{index}": value for index, value in enumerate(EMOTION_LOGITS[0])}
    assert emotions == pytest.approx({**logits, "emotion_index": EXPECTED_ARGMAX}), "logits must stay unchanged"

    frame = emotions_to_dataframe([replace(result, frame_id=0)])

    assert frame is not None
    assert list(frame.columns) == ["frame_id", *logits, "emotion_index"]
    assert frame.loc[0, "emotion_index"] == EXPECTED_ARGMAX


def test_plain_arrays_without_a_batch_axis_are_read_the_same(image):
    """Verify one-dimensional NumPy AU and gaze outputs and a NumPy landmark array give the same values."""
    result = _injected(_Heads(None, GAZE[0], AU_VALUES[0]), FIRST_FACE).detect(image)

    assert result.au_intensity == pytest.approx(dict(zip(STANDARD_AU_SETS["openface3"], AU_VALUES[0])))
    assert result.head_pose == pytest.approx({"yaw": 0.25, "pitch": -0.5, "roll": 0.0})
    np.testing.assert_allclose(result.landmarks, FIRST_FACE)


@pytest.mark.parametrize("landmarks", [_Tensorish(POINTS), POINTS], ids=["tensor", "flat_sequence"])
def test_landmarks_are_kept(image, landmarks):
    """Verify landmarks given as a tensor or as a flat sequence of coordinate pairs are kept."""
    result = _injected(_tensor_heads(), landmarks).detect(image)

    assert result.landmarks is not None, "landmarks were dropped"
    np.testing.assert_allclose(result.landmarks, FIRST_FACE)


@pytest.mark.parametrize(
    "landmarks", [[], object(), [[0.0, 1.0], [2.0]]], ids=["no_faces", "unconvertible", "ragged"]
)
def test_landmarks_that_cannot_be_used_warn(image, landmarks):
    """Verify an empty list, an unconvertible value or ragged points warn and leave the landmarks as None."""
    with pytest.warns(UserWarning, match="landmark"):
        result = _injected(_tensor_heads(), landmarks).detect(image)

    assert result.landmarks is None


def test_absent_outputs_leave_their_fields_empty_without_a_warning(image):
    """Verify no AU, gaze, emotion or landmark output gives empty AUs, no pose, no emotions and no landmarks."""
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        result = _injected(_Heads(None, None, None), None).detect(image)

    assert result.au_intensity == {}
    assert result.au_presence == {}
    assert result.head_pose is None
    assert result.landmarks is None
    assert "emotions" not in result.metadata
    assert not [item for item in recorded if "landmark" in str(item.message)]


def test_a_gaze_with_one_value_gives_no_head_pose(image):
    """Verify a gaze output shorter than two values is not read as a pose."""
    heads = _Heads(None, np.array([[0.25]]), AU_VALUES)

    assert _injected(heads, None).detect(image).head_pose is None


def test_no_face_gives_the_lost_frame_result(image):
    """Verify an image without a face gives the result of a lost frame.

    Presence and intensity are NaN for every AU of the openface3 set, the
    confidence is NaN, and there are no landmarks or head pose.
    """
    result = _injected(_tensor_heads(), FIRST_FACE, found=False).detect(image)

    for values in (result.au_presence, result.au_intensity):
        assert set(values) == set(STANDARD_AU_SETS["openface3"])
        assert all(np.isnan(value) for value in values.values())
    assert np.isnan(result.confidence)
    assert result.landmarks is None
    assert result.head_pose is None
    assert result.metadata["detector"] == "openface3"


@pytest.mark.parametrize("shape", [(1, 7), (9,)], ids=["seven_batched", "nine_unbatched"])
def test_an_au_head_with_other_than_eight_values_raises_naming_the_count(image, message_numbers, shape):
    """Verify an AU output of seven or nine values raises ValueError naming how many values it holds."""
    heads = _Heads(_Tensorish(EMOTION_LOGITS), _Tensorish(GAZE), _Tensorish(np.full(shape, 0.5)))

    with pytest.raises(ValueError) as raised:
        _injected(heads, FIRST_FACE).detect(image)

    assert shape[-1] in message_numbers(raised.value)


class _NoFrameRate:
    """Stands in for VideoFrameExtractor on a video whose frame rate reads as 0."""

    def __init__(self, video_path, **window):
        """Accept the video path and frame window."""
        self.fps = 0.0

    def __enter__(self):
        """Return this extractor for use in a ``with`` block."""
        return self

    def __exit__(self, *exc_info):
        """Leave the ``with`` block without suppressing an exception."""
        return False

    def extract_frames(self):
        """Yield two blank frames."""
        for index in range(2):
            yield index, np.zeros((64, 64, 3), dtype=np.uint8)


def test_a_video_without_a_frame_rate_raises(monkeypatch, tmp_path):
    """Verify detect_video raises ValueError when the video reports a frame rate of 0."""
    monkeypatch.setattr("facet.utils.video_utils.VideoFrameExtractor", _NoFrameRate)

    with pytest.raises(ValueError, match="frame rate"):
        _injected(_tensor_heads(), None).detect_video(tmp_path / "clip.avi")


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
    write_video, message_numbers, window, named
):
    """Verify an end_frame past the video, or a start_frame at or past its end, raises ValueError.

    The message names the offending frame and the video's frame count.
    """
    video = write_video(N_FRAMES)

    with pytest.raises(ValueError) as raised:
        _injected(_tensor_heads(), None).detect_video(video, **window)

    assert named <= message_numbers(raised.value)


def test_a_window_ending_at_the_frame_count_reaches_the_last_frame(write_video):
    """Verify end_frame equal to the frame count is accepted and the stride reaches the last frame."""
    video = write_video(N_FRAMES)

    results = _injected(_tensor_heads(), None).detect_video(video, start_frame=1, end_frame=N_FRAMES, stride=2)

    assert [result.frame_id for result in results] == list(range(1, N_FRAMES, 2))


class _UnreadableFrameCapture:
    """Stands in for ``cv2.VideoCapture``, failing each read of ``UNREADABLE_FRAME`` and passing others through."""

    def __init__(self, path):
        """Open ``path`` with OpenCV and start at frame 0."""
        self._capture = _OPENCV_CAPTURE(path)
        self._position = 0

    def set(self, prop, value):
        """Track a seek, then pass it to OpenCV."""
        if prop == cv2.CAP_PROP_POS_FRAMES:
            self._position = int(value)
        return self._capture.set(prop, value)

    def read(self):
        """Read the next frame, reporting a failed read at ``UNREADABLE_FRAME``."""
        position, self._position = self._position, self._position + 1
        found, frame = self._capture.read()
        return (False, None) if position == UNREADABLE_FRAME else (found, frame)

    def __getattr__(self, name):
        """Pass every other attribute to the OpenCV capture."""
        return getattr(self._capture, name)


def test_a_frame_opencv_cannot_read_is_a_nan_result(monkeypatch, write_video, message_numbers):
    """Verify every frame of the window has a result, and an unreadable frame is NaN with a warning naming it.

    The unreadable frame keeps its frame_id, with NaN presence and
    intensity for every openface3 AU and no landmarks.
    """
    video = write_video(N_FRAMES)
    monkeypatch.setattr(cv2, "VideoCapture", _UnreadableFrameCapture)

    with pytest.warns(UserWarning) as record:
        results = _injected(_tensor_heads(), None).detect_video(video)

    assert [result.frame_id for result in results] == list(range(N_FRAMES))
    lost = results[UNREADABLE_FRAME]
    for values in (lost.au_presence, lost.au_intensity):
        assert set(values) == set(STANDARD_AU_SETS["openface3"])
        assert all(np.isnan(value) for value in values.values())
    assert lost.landmarks is None
    assert results[UNREADABLE_FRAME + 1].au_intensity == pytest.approx(
        dict(zip(STANDARD_AU_SETS["openface3"], AU_VALUES[0]))
    )
    assert any(
        UNREADABLE_FRAME in message_numbers(warning.message) and "frame" in str(warning.message)
        for warning in record
    )
