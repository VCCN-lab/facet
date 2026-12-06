"""AU detectors: the abstract base class, one class per detector, an ensemble and a factory."""

from abc import ABC, abstractmethod
import contextlib
from dataclasses import dataclass, field, replace
from pathlib import Path
import tempfile
from typing import Optional, Dict, List, Tuple, Union, Any
import numpy as np
import logging
import shutil
import subprocess
import warnings

import importlib.util
import pandas as pd

from ..utils.au_io import AFARMatReader, OpenFaceCSVReader
from .config import (
    AFAR_MATLAB_CONFIG,
    DetectorConfig,
    OPENFACE2_CONFIG,
    OPENFACE3_CONFIG,
    PYAFAR_CONFIG,
    PYFEAT_CONFIG,
    STANDARD_AU_SETS,
    check_intensity_threshold,
    intensity_scale_max,
)

logger = logging.getLogger(__name__)


def _unbatched(output) -> np.ndarray:
    """Convert a model head's output to an array without its batch axis.

    Parameters
    ----------
    output : tensor or numpy.ndarray
        A framework tensor, converted through ``.cpu().numpy()``, or an
        array.

    Returns
    -------
    numpy.ndarray
        The values, with a leading batch axis of a multi-dimensional output
        squeezed away.
    """
    values = output.cpu().numpy() if hasattr(output, "cpu") else output
    return values.squeeze(0) if values.ndim > 1 else values


def _as_landmark_array(landmarks):
    """Convert a detector's landmark output to an array of points.

    Accepts a framework tensor, a NumPy array, a sequence of coordinate pairs,
    or one point set per detected face, as OpenFace 3.0's ``detect_landmarks``
    returns. Of several point sets the first is used: it belongs to ``dets[0]``,
    the face ``FaceDetector.get_face`` crops for the action-unit and emotion
    heads.

    A value of any other shape or type warns and yields ``None``. ``None``
    itself, meaning no landmarks were detected, is returned without a warning.

    Parameters
    ----------
    landmarks : object or None
        Landmark output as the model produced it.

    Returns
    -------
    numpy.ndarray or None
        An ``(N, 2)`` array of points, or ``None`` if there were none or the
        value could not be used.
    """
    if landmarks is None:
        return None

    if hasattr(landmarks, "cpu"):
        return np.asarray(landmarks.cpu().numpy())

    if isinstance(landmarks, np.ndarray):
        return landmarks

    if isinstance(landmarks, (list, tuple)):
        rows = list(landmarks)
        if _is_point_sequence(rows):
            return np.asarray(rows, dtype=float)
        faces = [face for face in rows if _is_point_set(face)]
        if faces:
            return np.asarray(faces[0], dtype=float)

    warnings.warn(
        f"Discarding landmark output of type {type(landmarks).__name__}: it is not a tensor, "
        "an array, a sequence of coordinate pairs or one such sequence per detected face.",
        UserWarning,
    )
    return None


def _is_point_set(value):
    """Report whether a value is one face's worth of coordinate pairs.

    Distinguishes a list of per-face point sets from a flat list of points: a
    row of the former is itself two-dimensional, a row of the latter is a pair
    of numbers.

    Parameters
    ----------
    value : object
        One element of a landmark sequence.

    Returns
    -------
    bool
        True if ``value`` holds coordinate pairs.
    """
    if isinstance(value, np.ndarray):
        return value.ndim == 2 and value.shape[1] == 2
    return isinstance(value, (list, tuple)) and _is_point_sequence(list(value))


def _as_emotion_columns(emotion_logits):
    """Convert an emotion head's output to the columns written for it.

    OpenFace 3.0's multitask model ends in an eight-way linear layer with no
    softmax, and the ``openface-test`` package names none of the classes. The
    logits are written unchanged under indexed names, together with the index
    of the largest logit, the value the toolkit's own ``demo`` reports.

    Parameters
    ----------
    emotion_logits : object or None
        The emotion head's output, with or without a leading batch dimension.

    Returns
    -------
    dict or None
        One ``emotion_logit_<index>`` per class plus ``emotion_index``, or
        ``None`` if the model produced no emotion output.
    """
    if emotion_logits is None:
        return None

    raw = emotion_logits.cpu().numpy() if hasattr(emotion_logits, "cpu") else emotion_logits
    values = np.asarray(raw, dtype=float).reshape(-1)
    if values.size == 0:
        warnings.warn(
            "The emotion head returned no values, so no emotion columns are written.",
            UserWarning,
        )
        return None

    columns = {f"emotion_logit_{index}": float(value) for index, value in enumerate(values)}
    columns["emotion_index"] = int(np.argmax(values))
    return columns


def _is_point_sequence(rows):
    """Report whether every row is a pair of real coordinates.

    Parameters
    ----------
    rows : list
        Candidate landmark rows.

    Returns
    -------
    bool
        True if ``rows`` is non-empty and every row holds two real numbers.
    """
    if not rows:
        return False
    return all(
        isinstance(row, (list, tuple, np.ndarray))
        and len(row) == 2
        and all(isinstance(value, (int, float, np.integer, np.floating)) for value in row)
        for row in rows
    )


@contextlib.contextmanager
def _temp_file(suffix):
    """Create a named temporary file and delete it on exit.

    Parameters
    ----------
    suffix : str
        File extension for the temporary file (e.g., ``'.png'``, ``'.avi'``).

    Yields
    ------
    pathlib.Path
        Path to the temporary file.
    """
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        path = Path(tmp.name)
    yield path
    path.unlink(missing_ok=True)


_TORCH_SPEC = importlib.util.find_spec("torch")


def resolve_device(requested: str) -> str:
    """Resolve a requested compute device against what is available.

    Parameters
    ----------
    requested : str
        Device to resolve: ``'cuda'``, ``'cpu'`` or ``'mps'`` from
        ``DetectorConfig.device``, or a value such as ``'cuda:1'`` from
        OpenFace 3.0's ``extra_params["device"]``.

    Returns
    -------
    str
        ``requested``, or ``'cpu'`` when a CUDA device was asked for and CUDA
        is unavailable.

    Warns
    -----
    UserWarning
        When a CUDA device is requested and unavailable.
    """
    import torch

    if requested.startswith("cuda") and not torch.cuda.is_available():
        warnings.warn(
            f"CUDA device {requested!r} was requested, but CUDA is not available; running on CPU.",
            UserWarning,
        )
        return "cpu"
    return requested


def presence_from_intensity(intensities: Dict[int, float], threshold: float) -> Dict[int, float]:
    """Derive AU presence by thresholding intensity.

    Used for py-feat, OpenFace 3.0 and the MATLAB AFAR toolbox, which predict
    no presence of their own. OpenFace 2.x presence comes from its ``AU*_c``
    columns and PyAFAR's is its occurrence probability. ``threshold`` must be
    on the intensities' scale.

    Parameters
    ----------
    intensities : dict of {int: float}
        Predicted intensity per AU identifier; NaN marks a missing value.
    threshold : float
        Intensity above which an AU counts as present. The comparison is
        strict: an intensity equal to the threshold counts as absent.

    Returns
    -------
    dict of {int: float}
        1.0 for each AU above the threshold, NaN for each AU whose intensity
        is NaN, and 0.0 for the rest, with one entry per AU given.
    """
    return {au_id: _thresholded(value, threshold) for au_id, value in intensities.items()}


def _thresholded(value: float, threshold: float) -> float:
    """Threshold one intensity into a presence value.

    Parameters
    ----------
    value : float
        Intensity, NaN when missing.
    threshold : float
        Intensity above which the AU counts as present.

    Returns
    -------
    float
        1.0 above ``threshold``, NaN for a NaN ``value``, and 0.0 otherwise.
    """
    if np.isnan(value):
        return float("nan")
    return 1.0 if value > threshold else 0.0


def _check_frame_window(start_frame: int, end_frame: Optional[int], stride: int) -> None:
    """Raise if the frame window ``[start_frame, end_frame)`` at ``stride`` holds no frames.

    Parameters
    ----------
    start_frame : int
        First frame of the window.
    end_frame : int or None
        Frame the window stops before; None selects every frame from
        ``start_frame`` on.
    stride : int
        Step between the frames of the window.

    Raises
    ------
    ValueError
        If ``start_frame`` is below 0 or ``stride`` below 1, naming the
        parameter and its value, or if ``end_frame`` is not None and at or
        before ``start_frame``.
    """
    from ..utils.video_utils import _check_start_and_stride

    _check_start_and_stride(start_frame, stride)
    if end_frame is not None and end_frame <= start_frame:
        raise ValueError(
            f"end_frame={end_frame} selects no frames: it must be greater than start_frame={start_frame}. "
            "Pass end_frame=None to read every frame from start_frame on."
        )


def _video_frame_count(video_path: Union[str, Path]) -> int:
    """Read the number of frames a video file reports.

    Parameters
    ----------
    video_path : str or pathlib.Path
        Path to the video file.

    Returns
    -------
    int
        The video's frame count, as OpenCV reads it from the file.

    Raises
    ------
    FileNotFoundError
        If ``video_path`` does not exist.
    ValueError
        If OpenCV cannot open the video, or the video holds no frames.
    """
    from ..utils.video_utils import VideoFrameExtractor

    with VideoFrameExtractor(video_path, show_progress=False) as extractor:
        return extractor.total_frames


def _check_video_window(
    video_path: Union[str, Path], start_frame: int, end_frame: Optional[int], stride: int
) -> int:
    """Raise if the frame window is empty or reaches past the frames of a video.

    The window ``[start_frame, end_frame)`` at ``stride`` is checked for
    holding frames first, then against the frame count of the video file. An
    ``end_frame`` equal to the frame count selects every frame up to the
    last one.

    Parameters
    ----------
    video_path : str or pathlib.Path
        Path to the video file.
    start_frame : int
        First frame of the window.
    end_frame : int or None
        Frame the window stops before; None selects every frame from
        ``start_frame`` on.
    stride : int
        Step between the frames of the window.

    Returns
    -------
    int
        The video's frame count.

    Raises
    ------
    ValueError
        If ``start_frame`` is below 0 or ``stride`` below 1; if ``end_frame``
        is not None and at or before ``start_frame``; if ``end_frame`` is
        greater than the video's frame count; or if ``start_frame`` is at or
        past the video's frame count. The message names the offending value,
        and the frame count where it is compared with it.
    FileNotFoundError
        If ``video_path`` does not exist.
    """
    _check_frame_window(start_frame, end_frame, stride)
    n_frames = _video_frame_count(video_path)
    if end_frame is not None and end_frame > n_frames:
        raise ValueError(
            f"end_frame={end_frame} is past the end of {video_path}, which has {n_frames} frames. "
            f"Pass an end_frame of at most {n_frames}, or end_frame=None to read to the last frame."
        )
    if start_frame >= n_frames:
        raise ValueError(
            f"start_frame={start_frame} is at or past the end of {video_path}, which has {n_frames} frames. "
            f"Pass a start_frame below {n_frames}."
        )
    return n_frames


def _check_output_frame_count(n_output: int, n_video: int, tool: str, video_path: Union[str, Path]) -> None:
    """Raise if a detector's output holds a different number of frames than its video.

    Parameters
    ----------
    n_output : int
        Number of frames in the detector's output.
    n_video : int
        The video's frame count.
    tool : str
        Name of the tool that wrote the output, for the message.
    video_path : str or pathlib.Path
        Path to the video file.

    Raises
    ------
    ValueError
        If ``n_output`` differs from ``n_video``, naming both counts.
    """
    if n_output != n_video:
        raise ValueError(
            f"{tool} reported {n_output} frames for {video_path}, which has {n_video} frames, "
            "so its rows cannot be matched to the video's frames."
        )


def _write_one_frame_video(image: np.ndarray, video_path: Path, codec: str) -> None:
    """Write an RGB image as a one-frame video at 1 frame per second.

    Parameters
    ----------
    image : numpy.ndarray
        Image of shape ``(H, W, 3)`` in RGB order.
    video_path : pathlib.Path
        File to write.
    codec : str
        FourCC code of the codec, such as ``"MJPG"`` or ``"mp4v"``.
    """
    import cv2

    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*codec), 1.0, (image.shape[1], image.shape[0])
    )
    writer.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    writer.release()


def _window_frames(start_frame: int, end_frame: Optional[int], stride: int, n_frames: int) -> range:
    """Return the frame numbers of a window over a video of ``n_frames`` frames.

    Parameters
    ----------
    start_frame : int
        First frame of the window.
    end_frame : int or None
        Frame the window stops before; None stops at ``n_frames``.
    stride : int
        Step between the frames of the window.
    n_frames : int
        The video's frame count.

    Returns
    -------
    range
        ``range(start_frame, stop, stride)``, where ``stop`` is ``end_frame``,
        or ``n_frames`` when ``end_frame`` is None.
    """
    return range(start_frame, n_frames if end_frame is None else end_frame, stride)


@dataclass
class AUResult:
    """
    Result from AU detection on a single frame or image.

    Attributes
    ----------
    au_presence : dict of int to float
        AU ID mapped to presence: 0 or 1 for OpenFace 2.x, py-feat,
        OpenFace 3.0 and the MATLAB AFAR toolbox, and an occurrence
        probability in [0, 1] for PyAFAR. NaN marks a frame without a value.
    au_intensity : dict of int to float
        AU ID mapped to intensity on the detector's native scale: 0-5 for
        OpenFace 2.x and PyAFAR, 0-1 for py-feat and OpenFace 3.0, and a
        probability in [0, 1] for the MATLAB AFAR toolbox.
        :func:`~facet.au_detection.config.intensity_scale_max` returns the
        top of each scale.
    landmarks : np.ndarray or None
        Facial landmarks as an (N, 2) array, or None.
    confidence : float
        Detection confidence (default 1.0).
    frame_id : int or None
        Frame number, for results from a video.
    timestamp : float or None
        Time in seconds, for results from a video.
    head_pose : dict of str to float or None
        ``pitch``, ``yaw`` and ``roll``, where the detector provides them.
    metadata : dict
        Detector-specific output, such as emotions.
    """

    au_presence: Dict[int, float] = field(default_factory=dict)
    au_intensity: Dict[int, float] = field(default_factory=dict)
    landmarks: Optional[np.ndarray] = None
    confidence: float = 1.0
    frame_id: Optional[int] = None
    timestamp: Optional[float] = None
    head_pose: Optional[Dict[str, float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get_active_aus(self, threshold: float = 0.5) -> List[int]:
        """Return the AUs whose presence meets a threshold.

        Parameters
        ----------
        threshold : float, optional
            Smallest presence value at which an AU counts as active.
            Default is 0.5.

        Returns
        -------
        list of int
            AU IDs whose presence is at or above ``threshold``.
        """
        return [au_id for au_id, prob in self.au_presence.items() if prob >= threshold]

    def to_dict(self) -> Dict[str, Any]:
        """Convert the result to a dictionary for serialization.

        Returns
        -------
        dict of str to Any
            Every field of the result, keyed by field name, with
            ``landmarks`` as a nested list, or ``None`` when there are no
            landmarks.
        """
        return {
            "au_presence": self.au_presence,
            "au_intensity": self.au_intensity,
            "landmarks": self.landmarks.tolist() if self.landmarks is not None else None,
            "confidence": self.confidence,
            "frame_id": self.frame_id,
            "timestamp": self.timestamp,
            "head_pose": self.head_pose,
            "metadata": self.metadata,
        }


def _lost_frame_result(au_presence_ids: List[int], au_intensity_ids: List[int], **fields) -> AUResult:
    """Build the result of a frame a detector has no values for.

    Parameters
    ----------
    au_presence_ids : list of int
        AUs whose presence the detector reports.
    au_intensity_ids : list of int
        AUs whose intensity the detector reports.
    **fields
        Further AUResult fields, such as ``frame_id`` and ``metadata``.

    Returns
    -------
    AUResult
        NaN presence and intensity for every AU given, a NaN confidence,
        and no landmarks or head pose.
    """
    return AUResult(
        au_presence={au_id: float("nan") for au_id in au_presence_ids},
        au_intensity={au_id: float("nan") for au_id in au_intensity_ids},
        confidence=float("nan"),
        **fields,
    )


def _output_directory(path: Optional[str], prefix: str) -> Path:
    """Return a detector's output directory, creating it if needed.

    Parameters
    ----------
    path : str or None
        Configured directory. A new temporary directory is made if None.
    prefix : str
        Name prefix for a temporary directory.

    Returns
    -------
    Path
        The existing directory.
    """
    if path is None:
        return Path(tempfile.mkdtemp(prefix=prefix))
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


class AUDetector(ABC):
    """
    Abstract base class for all AU detectors.

    Subclasses implement ``initialize``, ``detect`` and ``get_available_aus``.
    ``detect_batch`` calls ``detect`` per image, and detectors that read
    video override ``detect_video``.
    """

    def __init__(self, config: Optional[DetectorConfig] = None):
        """Store the configuration and mark the detector uninitialized.

        Parameters
        ----------
        config : DetectorConfig, optional
            Detector configuration. ``None`` gives
            ``DetectorConfig(model_name="base")``.
        """
        self.model = None
        self.is_initialized = False
        self.config = config or DetectorConfig(model_name="base")

    @property
    def config(self) -> DetectorConfig:
        """The detector's configuration.

        Setting it re-derives every setting taken from it and marks the
        detector as needing :meth:`initialize` again.

        Returns
        -------
        DetectorConfig
            The configuration in use.
        """
        return self._config

    @config.setter
    def config(self, config: DetectorConfig) -> None:
        """Replace the configuration, re-derive its settings and mark the detector uninitialized.

        Parameters
        ----------
        config : DetectorConfig
            The configuration to use.

        Raises
        ------
        ValueError
            If a detector checks its settings when they are derived and
            ``config`` fails the check, such as an ``intensity_threshold``
            at or above the top of the detector's intensity scale.
        """
        self._config = config
        self.is_initialized = False
        self._apply_config()

    def _apply_config(self) -> None:
        """Derive settings from ``self.config``; called whenever it is set."""

    @abstractmethod
    def initialize(self) -> None:
        """Load the model weights and prepare the detector for inference.

        Must set ``self.is_initialized = True`` when complete.
        """
        pass

    @abstractmethod
    def detect(self, image: np.ndarray) -> AUResult:
        """Detect AUs in a single image.

        Parameters
        ----------
        image : numpy.ndarray
            Input image as array of shape ``(H, W, 3)`` in RGB format.

        Returns
        -------
        AUResult
            Detection result containing AU presence and intensity.
        """
        pass

    def detect_batch(self, images: List[np.ndarray]) -> List[AUResult]:
        """Detect AUs in a batch of images.

        Calls :meth:`detect` on each image in turn.

        Parameters
        ----------
        images : list of numpy.ndarray
            Input images, each of shape ``(H, W, 3)`` in RGB format.

        Returns
        -------
        list of AUResult
            One detection result per input image.
        """
        return [self.detect(img) for img in images]

    @abstractmethod
    def get_available_aus(self) -> List[int]:
        """Return the AU IDs this detector reports.

        Returns
        -------
        list of int
            Sorted AU IDs.
        """
        pass

    def detect_video(
        self, video_path: Union[str, Path], start_frame: int = 0, end_frame: Optional[int] = None, stride: int = 1
    ) -> List[AUResult]:
        """Detect AUs in a video file.

        Parameters
        ----------
        video_path : str or pathlib.Path
            Path to the video file.
        start_frame : int, optional
            First frame to process. Default is 0.
        end_frame : int or None, optional
            Frame to stop before. ``None`` processes every frame from
            ``start_frame`` on. Default is ``None``.
        stride : int, optional
            Process every *stride*-th frame. Default is 1.

        Returns
        -------
        list of AUResult
            One detection result per processed frame.

        Raises
        ------
        NotImplementedError
            Always, in the base class; detectors that read video override
            this method.
        """
        if not self.is_initialized:
            self.initialize()

        raise NotImplementedError(f"{self.__class__.__name__} does not implement detect_video.")

    def __repr__(self) -> str:
        """Return a human-readable string representation of the detector.

        Returns
        -------
        str
            String showing the class name, model name, and device.
        """
        return f"{self.__class__.__name__}(model={self.config.model_name}, device={self.config.device})"


def _row_head_pose(row) -> Optional[Dict[str, float]]:
    """Read head pose from a result row's ``Pitch``, ``Yaw`` and ``Roll``.

    Parameters
    ----------
    row : dict or pandas.Series
        One frame of a detector's result table.

    Returns
    -------
    dict or None
        ``pitch``, ``yaw`` and ``roll``, or None if any column is missing.
    """
    if not all(column in row for column in ("Pitch", "Yaw", "Roll")):
        return None
    return {"pitch": float(row["Pitch"]), "yaw": float(row["Yaw"]), "roll": float(row["Roll"])}


# py-feat's face box columns, all NaN in the row of an image without a face.
_PYFEAT_FACE_BOX_COLUMNS = ("FaceRectX", "FaceRectY", "FaceRectWidth", "FaceRectHeight")


def _row_has_face(row) -> bool:
    """Tell whether a py-feat result row holds a detected face.

    Parameters
    ----------
    row : pandas.Series
        One row of py-feat's result table.

    Returns
    -------
    bool
        False when the row has face box columns and every one of them is
        NaN, as in py-feat's row for an image without a face; True
        otherwise.
    """
    boxes = [row[column] for column in _PYFEAT_FACE_BOX_COLUMNS if column in row]
    return not boxes or not all(pd.isna(value) for value in boxes)


def _row_landmarks(row, n_points: int) -> Optional[np.ndarray]:
    """Read 2D landmarks from a result row's ``x_<i>`` and ``y_<i>`` columns.

    Parameters
    ----------
    row : dict or pandas.Series
        One frame of a detector's result table.
    n_points : int
        Number of points the detector's landmark model has.

    Returns
    -------
    numpy.ndarray or None
        ``(n, 2)`` array of the points that have both coordinates, or None
        when the row has no ``x_0`` column or no complete point.
    """
    if "x_0" not in row:
        return None
    coords = [
        [float(row[f"x_{i}"]), float(row[f"y_{i}"])]
        for i in range(n_points)
        if f"x_{i}" in row and f"y_{i}" in row
    ]
    return np.array(coords) if coords else None


class PyAFARDetector(AUDetector):
    """
    PyAFAR (Python-based Automated Facial Action Recognition) detector.

    Runs MediaPipe, dlib and TensorFlow/Keras CNN models from the Affect
    Analysis Group (Pitt/CMU) over a whole video and returns per-frame AU
    occurrence and intensity.

    The adult models, trained on BP4D+, report occurrence for 12 AUs and
    intensity for 5.
    """

    # PyAFAR's keys for the occurrence and the intensity AUs
    _OCC_AU_KEYS = [
        "au_1",
        "au_2",
        "au_4",
        "au_6",
        "au_7",
        "au_10",
        "au_12",
        "au_14",
        "au_15",
        "au_17",
        "au_23",
        "au_24",
    ]
    _INT_AU_KEYS = ["au_6", "au_10", "au_12", "au_14", "au_17"]

    def __init__(self, config: Optional[DetectorConfig] = None):
        """Initialize the PyAFARDetector.

        Parameters
        ----------
        config : DetectorConfig, optional
            Detector configuration. Uses ``PYAFAR_CONFIG`` defaults if
            not provided. Relevant ``extra_params`` keys:

            - ``"max_frames"`` (int): Frames PyAFAR accumulates before each
              prediction pass; the whole video is processed. Default is 1000.
            - ``"pid"`` (bool): Run PyAFAR's person tracker, which adds a
              ``Person_ID`` column. Default is ``False``.
        """
        super().__init__(config or PYAFAR_CONFIG)

    def _apply_config(self) -> None:
        """Derive the settings passed to ``adult_afar`` from ``self.config``.

        Warns
        -----
        UserWarning
            If ``config.device`` requests CUDA and CUDA is unavailable; PyAFAR
            runs on the CPU.
        """
        self._gpu = resolve_device(self.config.device) == "cuda"
        self._batch_size = self.config.batch_size
        self._max_frames = self.config.extra_params.get("max_frames", 1000)
        self._pid = self.config.extra_params.get("pid", False)

    def initialize(self) -> None:
        """Check that PyAFAR and its model files are installed.

        Raises
        ------
        ImportError
            If the ``PyAFAR_GUI`` package is not installed.
        FileNotFoundError
            If PyAFAR model files are not found on disk.
        """
        if importlib.util.find_spec("PyAFAR_GUI") is None:
            raise ImportError(
                "PyAFAR is required for PyAFARDetector. "
                "Install via: uv pip install https://github.com/AffectAnalysisGroup/"
                "PyAFAR/releases/download/v4.0.0/PyAFAR_GPU-4.0-py3-none-any.whl"
            )

        # Check that models have been downloaded
        from PyAFAR_GUI import models_dir

        models_path = Path(models_dir)
        if not models_path.exists() or not list(models_path.glob("adult/occ/*.h5")):
            raise FileNotFoundError(
                f"PyAFAR models not found at {models_path}. Run 'download_models' to download them."
            )

        self._cache_model_loading()

        logger.info(f"PyAFAR detector initialized (GPU={self._gpu})")
        self.is_initialized = True

    @staticmethod
    def _cache_model_loading() -> None:
        """Make PyAFAR read each AU model file once per process.

        Replaces ``PyAFAR_GUI.adult_afar.load_model``, which ``adult_afar`` calls
        for every AU of every video, with a memo keyed on the model path and
        the load options. Repeated calls leave an installed memo in place.
        """
        import PyAFAR_GUI.adult_afar as pyafar_adult_afar

        loader = pyafar_adult_afar.load_model
        if getattr(loader, "__name__", "") == "_facet_cached_load_model":
            return

        cache = {}

        def _facet_cached_load_model(model_path, **options):
            """Load ``model_path`` on the first call with these options and return the cached model.

            Parameters
            ----------
            model_path : str or pathlib.Path
                Path of the model file.
            **options
                Keyword arguments passed to PyAFAR's ``load_model``.

            Returns
            -------
            object
                The model ``load_model`` returned for this path and these
                options.
            """
            key = (str(model_path), tuple(sorted(options.items())))
            if key not in cache:
                cache[key] = loader(str(model_path), **options)
            return cache[key]

        pyafar_adult_afar.load_model = _facet_cached_load_model

    @staticmethod
    def _au_key_to_id(key: str) -> int:
        """Convert a PyAFAR AU key string to an integer AU ID.

        Parameters
        ----------
        key : str
            PyAFAR-style AU key, e.g. ``"au_6"``.

        Returns
        -------
        int
            The numeric AU identifier (e.g. ``6``).
        """
        return int(key.split("_")[1])

    def detect(self, image: np.ndarray) -> AUResult:
        """Detect AUs in a single image through a temporary one-frame video.

        Writes the image to a temporary single-frame video and runs
        :meth:`detect_video` on it.

        Parameters
        ----------
        image : numpy.ndarray
            Input image of shape ``(H, W, 3)`` in RGB format.

        Returns
        -------
        AUResult
            The video's one result. Without a face it holds NaN for every AU,
            a NaN confidence, and no landmarks or head pose.
        """
        if not self.is_initialized:
            self.initialize()

        warnings.warn("PyAFAR processes videos; the image runs as a temporary one-frame video.")

        with _temp_file(suffix=".avi") as tmp_path:
            _write_one_frame_video(image, tmp_path, "MJPG")
            return self.detect_video(tmp_path)[0]

    def detect_video(
        self,
        video_path: Union[str, Path],
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        stride: int = 1,
    ) -> List[AUResult]:
        """Detect AUs in a video with the PyAFAR adult model.

        Runs PyAFAR's ``adult_afar`` over the whole video and returns AU
        occurrence and intensity for each frame in the window.

        Parameters
        ----------
        video_path : str or pathlib.Path
            Path to the video file.
        start_frame : int, optional
            First frame to include in results. Default is 0.
        end_frame : int or None, optional
            Frame to stop before. ``None`` includes every frame from
            ``start_frame`` on. Default is ``None``.
        stride : int, optional
            Include every *stride*-th frame. Default is 1.

        Returns
        -------
        list of AUResult
            At least one result per frame of the window, in frame order,
            containing AU occurrence, intensity, landmarks, and head pose
            when available. A frame with several rows in PyAFAR's table, as
            with its person tracker, gives one result per row. A frame
            PyAFAR's table leaves out, where it found no face, gives a result
            with NaN for every AU, a NaN confidence, and no landmarks or head
            pose.

        Raises
        ------
        ValueError
            If ``start_frame`` is below 0 or ``stride`` below 1, naming the
            value; if ``end_frame`` is at or before ``start_frame`` or past
            the video's frame count, or ``start_frame`` is at or past the
            video's frame count. The window is checked before PyAFAR runs.
        FileNotFoundError
            If ``video_path`` does not exist.
        """
        n_frames = _check_video_window(video_path, start_frame, end_frame, stride)
        if not self.is_initialized:
            self.initialize()

        rows = self._rows_by_frame(self._run_adult_afar(Path(video_path)))
        frames = _window_frames(start_frame, end_frame, stride, n_frames)
        return [result for frame_id in frames for result in self._frame_results(rows.get(frame_id, []), frame_id)]

    @staticmethod
    def _rows_by_frame(table: Dict[str, Any]) -> Dict[int, List[Dict[str, Any]]]:
        """Group the rows of ``adult_afar``'s table by frame.

        Parameters
        ----------
        table : dict
            ``adult_afar``'s column-oriented result table.

        Returns
        -------
        dict of {int: list of dict}
            Per frame, its rows in table order. A row's frame is its
            ``Frame`` value, or its position in a table without that column.
        """
        rows = {}
        for row_idx, row in enumerate(pd.DataFrame.from_dict(table).to_dict("records")):
            frame_id = int(row["Frame"]) if "Frame" in row else row_idx
            rows.setdefault(frame_id, []).append(row)
        return rows

    def _frame_results(self, rows: List[Dict[str, Any]], frame_id: int) -> List[AUResult]:
        """Build the results of one frame from its rows of the ``adult_afar`` table.

        Parameters
        ----------
        rows : list of dict
            The frame's rows; empty where PyAFAR found no face.
        frame_id : int
            Frame index to record.

        Returns
        -------
        list of AUResult
            One result per row, or for a frame without rows one result with
            NaN for every AU of the adult models, a NaN confidence, and no
            landmarks or head pose.
        """
        if rows:
            return [self._row_result(row, frame_id) for row in rows]
        occurrence = [self._au_key_to_id(key) for key in self._OCC_AU_KEYS]
        intensity = [self._au_key_to_id(key) for key in self._INT_AU_KEYS]
        metadata = {"detector": "pyafar", "version": "4.0"}
        return [_lost_frame_result(occurrence, intensity, frame_id=frame_id, metadata=metadata)]

    def _run_adult_afar(self, video_path: Path) -> Dict[str, Any]:
        """Run PyAFAR's adult model over a whole video.

        Parameters
        ----------
        video_path : pathlib.Path
            Path to the video file.

        Returns
        -------
        dict
            ``adult_afar``'s column-oriented result table.
        """
        from PyAFAR_GUI.adult_afar import adult_afar

        return adult_afar(
            filename=str(video_path),
            AUs=self._OCC_AU_KEYS,
            GPU=self._gpu,
            max_frames=self._max_frames,
            AU_Int=self._INT_AU_KEYS,
            batch_size=self._batch_size,
            PID=self._pid,
        )

    def _row_result(self, row: Dict[str, Any], frame_id: int) -> AUResult:
        """Build an AUResult from one row of the ``adult_afar`` table.

        Parameters
        ----------
        row : dict
            One frame, keyed by column name.
        frame_id : int
            Frame index to record.

        Returns
        -------
        AUResult
            Occurrence as presence, the five intensities, head pose and the
            468 MediaPipe points where the table has them.
        """
        return AUResult(
            au_presence=self._au_columns(row, "Occ", self._OCC_AU_KEYS),
            au_intensity=self._au_columns(row, "Int", self._INT_AU_KEYS),
            landmarks=_row_landmarks(row, 468),
            confidence=1.0,
            frame_id=frame_id,
            head_pose=_row_head_pose(row),
            metadata={"detector": "pyafar", "version": "4.0"},
        )

    @classmethod
    def _au_columns(cls, row: Dict[str, Any], prefix: str, keys: List[str]) -> Dict[int, float]:
        """Read ``<prefix>_<key>`` columns of a row into a dict keyed by AU id.

        Parameters
        ----------
        row : dict
            One row of PyAFAR's output table.
        prefix : str
            Column prefix, such as ``"Occ"`` or ``"Int"``.
        keys : list of str
            PyAFAR AU keys, such as ``"au_6"``.

        Returns
        -------
        dict of {int: float}
            The value of each ``<prefix>_<key>`` column the row has, keyed by
            AU id.
        """
        return {cls._au_key_to_id(key): float(row[f"{prefix}_{key}"]) for key in keys if f"{prefix}_{key}" in row}

    def get_available_aus(self) -> List[int]:
        """Return the 12 AUs whose occurrence the PyAFAR adult model reports.

        Returns
        -------
        list of int
            AU IDs from the ``"pyafar"`` standard AU set.
        """
        return STANDARD_AU_SETS["pyafar"]


ENSEMBLE_STRATEGIES = ("average", "weighted", "voting")


def _check_strategy(strategy: str) -> None:
    """Raise unless ``strategy`` is one of :data:`ENSEMBLE_STRATEGIES`.

    Parameters
    ----------
    strategy : str
        Ensemble combination strategy.

    Raises
    ------
    ValueError
        If ``strategy`` is unknown.
    """
    if strategy not in ENSEMBLE_STRATEGIES:
        choices = ", ".join(ENSEMBLE_STRATEGIES)
        raise ValueError(f"Unknown ensemble strategy {strategy!r}; use one of {choices}.")


def _combine_values(values: List[float], weights: List[float], strategy: str, kind: str) -> float:
    """Combine one AU's values from the members that report it.

    Parameters
    ----------
    values : list of float
        One value per reporting member.
    weights : list of float
        The same members' weights, used by ``"weighted"``.
    strategy : str
        ``"average"``, ``"weighted"`` or ``"voting"``.
    kind : str
        ``"presence"`` or ``"intensity"``; ``"voting"`` takes a majority of
        presence above 0.5 and the median intensity.

    Returns
    -------
    float
        The combined value.
    """
    if strategy == "average":
        return float(np.mean(values))
    if strategy == "weighted":
        return float(np.average(values, weights=weights))
    if kind == "presence":
        votes = sum(value > 0.5 for value in values)
        return 1.0 if votes > len(values) / 2 else 0.0
    return float(np.median(values))


def _combine_field(
    mappings: List[Dict[int, float]], weights: List[float], strategy: str, kind: str
) -> Dict[int, float]:
    """Combine one AU field across members, each AU over the members reporting it.

    Parameters
    ----------
    mappings : list of dict
        Per member, AU id to value; a missing AU or a NaN value does not
        count as a report.
    weights : list of float
        Per-member weights.
    strategy : str
        Ensemble combination strategy.
    kind : str
        ``"presence"`` or ``"intensity"``.

    Returns
    -------
    dict
        AU id to combined value, NaN for an AU no member reports a value for.
    """
    combined = {}
    for au in sorted(set().union(*mappings)):
        reports = [(m[au], w) for m, w in zip(mappings, weights) if au in m and not np.isnan(m[au])]
        if not reports:
            combined[au] = float("nan")
            continue
        values, member_weights = zip(*reports)
        combined[au] = _combine_values(list(values), list(member_weights), strategy, kind)
    return combined


def _rescaled(intensities: Dict[int, float], scale_max: float) -> Dict[int, float]:
    """Divide every intensity by the top of its detector's scale.

    Parameters
    ----------
    intensities : dict of {int: float}
        Intensity per AU on a detector's native scale.
    scale_max : float
        Top of that scale.

    Returns
    -------
    dict of {int: float}
        The intensities on 0-1, NaN where the input is NaN.
    """
    return {au_id: value / scale_max for au_id, value in intensities.items()}


class EnsembleDetector(AUDetector):
    """
    Ensemble of multiple AU detectors.

    Combines the detectors' per-AU predictions with one of three strategies:
    ``"average"`` takes the mean presence and intensity, ``"weighted"`` the
    weighted mean, and ``"voting"`` a majority vote of presence above 0.5 with
    the median intensity. Each member's intensities are divided by the top of
    its intensity scale before combining, so the combined intensity lies on
    0-1.
    """

    def __init__(
        self, detectors: List[AUDetector], strategy: str = "average", weights: Optional[List[float]] = None
    ):
        """Initialize the EnsembleDetector.

        Parameters
        ----------
        detectors : list of AUDetector
            AU detectors to combine into an ensemble.
        strategy : str, optional
            Combination strategy. One of ``"average"``,
            ``"weighted"``, or ``"voting"``. Default is ``"average"``.
        weights : list of float or None, optional
            Per-detector weights, required when *strategy* is
            ``"weighted"``. Must have the same length as *detectors*.
            Default is ``None``.

        Raises
        ------
        ValueError
            If *strategy* is not one of the three above, if it is
            ``"weighted"`` but *weights* is ``None``, or if the length of
            *weights* does not match *detectors*.
        """
        _check_strategy(strategy)

        super().__init__(DetectorConfig(model_name="ensemble"))
        self.detectors = detectors
        self.strategy = strategy
        self.weights = weights

        if strategy == "weighted" and weights is None:
            raise ValueError("The 'weighted' strategy needs weights: pass one weight per detector.")

        if weights is not None and len(weights) != len(detectors):
            raise ValueError(
                f"Got {len(weights)} weights for {len(detectors)} detectors; pass one weight per detector."
            )

    def initialize(self) -> None:
        """Initialize each member detector that is not initialized."""
        for detector in self.detectors:
            if not detector.is_initialized:
                detector.initialize()
        self.is_initialized = True

    def detect(self, image: np.ndarray) -> AUResult:
        """Detect AUs by combining predictions from all ensemble members.

        Parameters
        ----------
        image : numpy.ndarray
            Input image of shape ``(H, W, 3)`` in RGB format.

        Returns
        -------
        AUResult
            Combined detection result produced by
            :meth:`combine_predictions`.
        """
        if not self.is_initialized:
            self.initialize()

        results = [detector.detect(image) for detector in self.detectors]
        return self.combine_predictions(results)

    def combine_predictions(self, results: List[AUResult]) -> AUResult:
        """Combine predictions from multiple detectors.

        Merges AU presence and intensity across all results using the
        configured strategy (``"average"``, ``"weighted"``, or
        ``"voting"``). Each member's intensities are first divided by the
        top of its intensity scale, found by
        :func:`~facet.au_detection.config.intensity_scale_max` from the
        member's ``config.model_name``. Each AU is combined over the members
        that report a value for it; with ``"weighted"`` the weights of those
        members are renormalized. An AU no member reports a value for is NaN.

        Parameters
        ----------
        results : list of AUResult
            Detection results from each ensemble member, in the order of
            ``self.detectors``.

        Returns
        -------
        AUResult
            Combined result with merged AU presence, merged intensity on 0-1,
            the mean of the members' confidences that are not NaN, and
            landmarks from the first detector that provides them.

        Raises
        ------
        ValueError
            If ``self.strategy`` is not a known strategy, if the number of
            results differs from the number of members, or if no intensity
            scale is declared for a member's ``config.model_name``.
        """
        _check_strategy(self.strategy)
        weights = self.weights if self.weights is not None else [1.0] * len(results)
        confidences = [r.confidence for r in results if not np.isnan(r.confidence)]
        landmarks = next((r.landmarks for r in results if r.landmarks is not None), None)
        intensities = [_rescaled(r.au_intensity, scale) for r, scale in zip(results, self._member_scales(results))]

        return AUResult(
            au_presence=_combine_field([r.au_presence for r in results], weights, self.strategy, "presence"),
            au_intensity=_combine_field(intensities, weights, self.strategy, "intensity"),
            landmarks=landmarks,
            confidence=float(np.mean(confidences)) if confidences else float("nan"),
            metadata={"detector": "ensemble", "strategy": self.strategy, "num_detectors": len(results)},
        )

    def _member_scales(self, results: List[AUResult]) -> List[float]:
        """Return the top of each member's intensity scale.

        Parameters
        ----------
        results : list of AUResult
            One result per member, in the order of ``self.detectors``.

        Returns
        -------
        list of float
            Per member, :func:`~facet.au_detection.config.intensity_scale_max`
            of its ``config.model_name``.

        Raises
        ------
        ValueError
            If the number of results differs from the number of members, or
            no intensity scale is declared for a member's model name.
        """
        if len(results) != len(self.detectors):
            raise ValueError(
                f"Got {len(results)} results for {len(self.detectors)} ensemble members; "
                "pass one result per member, in member order."
            )
        return [intensity_scale_max(detector.config.model_name) for detector in self.detectors]

    def get_available_aus(self) -> List[int]:
        """Return the union of the members' AU sets.

        Returns
        -------
        list of int
            Sorted AU IDs that any member reports.
        """
        all_aus = set()
        for detector in self.detectors:
            all_aus.update(detector.get_available_aus())
        return sorted(list(all_aus))


# FeatureExtraction flags, in command order, and whether each is on by default.
_OPENFACE2_FLAG_DEFAULTS = {"wild": False, "2Dfp": True, "3Dfp": True, "pose": True, "aus": True}


def _openface2_head_pose(rotation: Optional[np.ndarray]) -> Optional[Dict[str, float]]:
    """Read pitch, yaw and roll from an OpenFace 2.x pose rotation.

    Parameters
    ----------
    rotation : numpy.ndarray or None
        The frame's ``pose_Rx``, ``pose_Ry`` and ``pose_Rz`` values, or None
        for a CSV without pose columns.

    Returns
    -------
    dict or None
        ``pitch``, ``yaw`` and ``roll`` in radians, or None when
        ``rotation`` is None.
    """
    if rotation is None:
        return None
    pitch, yaw, roll = (float(value) for value in rotation[:3])
    return {"pitch": pitch, "yaw": yaw, "roll": roll}


def _openface2_result(frame_data: Dict[str, Any], frame_id: Optional[int] = None) -> AUResult:
    """Build an AUResult from one frame of an OpenFace 2.x CSV.

    Parameters
    ----------
    frame_data : dict
        One frame as returned by ``OpenFaceCSVReader.get_frame_data``.
    frame_id : int or None, optional
        Frame index to record. Default is ``None``.

    Returns
    -------
    AUResult
        AU presence and intensity, 2D landmarks, head pose, and the 3D
        landmarks and pose translation in ``metadata``, with OpenFace's own
        per-frame confidence. Values of a frame OpenFace lost are NaN. An
        output missing from the CSV leaves its fields None: ``landmarks``
        for the 2D landmarks, ``metadata["landmarks_3d"]`` for the 3D
        landmarks, and ``head_pose`` and ``metadata["pose_translation"]``
        for pose. Missing AUs leave the presence and intensity dicts empty.
    """
    return AUResult(
        au_presence={au_id: float(val) for au_id, val in frame_data["au_presence"].items()},
        au_intensity={au_id: float(val) for au_id, val in frame_data["au_intensities"].items()},
        landmarks=frame_data["landmarks_2d"],
        confidence=frame_data["confidence"],
        frame_id=frame_id,
        head_pose=_openface2_head_pose(frame_data["pose_rotation"]),
        metadata={
            "detector": "openface2",
            "landmarks_3d": frame_data["landmarks_3d"],
            "pose_translation": frame_data["pose_translation"],
        },
    )


class OpenFace2Detector(AUDetector):
    """
    OpenFace 2.x detector, running the ``FeatureExtraction`` binary.

    Runs the binary in a subprocess and parses its CSV output: 18 AUs with
    presence, 17 of them with intensity, 68-point 2D and 3D landmarks, and
    head pose. Each output switched off through ``extra_params`` leaves its
    result fields None, or its AU dicts empty.
    """

    def __init__(self, config: Optional[DetectorConfig] = None):
        """Initialize the OpenFace2Detector.

        Parameters
        ----------
        config : DetectorConfig, optional
            Detector configuration. Uses ``OPENFACE2_CONFIG`` defaults
            if not provided. Relevant ``extra_params`` keys:

            - ``"binary_path"`` (str): Path to the ``FeatureExtraction``
              binary. ``None`` searches PATH and common installation
              locations.
            - ``"output_dir"`` (str): Directory the CSV output files
              are written to and kept in. When it is not set, each run
              writes into a temporary directory that is removed once the
              CSV has been read.
            - ``"wild"``, ``"2Dfp"``, ``"3Dfp"``, ``"pose"``, ``"aus"``
              (bool): Pass the FeatureExtraction flag of the same name
              (``-wild``, ``-2Dfp``, ...). ``wild`` defaults to False, the
              others to True.
        """
        super().__init__(config or OPENFACE2_CONFIG)

    def _apply_config(self) -> None:
        """Take the binary and output paths from ``self.config``.

        ``self.output_dir`` is the configured output directory, created if
        needed, or None when none is configured.
        """
        self.binary_path = self.config.extra_params.get("binary_path")
        output_dir = self.config.extra_params.get("output_dir")
        self.output_dir = None if output_dir is None else _output_directory(output_dir, "openface_")

    def initialize(self) -> None:
        """Find and verify the OpenFace ``FeatureExtraction`` binary.

        When ``binary_path`` is None, searches PATH, then common
        installation locations.

        Raises
        ------
        FileNotFoundError
            If the OpenFace binary cannot be found.
        RuntimeError
            If ``FeatureExtraction -help`` exits with a code other than 0
            or 1.
        """
        if self.binary_path is None:
            # Search PATH, then common installation locations
            self.binary_path = shutil.which("FeatureExtraction")

            if self.binary_path is None:
                for candidate in [
                    "/usr/local/bin/FeatureExtraction",
                    "/opt/OpenFace/build/bin/FeatureExtraction",
                    Path.home() / "OpenFace/build/bin/FeatureExtraction",
                ]:
                    if Path(candidate).exists():
                        self.binary_path = str(candidate)
                        break

        if self.binary_path is None:
            raise FileNotFoundError(
                "OpenFace's FeatureExtraction binary is not on PATH or in a common installation location. "
                "Install OpenFace 2.x or set extra_params['binary_path']. "
                "See: https://github.com/TadasBaltrusaitis/OpenFace"
            )

        # Check that the binary runs
        result = subprocess.run([self.binary_path, "-help"], capture_output=True, timeout=5)
        if result.returncode not in [0, 1]:  # -help may return 1
            raise RuntimeError(f"{self.binary_path} -help failed: {result.stderr.decode()}")

        self.is_initialized = True

    def detect(self, image: np.ndarray) -> AUResult:
        """Detect AUs in a single image with OpenFace 2.x.

        Saves the image to a temporary PNG file, runs the OpenFace binary on
        it and removes the file. OpenFace's CSV goes to the configured
        ``output_dir`` and stays there; without one it goes to a temporary
        directory that is removed once the CSV has been read.

        Parameters
        ----------
        image : numpy.ndarray
            Input image of shape ``(H, W, 3)`` in RGB format.

        Returns
        -------
        AUResult
            Detection result with AU presence, intensity, landmarks,
            and head pose. The fields of an output switched off in the
            configuration are None, or empty dicts for the AUs.

        Raises
        ------
        RuntimeError
            If the OpenFace subprocess returns a non-zero exit code or
            writes no CSV for the image.
        """
        if not self.is_initialized:
            self.initialize()

        import cv2

        with _temp_file(suffix=".png") as tmp_path:
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(tmp_path), image_bgr)
            return self._run_openface_on_file(tmp_path)

    def detect_video(
        self, video_path: Union[str, Path], start_frame: int = 0, end_frame: Optional[int] = None, stride: int = 1
    ) -> List[AUResult]:
        """Detect AUs in a video file using OpenFace 2.x.

        Runs the OpenFace binary on the video and parses the resulting
        CSV output. The CSV goes to the configured ``output_dir`` and stays
        there; without one it goes to a temporary directory that is removed
        once the CSV has been read.

        Parameters
        ----------
        video_path : str or pathlib.Path
            Path to the video file.
        start_frame : int, optional
            First frame to include. Default is 0.
        end_frame : int or None, optional
            Frame to stop before. ``None`` includes every frame from
            ``start_frame`` on. Default is ``None``.
        stride : int, optional
            Include every *stride*-th frame. Default is 1.

        Returns
        -------
        list of AUResult
            One result per included frame with AU presence, intensity,
            2D landmarks, head pose, and 3D landmark and pose translation
            metadata. The fields of an output switched off in the
            configuration are None, or empty dicts for the AUs.

        Raises
        ------
        ValueError
            If ``start_frame`` is below 0 or ``stride`` below 1, naming the
            value; if ``end_frame`` is at or before ``start_frame`` or past
            the video's frame count, or ``start_frame`` is at or past the
            video's frame count. The window is checked before OpenFace
            runs. Also if OpenFace's CSV holds a different number of frames
            than the video, naming both counts.
        FileNotFoundError
            If ``video_path`` does not exist.
        RuntimeError
            If the OpenFace subprocess returns a non-zero exit code or
            writes no CSV for the video.
        """
        n_frames = _check_video_window(video_path, start_frame, end_frame, stride)
        if not self.is_initialized:
            self.initialize()

        reader = self._read_openface_output(Path(video_path))
        _check_output_frame_count(reader.num_frames, n_frames, "OpenFace", video_path)
        return [
            _openface2_result(reader.get_frame_data(frame_idx), frame_idx)
            for frame_idx in _window_frames(start_frame, end_frame, stride, n_frames)
        ]

    def _run_openface_on_file(self, file_path: Path) -> AUResult:
        """Run the OpenFace binary on a single image file.

        Parameters
        ----------
        file_path : pathlib.Path
            Path to the image file (e.g., PNG or JPEG).

        Returns
        -------
        AUResult
            Parsed detection result from the OpenFace CSV output.

        Raises
        ------
        RuntimeError
            If the OpenFace subprocess returns a non-zero exit code
            or the expected output CSV is not found.
        """
        return _openface2_result(self._read_openface_output(file_path).get_frame_data(0))

    @contextlib.contextmanager
    def _output_location(self):
        """Provide the directory one OpenFace run writes its CSV to.

        Yields
        ------
        pathlib.Path
            The configured ``output_dir``, or a new temporary directory
            that is removed with its contents when the block exits.
        """
        if self.output_dir is not None:
            yield self.output_dir
            return
        with tempfile.TemporaryDirectory(prefix="openface_") as directory:
            yield Path(directory)

    def _read_openface_output(self, input_path: Path) -> OpenFaceCSVReader:
        """Run the OpenFace binary on a file and read its CSV.

        Parameters
        ----------
        input_path : pathlib.Path
            Path to the video or image file.

        Returns
        -------
        OpenFaceCSVReader
            The CSV, read in full before a temporary output directory is
            removed.

        Raises
        ------
        RuntimeError
            If the OpenFace subprocess returns a non-zero exit code or
            writes no CSV for the file.
        """
        with self._output_location() as output_dir:
            return OpenFaceCSVReader(self._run_openface_on_video(input_path, output_dir))

    def _run_openface_on_video(self, video_path: Path, output_dir: Optional[Path] = None) -> Path:
        """Run the OpenFace binary on a video or image file.

        Parameters
        ----------
        video_path : pathlib.Path
            Path to the video or image file.
        output_dir : pathlib.Path or None, optional
            Directory OpenFace writes its CSV to. None uses the configured
            ``output_dir``.

        Returns
        -------
        pathlib.Path
            Path to the generated CSV file containing per-frame
            AU, landmark, and pose data.

        Raises
        ------
        RuntimeError
            If the OpenFace subprocess returns a non-zero exit code
            or the expected output CSV is not found.
        """
        output_dir = self.output_dir if output_dir is None else output_dir
        command = [self.binary_path, "-f", str(video_path), "-out_dir", str(output_dir)]
        result = subprocess.run(command + self._feature_flags(), capture_output=True)

        if result.returncode != 0:
            raise RuntimeError(f"OpenFace failed: {result.stderr.decode()}")

        csv_path = output_dir / f"{video_path.stem}.csv"
        if not csv_path.exists():
            raise RuntimeError(f"OpenFace output CSV not found: {csv_path}")

        return csv_path

    def _feature_flags(self) -> List[str]:
        """The ``FeatureExtraction`` flags the configuration switches on.

        Returns
        -------
        list of str
            ``-wild`` when ``wild`` is set, and ``-2Dfp``, ``-3Dfp``,
            ``-pose`` and ``-aus`` unless their key is set to ``False``.
        """
        params = self.config.extra_params
        return [f"-{key}" for key, default in _OPENFACE2_FLAG_DEFAULTS.items() if params.get(key, default)]

    def get_available_aus(self) -> List[int]:
        """Return the 18 AUs OpenFace 2.x reports.

        Returns
        -------
        list of int
            AU IDs from the ``"openface2"`` standard AU set.
        """
        return STANDARD_AU_SETS["openface2"]


class PyFeatDetector(AUDetector):
    """
    py-feat detector.

    Runs the py-feat library with configurable models for face detection,
    landmark detection, AU detection, emotion recognition and head pose
    estimation. It reports:

    - faces from RetinaFace, MTCNN or FaceBoxes
    - 68-point landmarks
    - 17 AUs with intensity
    - 7 emotions
    - head pose
    """

    _EMOTION_COLUMNS = ("anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral")

    def __init__(self, config: Optional[DetectorConfig] = None):
        """Initialize the PyFeatDetector.

        Parameters
        ----------
        config : DetectorConfig, optional
            Detector configuration. Uses ``PYFEAT_CONFIG`` defaults if
            not provided. Relevant ``extra_params`` keys:

            - ``"detector"`` (str): Face detection model (e.g.,
              ``"retinaface"``).
            - ``"landmark_model"`` (str): Landmark model name.
            - ``"au_model"`` (str): AU detection model name.
            - ``"emotion_model"`` (str): Emotion recognition model name.
            - ``"facepose_model"`` (str): Head pose model name.

        Raises
        ------
        ValueError
            If ``config.intensity_threshold`` is at or above 1.0, the top of
            py-feat's intensity scale.
        """
        super().__init__(config or PYFEAT_CONFIG)

        self.detector_model = None

    def _apply_config(self) -> None:
        """Check ``config.intensity_threshold`` against py-feat's intensity scale.

        Raises
        ------
        ValueError
            If the threshold is at or above the top of the ``pyfeat`` scale.
        """
        check_intensity_threshold(self.config.intensity_threshold, "pyfeat")

    def initialize(self) -> None:
        """Create the py-feat ``Detector`` with the configured models.

        Builds a ``feat.Detector`` from the face detection, landmark, AU,
        emotion and head pose models in ``extra_params``, on the resolved
        device.

        Raises
        ------
        ImportError
            If py-feat is not installed.

        Warns
        -----
        UserWarning
            If CUDA is requested and unavailable; the detector runs on the
            CPU.
        """
        from feat import Detector

        self.detector_model = Detector(
            face_model=self.config.extra_params.get("detector", "retinaface"),
            landmark_model=self.config.extra_params.get("landmark_model", "mobilefacenet"),
            au_model=self.config.extra_params.get("au_model", "xgb"),
            emotion_model=self.config.extra_params.get("emotion_model", "resmasknet"),
            facepose_model=self.config.extra_params.get("facepose_model", "img2pose"),
            device=resolve_device(self.config.device),
        )

        self.is_initialized = True

    def _extract_aus(self, face_result) -> tuple:
        """Extract AU presence and intensity from a py-feat result row.

        Parameters
        ----------
        face_result : pandas.Series
            One detected face.

        Returns
        -------
        tuple of (dict, dict)
            (au_presence, au_intensity) dictionaries keyed by AU id.
        """
        au_intensities = {}
        au_presence = {}
        for au_id in self.get_available_aus():
            au_col = f"AU{au_id:02d}"
            if au_col in face_result:
                au_intensities[au_id] = float(face_result[au_col])
        au_presence = presence_from_intensity(au_intensities, self.config.intensity_threshold)
        return au_presence, au_intensities

    def detect(self, image: np.ndarray) -> AUResult:
        """Detect AUs in a single image using py-feat.

        py-feat reads images from disk, so the array is written to a
        temporary file for the duration of the call.

        Parameters
        ----------
        image : numpy.ndarray
            Input image of shape ``(H, W, 3)`` in RGB format.

        Returns
        -------
        AUResult
            Detection result for the first detected face, including AU
            presence, intensity, 68-point landmarks, and head pose. Emotion
            is not extracted on this route; :meth:`detect_video` extracts
            it. An image without a face, which py-feat reports as an empty
            table or as a row whose face box holds no value, gives the
            result of a lost frame: NaN presence and intensity for every
            py-feat AU, a NaN confidence, and no landmarks or head pose.

        Warns
        -----
        UserWarning
            If py-feat finds more than one face, naming how many; the first
            face py-feat reports is returned.
        """
        if not self.is_initialized:
            self.initialize()

        # py-feat's detect_image reads images from file paths.
        import cv2

        with _temp_file(suffix=".png") as tmp_path:
            cv2.imwrite(str(tmp_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            results = self.detector_model.detect_image(str(tmp_path))

        if len(results) == 0 or not _row_has_face(results.iloc[0]):
            au_ids = self.get_available_aus()
            return _lost_frame_result(au_ids, au_ids, metadata={"detector": "pyfeat"})

        if len(results) > 1:
            warnings.warn(
                f"py-feat found {len(results)} faces in the image; the result holds the first face it reports.",
                UserWarning,
            )
        face_result = results.iloc[0]
        return self._row_result(
            face_result, metadata={"detector": "pyfeat", "face_box": face_result.get("FaceRectangle")}
        )

    def detect_video(
        self,
        video_path: Union[str, Path],
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        stride: int = 1,
    ) -> List[AUResult]:
        """Detect AUs in a video with py-feat's ``detect_video``.

        Runs py-feat's ``detect_video`` and extracts AU, landmark, head
        pose and emotion predictions per frame. Each result's ``frame_id``
        is the video frame number in the ``frame`` column of py-feat's
        table, and the window and stride are applied to that number, with
        the stride counted from ``start_frame``. py-feat steps from frame 0,
        so the stride is passed to it as ``skip_frames`` when
        ``start_frame`` is a multiple of the stride; otherwise py-feat reads
        every frame and the frames off the stride are left out.

        Parameters
        ----------
        video_path : str or pathlib.Path
            Path to the video file.
        start_frame : int, optional
            First frame to include in results. Default is 0.
        end_frame : int or None, optional
            Frame to stop before. ``None`` includes every frame from
            ``start_frame`` on. Default is ``None``.
        stride : int, optional
            Process every *stride*-th frame. Default is 1.

        Returns
        -------
        list of AUResult
            One result per included frame, containing AU presence,
            intensity, 68-point landmarks, head pose, and emotion
            metadata. Of a frame with several faces, the first row py-feat
            reports for it is used.

        Raises
        ------
        ValueError
            If ``start_frame`` is below 0 or ``stride`` below 1, naming the
            value; if ``end_frame`` is at or before ``start_frame`` or past
            the video's frame count, or ``start_frame`` is at or past the
            video's frame count; or if py-feat's table has no ``frame``
            column. The window is checked against the frame count of the
            video file before py-feat runs.
        FileNotFoundError
            If ``video_path`` does not exist.

        Warns
        -----
        UserWarning
            Once per video, naming how many frames in the window have more
            than one face.
        """
        _check_video_window(video_path, start_frame, end_frame, stride)
        if not self.is_initialized:
            self.initialize()

        skip_frames = stride if stride > 1 and start_frame % stride == 0 else None
        detection = self._run_detect_video(Path(video_path), skip_frames)
        rows = self._first_face_per_frame(self._frames_in_window(detection, start_frame, end_frame, stride))
        return [self._video_row_result(row) for _, row in rows.iterrows()]

    @staticmethod
    def _frames_in_window(
        detection: pd.DataFrame, start_frame: int, end_frame: Optional[int], stride: int
    ) -> pd.DataFrame:
        """Select the rows of py-feat's table whose frame number lies in the window and on the stride.

        Parameters
        ----------
        detection : pandas.DataFrame
            py-feat's result table, one row per detected face, with a
            ``frame`` column.
        start_frame : int
            First frame to keep.
        end_frame : int or None
            Frame to stop before; None keeps every frame from
            ``start_frame`` on.
        stride : int
            Step between the frames kept, counted from ``start_frame``.

        Returns
        -------
        pandas.DataFrame
            The selected rows, in table order, with a fresh integer index.

        Raises
        ------
        ValueError
            If the table has no ``frame`` column.
        """
        if "frame" not in detection.columns:
            raise ValueError(
                "py-feat's result table has no 'frame' column, so its rows cannot be matched to video frames; "
                f"its columns are {list(detection.columns)}."
            )
        table = detection.reset_index(drop=True)
        keep = (table["frame"] >= start_frame) & ((table["frame"] - start_frame) % stride == 0)
        if end_frame is not None:
            keep &= table["frame"] < end_frame
        return table[keep]

    @staticmethod
    def _first_face_per_frame(table: pd.DataFrame) -> pd.DataFrame:
        """Keep the first row of each frame, warning if any frame has several.

        Parameters
        ----------
        table : pandas.DataFrame
            py-feat rows with a ``frame`` column, one row per detected face.

        Returns
        -------
        pandas.DataFrame
            One row per frame: the first row py-feat reports for it.

        Warns
        -----
        UserWarning
            If any frame has more than one row, naming how many such frames
            there are.
        """
        repeated = table["frame"].duplicated(keep="first")
        n_frames = table.loc[repeated, "frame"].nunique()
        if n_frames:
            warnings.warn(
                f"py-feat found more than one face in {n_frames} of the video's frames; "
                "each of these frames keeps the first face py-feat reports for it.",
                UserWarning,
            )
        return table[~repeated]

    def _video_row_result(self, face_result: pd.Series) -> AUResult:
        """Build the AUResult of one video frame from its py-feat row.

        Parameters
        ----------
        face_result : pandas.Series
            One row of py-feat's video table, with a ``frame`` entry.

        Returns
        -------
        AUResult
            The row's values, with ``frame_id`` from ``frame`` and the
            emotions in ``metadata``.
        """
        metadata = {"detector": "pyfeat", "emotions": self._emotions(face_result)}
        return self._row_result(face_result, frame_id=int(face_result["frame"]), metadata=metadata)

    def _run_detect_video(self, video_path: Path, skip_frames: Optional[int]) -> pd.DataFrame:
        """Run py-feat's ``detect_video`` with the configured loader settings.

        Parameters
        ----------
        video_path : pathlib.Path
            Path to the video file.
        skip_frames : int or None
            Step py-feat reads frames at, from frame 0; None reads every
            frame.

        Returns
        -------
        pandas.DataFrame
            py-feat's result table, one row per detected face, with the video
            frame number in its ``frame`` column.
        """
        return self.detector_model.detect_video(
            str(video_path),
            skip_frames=skip_frames,
            batch_size=self.config.batch_size,
            num_workers=self.config.num_workers,
            pin_memory="cuda" in self.config.device,
            output_size=self.config.extra_params.get("output_size", 700),
        )

    def _row_result(self, face_result, **fields) -> AUResult:
        """Build an AUResult from one row of a py-feat result table.

        Parameters
        ----------
        face_result : pandas.Series
            One detected face.
        **fields
            Further AUResult fields, such as ``frame_id`` and ``metadata``.

        Returns
        -------
        AUResult
            AU presence and intensity, 68-point landmarks, head pose, and
            ``FaceScore`` as confidence (NaN when absent).
        """
        au_presence, au_intensities = self._extract_aus(face_result)
        return AUResult(
            au_presence=au_presence,
            au_intensity=au_intensities,
            landmarks=_row_landmarks(face_result, 68),
            confidence=float(face_result.get("FaceScore", np.nan)),
            head_pose=_row_head_pose(face_result),
            **fields,
        )

    @classmethod
    def _emotions(cls, face_result) -> Dict[str, float]:
        """Read the emotion columns a py-feat row has, keyed by emotion.

        Parameters
        ----------
        face_result : pandas.Series
            One row of py-feat's result table.

        Returns
        -------
        dict of {str: float}
            The value of each of py-feat's seven emotion columns the row has.
        """
        return {emotion: float(face_result[emotion]) for emotion in cls._EMOTION_COLUMNS if emotion in face_result}

    def detect_batch(self, images: List[np.ndarray]) -> List[AUResult]:
        """Detect AUs in a batch of images using py-feat.

        Processes each image sequentially via :meth:`detect`.

        Parameters
        ----------
        images : list of numpy.ndarray
            Input images, each of shape ``(H, W, 3)`` in RGB format.

        Returns
        -------
        list of AUResult
            One detection result per input image.
        """
        if not self.is_initialized:
            self.initialize()

        results = []
        for image in images:
            result = self.detect(image)
            results.append(result)

        return results

    def get_available_aus(self) -> List[int]:
        """Return the 17 AUs py-feat reports.

        Returns
        -------
        list of int
            AU IDs from the ``"pyfeat"`` standard AU set.
        """
        return STANDARD_AU_SETS["pyfeat"]


class OpenFace3Detector(AUDetector):
    """
    OpenFace 3.0 detector, running CMU's PyTorch implementation of OpenFace.

    OpenFace 3.0 is distributed as the ``openface-test`` development
    package, whose API may change between versions. The detector reports:

    - the face RetinaFace detects
    - 98-point landmarks from the STAR model, written as detected
    - 8 AUs from the multitask model
    - emotion logits over 8 unnamed classes from the same model
    - head pose as the gaze head's yaw and pitch, with roll written as 0
    """

    def __init__(self, config: Optional[DetectorConfig] = None):
        """Initialize the OpenFace3Detector.

        Parameters
        ----------
        config : DetectorConfig, optional
            Detector configuration. Uses ``OPENFACE3_CONFIG`` defaults
            if not provided. Relevant ``extra_params`` keys:

            - ``"device"`` (str): Compute device, e.g. ``"cuda:1"``.
              When the key is absent, ``config.device`` is used.
            - ``"weights_path"`` (str): Directory containing model
              weight files. Defaults to ``/weights``.

        Raises
        ------
        ValueError
            If ``config.intensity_threshold`` is at or above 1.0, the top of
            OpenFace 3.0's intensity scale.
        """
        super().__init__(config or OPENFACE3_CONFIG)

        self.face_detector = None
        self.landmark_detector = None
        self.multitask_model = None

    def _apply_config(self) -> None:
        """Check ``config.intensity_threshold`` against OpenFace 3.0's intensity scale.

        Raises
        ------
        ValueError
            If the threshold is at or above the top of the ``openface3`` scale.
        """
        check_intensity_threshold(self.config.intensity_threshold, "openface3")

    def initialize(self) -> None:
        """Initialize OpenFace 3.0 face, landmark, and multitask models.

        Loads RetinaFace for face detection, STAR for landmark
        detection, and the multitask predictor for AU, emotion, and
        gaze estimation.

        Raises
        ------
        ImportError
            If PyTorch or the ``openface`` package is not installed.
        """
        self._check_installed()
        warnings.warn(
            "OpenFace 3.0 is in development: the openface-test package's API may change between "
            "versions. OpenFace 2.x and py-feat are released packages.",
            UserWarning,
        )

        device = resolve_device(self.config.extra_params.get("device", self.config.device))
        device, self._device_ids = self._split_device(device)

        weights_path = self.config.extra_params.get("weights_path")
        weights_path = Path("/weights") if weights_path is None else Path(weights_path)

        # RetinaFace loads ./weights/mobilenetV1X0.25_pretrain.tar relative to
        # the working directory, so the models load from the parent of weights_path.
        with contextlib.chdir(weights_path.parent):
            self._load_models(weights_path, device)

        self.is_initialized = True

    @staticmethod
    def _check_installed() -> None:
        """Raise ImportError unless PyTorch and ``openface`` are importable.

        Raises
        ------
        ImportError
            If PyTorch or the ``openface`` package of OpenFace 3.0 is not
            installed, naming the missing one.
        """
        if _TORCH_SPEC is None:
            raise ImportError("OpenFace3Detector needs PyTorch, which is not installed.")

        if importlib.util.find_spec("openface") is None:
            raise ImportError(
                "OpenFace3Detector needs OpenFace 3.0, which is not installed.\n"
                "Install with: uv pip install openface-test\n"
                "Then download weights: openface download --output <dir>, and set\n"
                "extra_params['weights_path'] to <dir> (default /weights).\n"
                "openface-test is a development package whose API may change between versions.\n"
                "See: https://github.com/CMU-MultiComp-Lab/OpenFace-3.0"
            )

    @staticmethod
    def _split_device(device: str) -> Tuple[str, List[int]]:
        """Split a device into the name and ``device_ids`` LandmarkDetector takes.

        Parameters
        ----------
        device : str
            Resolved device, e.g. ``"cpu"``, ``"cuda"`` or ``"cuda:1"``.

        Returns
        -------
        tuple of (str, list of int)
            ``("cuda", [n])`` for ``"cuda:<n>"``, ``(device, [0])`` for
            ``"cuda"``, and ``(device, [-1])`` otherwise.
        """
        if not device.startswith("cuda"):
            return device, [-1]
        if ":" in device:
            return "cuda", [int(device.split(":")[1])]
        return device, [0]

    def _load_models(self, weights_path: Path, device: str) -> None:
        """Load the face, landmark and multitask models from ``weights_path``.

        Parameters
        ----------
        weights_path : pathlib.Path
            Directory holding ``Alignment_RetinaFace.pth``,
            ``Landmark_98.pkl`` and ``MTL_backbone.pth``.
        device : str
            Device name the models load on, such as ``"cpu"`` or ``"cuda"``.
        """
        from openface.face_detection import FaceDetector
        from openface.landmark_detection import LandmarkDetector
        from openface.multitask_model import MultitaskPredictor

        self.face_detector = FaceDetector(
            model_path=str(weights_path / "Alignment_RetinaFace.pth"),
            device=device,
        )

        # LandmarkDetector's STAR config calls init_instance(), which creates a
        # TensorBoard SummaryWriter in a log directory hardcoded upstream. The call
        # sets up training only and is replaced with a no-op while the model loads.
        from openface.STAR.conf.base import Base

        _orig_init_instance = Base.init_instance
        Base.init_instance = lambda self: None
        self.landmark_detector = LandmarkDetector(
            model_path=str(weights_path / "Landmark_98.pkl"),
            device=device,
            device_ids=self._device_ids,
        )
        Base.init_instance = _orig_init_instance

        self.multitask_model = MultitaskPredictor(
            model_path=str(weights_path / "MTL_backbone.pth"),
            device=device,
        )

    def detect(self, image: np.ndarray) -> AUResult:
        """Detect AUs in a single image using OpenFace 3.0.

        Saves the image to a temporary file for face detection, then
        runs landmark detection and multitask prediction for AUs,
        emotions, and gaze.

        Parameters
        ----------
        image : numpy.ndarray
            Input image of shape ``(H, W, 3)`` in RGB format.

        Returns
        -------
        AUResult
            Detection result with AU presence, intensity, landmarks,
            and gaze-based head pose. An image without a face gives the
            result of a lost frame: NaN presence and intensity for every
            OpenFace 3.0 AU, a NaN confidence, and no landmarks or head
            pose.

        Raises
        ------
        ValueError
            If the multitask model's AU head returns a number of values
            other than the 8 the openface3 AU set maps, naming the number.
        """
        if not self.is_initialized:
            self.initialize()

        import cv2

        # Input image is RGB; OpenCV expects BGR on disk.
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cropped_face, dets = self._find_face(image_bgr)

        if cropped_face is None:
            return self._lost_frame()

        # LandmarkDetector.detect_landmarks() accepts a numpy array (BGR).
        landmarks = self.landmark_detector.detect_landmarks(image_bgr, dets)
        emotion_logits, gaze_output, au_output = self.multitask_model.predict(cropped_face)
        au_intensities = self._au_intensities(au_output)

        metadata = {"detector": "openface3", "version": "3.0 (test)", "face_bbox": dets}
        emotions = _as_emotion_columns(emotion_logits)
        if emotions is not None:
            metadata["emotions"] = emotions

        return AUResult(
            au_presence=presence_from_intensity(au_intensities, self.config.intensity_threshold),
            au_intensity=au_intensities,
            landmarks=_as_landmark_array(landmarks),
            confidence=1.0,  # OpenFace 3.0 reports no per-detection confidence
            head_pose=self._gaze_head_pose(gaze_output),
            metadata=metadata,
        )

    def _find_face(self, image_bgr: np.ndarray) -> tuple:
        """Run RetinaFace on a BGR frame.

        ``FaceDetector.get_face()`` reads a file path with ``cv2.imread``,
        so the frame is written to a temporary file first.

        Parameters
        ----------
        image_bgr : numpy.ndarray
            Frame of shape ``(H, W, 3)`` in BGR order.

        Returns
        -------
        tuple
            The cropped face, or None when no face is found, and the
            detections.
        """
        import cv2

        with _temp_file(suffix=".png") as tmp_path:
            cv2.imwrite(str(tmp_path), image_bgr)
            return self.face_detector.get_face(str(tmp_path))

    def _au_intensities(self, au_output) -> Dict[int, float]:
        """Map the AU head's outputs, in order, onto the openface3 AU ids.

        Parameters
        ----------
        au_output : tensor, numpy.ndarray or None
            The AU head, shaped ``(8,)`` or ``(1, 8)``.

        Returns
        -------
        dict of {int: float}
            One intensity per output position, or empty for no output.

        Raises
        ------
        ValueError
            If the output holds a number of values other than the 8 AUs of
            the openface3 set, naming the number.
        """
        if au_output is None:
            return {}
        # The output order follows the upstream demo2.py labels; the
        # package itself names no outputs.
        values = _unbatched(au_output)
        au_ids = self.get_available_aus()
        if len(values) != len(au_ids):
            raise ValueError(
                f"OpenFace 3.0's multitask model returned {len(values)} AU values; facet maps "
                f"{len(au_ids)}, one per AU of the openface3 set {au_ids}."
            )
        return {au_id: float(value) for au_id, value in zip(au_ids, values)}

    def _lost_frame(self) -> AUResult:
        """Return the result of a frame OpenFace 3.0 has no values for.

        Returns
        -------
        AUResult
            NaN presence and intensity for every OpenFace 3.0 AU, a NaN
            confidence, and no landmarks or head pose.
        """
        au_ids = self.get_available_aus()
        return _lost_frame_result(au_ids, au_ids, metadata={"detector": "openface3"})

    @staticmethod
    def _gaze_head_pose(gaze_output) -> Optional[Dict[str, float]]:
        """Read yaw and pitch from the gaze head, with roll 0.

        Parameters
        ----------
        gaze_output : tensor, numpy.ndarray or None
            The gaze head, shaped ``(2,)`` or ``(1, 2)``.

        Returns
        -------
        dict or None
            ``yaw``, ``pitch`` and ``roll``, or None when the head gave
            fewer than two values.
        """
        if gaze_output is None:
            return None
        values = _unbatched(gaze_output)
        if len(values) < 2:
            return None
        # The gaze head has no roll
        return {"yaw": float(values[0]), "pitch": float(values[1]), "roll": 0.0}

    def detect_video(
        self,
        video_path: Union[str, Path],
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        stride: int = 1,
    ) -> List[AUResult]:
        """Detect AUs in a video with OpenFace 3.0, one frame at a time.

        Reads the frames with :class:`~facet.utils.video_utils.VideoFrameExtractor`
        and runs :meth:`detect` on each frame OpenCV reads.

        Parameters
        ----------
        video_path : str or pathlib.Path
            Path to the video file.
        start_frame : int, optional
            First frame to process. Default is 0.
        end_frame : int or None, optional
            Frame to stop before. ``None`` processes every frame from
            ``start_frame`` on. Default is ``None``.
        stride : int, optional
            Process every *stride*-th frame. Default is 1.

        Returns
        -------
        list of AUResult
            One result per frame of the window, with ``frame_id`` and
            ``timestamp`` populated. A frame OpenCV cannot read gives a
            result with NaN presence and intensity for every OpenFace 3.0
            AU, a NaN confidence, and no landmarks or head pose.

        Raises
        ------
        ValueError
            If ``start_frame`` is below 0 or ``stride`` below 1, naming the
            value; if ``end_frame`` is at or before ``start_frame`` or past
            the video's frame count, or ``start_frame`` is at or past the
            video's frame count; or if the video reports a frame rate of 0
            or less.
        FileNotFoundError
            If ``video_path`` does not exist.

        Warns
        -----
        UserWarning
            For each frame OpenCV cannot read, naming the frame.
        """
        _check_frame_window(start_frame, end_frame, stride)
        if not self.is_initialized:
            self.initialize()

        from ..utils.video_utils import VideoFrameExtractor

        with VideoFrameExtractor(
            video_path, start_frame=start_frame, end_frame=end_frame, stride=stride, yield_unreadable=True
        ) as extractor:
            fps = extractor.fps
            if not fps > 0:
                raise ValueError(f"{video_path} reports a frame rate of {fps}; frame timestamps are undefined.")
            return [
                self._video_frame_result(frame, frame_idx, fps) for frame_idx, frame in extractor.extract_frames()
            ]

    def _video_frame_result(self, frame: Optional[np.ndarray], frame_idx: int, fps: float) -> AUResult:
        """Detect AUs in one video frame and record its number and time.

        Parameters
        ----------
        frame : numpy.ndarray or None
            The frame in RGB order, or None for a frame OpenCV could not read.
        frame_idx : int
            Frame number.
        fps : float
            The video's frame rate.

        Returns
        -------
        AUResult
            The frame's :meth:`detect` result, or for a frame without an
            image a result with NaN for every OpenFace 3.0 AU, with
            ``frame_id`` and ``timestamp`` set.
        """
        result = self._lost_frame() if frame is None else self.detect(frame)
        return replace(result, frame_id=frame_idx, timestamp=frame_idx / fps)

    def get_available_aus(self) -> List[int]:
        """Return the 8 AUs the OpenFace 3.0 multitask model reports.

        Returns
        -------
        list of int
            AU IDs from the ``"openface3"`` standard AU set. The
            ``openface-test`` package does not name its eight AU outputs;
            the IDs follow the upstream repository's ``demo2.py``.
        """
        return STANDARD_AU_SETS["openface3"]


_AFAR_TOOLBOX_MODULES = ("zface", "FETA", "AU_detector")


def _matlab_engine():
    """Import the MATLAB Engine API for Python.

    Returns
    -------
    module
        ``matlab.engine``.

    Raises
    ------
    ImportError
        If the ``matlab`` package of the MATLAB Engine API is not installed.
    """
    if importlib.util.find_spec("matlab") is None:
        raise ImportError(
            "The AFAR toolbox runs through the MATLAB Engine API for Python, which is not installed. "
            "It ships with MATLAB and installs from <matlabroot>/extern/engines/python; see "
            "https://www.mathworks.com/help/matlab/matlab_external/install-the-matlab-engine-for-python.html"
        )
    import matlab.engine

    return matlab.engine


def _matlab_string(path: Union[str, Path]) -> str:
    """Write a path as a MATLAB character vector.

    Parameters
    ----------
    path : str or pathlib.Path
        The path to write.

    Returns
    -------
    str
        The path in single quotes, with each single quote inside it
        doubled, so MATLAB reads it back unchanged.
    """
    escaped = str(path).replace("'", "''")
    return f"'{escaped}'"


def _link_into(video_path: Path, directory: Path) -> Path:
    """Create a symbolic link to a video in a directory, under the video's name.

    Parameters
    ----------
    video_path : pathlib.Path
        Path to the video file.
    directory : pathlib.Path
        Directory to create the link in.

    Returns
    -------
    pathlib.Path
        Path of the link, ``directory / video_path.name``.
    """
    link = directory / video_path.name
    link.symlink_to(video_path.resolve())
    return link


class AFARMatlabDetector(AUDetector):
    """
    AFAR detector running the MATLAB AFAR toolbox through the MATLAB Engine API.

    Runs the toolbox's Z-Face, FETA and AU detection steps on a video in a
    MATLAB session started through the MATLAB Engine API for Python, which
    needs a MATLAB installation. The toolbox's AU outputs are probabilities
    in [0, 1]; an AU is present where its probability is above
    ``config.intensity_threshold``.
    """

    def __init__(self, config: Optional[DetectorConfig] = None):
        """Initialize the AFARMatlabDetector.

        Parameters
        ----------
        config : DetectorConfig, optional
            Detector configuration. Uses ``AFAR_MATLAB_CONFIG`` defaults
            if not provided. Relevant ``extra_params`` keys:

            - ``"toolbox_path"`` (str): Path to the AFAR toolbox
              directory (required for ``initialize()``).
            - ``"output_dir"`` (str): Directory for output MAT files.
              A temporary directory is created if not specified.
            - ``"run_zface"``, ``"run_feta"``, ``"run_au"``,
              ``"zface_parallel"``, ``"feta_parallel"``,
              ``"save_zface_video"``, ``"de_identify"`` and ``"verbose"``
              (bool): switches passed to the toolbox's ``runPipeline``.

        Raises
        ------
        ValueError
            If ``config.intensity_threshold`` is at or above 1.0, the top of
            the toolbox's probability scale.
        """
        super().__init__(config or AFAR_MATLAB_CONFIG)

    def _apply_config(self) -> None:
        """Check the intensity threshold and take the toolbox and output paths from ``self.config``.

        Raises
        ------
        ValueError
            If ``config.intensity_threshold`` is at or above the top of the
            ``afar_matlab`` scale.
        """
        check_intensity_threshold(self.config.intensity_threshold, "afar_matlab")
        self.toolbox_path = self.config.extra_params.get("toolbox_path")
        self.output_dir = _output_directory(self.config.extra_params.get("output_dir"), "afar_")

    def initialize(self) -> None:
        """Check that the AFAR toolbox and its modules are present.

        Raises
        ------
        ValueError
            If ``toolbox_path`` was not specified in the configuration.
        FileNotFoundError
            If the toolbox directory, or its ``zface``, ``FETA`` or
            ``AU_detector`` sub-directory, does not exist.
        """
        if self.toolbox_path is None:
            raise ValueError(
                "No AFAR toolbox directory is configured: set config.extra_params['toolbox_path']. "
                "The toolbox is at https://github.com/abeleinin/AFARtoolbox"
            )

        self.toolbox_path = Path(self.toolbox_path)
        if not self.toolbox_path.exists():
            raise FileNotFoundError(f"AFAR toolbox not found: {self.toolbox_path}")

        for module in _AFAR_TOOLBOX_MODULES:
            module_path = self.toolbox_path / module
            if not module_path.is_dir():
                raise FileNotFoundError(
                    f"The AFAR toolbox at {self.toolbox_path} has no {module} module: "
                    f"{module_path} does not exist."
                )

        self.is_initialized = True

    def detect(self, image: np.ndarray) -> AUResult:
        """Detect AUs in a single image through the AFAR toolbox.

        Writes the image as a one-frame video into a new temporary
        directory that holds nothing else, so the toolbox, which runs on
        every video of a directory, runs on that video alone. Then runs
        :meth:`detect_video` on it and removes the directory.

        Parameters
        ----------
        image : numpy.ndarray
            Input image of shape ``(H, W, 3)`` in RGB format.

        Returns
        -------
        AUResult
            The one frame's result.
        """
        warnings.warn(
            "The AFAR toolbox processes videos; the image runs as a temporary one-frame video, "
            "and its result may be unreliable."
        )

        with tempfile.TemporaryDirectory(prefix="afar_image_") as directory:
            video_path = Path(directory) / "image.mp4"
            _write_one_frame_video(image, video_path, "mp4v")
            return self.detect_video(video_path)[0]

    def detect_video(
        self, video_path: Union[str, Path], start_frame: int = 0, end_frame: Optional[int] = None, stride: int = 1
    ) -> List[AUResult]:
        """Detect AUs in a video through the AFAR toolbox.

        Runs the AFAR pipeline's Z-Face, FETA and AU detection steps on a
        new temporary directory that holds only a symbolic link to the
        video under its own name. Reads the MAT file named after the video,
        ``<stem>_au_out.mat``, and removes the directory.

        Parameters
        ----------
        video_path : str or pathlib.Path
            Path to the video file.
        start_frame : int, optional
            First frame to include. Default is 0.
        end_frame : int or None, optional
            Frame to stop before. ``None`` includes every frame from
            ``start_frame`` on. Default is ``None``.
        stride : int, optional
            Include every *stride*-th frame. Default is 1.

        Returns
        -------
        list of AUResult
            One result per included frame, with the toolbox's probabilities
            as intensity and presence 1.0 where a probability is above
            ``config.intensity_threshold``.

        Raises
        ------
        ValueError
            If ``start_frame`` is below 0 or ``stride`` below 1, naming the
            value; if ``end_frame`` is at or before ``start_frame`` or past
            the video's frame count, or ``start_frame`` is at or past the
            video's frame count. The window is checked before the toolbox
            runs. Also if the MAT file holds a different number of frames
            than the video, naming both counts.
        FileNotFoundError
            If ``video_path`` does not exist.
        ImportError
            If the MATLAB Engine API for Python is not installed.
        RuntimeError
            If the toolbox writes no ``<stem>_au_out.mat``, or one holding
            no AU.
        """
        n_frames = _check_video_window(video_path, start_frame, end_frame, stride)
        if not self.is_initialized:
            self.initialize()

        with tempfile.TemporaryDirectory(prefix="afar_video_") as directory:
            mat_path = self._run_afar_pipeline(_link_into(Path(video_path), Path(directory)))
        intensities = AFARMatReader(mat_path).get_au_intensities()
        if not intensities:
            raise RuntimeError(f"The AFAR output {mat_path} holds no AU predictions.")

        _check_output_frame_count(len(next(iter(intensities.values()))), n_frames, "The AFAR toolbox", video_path)
        frames = _window_frames(start_frame, end_frame, stride, n_frames)
        return [self._frame_result(intensities, frame_idx) for frame_idx in frames]

    def _frame_result(self, intensities: Dict[int, np.ndarray], frame_idx: int) -> AUResult:
        """Build the AUResult of one frame from the toolbox's per-AU outputs.

        Parameters
        ----------
        intensities : dict of {int: numpy.ndarray}
            Per AU, the probability in every frame.
        frame_idx : int
            Frame to read.

        Returns
        -------
        AUResult
            The frame's probabilities as intensity, with presence derived
            from them at ``config.intensity_threshold``.
        """
        au_intensity = {au_id: float(values[frame_idx]) for au_id, values in intensities.items()}
        return AUResult(
            au_presence=presence_from_intensity(au_intensity, self.config.intensity_threshold),
            au_intensity=au_intensity,
            confidence=1.0,
            frame_id=frame_idx,
            metadata={"detector": "afar_matlab"},
        )

    def _flag(self, key: str, default: bool) -> str:
        """Return an ``extra_params`` switch as a MATLAB logical literal.

        Parameters
        ----------
        key : str
            Key in ``extra_params``.
        default : bool
            Value used when the key is absent.

        Returns
        -------
        str
            ``"true"`` or ``"false"``.
        """
        return "true" if self.config.extra_params.get(key, default) else "false"

    def _matlab_script(self, video_path: Path) -> str:
        """Return the MATLAB script that runs the toolbox's ``runPipeline`` on a video's directory.

        Parameters
        ----------
        video_path : pathlib.Path
            Path to the video file.

        Returns
        -------
        str
            The script, with every switch written as a MATLAB logical and
            every path as a MATLAB character vector whose single quotes are
            doubled.
        """
        toolbox = Path(self.toolbox_path)
        zface_dir, feta_dir, au_dir = (_matlab_string(toolbox / module) for module in _AFAR_TOOLBOX_MODULES)
        return f"""
        addpath(genpath({_matlab_string(toolbox)}));
        video_dir = {_matlab_string(video_path.parent)};
        out_dir = {_matlab_string(self.output_dir)};
        zface_dir = {zface_dir};
        FETA_dir = {feta_dir};
        AU_dir = {au_dir};

        runPipeline(video_dir, out_dir, zface_dir, FETA_dir, AU_dir, ...
            {self._flag('run_zface', True)}, ...
            {self._flag('run_feta', True)}, ...
            {self._flag('run_au', True)}, ...
            'zface_parallel', {self._flag('zface_parallel', True)}, ...
            'feta_parallel', {self._flag('feta_parallel', True)}, ...
            'zface_save_video', {self._flag('save_zface_video', False)}, ...
            'de_identify', {self._flag('de_identify', False)}, ...
            'verbose', {self._flag('verbose', True)});
        quit;
        """

    def _run_afar_pipeline(self, video_path: Path) -> Path:
        """Run the AFAR toolbox pipeline on a video through the MATLAB Engine API.

        Starts a MATLAB session, runs the Z-Face, FETA and AU detection
        stages in it on every video of the video's directory, and closes it.

        Parameters
        ----------
        video_path : pathlib.Path
            Path to the video file.

        Returns
        -------
        pathlib.Path
            Path to the video's output MAT file, ``<stem>_au_out.mat`` in
            the output directory.

        Raises
        ------
        ImportError
            If the MATLAB Engine API for Python is not installed.
        RuntimeError
            If the output directory holds no ``<stem>_au_out.mat``, naming
            it.
        """
        engine = _matlab_engine().start_matlab()
        engine.eval(self._matlab_script(video_path), nargout=0)
        engine.quit()

        mat_path = self.output_dir / f"{video_path.stem}_au_out.mat"
        if not mat_path.is_file():
            raise RuntimeError(f"The AFAR toolbox wrote no {mat_path.name} to {self.output_dir}.")
        return mat_path

    def get_available_aus(self) -> List[int]:
        """Return the 12 AUs the AFAR toolbox reports.

        Returns
        -------
        list of int
            AU IDs from the ``"afar_matlab"`` standard AU set.
        """
        return STANDARD_AU_SETS["afar_matlab"]


def create_openface_detector(version: str, config: Optional[DetectorConfig] = None) -> AUDetector:
    """Create an OpenFace 2.x, OpenFace 3.0 or py-feat detector.

    Parameters
    ----------
    version : str
        Detector to use. Accepted values:

        - ``"2"``: OpenFace 2.x, running its C++ binary in a subprocess.
        - ``"3"``: OpenFace 3.0, from the ``openface-test`` development
          package.
        - ``"pyfeat"``: py-feat.
    config : DetectorConfig, optional
        Detector configuration passed to the chosen detector.

    Returns
    -------
    AUDetector
        An uninitialized detector instance of the requested type.

    Raises
    ------
    ValueError
        If *version* is not one of ``"2"``, ``"3"``, or ``"pyfeat"``.

    Examples
    --------
    >>> detector = create_openface_detector(version='2')
    >>> detector = create_openface_detector(version='3')
    >>> detector = create_openface_detector(version='pyfeat')
    """
    if version == "2":
        return OpenFace2Detector(config)
    elif version == "3":
        return OpenFace3Detector(config)
    elif version == "pyfeat":
        return PyFeatDetector(config)
    else:
        raise ValueError(
            f"Unknown detector version: {version}. "
            f"Use '2' (OpenFace 2.x binary), '3' (OpenFace 3.0 PyTorch) or 'pyfeat' (py-feat library). "
            f"See 'Detector selection' in the detector overview of the documentation."
        )
