"""
Run AU detection over a BIDS dataset or a directory of videos.

Finds the videos, runs one of four detectors on each, and writes
per-recording TSVs into a ``derivatives/facet-<detector>`` directory.
:func:`read_au_results` reads those TSVs back for analysis.
"""

import json
import logging
import warnings
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .detectors import (
    AFARMatlabDetector,
    AUResult,
    OpenFace2Detector,
    OpenFace3Detector,
    PyAFARDetector,
    PyFeatDetector,
)
from .config import AU_NAMES, intensity_scale_max
from ..data.bids_converter import is_bids_directory

logger = logging.getLogger(__name__)

DETECTOR_VERSIONS = ("openface2", "openface3", "pyafar", "pyfeat", "afar_matlab")

VIDEO_EXTENSIONS = (".avi", ".mp4", ".mov", ".mkv", ".webm")

MODES = ("presence", "intensity", "intensity_rescaled")

MODE_LABELS = {
    "presence": "presence",
    "intensity": "intensity",
    "intensity_rescaled": "intensityRescaled",
    "landmarks": "landmarks",
    "landmarks3d": "landmarks3d",
    "headpose": "headpose",
    "pose6dof": "pose6dof",
    "emotions": "emotions",
}


def discover_bids_videos(
    bids_root: Path,
    subjects: Optional[List[str]] = None,
) -> List[Path]:
    """Find the video files under ``sub-*/beh/`` and ``sub-*/ses-*/beh/`` of a BIDS dataset.

    A video file is one with an extension in :data:`VIDEO_EXTENSIONS`. Each
    one's name must end in ``_beh`` before the extension, the suffix the
    analyses find its derivatives by.

    Parameters
    ----------
    bids_root : Path
        Path to BIDS dataset root.
    subjects : list of str or None, optional
        Subject labels to keep, without the ``sub-`` prefix. None keeps every
        subject.

    Returns
    -------
    list of Path
        Sorted paths of the video files, under the given root.

    Raises
    ------
    ValueError
        If ``bids_root`` is not a BIDS dataset, or it holds no video for the
        selected subjects. Also if a video's name does not end in ``_beh``,
        or two videos in one directory share a stem, naming the videos.
    """
    bids_root = Path(bids_root)
    if not is_bids_directory(bids_root):
        raise ValueError(
            f"'{bids_root}' is not a valid BIDS directory: it is not a directory or has no "
            "dataset_description.json."
        )

    if subjects is not None:
        base_patterns = [f"sub-{sub}/beh/*" for sub in subjects]
        base_patterns += [f"sub-{sub}/ses-*/beh/*" for sub in subjects]
    else:
        base_patterns = ["sub-*/beh/*", "sub-*/ses-*/beh/*"]

    videos = []
    for base in base_patterns:
        for ext in VIDEO_EXTENSIONS:
            videos.extend(bids_root.glob(f"{base}{ext}"))

    videos = sorted(set(videos))

    if not videos:
        selection = "" if subjects is None else f" for subjects {subjects}"
        raise ValueError(
            f"No video files found in BIDS dataset at '{bids_root}'{selection}. "
            f"Supported extensions: {', '.join(VIDEO_EXTENSIONS)}"
        )

    _require_beh_suffix(videos)
    _require_unique_stems(videos)
    return videos


def _require_beh_suffix(videos: List[Path]) -> None:
    """Raise unless every video's name ends in ``_beh`` before its extension.

    Parameters
    ----------
    videos : list of Path
        Videos found under the ``beh`` directories of a BIDS dataset.

    Raises
    ------
    ValueError
        If a video's stem does not end in ``_beh``, naming each such video.
    """
    unsuffixed = [video.name for video in videos if not video.stem.endswith("_beh")]
    if unsuffixed:
        raise ValueError(
            f"Video(s) {', '.join(unsuffixed)} do not end in '_beh', so the analyses would not find "
            f"their derivatives. Rename them to end in '_beh' before the extension."
        )


def _require_unique_stems(videos: List[Path]) -> None:
    """Raise if two videos in one directory share a stem.

    Their outputs are named after the stem, so they would overwrite each
    other.

    Parameters
    ----------
    videos : list of Path
        Video files.

    Raises
    ------
    ValueError
        If two videos in one directory differ only in their extension,
        naming both.
    """
    seen = {}
    for video in sorted(videos):
        key = (video.parent, video.stem)
        if key in seen:
            raise ValueError(
                f"{seen[key]} and {video} share the stem {video.stem!r}, so their outputs would have "
                f"the same names. Keep one of them, or rename the other."
            )
        seen[key] = video


def build_derivatives_path(
    bids_root: Path,
    video_path: Path,
    detector_version: str = "openface2",
) -> Path:
    """Return the derivatives directory for a video file.

    The directory mirrors the video's subject, session and ``beh``
    directories under ``derivatives/facet-<detector>/``. The ``facet-``
    prefix marks the derivative as written by facet.

    Parameters
    ----------
    bids_root : Path
        BIDS dataset root.
    video_path : Path
        Absolute path to the source video.
    detector_version : str, optional
        Detector name (default ``'openface2'``).

    Returns
    -------
    Path
        Path to the derivatives output directory for this recording.
    """
    relative = video_path.parent.relative_to(bids_root)
    return bids_root / "derivatives" / f"facet-{detector_version}" / relative


def rescale_intensities(
    intensities: Dict[int, float],
    max_value: float = 5.0,
) -> Dict[int, float]:
    """Linearly rescale AU intensities from 0-``max_value`` to 0-1.

    Parameters
    ----------
    intensities : dict of {int: float}
        Mapping of AU ID to raw intensity on the 0-``max_value`` scale.
    max_value : float, optional
        Top of the detector's native scale (default 5.0, the FACS scale).

    Returns
    -------
    dict of {int: float}
        Mapping of AU ID to rescaled intensity on the 0-1 scale; a NaN
        intensity stays NaN.

    Raises
    ------
    ValueError
        If an intensity is above ``max_value``, naming the AU and the value.
    """
    for au_id, value in intensities.items():
        if value > max_value:
            raise ValueError(
                f"AU{au_id:02d} intensity {value} is above the scale maximum {max_value}, "
                f"so it cannot be rescaled to 0-1."
            )
    return {au_id: value / max_value for au_id, value in intensities.items()}


def au_results_to_dataframe(
    results: List[AUResult],
    mode: str,
    intensity_max: Optional[float] = None,
) -> pd.DataFrame:
    """Convert a list of AUResult objects into a pandas DataFrame.

    Parameters
    ----------
    results : list of AUResult
        Per-frame detection results.
    mode : str
        One of ``'presence'``, ``'intensity'``, or ``'intensity_rescaled'``.
    intensity_max : float or None, optional
        Top of the detector's native intensity scale, which
        ``'intensity_rescaled'`` divides by. Required for that mode and
        unused otherwise; see :func:`facet.au_detection.config.intensity_scale_max`.

    Returns
    -------
    pandas.DataFrame
        DataFrame with columns ``frame_id``, ``AU01``, ``AU02``, etc.

    Raises
    ------
    ValueError
        If ``results`` is empty, ``mode`` is unknown, ``mode`` is
        ``'intensity_rescaled'`` and ``intensity_max`` is not given, or an
        intensity is above ``intensity_max`` in that mode.
    """
    if not results:
        raise ValueError("results is empty, so no DataFrame can be built.")

    if mode not in MODES:
        raise ValueError(f"Unknown mode '{mode}'. Must be one of {MODES}.")

    if mode == "intensity_rescaled" and intensity_max is None:
        raise ValueError("intensity_max is required for mode 'intensity_rescaled'.")

    rows = []
    for result in results:
        row = {"frame_id": result.frame_id}

        if mode == "presence":
            source = result.au_presence
        elif mode == "intensity":
            source = result.au_intensity
        else:
            source = rescale_intensities(result.au_intensity, max_value=intensity_max)

        for au_id, value in source.items():
            row[f"AU{au_id:02d}"] = value

        rows.append(row)

    df = pd.DataFrame(rows)

    au_cols = sorted([c for c in df.columns if c.startswith("AU")])
    other_cols = [c for c in df.columns if not c.startswith("AU")]
    df = df[other_cols + au_cols]

    return df


def _per_frame_table(results: List[AUResult], extract) -> Optional[pd.DataFrame]:
    """Build a table with one row per result from one extra output.

    Parameters
    ----------
    results : list of AUResult
        Per-frame detection results.
    extract : callable
        Maps one AUResult to a dict of column name to value, or to None when
        the result lacks the output.

    Returns
    -------
    pandas.DataFrame or None
        One row per result in result order, with ``frame_id`` first and the
        value columns in the order the results first report them. A result
        without the output keeps its row with NaN in every value column.
        None if no result has the output.
    """
    values = [extract(result) for result in results]
    if all(row is None for row in values):
        return None
    rows = [{"frame_id": result.frame_id, **(row or {})} for result, row in zip(results, values)]
    return pd.DataFrame(rows)


def _landmark_values(result: AUResult) -> Optional[Dict[str, float]]:
    """Return a result's 2D landmarks as ``x_<i>``/``y_<i>`` values, or None without landmarks.

    Parameters
    ----------
    result : AUResult
        One frame's detection result.

    Returns
    -------
    dict of {str: float} or None
        ``x_<i>`` and ``y_<i>`` per landmark point, or None when the result
        has no landmarks.
    """
    if result.landmarks is None:
        return None
    row = {}
    for i, (x, y) in enumerate(result.landmarks):
        row[f"x_{i}"] = float(x)
        row[f"y_{i}"] = float(y)
    return row


def landmarks_to_dataframe(results: List[AUResult]) -> Optional[pd.DataFrame]:
    """Convert AUResult landmarks into a DataFrame.

    Parameters
    ----------
    results : list of AUResult
        Detection results containing landmark coordinates.

    Returns
    -------
    pandas.DataFrame or None
        DataFrame with one row per result and columns ``frame_id``,
        ``x_0``, ``y_0``, ..., ``x_<n-1>``, ``y_<n-1>`` for the detector's
        n landmarks (68, 98 or 468). A result without landmarks keeps its
        row with NaN coordinates. None if no result contains landmarks.
    """
    return _per_frame_table(results, _landmark_values)


def _head_pose_values(result: AUResult) -> Optional[Dict[str, float]]:
    """Return a result's head pose angles, or None without a head pose.

    Parameters
    ----------
    result : AUResult
        One frame's detection result.

    Returns
    -------
    dict of {str: float} or None
        The head pose angles keyed by name, or None when the result has no
        head pose.
    """
    if result.head_pose is None:
        return None
    return dict(result.head_pose)


def head_pose_to_dataframe(results: List[AUResult]) -> Optional[pd.DataFrame]:
    """Convert AUResult head pose into a DataFrame.

    Parameters
    ----------
    results : list of AUResult
        Detection results containing head pose estimates.

    Returns
    -------
    pandas.DataFrame or None
        DataFrame with one row per result and columns ``frame_id``,
        ``pitch``, ``yaw``, ``roll``. A result without a head pose keeps
        its row with NaN angles. None if no result contains head pose data.
    """
    return _per_frame_table(results, _head_pose_values)


def _emotion_values(result: AUResult) -> Optional[Dict[str, float]]:
    """Return a result's emotion values from metadata, or None when it has none.

    Parameters
    ----------
    result : AUResult
        One frame's detection result.

    Returns
    -------
    dict or None
        The ``emotions`` entry of the result's metadata, or None when it is
        absent or empty.
    """
    emotions = result.metadata.get("emotions")
    if not emotions:
        return None
    return dict(emotions)


def emotions_to_dataframe(results: List[AUResult]) -> Optional[pd.DataFrame]:
    """Convert AUResult emotion predictions into a DataFrame.

    Parameters
    ----------
    results : list of AUResult
        Detection results containing emotion predictions in metadata.

    Returns
    -------
    pandas.DataFrame or None
        DataFrame with one row per result, ``frame_id`` and one column per
        emotion key the detector reports. A result without emotions keeps
        its row with NaN values. None if no result carries emotions.
        py-feat reports its seven named emotions; OpenFace 3.0 reports
        ``emotion_logit_<i>`` and ``emotion_index``.
    """
    return _per_frame_table(results, _emotion_values)


def _landmark_3d_values(result: AUResult) -> Optional[Dict[str, float]]:
    """Return a result's 3D landmarks as ``X_<i>``/``Y_<i>``/``Z_<i>`` values, or None without them.

    Parameters
    ----------
    result : AUResult
        One frame's detection result.

    Returns
    -------
    dict of {str: float} or None
        ``X_<i>``, ``Y_<i>`` and ``Z_<i>`` per landmark point, or None when
        the metadata holds no ``landmarks_3d``.
    """
    lm3d = result.metadata.get("landmarks_3d")
    if lm3d is None:
        return None
    row = {}
    for i in range(len(lm3d)):
        row[f"X_{i}"] = float(lm3d[i, 0])
        row[f"Y_{i}"] = float(lm3d[i, 1])
        row[f"Z_{i}"] = float(lm3d[i, 2])
    return row


def landmarks_3d_to_dataframe(results: List[AUResult]) -> Optional[pd.DataFrame]:
    """Convert AUResult 3D landmarks into a DataFrame.

    Reads ``landmarks_3d`` from ``AUResult.metadata``, which
    ``OpenFace2Detector`` fills.

    Parameters
    ----------
    results : list of AUResult
        Detection results containing 3D landmark arrays in metadata.

    Returns
    -------
    pandas.DataFrame or None
        DataFrame with one row per result and columns ``frame_id``,
        ``X_0``, ``Y_0``, ``Z_0``, ``X_1``, ``Y_1``, ``Z_1``, ... ``X_67``,
        ``Y_67``, ``Z_67``. A result without 3D landmarks keeps its row
        with NaN coordinates. None if no result contains 3D landmarks.
    """
    return _per_frame_table(results, _landmark_3d_values)


def _pose_6dof_values(result: AUResult) -> Optional[Dict[str, float]]:
    """Return a result's translation and rotation, or None when it lacks either.

    Parameters
    ----------
    result : AUResult
        One frame's detection result.

    Returns
    -------
    dict of {str: float} or None
        ``Tx``, ``Ty``, ``Tz`` from ``metadata["pose_translation"]`` and
        ``Rx``, ``Ry``, ``Rz`` from the head pose's pitch, yaw and roll, or
        None when the result lacks either.
    """
    translation = result.metadata.get("pose_translation")
    if result.head_pose is None or translation is None:
        return None
    return {
        "Tx": float(translation[0]),
        "Ty": float(translation[1]),
        "Tz": float(translation[2]),
        "Rx": float(result.head_pose["pitch"]),
        "Ry": float(result.head_pose["yaw"]),
        "Rz": float(result.head_pose["roll"]),
    }


def pose_6dof_to_dataframe(results: List[AUResult]) -> Optional[pd.DataFrame]:
    """Convert AUResult head pose and translation into a 6-DoF DataFrame.

    Extracts rotation from ``head_pose`` (Rx=pitch, Ry=yaw, Rz=roll) and
    translation from ``metadata["pose_translation"]`` (Tx, Ty, Tz).

    Parameters
    ----------
    results : list of AUResult
        Detection results containing head pose and pose translation in
        metadata.

    Returns
    -------
    pandas.DataFrame or None
        DataFrame with one row per result and columns ``frame_id``,
        ``Tx``, ``Ty``, ``Tz``, ``Rx``, ``Ry``, ``Rz``. A result lacking
        the head pose or the translation keeps its row with NaN values.
        None if no result contains both pose and translation data.
    """
    return _per_frame_table(results, _pose_6dof_values)


# Outputs written when the detector supplies the data, such as landmarks and
# pose from OpenFace 2.x or emotions from py-feat.
EXTRA_OUTPUT_CONVERTERS = (
    ("landmarks", landmarks_to_dataframe),
    ("landmarks3d", landmarks_3d_to_dataframe),
    ("headpose", head_pose_to_dataframe),
    ("pose6dof", pose_6dof_to_dataframe),
    ("emotions", emotions_to_dataframe),
)


def discover_derivative_clips(
    derivatives_root: Path, subjects: Optional[List[str]] = None
) -> List[Tuple[str, str, Path]]:
    """Find the clips a detector has written AU derivatives for.

    The search covers ``sub-*/beh`` and ``sub-*/ses-*/beh``.

    Parameters
    ----------
    derivatives_root : Path
        A detector's derivative directory, such as
        ``<bids>/derivatives/facet-openface2``.
    subjects : list of str, optional
        Subject labels to keep, without the ``sub-`` prefix. None keeps all.

    Returns
    -------
    list of tuple
        ``(subject, stem, beh_dir)`` per clip, sorted by path. ``stem`` is
        the filename up to ``_desc-``, so the other outputs of the same clip
        are ``beh_dir / f"{stem}_desc-<mode>_beh.tsv"``.
    """
    derivatives_root = Path(derivatives_root)
    pattern = "*_desc-presence_beh.tsv"
    paths = set(derivatives_root.glob(f"sub-*/beh/{pattern}")) | set(
        derivatives_root.glob(f"sub-*/ses-*/beh/{pattern}")
    )
    clips = []
    for path in sorted(paths):
        subject = path.relative_to(derivatives_root).parts[0].removeprefix("sub-")
        if subjects is not None and subject not in subjects:
            continue
        clips.append((subject, path.name.split("_desc-")[0], path.parent))
    return clips


def read_au_results(beh_dir: Path, stem: str, fps: Optional[float] = None) -> List[AUResult]:
    """Read one clip's AU derivatives back into per-frame results.

    Builds one ``AUResult`` per frame from the clip's ``desc-intensity``
    and ``desc-presence`` files, in the form the analyzers take.

    Parameters
    ----------
    beh_dir : Path
        Directory holding the clip's TSVs.
    stem : str
        Filename up to ``_desc-``, as :func:`discover_derivative_clips`
        returns.
    fps : float, optional
        Frame rate used to set each result's ``timestamp``. None leaves the
        timestamps unset.

    Returns
    -------
    list of AUResult
        One result per frame, in the intensity file's row order, with
        intensity and presence populated for every AU the files carry. Each
        frame's presence is the presence row of the same ``frame_id``.

    Raises
    ------
    FileNotFoundError
        If the intensity or presence file is absent, which means the clip was
        not written by a detector run.
    ValueError
        If the two files cover different ``frame_id`` values, or one repeats
        a ``frame_id``.
    """
    beh_dir = Path(beh_dir)
    intensity_path = beh_dir / f"{stem}_desc-intensity_beh.tsv"
    presence_path = beh_dir / f"{stem}_desc-presence_beh.tsv"
    for path in (intensity_path, presence_path):
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing, so this clip has no AU derivatives to read.")

    intensity = _read_frame_table(intensity_path)
    presence = _read_frame_table(presence_path)
    _require_same_frames(intensity, presence, intensity_path, presence_path)
    presence = presence.loc[intensity.index]
    return [
        _frame_result(frame_id, intensity.loc[frame_id], presence.loc[frame_id], fps)
        for frame_id in intensity.index
    ]


def _read_frame_table(path: Path) -> pd.DataFrame:
    """Read a derivative TSV indexed by its ``frame_id`` column.

    Parameters
    ----------
    path : Path
        The TSV to read.

    Returns
    -------
    pandas.DataFrame
        The table's AU columns, indexed by integer ``frame_id``.

    Raises
    ------
    ValueError
        If a ``frame_id`` appears more than once.
    """
    table = pd.read_csv(path, sep="\t")
    repeated = sorted(set(table["frame_id"][table["frame_id"].duplicated()]))
    if repeated:
        raise ValueError(f"{path.name} repeats frame_id {repeated[:5]}, so its frames cannot be paired.")
    return table.set_index(table["frame_id"].astype(int))[_au_columns(table)]


def _require_same_frames(
    intensity: pd.DataFrame, presence: pd.DataFrame, intensity_path: Path, presence_path: Path
):
    """Raise unless an intensity and a presence table cover the same frames.

    Parameters
    ----------
    intensity, presence : pandas.DataFrame
        Tables indexed by ``frame_id``, as :func:`_read_frame_table` returns them.
    intensity_path, presence_path : Path
        The files they were read from, named in the error.

    Raises
    ------
    ValueError
        If either table holds a ``frame_id`` the other lacks.
    """
    only_intensity = sorted(set(intensity.index) - set(presence.index))
    only_presence = sorted(set(presence.index) - set(intensity.index))
    if only_intensity or only_presence:
        raise ValueError(
            f"{intensity_path.name} and {presence_path.name} cover different frames: frame_id "
            f"{only_intensity[:5]} only in the intensity file, {only_presence[:5]} only in the presence file."
        )


def _frame_result(frame_id: int, intensity: pd.Series, presence: pd.Series, fps: Optional[float]) -> AUResult:
    """Build one frame's result from its intensity and presence rows.

    Parameters
    ----------
    frame_id : int
        The frame's id.
    intensity, presence : pandas.Series
        The frame's row of each table, indexed by AU column name.
    fps : float or None
        Frame rate that sets ``timestamp``; None leaves it unset.

    Returns
    -------
    AUResult
        The frame, with an AU entry for every column of each row.
    """
    frame_id = int(frame_id)
    return AUResult(
        au_intensity={int(column[2:]): float(value) for column, value in intensity.items()},
        au_presence={int(column[2:]): float(value) for column, value in presence.items()},
        frame_id=frame_id,
        timestamp=None if fps is None else frame_id / fps,
    )


def _au_columns(table: pd.DataFrame) -> List[str]:
    """Return a derivative table's AU columns, in file order.

    Parameters
    ----------
    table : pandas.DataFrame
        A table read from a derivative TSV.

    Returns
    -------
    list of str
        The columns whose names start with ``AU``.
    """
    return [column for column in table.columns if column.startswith("AU")]


def write_au_tsv(df: pd.DataFrame, output_path: Path) -> None:
    """Write a DataFrame to a tab-separated file, with NaN as ``n/a``.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame to write.
    output_path : Path
        Destination file path. Parent directories are created if needed.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, sep="\t", index=False, na_rep="n/a")


def generate_output_filename(video_name: str, mode: str) -> str:
    """Return the BIDS-derivatives filename of a video for one output mode.

    The ``desc-<label>`` entity goes before a final ``_beh`` suffix, so
    ``sub-01_task-AU01_beh.mp4`` becomes
    ``sub-01_task-AU01_desc-presence_beh.tsv``. A stem without ``_beh``
    ends in ``_desc-<label>``.

    Parameters
    ----------
    video_name : str
        Original BIDS video filename.
    mode : str
        A key of ``MODE_LABELS``: ``'presence'``, ``'intensity'``,
        ``'intensity_rescaled'``, ``'landmarks'``, ``'landmarks3d'``,
        ``'headpose'``, ``'pose6dof'`` or ``'emotions'``.

    Returns
    -------
    str
        BIDS-derivatives filename with ``.tsv`` extension.
    """
    desc_label = MODE_LABELS[mode]

    stem = Path(video_name).stem
    if stem.endswith("_beh"):
        base = stem[:-4]
        new_stem = f"{base}_desc-{desc_label}_beh"
    else:
        new_stem = f"{stem}_desc-{desc_label}"

    return f"{new_stem}.tsv"


# Pipeline metadata written into each derivatives dataset_description.json.
DETECTOR_PIPELINES = {
    "pyfeat": {
        "Name": "py-feat",
        "Version": version("py-feat"),
        "Description": (
            "AU detection using py-feat (RetinaFace, MobileFaceNet, XGBoost). "
            "Produces per-frame AU intensity (17 AUs, 0-1), AU presence (0/1) "
            "derived from intensity at the configured intensity threshold, "
            "68-point landmarks, head pose, and emotion estimates."
        ),
    },
    "pyafar": {
        "Name": "PyAFAR",
        "Version": "4.0",
        "Description": (
            "AU detection using PyAFAR v4 (TensorFlow/Keras CNN models). "
            "Produces per-frame AU occurrence (12 AUs) and intensity (5 AUs). "
            "Trained on BP4D+ dataset."
        ),
    },
    "openface3": {
        "Name": "OpenFace 3.0",
        "Version": "3.0",
        "Description": (
            "AU detection using OpenFace 3.0 multitask deep learning model. "
            "Produces per-frame AU intensity (0-1), AU presence (0/1) derived "
            "from intensity at the configured intensity threshold, "
            "and rescaled intensity (0-1)."
        ),
    },
    "openface2": {
        "Name": "OpenFace",
        "Version": "2.x",
        "Description": (
            "AU detection using OpenFace 2.x FeatureExtraction binary. "
            "Produces per-frame AU presence (binary occurrence, 0/1), "
            "intensity (0-5 FACS scale), and rescaled intensity (0-1)."
        ),
    },
    "afar_matlab": {
        "Name": "AFAR",
        "Version": "n/a",
        "Description": (
            "AU detection using the AFAR MATLAB toolbox (Z-Face, FETA and its AU models) through the "
            "MATLAB Engine API; the toolbox reports no version. Produces per-frame AU probability (12 AUs, "
            "0-1) as intensity, AU presence (0/1) derived from it at the configured intensity threshold, "
            "and rescaled intensity (0-1), equal to the probability."
        ),
    },
}


def create_derivatives_description(
    derivatives_dir: Path,
    detector_version: str = "openface2",
) -> None:
    """Write ``dataset_description.json`` into a detector's derivatives directory.

    Parameters
    ----------
    derivatives_dir : Path
        Path to the derivatives directory (e.g.
        ``derivatives/facet-openface2/``).
    detector_version : str, optional
        Detector identifier (default ``'openface2'``). It selects the
        pipeline name, version and description written to the file.

    Raises
    ------
    ValueError
        If ``detector_version`` has no entry in :data:`DETECTOR_PIPELINES`;
        nothing is written.
    """
    if detector_version not in DETECTOR_PIPELINES:
        raise ValueError(
            f"Unknown detector {detector_version!r}: no pipeline description exists for it. "
            f"Must be one of {sorted(DETECTOR_PIPELINES)}."
        )
    pipeline = DETECTOR_PIPELINES[detector_version]

    desc = {
        "Name": f"{pipeline['Name']} AU Detection",
        "BIDSVersion": "1.8.0",
        "DatasetType": "derivative",
        "GeneratedBy": [
            {
                "Name": "FACET",
                "Description": ("Facial Action Coding and Evaluation Toolbox"),
            }
        ],
        "PipelineDescription": dict(pipeline),
    }

    with open(derivatives_dir / "dataset_description.json", "w") as f:
        json.dump(desc, f, indent=2)


def _create_detector(detector_version, detector_config, config_overrides, extra_params_overrides):
    """Instantiate and configure the requested AU detector.

    Parameters
    ----------
    detector_version : str
        Detector identifier (e.g. ``'openface2'``, ``'openface3'``,
        ``'pyafar'``, ``'pyfeat'``).
    detector_config : DetectorConfig or None
        Optional configuration object passed to the detector constructor.
    config_overrides : dict or None
        Field-level overrides applied via ``dataclasses.replace`` on the
        detector's config (e.g. ``{'batch_size': 16}``).
    extra_params_overrides : dict or None
        Key-value pairs merged into ``config.extra_params``.

    Returns
    -------
    OpenFace2Detector or OpenFace3Detector or PyAFARDetector or PyFeatDetector
        Configured detector instance ready for inference.

    Raises
    ------
    ValueError
        If ``detector_version`` names no known detector.
    """
    _detector_classes = {
        "afar_matlab": AFARMatlabDetector,
        "openface2": OpenFace2Detector,
        "openface3": OpenFace3Detector,
        "pyafar": PyAFARDetector,
        "pyfeat": PyFeatDetector,
    }
    if detector_version not in _detector_classes:
        raise ValueError(f"Unknown detector {detector_version!r}; must be one of {sorted(_detector_classes)}.")
    detector = _detector_classes[detector_version](config=detector_config)

    if config_overrides:
        detector.config = replace(detector.config, **config_overrides)
    if extra_params_overrides:
        merged = {**detector.config.extra_params, **extra_params_overrides}
        detector.config = replace(detector.config, extra_params=merged)

    return detector


def _write_video_outputs(results, out_dir, video_name, detector_version):
    """Write AU, landmark, head-pose, and emotion TSVs for one video.

    Parameters
    ----------
    results : list of AUResult
        Per-frame detection results for a single video.
    out_dir : Path
        Directory where TSV files will be written.
    video_name : str
        Original video filename, used to derive output filenames.
    detector_version : str
        Detector the results came from. Its intensity scale maximum divides
        the rescaled intensities.

    Returns
    -------
    list of Path
        Paths to all TSV files that were written.

    Warns
    -----
    UserWarning
        If ``results`` is empty; nothing is written.

    Raises
    ------
    ValueError
        If no intensity scale is declared for ``detector_version``.
    """
    intensity_max = intensity_scale_max(detector_version)
    written = []

    if not results:
        warnings.warn(f"No detection results for {video_name}; no output is written.")
        return written

    # The AU outputs, written for every video with results.
    for mode in MODES:
        df = au_results_to_dataframe(results, mode=mode, intensity_max=intensity_max)
        out_path = out_dir / generate_output_filename(video_name, mode=mode)
        write_au_tsv(df, out_path)
        written.append(out_path)

    for mode, converter in EXTRA_OUTPUT_CONVERTERS:
        df = converter(results)
        if df is not None:
            out_path = out_dir / generate_output_filename(video_name, mode=mode)
            write_au_tsv(df, out_path)
            written.append(out_path)

    return written


def process_bids_openface(
    bids_root: Path,
    subjects: Optional[List[str]] = None,
    detector_config=None,
    detector_version: str = "openface2",
    config_overrides: Optional[dict] = None,
    extra_params_overrides: Optional[dict] = None,
) -> dict:
    """Run AU detection on all videos in a BIDS dataset.

    Runs the selected detector on each video and writes TSV files into
    ``derivatives/facet-<detector>/``, under the video's subject, session and
    ``beh`` directories:

    - ``desc-presence``: AU presence. OpenFace 2.x writes its binary
      occurrence (0/1) and PyAFAR its occurrence probability (0-1). For
      OpenFace 3.0 and py-feat, presence is 1 where the AU's intensity is
      above the configured ``intensity_threshold`` and 0 elsewhere.
    - ``desc-intensity``: raw intensity on the detector's native scale
    - ``desc-intensityRescaled``: intensity divided by that scale's maximum (0-1)

    Parameters
    ----------
    bids_root : Path
        Path to BIDS dataset root.
    subjects : list of str or None, optional
        Subject labels to process, without the ``sub-`` prefix. None
        processes every subject.
    detector_config : DetectorConfig or None, optional
        Configuration object passed to the detector constructor.
    detector_version : str, optional
        Detector to use (default ``'openface2'``). Must be one of
        ``'openface2'``, ``'openface3'``, ``'pyafar'``, ``'pyfeat'``.
    config_overrides : dict or None, optional
        Field-level overrides for the detector config (e.g.
        ``{'batch_size': 16, 'device': 'cuda'}``).
    extra_params_overrides : dict or None, optional
        Key-value pairs merged into ``config.extra_params``.

    Returns
    -------
    dict
        Summary with keys ``'videos_processed'`` (int),
        ``'subjects'`` (list of str), and ``'output_files'``
        (list of Path).

    Warns
    -----
    UserWarning
        For a video whose detection returns no result, naming it; nothing is
        written for it and the run continues.

    Raises
    ------
    ValueError
        If ``detector_version`` is unknown, or :func:`discover_bids_videos`
        raises: the dataset holds no video for the selected subjects, a
        video's name does not end in ``_beh``, or two videos in one
        directory share a stem. Nothing is written in these cases.
    """
    if detector_version not in DETECTOR_VERSIONS:
        raise ValueError(f"Unknown detector_version '{detector_version}'; must be one of {DETECTOR_VERSIONS}.")

    bids_root = Path(bids_root)
    videos = discover_bids_videos(bids_root, subjects=subjects)

    detector = _create_detector(
        detector_version,
        detector_config,
        config_overrides,
        extra_params_overrides,
    )

    derivatives_dir = bids_root / "derivatives" / f"facet-{detector_version}"
    derivatives_dir.mkdir(parents=True, exist_ok=True)
    create_derivatives_description(derivatives_dir, detector_version)

    subjects_seen = set()
    output_files = []

    for video_path in videos:
        parts = video_path.relative_to(bids_root).parts
        subject_label = parts[0].replace("sub-", "")
        subjects_seen.add(subject_label)

        logger.info(f"Processing: {video_path.name}")
        results = detector.detect_video(video_path)

        out_dir = build_derivatives_path(bids_root, video_path, detector_version)
        output_files.extend(_write_video_outputs(results, out_dir, video_path.name, detector_version))

    return {
        "videos_processed": len(videos),
        "subjects": sorted(subjects_seen),
        "output_files": output_files,
    }


def discover_video_files(input_dir: Path) -> List[Path]:
    """Find the video files directly inside a directory, without descending into subdirectories.

    Parameters
    ----------
    input_dir : Path
        Directory to search for video files.

    Returns
    -------
    list of Path
        Sorted paths of the video files, under the given root.

    Raises
    ------
    ValueError
        If ``input_dir`` is not a directory, holds no video file, or holds
        two videos that share a stem, naming both.
    """
    input_dir = Path(input_dir)
    if not input_dir.is_dir():
        raise ValueError(f"'{input_dir}' is not a directory.")

    videos = []
    for ext in VIDEO_EXTENSIONS:
        videos.extend(input_dir.glob(f"*{ext}"))

    videos = sorted(set(videos))

    if not videos:
        raise ValueError(
            f"No video files found in '{input_dir}'. Supported extensions: {', '.join(VIDEO_EXTENSIONS)}"
        )

    _require_unique_stems(videos)
    return videos


def generate_directory_output_filename(video_stem: str, mode: str) -> str:
    """Return the output filename of a video outside a BIDS dataset for one output mode.

    Parameters
    ----------
    video_stem : str
        Video filename without extension (e.g. ``'myvideo'``).
    mode : str
        Output mode (e.g. ``'presence'``, ``'intensity'``,
        ``'headpose'``).

    Returns
    -------
    str
        Filename like ``'myvideo_desc-presence_beh.tsv'``.
    """
    desc_label = MODE_LABELS[mode]
    return f"{video_stem}_desc-{desc_label}_beh.tsv"


MODE_DESCRIPTIONS = {
    "presence": "Binary AU occurrence (0/1) per frame",
    "intensity": "AU intensity per frame, on the detector's native 0-IntensityScaleMax scale",
    "intensity_rescaled": "AU intensity divided by IntensityScaleMax (0-1) per frame",
    "landmarks": "2D facial landmarks ({points}-point) per frame",
    "landmarks3d": "3D facial landmarks ({points}-point) per frame",
    "headpose": "Head pose (pitch, yaw, roll) per frame",
    "pose6dof": "6-DoF head pose (Tx, Ty, Tz, Rx, Ry, Rz) per frame",
    "emotions": "Emotion predictions per frame",
}

# PyAFAR's presence is an occurrence probability between 0 and 1.
PROBABILITY_PRESENCE_DETECTORS = ("pyafar",)
PROBABILITY_PRESENCE_DESCRIPTION = "AU occurrence probability (0-1) per frame"

# OpenFace 3.0, py-feat and AFAR (MATLAB) presence is 1 where the intensity is
# above the configured intensity threshold. AFAR's intensity is the toolbox's
# AU probability.
DERIVED_PRESENCE_DETECTORS = ("openface3", "pyfeat", "afar_matlab")
DERIVED_PRESENCE_DESCRIPTION = (
    "AU presence (0/1) per frame, derived from intensity: 1 where the AU's intensity is above the "
    "intensity threshold {threshold}, 0 elsewhere"
)

AU_COLUMN_UNITS = {
    "presence": "binary (0/1)",
    "intensity": "FACS (0-5)",
    "intensity_rescaled": "normalized (0-1)",
}

# Points in each detector's 2D landmark output.
LANDMARK_POINTS = {"openface2": 68, "openface3": 98, "pyafar": 468, "pyfeat": 68}

# Units of each detector's 2D landmarks. PyAFAR reports the coordinates as
# fractions of the image width and height.
LANDMARK_UNITS = {
    "openface2": "pixels",
    "openface3": "pixels",
    "pyafar": "normalized image coordinates (0-1)",
    "pyfeat": "pixels",
}

# Units of each detector's head pose. PyAFAR and py-feat report angles above
# pi on the publication stimuli.
HEADPOSE_UNITS = {"openface2": "radians", "openface3": "radians", "pyafar": "degrees", "pyfeat": "degrees"}

_INTENSITY_MODES = ("intensity", "intensity_rescaled")

# Detectors whose results carry emotions, and detectors whose results carry
# 3D landmarks, in their metadata.
EMOTION_DETECTORS = ("openface3", "pyfeat")
LANDMARK_3D_DETECTORS = ("openface2",)


def _require_output(mode, detector_version):
    """Raise unless ``mode`` is an output facet writes for ``detector_version``.

    Parameters
    ----------
    mode : str
        Output mode, one of the keys of :data:`MODE_DESCRIPTIONS`.
    detector_version : str
        Detector the values came from.

    Raises
    ------
    ValueError
        If ``mode`` is unknown, or names emotions or 3D landmarks for a
        detector that writes none.
    """
    if mode not in MODE_DESCRIPTIONS:
        raise ValueError(f"Unknown output mode {mode!r}; must be one of {sorted(MODE_DESCRIPTIONS)}.")
    if mode == "emotions" and detector_version not in EMOTION_DETECTORS:
        raise ValueError(f"Detector {detector_version!r} writes no emotions; only {EMOTION_DETECTORS} do.")
    if mode == "landmarks3d" and detector_version not in LANDMARK_3D_DETECTORS:
        raise ValueError(f"Detector {detector_version!r} writes no 3D landmarks; only {LANDMARK_3D_DETECTORS} do.")


def _au_column_units(mode, detector_version):
    """Return the units of a mode's AU columns for one detector.

    Parameters
    ----------
    mode : str
        One of the keys of :data:`AU_COLUMN_UNITS`.
    detector_version : str
        Detector the values came from.

    Returns
    -------
    str
        Units string; raw intensity on a scale other than FACS 0-5 is
        reported as its range.
    """
    if mode == "intensity":
        scale = intensity_scale_max(detector_version)
        if scale != 5.0:
            return f"0-{scale:g}"
    if mode == "presence" and detector_version in PROBABILITY_PRESENCE_DETECTORS:
        return "probability (0-1)"
    return AU_COLUMN_UNITS[mode]


EMOTION_COLUMNS = ("anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral")
OPENFACE3_EMOTION_COLUMNS = tuple(f"emotion_logit_{index}" for index in range(8)) + ("emotion_index",)


def _default_emotion_columns(detector_version):
    """Return the emotion columns a detector writes.

    Parameters
    ----------
    detector_version : str
        Detector the values came from.

    Returns
    -------
    tuple of str
        OpenFace 3.0's logits and index, or py-feat's seven named emotions.

    Raises
    ------
    ValueError
        If ``detector_version`` writes no emotions.
    """
    _require_output("emotions", detector_version)
    return OPENFACE3_EMOTION_COLUMNS if detector_version == "openface3" else EMOTION_COLUMNS


def _emotion_column_description(column):
    """Describe one emotion column by its name.

    Parameters
    ----------
    column : str
        A named emotion, ``emotion_logit_<i>`` or ``emotion_index``.

    Returns
    -------
    dict
        The column's sidecar description.
    """
    if column.startswith("emotion_logit_"):
        index = column[len("emotion_logit_") :]
        return {"Description": f"Logit of unnamed emotion class {index}", "Units": "logit"}
    if column == "emotion_index":
        return {"Description": "Index of the largest emotion logit", "Units": "index"}
    return {"Description": f"{column.capitalize()} probability", "Units": "probability (0-1)"}


def _au_column_descriptions(au_columns, unit):
    """Describe AU intensity or presence columns, naming each AU where known.

    Parameters
    ----------
    au_columns : list of str
        Column names such as ``'AU01'``.
    unit : str
        Units string recorded for every column.

    Returns
    -------
    dict
        Mapping of column name to its sidecar description.
    """
    described = {}
    for col in au_columns:
        if col == "frame_id":
            continue
        stripped = col.replace("AU", "")
        au_name = AU_NAMES.get(int(stripped), col) if stripped.isdigit() else col
        described[col] = {"Description": au_name, "Units": unit}
    return described


def _landmark_column_descriptions(axes, unit, points):
    """Describe per-landmark coordinate columns.

    Parameters
    ----------
    axes : str
        Axis prefixes, e.g. ``'xy'`` for 2D or ``'XYZ'`` for 3D.
    unit : str
        Units string recorded for every column.
    points : int
        Number of landmarks.

    Returns
    -------
    dict
        Mapping of column name to its sidecar description.
    """
    return {
        f"{axis}_{i}": {"Description": f"Landmark {i} {axis}-coordinate", "Units": unit}
        for i in range(points)
        for axis in axes
    }


def _landmark_points(mode, columns, detector_version):
    """Count the landmarks of a landmark output.

    Parameters
    ----------
    mode : str
        ``'landmarks'`` or ``'landmarks3d'``.
    columns : list of str or None
        The TSV's columns, or None to use the detector's layout.
    detector_version : str
        Detector the values came from.

    Returns
    -------
    int
        The number of points in ``columns``, or the detector's point count
        when ``columns`` is None. 3D landmarks come from OpenFace 2.x's
        68-point model.

    Raises
    ------
    ValueError
        If ``mode`` is ``'landmarks3d'`` and ``detector_version`` writes no
        3D landmarks.
    """
    _require_output(mode, detector_version)
    prefix = "x_" if mode == "landmarks" else "X_"
    if columns is not None:
        return sum(1 for column in columns if column.startswith(prefix))
    return LANDMARK_POINTS[detector_version] if mode == "landmarks" else 68


def _derived_presence_description(intensity_threshold):
    """Describe presence derived from intensity at a threshold.

    Parameters
    ----------
    intensity_threshold : float or None
        The threshold the presence was derived at, or None when it is not
        given.

    Returns
    -------
    str
        :data:`DERIVED_PRESENCE_DESCRIPTION` naming the threshold's value,
        or the detector's configured threshold when it is None.
    """
    if intensity_threshold is None:
        return DERIVED_PRESENCE_DESCRIPTION.format(threshold="configured for the detector")
    return DERIVED_PRESENCE_DESCRIPTION.format(threshold=f"{intensity_threshold:g}")


def _mode_description(mode, columns, detector_version, intensity_threshold=None):
    """Return the sidecar's overall description of an output.

    Parameters
    ----------
    mode : str
        Output mode, as accepted by :func:`create_output_sidecar`.
    columns : list of str or None
        The TSV's columns, or None to use the detector's layout.
    detector_version : str
        Detector the values came from.
    intensity_threshold : float or None, optional
        Threshold OpenFace 3.0 and py-feat presence was derived at.

    Returns
    -------
    str
        Description of the output, naming the landmark count where it varies
        and, for OpenFace 3.0 and py-feat presence, its derivation from
        intensity.

    Raises
    ------
    ValueError
        If ``mode`` is unknown, or names an output ``detector_version`` does
        not write.
    """
    _require_output(mode, detector_version)
    if mode == "presence" and detector_version in PROBABILITY_PRESENCE_DETECTORS:
        return PROBABILITY_PRESENCE_DESCRIPTION
    if mode == "presence" and detector_version in DERIVED_PRESENCE_DETECTORS:
        return _derived_presence_description(intensity_threshold)
    if mode in ("landmarks", "landmarks3d"):
        return MODE_DESCRIPTIONS[mode].format(points=_landmark_points(mode, columns, detector_version))
    return MODE_DESCRIPTIONS[mode]


def _mode_column_descriptions(mode, au_columns, detector_version, columns=None):
    """Describe every data column of an output TSV for one mode.

    Parameters
    ----------
    mode : str
        Output mode, as accepted by :func:`create_output_sidecar`.
    au_columns : list of str or None
        AU column names, used only for the AU modes.
    detector_version : str
        Detector the values came from, which sets units and default layouts.
    columns : list of str or None, optional
        The TSV's columns, which set the landmark count and the emotion
        columns. None uses the detector's layout.

    Returns
    -------
    dict
        Mapping of column name to its sidecar description, always including
        ``frame_id``.

    Raises
    ------
    ValueError
        If ``mode`` is unknown, or names an output ``detector_version`` does
        not write.
    """
    _require_output(mode, detector_version)
    described = {"frame_id": {"Description": "Frame number (0-indexed)"}}

    if mode in AU_COLUMN_UNITS:
        if au_columns:
            described.update(_au_column_descriptions(au_columns, _au_column_units(mode, detector_version)))
    elif mode == "landmarks":
        points = _landmark_points(mode, columns, detector_version)
        described.update(_landmark_column_descriptions("xy", LANDMARK_UNITS[detector_version], points))
    elif mode == "landmarks3d":
        points = _landmark_points(mode, columns, detector_version)
        described.update(_landmark_column_descriptions("XYZ", "mm", points))
    elif mode == "headpose":
        units = HEADPOSE_UNITS[detector_version]
        described["pitch"] = {"Description": "Head pitch (Rx)", "Units": units}
        described["yaw"] = {"Description": "Head yaw (Ry)", "Units": units}
        described["roll"] = {"Description": "Head roll (Rz)", "Units": units}
    elif mode == "pose6dof":
        for axis, label in (("x", "X"), ("y", "Y"), ("z", "Z")):
            described[f"T{axis}"] = {"Description": f"Translation {label}", "Units": "mm"}
        for axis, label in (("x", "X (pitch)"), ("y", "Y (yaw)"), ("z", "Z (roll)")):
            described[f"R{axis}"] = {"Description": f"Rotation {label}", "Units": "radians"}
    elif mode == "emotions":
        names = [c for c in columns if c != "frame_id"] if columns else _default_emotion_columns(detector_version)
        described.update({name: _emotion_column_description(name) for name in names})

    return described


def create_output_sidecar(
    output_path: Path,
    mode: str,
    source_video: str,
    detector_version: str,
    au_columns: Optional[List[str]] = None,
    columns: Optional[List[str]] = None,
    intensity_threshold: Optional[float] = None,
) -> None:
    """Write the JSON sidecar of an output TSV.

    The sidecar sits next to the TSV and describes its columns, source video
    and detector. A presence sidecar describes the detector's presence:
    OpenFace 2.x's binary occurrence, PyAFAR's occurrence probability, or,
    for OpenFace 3.0 and py-feat, presence derived from intensity at
    ``intensity_threshold``, which the sidecar also records as
    ``IntensityThreshold``.

    Parameters
    ----------
    output_path : Path
        Path to the TSV file. The sidecar has the same stem and a ``.json``
        suffix.
    mode : str
        Output mode (e.g. ``'presence'``, ``'intensity'``,
        ``'landmarks'``).
    source_video : str
        Original video filename.
    detector_version : str
        Detector used (e.g. ``'openface2'``).
    au_columns : list of str or None, optional
        AU column names of the TSV, used for the AU modes.
    columns : list of str or None, optional
        All columns of the TSV, which set the landmark count and the emotion
        columns described. None describes the detector's own layout.
    intensity_threshold : float or None, optional
        Threshold OpenFace 3.0 and py-feat presence was derived at, used for
        their presence sidecars. None leaves ``IntensityThreshold`` out and
        refers to the detector's configured threshold.

    Raises
    ------
    ValueError
        If ``mode`` is unknown, names emotions or 3D landmarks for a detector
        that writes none, or is an intensity mode and no intensity scale is
        declared for ``detector_version``. No sidecar is written.
    """
    sidecar = {
        "Description": _mode_description(mode, columns, detector_version, intensity_threshold),
        "SourceVideo": source_video,
        "Detector": detector_version,
        "GeneratedBy": "FACET",
        "Columns": _mode_column_descriptions(mode, au_columns, detector_version, columns),
    }
    if mode in _INTENSITY_MODES:
        sidecar["IntensityScaleMax"] = intensity_scale_max(detector_version)
    if mode == "presence" and detector_version in DERIVED_PRESENCE_DETECTORS and intensity_threshold is not None:
        sidecar["IntensityThreshold"] = intensity_threshold

    with open(output_path.with_suffix(".json"), "w") as f:
        json.dump(sidecar, f, indent=2)


def _create_directory_project(output_dir, dataset_name, detector_version, overwrite):
    """Create the output project scaffold and its dataset descriptions.

    Parameters
    ----------
    output_dir : Path
        Parent directory that will hold the project directory.
    dataset_name : str
        Name of the project directory to create.
    detector_version : str
        Detector identifier, used for the derivatives directory name.
    overwrite : bool
        If True, rewrite ``dataset_description.json`` when it already exists.

    Returns
    -------
    tuple of Path
        ``(project_dir, stimuli_dir, derivatives_dir)``.
    """
    project_dir = output_dir / dataset_name
    if not project_dir.exists() or overwrite:
        project_dir.mkdir(parents=True, exist_ok=True)

    stimuli_dir = project_dir / "stimuli"
    stimuli_dir.mkdir(parents=True, exist_ok=True)

    derivatives_dir = project_dir / "derivatives" / f"facet-{detector_version}"
    derivatives_dir.mkdir(parents=True, exist_ok=True)

    desc_path = project_dir / "dataset_description.json"
    if not desc_path.exists() or overwrite:
        desc = {
            "Name": dataset_name,
            "BIDSVersion": "1.8.0",
            "DatasetType": "raw",
            "Description": "AU detection results generated by FACET",
            "GeneratedBy": [{"Name": "FACET", "Description": "Facial Action Coding and Evaluation Toolbox"}],
        }
        with open(desc_path, "w") as f:
            json.dump(desc, f, indent=2)

    create_derivatives_description(derivatives_dir, detector_version)
    return project_dir, stimuli_dir, derivatives_dir


def _link_stimuli(videos, stimuli_dir, overwrite):
    """Symlink each source video into the project stimuli directory.

    Parameters
    ----------
    videos : list of Path
        Source video files.
    stimuli_dir : Path
        Directory to create the symlinks in.
    overwrite : bool
        If True, replace an existing link; otherwise leave it in place.
    """
    for video_path in videos:
        link_path = stimuli_dir / video_path.name
        if link_path.exists() or link_path.is_symlink():
            if not overwrite:
                continue
            link_path.unlink()
        link_path.symlink_to(video_path.resolve())


def _write_directory_video_outputs(
    results, video_path, derivatives_dir, detector_version, overwrite, intensity_threshold=None
):
    """Write every TSV and sidecar for one video of a directory run.

    Parameters
    ----------
    results : list of AUResult
        Per-frame detection results for a single video.
    video_path : Path
        Source video, used for output names and sidecar provenance.
    derivatives_dir : Path
        Directory the outputs are written to.
    detector_version : str
        Detector identifier recorded in each sidecar.
    overwrite : bool
        If True, overwrite existing outputs; otherwise skip them with a
        warning.
    intensity_threshold : float or None, optional
        Threshold OpenFace 3.0 and py-feat presence was derived at, recorded
        in their presence sidecars.

    Returns
    -------
    list of Path
        Paths that were written.

    Warns
    -----
    UserWarning
        For each existing output skipped when ``overwrite`` is False, and
        when ``results`` is empty, naming the video; nothing is written for
        it then.
    """
    video_stem = video_path.stem
    written = []

    if not results:
        warnings.warn(f"No detection results for {video_path.name}; no output is written.")
        return written

    for mode in MODES:
        out_path = derivatives_dir / generate_directory_output_filename(video_stem, mode)
        if out_path.exists() and not overwrite:
            warnings.warn(f"Skipping existing file: {out_path}")
            continue
        df = au_results_to_dataframe(results, mode=mode, intensity_max=intensity_scale_max(detector_version))
        write_au_tsv(df, out_path)
        au_cols = [c for c in df.columns if c.startswith("AU")]
        create_output_sidecar(
            out_path,
            mode,
            video_path.name,
            detector_version,
            au_columns=au_cols,
            intensity_threshold=intensity_threshold,
        )
        written.append(out_path)

    for mode, converter in EXTRA_OUTPUT_CONVERTERS:
        df = converter(results)
        if df is None:
            continue
        out_path = derivatives_dir / generate_directory_output_filename(video_stem, mode)
        if out_path.exists() and not overwrite:
            warnings.warn(f"Skipping existing file: {out_path}")
            continue
        write_au_tsv(df, out_path)
        create_output_sidecar(out_path, mode, video_path.name, detector_version, columns=list(df.columns))
        written.append(out_path)

    return written


def process_video_directory(
    input_dir: Path,
    output_dir: Optional[Path] = None,
    dataset_name: str = "ds-FacetAUDetection",
    detector_version: str = "openface2",
    detector_config=None,
    config_overrides: Optional[dict] = None,
    extra_params_overrides: Optional[dict] = None,
    overwrite: bool = False,
) -> dict:
    """Run AU detection on every video in a directory and write a BIDS-like project.

    The project holds a symlink to each video under ``stimuli/``, and the
    detection outputs with one JSON sidecar each under
    ``derivatives/facet-<detector>/``. The presence sidecars of OpenFace 3.0
    and py-feat record the detector's ``intensity_threshold``, at which
    their presence is derived from intensity.

    Parameters
    ----------
    input_dir : Path
        Directory containing video files.
    output_dir : Path or None, optional
        Parent directory of the project. None uses the current working
        directory.
    dataset_name : str, optional
        Name of the output project directory (default
        ``'ds-FacetAUDetection'``).
    detector_version : str, optional
        Detector to use (default ``'openface2'``). Must be one of
        ``'openface2'``, ``'openface3'``, ``'pyafar'``, ``'pyfeat'``.
    detector_config : DetectorConfig or None, optional
        Configuration object passed to the detector constructor.
    config_overrides : dict or None, optional
        Field-level overrides for the detector config.
    extra_params_overrides : dict or None, optional
        Key-value pairs merged into ``config.extra_params``.
    overwrite : bool, optional
        If True, overwrite existing output files (default False).

    Returns
    -------
    dict
        Summary with keys ``'videos_processed'`` (int),
        ``'output_files'`` (list of Path), and ``'project_dir'`` (Path).

    Warns
    -----
    UserWarning
        For a video whose detection returns no result, naming it; nothing is
        written for it and the run continues.

    Raises
    ------
    ValueError
        If ``detector_version`` is unknown, ``input_dir`` holds no video, or
        two of its videos share a stem, naming both; no project is created
        in these cases.
    """
    if detector_version not in DETECTOR_VERSIONS:
        raise ValueError(f"Unknown detector_version '{detector_version}'; must be one of {DETECTOR_VERSIONS}.")

    videos = discover_video_files(Path(input_dir))

    project_dir, stimuli_dir, derivatives_dir = _create_directory_project(
        Path(output_dir) if output_dir else Path.cwd(),
        dataset_name,
        detector_version,
        overwrite,
    )
    _link_stimuli(videos, stimuli_dir, overwrite)

    detector = _create_detector(detector_version, detector_config, config_overrides, extra_params_overrides)

    threshold = detector.config.intensity_threshold
    output_files = []
    for video_path in videos:
        logger.info(f"Processing: {video_path.name}")
        results = detector.detect_video(video_path)
        output_files.extend(
            _write_directory_video_outputs(
                results, video_path, derivatives_dir, detector_version, overwrite, intensity_threshold=threshold
            )
        )

    return {
        "videos_processed": len(videos),
        "output_files": output_files,
        "project_dir": project_dir,
    }
