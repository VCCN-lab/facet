"""
Read OpenFace CSV and AFAR MAT output, frames x AUs matrices and landmark maps
stored in MAT files, and write AU results as CSV, JSON, HDF5 or MAT.
"""

import math
from pathlib import Path
from typing import Dict, List, Union, Any
import numpy as np
import json

import importlib.util
import pandas as pd
from scipy.io import loadmat, savemat

_H5PY_SPEC = importlib.util.find_spec("h5py")


def normalize_au_name(au_id: Union[int, str], format: str = "standard") -> str:
    """
    Return an AU name in one naming convention.

    Parameters
    ----------
    au_id : int or str
        AU identifier, such as 1, "1", "AU1", "AU01" or "AU_01".
    format : str
        Naming convention: 'standard' gives AU01, 'underscore' AU_01 and
        'no_zero' AU1.

    Returns
    -------
    str
        The AU name.

    Raises
    ------
    TypeError
        If ``au_id`` is neither int nor str.
    ValueError
        If ``format`` is none of the three conventions.
    """
    if isinstance(au_id, int):
        num_id = au_id
    elif isinstance(au_id, str):
        clean = au_id.replace("AU_", "").replace("AU", "").replace("au", "").strip("_")
        num_id = int(clean)
    else:
        raise TypeError(f"AU ID must be int or str, got {type(au_id)}")

    if format == "standard":
        return f"AU{num_id:02d}"
    elif format == "underscore":
        return f"AU_{num_id:02d}"
    elif format == "no_zero":
        return f"AU{num_id}"
    else:
        raise ValueError(f"Unknown format: {format!r}; use 'standard', 'underscore' or 'no_zero'.")


TRACKING_COLUMNS = ("confidence", "success")
# Columns OpenFace writes for every frame whether or not it found the face.
_FRAME_COLUMNS = ("frame", "face_id", "timestamp") + TRACKING_COLUMNS


def _read_feature_extraction_csv(csv_path: Path) -> pd.DataFrame:
    """Read a FeatureExtraction CSV, with a comma or a comma and a space between fields.

    OpenFace 2.2.0 separates its header and values with ", ", and later
    commits with ",". Both read to the same column names and values.

    Parameters
    ----------
    csv_path : Path
        The FeatureExtraction table.

    Returns
    -------
    pandas.DataFrame
        The table, with column names stripped of surrounding spaces.
    """
    df = pd.read_csv(csv_path, skipinitialspace=True)
    df.columns = df.columns.str.strip()
    return df


def _require_tracking_columns(df: pd.DataFrame, csv_path: Path) -> pd.DataFrame:
    """Return ``df`` after checking it has OpenFace's tracking columns.

    Parameters
    ----------
    df : pandas.DataFrame
        The FeatureExtraction table.
    csv_path : Path
        The file it was read from, named in the error.

    Returns
    -------
    pandas.DataFrame
        ``df`` unchanged.

    Raises
    ------
    ValueError
        If ``confidence`` or ``success`` is missing.
    """
    missing = [column for column in TRACKING_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} has no {' or '.join(missing)} column; FeatureExtraction writes both.")
    return df


def _mask_lost_frames(df: pd.DataFrame) -> pd.DataFrame:
    """Set every measurement of a frame with ``success`` 0 to NaN.

    Parameters
    ----------
    df : pandas.DataFrame
        The FeatureExtraction table, with a ``success`` column.

    Returns
    -------
    pandas.DataFrame
        A copy in which the measurement columns are float and NaN on lost
        frames; ``frame``, ``face_id``, ``timestamp``, ``confidence`` and
        ``success`` are kept as written.
    """
    measured = [column for column in df.columns if column not in _FRAME_COLUMNS]
    masked = df.copy()
    masked[measured] = masked[measured].astype(float)
    masked.loc[masked["success"] == 0, measured] = np.nan
    return masked


def _landmark_columns(axes: str) -> List[List[str]]:
    """Return OpenFace's landmark column names, one list of 68 per axis.

    Parameters
    ----------
    axes : str
        The axis letters, ``"xy"`` for 2D or ``"XYZ"`` for 3D landmarks.

    Returns
    -------
    list of list of str
        For each axis, the columns ``<axis>_0`` to ``<axis>_67``.
    """
    return [[f"{axis}_{i}" for i in range(68)] for axis in axes]


_POSE_ROTATION_COLUMNS = ["pose_Rx", "pose_Ry", "pose_Rz"]
_POSE_TRANSLATION_COLUMNS = ["pose_Tx", "pose_Ty", "pose_Tz"]

# Name, FeatureExtraction flag and columns of each output a CSV can lack.
_OPTIONAL_OUTPUTS = {
    "landmarks_2d": ("2D landmark", "-2Dfp", sum(_landmark_columns("xy"), [])),
    "landmarks_3d": ("3D landmark", "-3Dfp", sum(_landmark_columns("XYZ"), [])),
    "pose": ("head pose", "-pose", _POSE_ROTATION_COLUMNS + _POSE_TRANSLATION_COLUMNS),
}


def _frame_row(values: Union[np.ndarray, None], frame_idx: int) -> Union[np.ndarray, None]:
    """Return row ``frame_idx`` of a clip-level array, or None for an absent output.

    Parameters
    ----------
    values : numpy.ndarray or None
        The clip-level array, None when the CSV lacks the output.
    frame_idx : int
        Frame index.

    Returns
    -------
    numpy.ndarray or None
        ``values[frame_idx]``, or None when ``values`` is None.
    """
    return None if values is None else values[frame_idx]


class OpenFaceCSVReader:
    """
    Read OpenFace 2.x CSV output files.

    The reader returns 2D and 3D landmarks (68 points each), head pose
    (rotation and translation), AU intensities (0-5 scale), AU presence
    (binary) and the per-frame tracking confidence and success.

    Every measurement of a frame whose ``success`` is 0, where OpenFace lost
    the face, is NaN.

    FeatureExtraction leaves out the columns of each output flag it is not
    given (``-2Dfp``, ``-3Dfp``, ``-pose``, ``-aus``). A CSV without 2D
    landmarks, 3D landmarks or head pose gives None for them in
    :meth:`get_frame_data`, and the matching getter raises ValueError; a CSV
    without AUs gives empty AU dicts.
    """

    def __init__(self, csv_path: Union[str, Path]):
        """
        Initialize CSV reader.

        Parameters
        ----------
        csv_path : str or Path
            OpenFace CSV file.

        Raises
        ------
        FileNotFoundError
            If ``csv_path`` does not exist.
        ValueError
            If the CSV has no ``confidence`` or no ``success`` column.
        """

        self.csv_path = Path(csv_path)
        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")

        self.df = _mask_lost_frames(
            _require_tracking_columns(_read_feature_extraction_csv(self.csv_path), self.csv_path)
        )
        self.num_frames = len(self.df)
        self._clip_arrays = None

    def _has_output(self, output: str) -> bool:
        """Return whether the CSV holds every column of an optional output.

        Parameters
        ----------
        output : str
            ``'landmarks_2d'``, ``'landmarks_3d'`` or ``'pose'``.

        Returns
        -------
        bool
            True when all of the output's columns are present.
        """
        return all(column in self.df.columns for column in _OPTIONAL_OUTPUTS[output][2])

    def _require_output(self, output: str) -> None:
        """Check the CSV holds every column of an optional output.

        Parameters
        ----------
        output : str
            ``'landmarks_2d'``, ``'landmarks_3d'`` or ``'pose'``.

        Raises
        ------
        ValueError
            If a column of the output is missing, naming the output, the
            first missing column, the FeatureExtraction flag that writes it
            and the CSV path.
        """
        name, flag, columns = _OPTIONAL_OUTPUTS[output]
        missing = [column for column in columns if column not in self.df.columns]
        if missing:
            raise ValueError(
                f"{self.csv_path} lacks {len(missing)} of the {name} columns, starting with {missing[0]}; "
                f"FeatureExtraction writes them when given {flag}."
            )

    def _stacked_landmarks(self, output: str, axes: str) -> np.ndarray:
        """Stack the landmark columns of each axis into one array.

        Parameters
        ----------
        output : str
            ``'landmarks_2d'`` or ``'landmarks_3d'``.
        axes : str
            The axis letters of the output's columns, ``"xy"`` or ``"XYZ"``.

        Returns
        -------
        np.ndarray
            Array of shape (num_frames, 68, len(axes)).

        Raises
        ------
        ValueError
            If the CSV lacks a column of the output.
        """
        self._require_output(output)
        return np.stack([self.df[columns].values for columns in _landmark_columns(axes)], axis=-1)

    def get_landmarks_2d(self) -> np.ndarray:
        """
        Get 2D landmarks for all frames.

        Returns
        -------
        np.ndarray
            Array of shape (num_frames, 68, 2) with (x, y) coordinates.

        Raises
        ------
        ValueError
            If the CSV lacks the 2D landmark columns ``x_0`` to ``y_67``,
            which FeatureExtraction writes when given ``-2Dfp``; the message
            names the CSV.
        """
        return self._stacked_landmarks("landmarks_2d", "xy")

    def get_landmarks_3d(self) -> np.ndarray:
        """
        Get 3D landmarks for all frames.

        Returns
        -------
        np.ndarray
            Array of shape (num_frames, 68, 3) with (X, Y, Z) coordinates.

        Raises
        ------
        ValueError
            If the CSV lacks the 3D landmark columns ``X_0`` to ``Z_67``,
            which FeatureExtraction writes when given ``-3Dfp``; the message
            names the CSV.
        """
        return self._stacked_landmarks("landmarks_3d", "XYZ")

    def get_head_pose(self) -> Dict[str, np.ndarray]:
        """
        Get head pose parameters.

        Returns
        -------
        dict of str to numpy.ndarray
            ``'rotation'`` (Rx, Ry, Rz) and ``'translation'`` (Tx, Ty, Tz),
            each an array of shape (num_frames, 3).

        Raises
        ------
        ValueError
            If the CSV lacks the head pose columns ``pose_Tx`` to
            ``pose_Rz``, which FeatureExtraction writes when given
            ``-pose``; the message names the CSV.
        """
        self._require_output("pose")
        return {
            "rotation": self.df[_POSE_ROTATION_COLUMNS].values,
            "translation": self.df[_POSE_TRANSLATION_COLUMNS].values,
        }

    def get_au_intensities(self) -> Dict[int, np.ndarray]:
        """
        Get AU intensities on the 0-5 scale.

        Returns
        -------
        dict of int to numpy.ndarray
            AU id mapped to an intensity array of shape (num_frames,).
        """
        # Find AU intensity columns (ending with _r)
        au_cols = [col for col in self.df.columns if col.endswith("_r") and col.startswith("AU")]

        au_intensities = {}
        for col in au_cols:
            # Extract AU number from column name (e.g., "AU01_r" -> 1)
            au_name = col.replace("_r", "")
            au_id = int(au_name.replace("AU", ""))
            au_intensities[au_id] = self.df[col].values

        return au_intensities

    def get_au_presence(self) -> Dict[int, np.ndarray]:
        """
        Get AU presence, 0 or 1.

        Returns
        -------
        dict of int to numpy.ndarray
            AU id mapped to a presence array of shape (num_frames,).
        """
        # Find AU presence columns (ending with _c)
        au_cols = [col for col in self.df.columns if col.endswith("_c") and col.startswith("AU")]

        au_presence = {}
        for col in au_cols:
            au_name = col.replace("_c", "")
            au_id = int(au_name.replace("AU", ""))
            au_presence[au_id] = self.df[col].values

        return au_presence

    def get_frame_data(self, frame_idx: int) -> Dict[str, Any]:
        """
        Get all data for a single frame.

        Parameters
        ----------
        frame_idx : int
            Frame index.

        Returns
        -------
        dict
            ``frame_id``, OpenFace's ``confidence`` (float) and ``success``
            (bool) for the frame, ``landmarks_2d`` (68, 2),
            ``landmarks_3d`` (68, 3), ``pose_rotation`` (3,),
            ``pose_translation`` (3,), and ``au_intensities`` and
            ``au_presence`` keyed by AU id. ``landmarks_2d``,
            ``landmarks_3d``, ``pose_rotation`` and ``pose_translation``
            are None when the CSV lacks their columns; the AU dicts are
            empty when it lacks AU columns.

        Raises
        ------
        ValueError
            If ``frame_idx`` is outside ``[0, num_frames)``.
        """
        if frame_idx < 0 or frame_idx >= self.num_frames:
            raise ValueError(f"Frame index {frame_idx} out of range [0, {self.num_frames}).")

        arrays = self._arrays()
        pose = arrays["pose"] or {"rotation": None, "translation": None}
        return {
            "frame_id": frame_idx,
            "confidence": float(self.df["confidence"].iloc[frame_idx]),
            "success": bool(self.df["success"].iloc[frame_idx]),
            "landmarks_2d": _frame_row(arrays["landmarks_2d"], frame_idx),
            "landmarks_3d": _frame_row(arrays["landmarks_3d"], frame_idx),
            "pose_rotation": _frame_row(pose["rotation"], frame_idx),
            "pose_translation": _frame_row(pose["translation"], frame_idx),
            "au_intensities": {au_id: vals[frame_idx] for au_id, vals in arrays["au_intensities"].items()},
            "au_presence": {au_id: vals[frame_idx] for au_id, vals in arrays["au_presence"].items()},
        }

    def _optional_array(self, output: str, getter) -> Any:
        """Return a getter's result, or None when the CSV lacks the output.

        Parameters
        ----------
        output : str
            ``'landmarks_2d'``, ``'landmarks_3d'`` or ``'pose'``.
        getter : callable
            The method that reads the output.

        Returns
        -------
        Any
            ``getter()`` when every column of the output is present, None
            otherwise.
        """
        return getter() if self._has_output(output) else None

    def _arrays(self) -> Dict[str, Any]:
        """Return the clip-level arrays, built on the first call and kept.

        Returns
        -------
        dict
            Keyed by ``landmarks_2d``, ``landmarks_3d``, ``pose``,
            ``au_intensities`` and ``au_presence``. ``landmarks_2d``,
            ``landmarks_3d`` and ``pose`` are None when the CSV lacks their
            columns; the AU dicts are empty when it lacks AU columns.
        """
        if self._clip_arrays is None:
            self._clip_arrays = {
                "landmarks_2d": self._optional_array("landmarks_2d", self.get_landmarks_2d),
                "landmarks_3d": self._optional_array("landmarks_3d", self.get_landmarks_3d),
                "pose": self._optional_array("pose", self.get_head_pose),
                "au_intensities": self.get_au_intensities(),
                "au_presence": self.get_au_presence(),
            }
        return self._clip_arrays


class AFARMatReader:
    """
    Read AFAR toolbox MATLAB .mat output files.
    """

    def __init__(self, mat_path: Union[str, Path]):
        """
        Initialize MAT reader.

        Parameters
        ----------
        mat_path : str or Path
            AFAR .mat file.

        Raises
        ------
        FileNotFoundError
            If ``mat_path`` does not exist.
        """

        self.mat_path = Path(mat_path)
        if not self.mat_path.exists():
            raise FileNotFoundError(f"MAT file not found: {mat_path}")

        self.data = loadmat(str(self.mat_path), struct_as_record=False, squeeze_me=True)

    def get_au_results(self) -> Dict[str, Any]:
        """
        Extract AU results from AFAR output.

        Returns
        -------
        dict
            ``au_data`` (the AU values as a frames x AUs array, also for a
            result with one frame or one AU), ``au_names`` (list) and
            ``num_frames``.

        Raises
        ------
        ValueError
            If the file holds no ``AFARresults`` variable, or its AU values
            do not split into one column per AU name.
        """
        # AFAR output structure: AFARresults.AUs, AFARresults.AUnames
        if "AFARresults" in self.data:
            afar_results = self.data["AFARresults"]

            # Handle both struct and dict formats
            if hasattr(afar_results, "AUs"):
                aus = afar_results.AUs
                au_names = afar_results.AUnames
            else:
                aus = afar_results["AUs"]
                au_names = afar_results["AUnames"]

            if isinstance(au_names, np.ndarray):
                au_names = au_names.tolist()
            elif not isinstance(au_names, list):
                au_names = [au_names]

            au_data = _frames_by_aus(aus, len(au_names), self.mat_path)
            return {
                "au_data": au_data,
                "au_names": au_names,
                "num_frames": au_data.shape[0],
            }
        else:
            raise ValueError(f"No AFARresults found in {self.mat_path}.")

    def get_au_intensities(self) -> Dict[int, np.ndarray]:
        """
        Get AU intensities keyed by AU id.

        Returns
        -------
        dict of int to numpy.ndarray
            AU id mapped to its intensity in every frame, an array of length
            ``num_frames``.
        """
        results = self.get_au_results()
        au_data = results["au_data"]
        au_names = results["au_names"]

        intensities = {}
        for i, au_name in enumerate(au_names):
            au_id = int(normalize_au_name(au_name, format="no_zero").replace("AU", ""))
            intensities[au_id] = au_data[:, i]

        return intensities


def _frames_by_aus(aus: Any, n_aus: int, mat_path: Path) -> np.ndarray:
    """Return AFAR's AU values as a frames x AUs array.

    ``loadmat`` with ``squeeze_me=True`` drops the axis of length one from a
    one-frame or a one-AU result matrix; this restores it.

    Parameters
    ----------
    aus : numpy.ndarray or float
        The ``AUs`` field as ``loadmat`` returns it.
    n_aus : int
        Number of AU names in the file.
    mat_path : Path
        The MAT file, for the message.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(num_frames, n_aus)``.

    Raises
    ------
    ValueError
        If the values do not split into one column per AU name, naming
        their shape and the number of names.
    """
    values = np.asarray(aus, dtype=float)
    columns_fit = values.ndim < 2 or (values.ndim == 2 and values.shape[1] == n_aus)
    if n_aus == 0 or values.size % n_aus or not columns_fit:
        raise ValueError(
            f"The AUs of {mat_path} have shape {values.shape}, which does not split into one column for each "
            f"of its {n_aus} AU names."
        )
    return values.reshape(-1, n_aus)


def _mat_variable(mat_path: Union[str, Path], variable: str) -> np.ndarray:
    """Load one variable of a MATLAB .mat file.

    Parameters
    ----------
    mat_path : str or Path
        The .mat file.
    variable : str
        Name of the variable to load.

    Returns
    -------
    numpy.ndarray
        The variable as ``loadmat`` returns it.

    Raises
    ------
    FileNotFoundError
        If ``mat_path`` does not exist.
    ValueError
        If the file holds no variable of that name, naming the variables it
        holds.
    """
    if not Path(mat_path).is_file():
        raise FileNotFoundError(f"MAT file not found: {mat_path}")
    data = loadmat(str(mat_path))
    if variable not in data:
        present = [name for name in data if not name.startswith("__")]
        raise ValueError(f"{mat_path} holds no variable {variable!r}; it holds {present}.")
    return data[variable]


def read_au_matrix(mat_path: Union[str, Path], variable: str, au_ids: List[int]) -> pd.DataFrame:
    """
    Read a frames x AUs matrix stored as one variable of a .mat file.

    The study files of the publication store each clip's rig ground truth and
    each detector's prediction this way, for example ``actual_mat`` or
    ``normed_OF_pred``, with one column per AU and no AU names in the file.

    Parameters
    ----------
    mat_path : str or Path
        The .mat file.
    variable : str
        Name of the matrix variable.
    au_ids : list of int
        The AU of each column, in column order.

    Returns
    -------
    pandas.DataFrame
        One row per frame, indexed from 0, and one column per AU, named
        ``AU01`` and so on, in float64.

    Raises
    ------
    FileNotFoundError
        If ``mat_path`` does not exist.
    ValueError
        If the file holds no such variable, naming the variables it holds,
        or if the variable is not a matrix with one column per AU id, naming
        its shape and the number of ids.
    """
    values = np.asarray(_mat_variable(mat_path, variable), dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(au_ids):
        raise ValueError(
            f"{variable!r} in {mat_path} has shape {values.shape}, which does not give one column for each "
            f"of the {len(au_ids)} AU ids."
        )
    return pd.DataFrame(values, columns=[normalize_au_name(au_id) for au_id in au_ids])


def read_landmark_mapping(mat_path: Union[str, Path], variable: str = "AU_landm_mapping") -> Dict[str, np.ndarray]:
    """
    Read a landmark map stored as a cell array of label, name and landmark indices.

    The publication's ``AU_landm_mapping.mat`` holds one row per animation:
    its label, such as ``AU01`` or ``browsAU12``, a description, and the
    1-based indices of the within-face landmarks the animation is expected
    to move.

    Parameters
    ----------
    mat_path : str or Path
        The .mat file.
    variable : str
        Name of the cell-array variable.

    Returns
    -------
    dict of str to numpy.ndarray
        Each label's landmark indices, 0-based, in file order.

    Raises
    ------
    FileNotFoundError
        If ``mat_path`` does not exist.
    ValueError
        If the file holds no such variable, naming the variables it holds,
        or if the variable is not a cell array of three columns, naming its
        shape.
    """
    cells = _mat_variable(mat_path, variable)
    if cells.dtype != object or cells.ndim != 2 or cells.shape[1] != 3:
        raise ValueError(
            f"{variable!r} in {mat_path} has shape {cells.shape}; a landmark map is a cell array with "
            f"three columns: label, name and landmark indices."
        )
    return {str(np.ravel(label)[0]): np.ravel(indices).astype(int) - 1 for label, _, indices in cells}


def nan_to_none(value: Any) -> Any:
    """Return ``value`` with every NaN float, at any depth of dicts and lists, as None.

    Parameters
    ----------
    value : Any
        A float, or a dict or list holding floats.

    Returns
    -------
    Any
        The same structure with NaN as None, which JSON writes as ``null``.
    """
    if isinstance(value, dict):
        return {key: nan_to_none(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [nan_to_none(item) for item in value]
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


SUFFIX_FORMATS = {".csv": "csv", ".json": "json", ".h5": "hdf5", ".hdf5": "hdf5", ".mat": "mat"}


def format_for_path(output_path: Union[str, Path]) -> str:
    """
    Return the :class:`AUResultWriter` format an output path's suffix names.

    Parameters
    ----------
    output_path : str or Path
        File the results are written to.

    Returns
    -------
    str
        ``'csv'``, ``'json'``, ``'hdf5'`` or ``'mat'``, matched to the
        suffix without regard to case.

    Raises
    ------
    ValueError
        If the suffix is none of ``.csv``, ``.json``, ``.h5``, ``.hdf5`` and
        ``.mat``.
    """
    suffix = Path(output_path).suffix.lower()
    if suffix not in SUFFIX_FORMATS:
        raise ValueError(
            f"No writer handles the suffix {suffix!r} of {output_path}; use one of {sorted(SUFFIX_FORMATS)}."
        )
    return SUFFIX_FORMATS[suffix]


class AUResultWriter:
    """
    Write AU detection results as CSV, JSON, HDF5 or MAT.

    JSON output is strict JSON: NumPy arrays become nested lists and every
    NaN is written as ``null``.
    """

    def __init__(self, output_path: Union[str, Path], format: str = "csv"):
        """
        Initialize result writer.

        Parameters
        ----------
        output_path : str or Path
            Output file.
        format : str
            Output format: ``'csv'``, ``'json'``, ``'hdf5'`` (or ``'h5'``)
            or ``'mat'``, case-insensitive.

        Raises
        ------
        ValueError
            If ``format`` is not one of these.
        """
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        self.format = format.lower()
        if self.format not in ["csv", "json", "hdf5", "mat", "h5"]:
            raise ValueError(f"Unsupported format: {format!r}; use 'csv', 'json', 'hdf5', 'h5' or 'mat'.")

    def write(self, results: List[Dict[str, Any]]):
        """
        Write results to file.

        Parameters
        ----------
        results : list of dict
            Result dictionaries, one per frame.
        """
        if self.format == "csv":
            self._write_csv(results)
        elif self.format == "json":
            self._write_json(results)
        elif self.format in ["hdf5", "h5"]:
            self._write_hdf5(results)
        elif self.format == "mat":
            self._write_mat(results)

    def _write_csv(self, results: List[Dict[str, Any]]):
        """Write results as CSV.

        Each frame becomes one row with a ``frame_id`` column and one
        ``AU<NN>_intensity`` and ``AU<NN>_presence`` column per AU.

        Parameters
        ----------
        results : list of dict
            Result dictionaries, one per frame.
        """
        rows = []
        for result in results:
            row = {"frame_id": result.get("frame_id", -1)}

            # Expand nested AU intensity dict into per-AU columns
            if "au_intensity" in result:
                for au_id, intensity in result["au_intensity"].items():
                    row[f"AU{au_id:02d}_intensity"] = intensity

            # Expand nested AU presence dict into per-AU columns
            if "au_presence" in result:
                for au_id, presence in result["au_presence"].items():
                    row[f"AU{au_id:02d}_presence"] = presence

            rows.append(row)

        df = pd.DataFrame(rows)
        df.to_csv(self.output_path, index=False)

    def _write_json(self, results: List[Dict[str, Any]]):
        """Write results as strict JSON.

        NumPy arrays become nested lists, and every NaN, whether a scalar,
        a value of a nested dict or an array element, is written as
        ``null``.

        Parameters
        ----------
        results : list of dict
            Result dictionaries, one per frame.
        """
        json_results = nan_to_none(_arrays_to_lists(results))
        with open(self.output_path, "w") as f:
            json.dump(json_results, f, indent=2, allow_nan=False)

    def _write_hdf5(self, results: List[Dict[str, Any]]):
        """Write results as HDF5.

        Each frame becomes one group, ``frame_0``, ``frame_1`` and so on.
        Scalars and strings are stored as group attributes and NumPy arrays
        as datasets. A nested dict, such as an AU map, becomes a sub-group
        holding its values as attributes.

        Parameters
        ----------
        results : list of dict
            Result dictionaries, one per frame.

        Raises
        ------
        ImportError
            If h5py is not installed.
        """
        if _H5PY_SPEC is None:
            raise ImportError("h5py is required for HDF5 writing. " 'Install it with: uv pip install -e ".[hdf5]"')
        import h5py

        with h5py.File(self.output_path, "w") as f:
            for i, result in enumerate(results):
                grp = f.create_group(f"frame_{i}")

                for key, value in result.items():
                    if isinstance(value, (int, float, str)):
                        grp.attrs[key] = value
                    elif isinstance(value, np.ndarray):
                        grp.create_dataset(key, data=value)
                    elif isinstance(value, dict):
                        subgrp = grp.create_group(key)
                        for subkey, subval in value.items():
                            subgrp.attrs[str(subkey)] = subval

    def _write_mat(self, results: List[Dict[str, Any]]):
        """Write results as a MATLAB .mat file.

        The result dicts are stored under one ``results`` key, which MATLAB
        reads as a struct array (``load('file.mat').results``). AU maps
        keyed by AU number become structs with fields such as ``AU01``,
        since a MATLAB field name cannot be a number. A value of None, such
        as the ``frame_id`` of a result from a single image, is written as
        NaN.

        Parameters
        ----------
        results : list of dict
            Result dictionaries, one per frame.
        """
        mat_dict = {"results": [_with_named_au_keys(_none_as_nan(result)) for result in results]}
        savemat(str(self.output_path), mat_dict)


def _arrays_to_lists(value: Any) -> Any:
    """Return ``value`` with every NumPy array, at any depth of dicts and lists, as a nested list.

    Parameters
    ----------
    value : Any
        A NumPy array, or a dict or list holding arrays.

    Returns
    -------
    Any
        The same structure, with each array converted by ``tolist``.
    """
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {key: _arrays_to_lists(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_arrays_to_lists(item) for item in value]
    return value


def _none_as_nan(result: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of a result dictionary with every None value as NaN.

    Parameters
    ----------
    result : dict
        One frame's result dictionary.

    Returns
    -------
    dict
        The same keys, with NaN for each value that is None.
    """
    return {key: float("nan") if value is None else value for key, value in result.items()}


def _with_named_au_keys(result: Dict[str, Any]) -> Dict[str, Any]:
    """Rename the integer keys of a result's nested dicts to AU names.

    Parameters
    ----------
    result : dict
        One frame's result dictionary.

    Returns
    -------
    dict
        A copy in which every nested dict keyed by AU number, such as
        ``{1: 0.5}``, is keyed by the matching AU name, such as
        ``{"AU01": 0.5}``.
    """
    renamed = {}
    for key, value in result.items():
        if isinstance(value, dict):
            value = {normalize_au_name(k) if isinstance(k, int) else k: v for k, v in value.items()}
        renamed[key] = value
    return renamed


def _shared_au_matrices(of_intensities, afar_intensities):
    """Stack both sources' shared AUs into frames-by-AUs matrices.

    Parameters
    ----------
    of_intensities : dict of {int: numpy.ndarray}
        OpenFace intensities per AU id.
    afar_intensities : dict of {int: numpy.ndarray}
        AFAR intensities per AU id.

    Returns
    -------
    tuple of numpy.ndarray
        OpenFace and AFAR matrices, one column per shared AU in ascending
        AU order.

    Raises
    ------
    ValueError
        If the two sources share no AU.
    """
    shared = sorted(set(of_intensities) & set(afar_intensities))
    if not shared:
        raise ValueError(
            f"The OpenFace and AFAR outputs share no action unit: OpenFace reports "
            f"{sorted(of_intensities)}, AFAR reports {sorted(afar_intensities)}."
        )
    of_matrix = np.column_stack([of_intensities[au_id] for au_id in shared])
    afar_matrix = np.column_stack([afar_intensities[au_id] for au_id in shared])
    return of_matrix, afar_matrix


def create_au_mat_files(
    openface_csv: Union[str, Path],
    afar_mat: Union[str, Path],
    output_dir: Union[str, Path],
    subject_id: str,
    animation: str,
):
    """
    Create AU .mat files combining OpenFace and AFAR outputs.

    Follows ``matlab/creating_AU_mat_files.m`` in the study's analysis code,
    https://github.com/VCCN-lab/AU_detection_MH_project: each file holds one
    frames-by-AUs matrix over the AUs both detectors report, in ascending AU
    order, with OpenFace divided by five.

    Parameters
    ----------
    openface_csv : str or Path
        OpenFace CSV output.
    afar_mat : str or Path
        AFAR MAT output.
    output_dir : str or Path
        Output directory.
    subject_id : str
        Subject identifier.
    animation : str
        Animation or condition name.

    Returns
    -------
    tuple of Path
        The OpenFace and AFAR ``.mat`` files written.

    Raises
    ------
    ValueError
        If the two outputs share no AU.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    of_matrix, afar_matrix = _shared_au_matrices(
        OpenFaceCSVReader(openface_csv).get_au_intensities(),
        AFARMatReader(afar_mat).get_au_intensities(),
    )

    of_output = output_dir / f"{subject_id}_OFpred_anim_{animation}.mat"
    afar_output = output_dir / f"{subject_id}_AFARpred_anim_{animation}.mat"

    # OpenFace's 0-5 intensities are divided by five, so normed_OF_pred is on a 0-1 scale
    savemat(str(of_output), {"normed_OF_pred": of_matrix / 5.0})
    savemat(str(afar_output), {"AFAR_pred": afar_matrix})

    return of_output, afar_output
