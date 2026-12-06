"""Tests for AU input/output helpers.

Covers ``normalize_au_name``, ``OpenFaceCSVReader``, ``AFARMatReader``,
``AUResultWriter``, ``read_au_matrix`` and ``read_landmark_mapping`` in
``facet.utils.au_io``.
"""

import importlib.util
import json
import re

import numpy as np
import pandas as pd
import pytest
from scipy.io import loadmat, savemat

from facet.utils.au_io import (
    AFARMatReader,
    AUResultWriter,
    OpenFaceCSVReader,
    create_au_mat_files,
    normalize_au_name,
    read_au_matrix,
    read_landmark_mapping,
)

H5PY_MISSING = importlib.util.find_spec("h5py") is None

OPENFACE_AU_INTENSITY_IDS = (1, 2, 6, 12)
OPENFACE_AU_PRESENCE_IDS = (1, 6, 12)


def _openface_frame_columns(n_frames):
    """Build a dict of synthetic OpenFace CSV columns for ``n_frames`` frames.

    Parameters
    ----------
    n_frames : int
        Number of frames to generate.

    Returns
    -------
    dict
        Mapping of OpenFace column name to per-frame values.
    """
    rng = np.random.default_rng(7)
    columns = {
        "frame": np.arange(1, n_frames + 1),
        "confidence": rng.uniform(0.5, 1.0, n_frames),
        "success": np.ones(n_frames, dtype=int),
    }

    for i in range(68):
        columns[f"x_{i}"] = rng.random(n_frames) * 100
        columns[f"y_{i}"] = rng.random(n_frames) * 100
        columns[f"X_{i}"] = rng.random(n_frames) * 10
        columns[f"Y_{i}"] = rng.random(n_frames) * 10
        columns[f"Z_{i}"] = rng.random(n_frames) * 10

    for axis in ("Rx", "Ry", "Rz", "Tx", "Ty", "Tz"):
        columns[f"pose_{axis}"] = rng.random(n_frames)

    for au_id in OPENFACE_AU_INTENSITY_IDS:
        columns[f"AU{au_id:02d}_r"] = rng.random(n_frames) * 5
    for au_id in OPENFACE_AU_PRESENCE_IDS:
        columns[f"AU{au_id:02d}_c"] = rng.integers(0, 2, n_frames)

    return columns


@pytest.fixture
def openface_csv(tmp_path):
    """Write a synthetic 12-frame OpenFace 2.x CSV file and return its path."""
    path = tmp_path / "sub-Ada_openface.csv"
    pd.DataFrame(_openface_frame_columns(12)).to_csv(path, index=False)
    return path


@pytest.fixture
def openface_reader(openface_csv):
    """Return a reader over the synthetic OpenFace CSV."""
    return OpenFaceCSVReader(openface_csv)


@pytest.fixture
def afar_mat(tmp_path):
    """Write a synthetic AFAR .mat file with a 10-frame, 3-AU result matrix and return its path."""
    path = tmp_path / "afar_results.mat"
    au_data = np.arange(30, dtype=float).reshape(10, 3)
    savemat(
        str(path),
        {"AFARresults": {"AUs": au_data, "AUnames": np.array(["AU06", "AU12", "AU17"])}},
    )
    return path


@pytest.fixture
def frame_results():
    """Return two frames of result dictionaries in the form the writers take."""
    return [
        {
            "frame_id": 0,
            "au_intensity": {1: 0.5, 12: 2.5},
            "au_presence": {1: 0.0, 12: 1.0},
        },
        {
            "frame_id": 1,
            "au_intensity": {1: 1.5, 12: 3.5},
            "au_presence": {1: 1.0, 12: 1.0},
        },
    ]


# ---------------------------------------------------------------------------
# normalize_au_name
# ---------------------------------------------------------------------------


def test_normalize_au_name_accepts_every_documented_spelling():
    """Verify each documented int and str spelling maps to the standard name."""
    for raw in (1, "1", "AU1", "AU01", "AU_01", "au1", "au_01"):
        assert normalize_au_name(raw) == "AU01", f"spelling {raw!r}"


@pytest.mark.parametrize(
    "format, single_digit, two_digit",
    [("standard", "AU06", "AU17"), ("underscore", "AU_06", "AU_17"), ("no_zero", "AU6", "AU17")],
)
def test_normalize_au_name_formats(format, single_digit, two_digit):
    """Verify each format's separator and padding, and that a two-digit AU number is unchanged by padding."""
    assert normalize_au_name(6, format=format) == single_digit
    assert normalize_au_name(17, format=format) == two_digit
    assert normalize_au_name("AU17", format=format) == two_digit


def test_normalize_au_name_rejects_unknown_format():
    """Verify an unsupported format name raises ValueError."""
    with pytest.raises(ValueError, match="Unknown format"):
        normalize_au_name(1, format="klingon")


def test_normalize_au_name_rejects_non_string_non_int():
    """Verify a float AU identifier raises TypeError."""
    with pytest.raises(TypeError, match="must be int or str"):
        normalize_au_name(1.0)


# ---------------------------------------------------------------------------
# OpenFaceCSVReader
# ---------------------------------------------------------------------------


def test_openface_reader_rejects_missing_file(tmp_path):
    """Verify a non-existent CSV path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="CSV file not found"):
        OpenFaceCSVReader(tmp_path / "absent.csv")


def test_openface_reader_clip_arrays(openface_csv, openface_reader):
    """Verify frame count, landmark, pose and AU arrays are read from their CSV columns.

    Landmarks are (frames, 68, 2) from the x_/y_ columns in order and
    (frames, 68, 3) in 3D, head pose is rotation and translation as
    (frames, 3), and AU columns ending in _r and _c map to integer AU ids
    with one value per frame.
    """
    source = pd.read_csv(openface_csv)
    assert openface_reader.num_frames == 12

    landmarks = openface_reader.get_landmarks_2d()
    assert landmarks.shape == (12, 68, 2)
    assert landmarks[:, 0, 0] == pytest.approx(source["x_0"].values)
    assert landmarks[:, 67, 1] == pytest.approx(source["y_67"].values)
    assert openface_reader.get_landmarks_3d().shape == (12, 68, 3)

    pose = openface_reader.get_head_pose()
    assert set(pose) == {"rotation", "translation"}
    assert pose["rotation"].shape == (12, 3)
    assert pose["translation"].shape == (12, 3)

    intensities = openface_reader.get_au_intensities()
    assert set(intensities) == set(OPENFACE_AU_INTENSITY_IDS)
    assert all(isinstance(au_id, int) for au_id in intensities)
    for series in intensities.values():
        assert series.shape == (12,)
    assert set(openface_reader.get_au_presence()) == set(OPENFACE_AU_PRESENCE_IDS)


def test_openface_reader_reads_the_spaced_csv_of_openface_2_2_0(tmp_path, openface_csv):
    """Verify a CSV written as OpenFace 2.2.0 writes it, with ", " between fields, reads like the plain one.

    FeatureExtraction 2.2.0 separates both the header and the values with a
    comma and a space, so its columns read as " confidence" or " AU12_r"
    without stripping.
    """
    spaced = tmp_path / "sub-Ada_openface_2_2_0.csv"
    lines = openface_csv.read_text().splitlines()
    spaced.write_text("\n".join(", ".join(line.split(",")) for line in lines) + "\n")

    plain, reader = OpenFaceCSVReader(openface_csv), OpenFaceCSVReader(spaced)

    assert reader.num_frames == plain.num_frames
    np.testing.assert_allclose(reader.get_landmarks_3d(), plain.get_landmarks_3d())
    for au_id, values in plain.get_au_intensities().items():
        np.testing.assert_allclose(reader.get_au_intensities()[au_id], values)
    assert reader.get_frame_data(3)["confidence"] == plain.get_frame_data(3)["confidence"]


def test_openface_reader_frame_data(openface_csv, openface_reader):
    """Verify a frame's data carries every documented key, its CSV confidence and success, and its clip rows."""
    source = pd.read_csv(openface_csv)
    landmarks = openface_reader.get_landmarks_2d()
    intensities = openface_reader.get_au_intensities()

    data = openface_reader.get_frame_data(3)
    assert set(data) == {
        "frame_id",
        "landmarks_2d",
        "landmarks_3d",
        "pose_rotation",
        "pose_translation",
        "au_intensities",
        "au_presence",
        "confidence",
        "success",
    }
    assert data["frame_id"] == 3
    assert data["landmarks_2d"].shape == (68, 2)
    assert data["landmarks_3d"].shape == (68, 3)
    assert data["pose_rotation"].shape == (3,)

    for index in (0, 5, 7, 11):
        data = openface_reader.get_frame_data(index)
        assert data["confidence"] == pytest.approx(source["confidence"][index])
        assert data["success"] is True
        assert np.array_equal(data["landmarks_2d"], landmarks[index])
        assert data["au_intensities"] == {au: values[index] for au, values in intensities.items()}


def test_reading_every_frame_builds_each_array_once(openface_reader, monkeypatch):
    """Verify walking a clip frame by frame does not rebuild the whole clip per frame."""
    calls = {}
    for name in ("get_landmarks_2d", "get_landmarks_3d", "get_head_pose", "get_au_intensities", "get_au_presence"):
        original = getattr(openface_reader, name)

        def counted(original=original, name=name):
            """Count one call of ``name``, then call the original method."""
            calls[name] = calls.get(name, 0) + 1
            return original()

        monkeypatch.setattr(openface_reader, name, counted)

    frames = [openface_reader.get_frame_data(index) for index in range(openface_reader.num_frames)]

    assert [frame["frame_id"] for frame in frames] == list(range(12))
    assert calls == dict.fromkeys(calls, 1)
    assert len(calls) == 5


FAILED_FRAME = 4


@pytest.fixture
def failed_frame_reader(tmp_path):
    """Return a reader over a 12-frame CSV in which OpenFace lost tracking at ``FAILED_FRAME``."""
    columns = _openface_frame_columns(12)
    columns["success"][FAILED_FRAME] = 0
    columns["confidence"][FAILED_FRAME] = 0.02
    path = tmp_path / "failed.csv"
    pd.DataFrame(columns).to_csv(path, index=False)
    return OpenFaceCSVReader(path)


def test_a_frame_that_lost_tracking_is_nan(failed_frame_reader):
    """Verify a success=0 frame is NaN in every clip array and in its frame data, and other frames keep theirs.

    The frame data of the failed frame reports success False and its own
    confidence.
    """
    reader = failed_frame_reader
    pose = reader.get_head_pose()
    arrays = [reader.get_landmarks_2d(), reader.get_landmarks_3d(), pose["rotation"], pose["translation"]]
    arrays += list(reader.get_au_intensities().values()) + list(reader.get_au_presence().values())

    for values in arrays:
        assert np.isnan(values[FAILED_FRAME]).all()
        assert np.isfinite(np.delete(values, FAILED_FRAME, axis=0)).all()

    data = reader.get_frame_data(FAILED_FRAME)
    assert data["success"] is False
    assert data["confidence"] == pytest.approx(0.02)
    assert np.isnan(data["landmarks_2d"]).all()
    assert np.isnan(data["pose_rotation"]).all()
    assert all(np.isnan(value) for value in data["au_intensities"].values())
    assert all(np.isnan(value) for value in data["au_presence"].values())


def test_a_csv_without_confidence_or_success_raises(tmp_path):
    """Verify a CSV missing either FeatureExtraction tracking column raises ValueError naming it."""
    for column in ("confidence", "success"):
        columns = _openface_frame_columns(3)
        del columns[column]
        path = tmp_path / f"without_{column}.csv"
        pd.DataFrame(columns).to_csv(path, index=False)

        with pytest.raises(ValueError, match=column):
            OpenFaceCSVReader(path)


def test_openface_reader_frame_data_rejects_an_index_outside_the_clip(openface_reader):
    """Verify a negative frame index, or one at num_frames, raises ValueError."""
    for index in (-1, 12):
        with pytest.raises(ValueError, match="out of range"):
            openface_reader.get_frame_data(index)


LOST_FRAME = 2


def _feature_extraction_csv(path, dropped):
    """Write a 6-frame FeatureExtraction CSV that lost the face at ``LOST_FRAME``.

    Parameters
    ----------
    path : Path
        File to write.
    dropped : str or None
        Regular expression matching the full name of each column left out,
        as FeatureExtraction leaves out the columns of an output it is not
        asked for; None keeps every column.

    Returns
    -------
    Path
        ``path``, holding ``frame``, ``face_id``, ``timestamp``,
        ``confidence`` and ``success`` and the measurement columns kept.
    """
    measurements = _openface_frame_columns(6)
    measurements["success"][LOST_FRAME] = 0
    columns = {"face_id": np.zeros(6, dtype=int), "timestamp": np.arange(6) / 30.0, **measurements}
    if dropped is not None:
        columns = {name: values for name, values in columns.items() if not re.fullmatch(dropped, name)}
    pd.DataFrame(columns).to_csv(path, index=False)
    return path


_SWITCHED_OFF_OUTPUTS = [
    pytest.param(r"[xy]_\d+", {"landmarks_2d": None}, ["get_landmarks_2d"], r"2D|x_|y_", [], id="no-2Dfp"),
    pytest.param(r"[XYZ]_\d+", {"landmarks_3d": None}, ["get_landmarks_3d"], r"3D|X_|Y_|Z_", [], id="no-3Dfp"),
    pytest.param(
        r"pose_[RT][xyz]",
        {"pose_rotation": None, "pose_translation": None},
        ["get_head_pose"],
        r"pose",
        [],
        id="no-pose",
    ),
    pytest.param(
        r"AU\d+_[rc]",
        {"au_intensities": {}, "au_presence": {}},
        [],
        None,
        ["get_au_intensities", "get_au_presence"],
        id="no-aus",
    ),
]


@pytest.mark.parametrize("dropped, absent, raising, output_name, empty", _SWITCHED_OFF_OUTPUTS)
def test_a_csv_without_an_output_reads_the_outputs_it_has(tmp_path, dropped, absent, raising, output_name, empty):
    """Verify a CSV from FeatureExtraction run without one output reads every output it holds.

    The frame data gives None for missing landmarks or pose, and empty AU
    dicts for missing AUs, and every other key holds what a CSV with every
    output gives, NaN on the lost frame. A clip-level getter of a missing
    landmark or pose output raises ValueError naming the output or its
    columns, and the CSV.
    """
    full = OpenFaceCSVReader(_feature_extraction_csv(tmp_path / "full.csv", None))
    path = _feature_extraction_csv(tmp_path / "partial.csv", dropped)
    reader = OpenFaceCSVReader(path)

    for index in (0, LOST_FRAME):
        np.testing.assert_equal(reader.get_frame_data(index), {**full.get_frame_data(index), **absent})

    lost = reader.get_frame_data(LOST_FRAME)
    for key in set(("landmarks_2d", "landmarks_3d", "pose_rotation", "pose_translation")) - set(absent):
        assert np.isnan(lost[key]).all(), key
    assert all(np.isnan(value) for key in ("au_intensities", "au_presence") for value in lost[key].values())

    for getter in raising:
        with pytest.raises(ValueError) as raised:
            getattr(reader, getter)()
        message = str(raised.value)
        assert str(path) in message
        assert re.search(output_name, message.replace(str(path), "")), message
    for getter in empty:
        assert getattr(reader, getter)() == {}


# ---------------------------------------------------------------------------
# AFARMatReader
# ---------------------------------------------------------------------------


def test_afar_reader_rejects_missing_file(tmp_path):
    """Verify a non-existent .mat path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="MAT file not found"):
        AFARMatReader(tmp_path / "absent.mat")


def test_afar_reader_reads_the_results(afar_mat):
    """Verify AU names and frame count are read, and each AU id maps to its own column of the result matrix."""
    reader = AFARMatReader(afar_mat)
    results = reader.get_au_results()
    assert results["num_frames"] == 10
    assert list(results["au_names"]) == ["AU06", "AU12", "AU17"]

    intensities = reader.get_au_intensities()
    expected = np.arange(30, dtype=float).reshape(10, 3)
    assert set(intensities) == {6, 12, 17}
    assert intensities[6] == pytest.approx(expected[:, 0])
    assert intensities[12] == pytest.approx(expected[:, 1])
    assert intensities[17] == pytest.approx(expected[:, 2])


@pytest.mark.parametrize(
    "au_data, au_names, n_frames",
    [
        (np.array([[0.25, 0.5, 0.75]]), ["AU06", "AU12", "AU17"], 1),
        (np.arange(10, dtype=float).reshape(10, 1), ["AU06"], 10),
    ],
    ids=["one_frame", "one_au"],
)
def test_afar_reader_keeps_the_frame_axis(tmp_path, au_data, au_names, n_frames):
    """Verify a one-frame or a one-AU result matrix gives its frame count and one array over all frames per AU."""
    path = tmp_path / "afar_small.mat"
    savemat(str(path), {"AFARresults": {"AUs": au_data, "AUnames": np.array(au_names)}})
    reader = AFARMatReader(path)

    intensities = reader.get_au_intensities()

    assert reader.get_au_results()["num_frames"] == n_frames
    assert list(intensities) == [int(name[2:]) for name in au_names]
    for column, values in enumerate(intensities.values()):
        assert np.shape(values) == (n_frames,)
        np.testing.assert_allclose(values, au_data[:, column])


def test_afar_reader_rejects_values_that_do_not_split_into_one_column_per_au(tmp_path, message_numbers):
    """Verify a 10 x 2 result matrix with three AU names raises ValueError naming its shape and the name count."""
    path = tmp_path / "afar_mismatch.mat"
    au_data = np.arange(20, dtype=float).reshape(10, 2)
    savemat(str(path), {"AFARresults": {"AUs": au_data, "AUnames": np.array(["AU06", "AU12", "AU17"])}})

    with pytest.raises(ValueError) as raised:
        AFARMatReader(path).get_au_results()

    assert {10, 2, 3} <= message_numbers(raised.value)


def test_afar_reader_rejects_mat_without_afar_results(tmp_path):
    """Verify a .mat file lacking AFARresults raises ValueError."""
    path = tmp_path / "other.mat"
    savemat(str(path), {"something_else": np.zeros(3)})
    with pytest.raises(ValueError, match="No AFARresults found"):
        AFARMatReader(path).get_au_results()


# ---------------------------------------------------------------------------
# AUResultWriter
# ---------------------------------------------------------------------------


def test_writer_rejects_unsupported_format(tmp_path):
    """Verify an unknown output format raises ValueError."""
    with pytest.raises(ValueError, match="Unsupported format"):
        AUResultWriter(tmp_path / "out.xyz", format="xyz")


def test_writer_normalizes_the_format_and_creates_parent_directories(tmp_path):
    """Verify an upper-case format name is accepted and normalized, and the parent directory is created."""
    target = tmp_path / "nested" / "deeper" / "out.csv"

    assert AUResultWriter(target, format="CSV").format == "csv"
    assert target.parent.is_dir()


def test_writer_csv_expands_au_dicts_into_columns(tmp_path, frame_results):
    """Verify one row per frame, with nested AU dicts as AU<NN>_intensity / _presence columns."""
    path = tmp_path / "out.csv"
    AUResultWriter(path, format="csv").write(frame_results)
    frame = pd.read_csv(path)
    assert len(frame) == 2
    assert list(frame.columns) == [
        "frame_id",
        "AU01_intensity",
        "AU12_intensity",
        "AU01_presence",
        "AU12_presence",
    ]
    assert frame["AU12_intensity"].tolist() == pytest.approx([2.5, 3.5])


def test_writer_json_round_trips_the_results(tmp_path, frame_results):
    """Verify JSON output preserves frame ids and AU values, and writes NumPy arrays as lists."""
    path = tmp_path / "out.json"
    results = [{**frame_results[0], "landmarks": np.arange(6).reshape(3, 2)}, frame_results[1]]
    AUResultWriter(path, format="json").write(results)
    loaded = json.loads(path.read_text())
    assert len(loaded) == 2
    assert loaded[0]["frame_id"] == 0
    assert loaded[1]["au_intensity"]["12"] == pytest.approx(3.5)
    assert loaded[0]["landmarks"] == [[0, 1], [2, 3], [4, 5]]


def _refuse_constant(name):
    """Raise ValueError for ``NaN``, ``Infinity`` or ``-Infinity`` met while parsing JSON."""
    raise ValueError(f"The JSON text holds {name}, which the JSON standard does not define.")


def test_writer_json_writes_nan_as_null(tmp_path, frame_results):
    """Verify a NaN scalar, a NaN in an AU dict and a NaN in a NumPy array are written as null.

    The file parses as standard JSON, and the values next to each NaN are
    kept.
    """
    path = tmp_path / "out.json"
    nan_frame = {
        **frame_results[0],
        "confidence": float("nan"),
        "au_intensity": {1: float("nan"), 12: 2.5},
        "au_presence": {1: np.float64("nan"), 12: 1.0},
        "landmarks": np.array([[0.5, np.nan], [2.0, 3.0]]),
    }
    AUResultWriter(path, format="json").write([nan_frame, frame_results[1]])

    loaded = json.loads(path.read_text(), parse_constant=_refuse_constant)

    assert loaded[0]["confidence"] is None
    assert loaded[0]["au_intensity"] == {"1": None, "12": 2.5}
    assert loaded[0]["au_presence"] == {"1": None, "12": 1.0}
    assert loaded[0]["landmarks"] == [[0.5, None], [2.0, 3.0]]
    assert loaded[1]["au_intensity"] == {"1": 1.5, "12": 3.5}


def test_writer_mat_keeps_every_au_value(tmp_path, frame_results):
    """Verify .mat output nests the frames under 'results' and keeps every AU value.

    scipy stores a dict keyed by integers as an empty object, so the AU maps
    are expected back keyed by AU name.
    """
    path = tmp_path / "out.mat"
    AUResultWriter(path, format="mat").write(frame_results)

    frames = loadmat(str(path), simplify_cells=True)["results"]

    assert [frame["frame_id"] for frame in frames] == [0, 1]
    assert frames[1]["au_intensity"] == {"AU01": 1.5, "AU12": 3.5}
    assert frames[0]["au_presence"] == {"AU01": 0.0, "AU12": 1.0}


def test_writer_mat_writes_a_result_without_a_frame_id_as_nan(tmp_path, frame_results):
    """Verify a result whose frame_id is None, as from a single image, is written to .mat with frame_id NaN.

    The other result keeps its frame_id, and both keep their AU values.
    """
    path = tmp_path / "out.mat"
    AUResultWriter(path, format="mat").write([{**frame_results[0], "frame_id": None}, frame_results[1]])

    frames = loadmat(str(path), simplify_cells=True)["results"]

    assert np.isnan(frames[0]["frame_id"])
    assert frames[1]["frame_id"] == 1
    assert frames[0]["au_intensity"] == {"AU01": 0.5, "AU12": 2.5}


@pytest.mark.skipif(H5PY_MISSING, reason="h5py is not installed")
def test_writer_hdf5_creates_one_group_per_frame(tmp_path, frame_results):
    """Verify HDF5 output creates a frame_<i> group per result, with nested AU dicts as attributed sub-groups."""
    import h5py

    path = tmp_path / "out.h5"
    AUResultWriter(path, format="h5").write(frame_results)
    with h5py.File(path, "r") as handle:
        assert sorted(handle.keys()) == ["frame_0", "frame_1"]
        assert handle["frame_0"].attrs["frame_id"] == 0
        assert handle["frame_1"]["au_intensity"].attrs["12"] == pytest.approx(3.5)


# ---------------------------------------------------------------------------
# create_au_mat_files
#
# The study's matlab/creating_AU_mat_files.m saves, per avatar and animation,
# a frames-by-AUs matrix for each detector, restricted to the AUs OpenFace and
# AFAR share and in ascending AU order; OpenFace is divided by five.
# ---------------------------------------------------------------------------


def test_create_au_mat_files_writes_both_matrices(tmp_path, openface_csv, afar_mat):
    """Verify both files are named as the study reads them and hold frames by the shared AUs.

    The filenames follow <subject>_<source>pred_anim_<animation>.mat;
    OpenFace is divided by five and AFAR is unscaled.
    """
    of_path, afar_path = create_au_mat_files(openface_csv, afar_mat, tmp_path / "out", "Ada", "AU12")

    assert (of_path, afar_path) == (
        tmp_path / "out" / "Ada_OFpred_anim_AU12.mat",
        tmp_path / "out" / "Ada_AFARpred_anim_AU12.mat",
    )

    of_matrix = loadmat(str(of_path))["normed_OF_pred"]
    source = pd.read_csv(openface_csv)
    expected_of = np.column_stack([source["AU06_r"], source["AU12_r"]]) / 5.0
    assert of_matrix.shape == (12, 2)
    assert of_matrix == pytest.approx(expected_of)

    afar_matrix = loadmat(str(afar_path))["AFAR_pred"]
    expected_afar = np.arange(30, dtype=float).reshape(10, 3)[:, :2]
    assert afar_matrix.shape == (10, 2)
    assert afar_matrix == pytest.approx(expected_afar)


def test_create_au_mat_files_refuses_sources_sharing_no_au(tmp_path, openface_csv):
    """Verify sources with no AU in common raise ValueError."""
    afar = tmp_path / "afar_disjoint.mat"
    savemat(str(afar), {"AFARresults": {"AUs": np.zeros((10, 1)), "AUnames": np.array(["AU17"])}})

    with pytest.raises(ValueError, match="share no"):
        create_au_mat_files(openface_csv, afar, tmp_path / "out", "Ada", "AU12")


# ---------------------------------------------------------------------------
# read_au_matrix and read_landmark_mapping
# ---------------------------------------------------------------------------


@pytest.fixture
def au_matrix_mat(tmp_path):
    """Write a 5-frame, 3-AU matrix under the variable ``actual_mat`` and return the path and the values."""
    path = tmp_path / "Ada_actualValues_anim_AU12.mat"
    values = np.arange(15, dtype=float).reshape(5, 3) / 10
    savemat(str(path), {"actual_mat": values})
    return path, values


def test_read_au_matrix_returns_frames_by_named_aus(au_matrix_mat):
    """Verify the matrix loads as one row per frame and one AUxx column per AU id, in the given order."""
    path, values = au_matrix_mat

    table = read_au_matrix(path, "actual_mat", [1, 2, 12])

    assert list(table.columns) == ["AU01", "AU02", "AU12"]
    assert table.index.tolist() == list(range(5))
    np.testing.assert_array_equal(table.to_numpy(), values)


def test_read_au_matrix_names_the_variables_a_file_holds(au_matrix_mat):
    """Verify a variable the file lacks raises ValueError naming it and the variables present."""
    path, _ = au_matrix_mat

    with pytest.raises(ValueError, match="'normed_OF_pred'.*'actual_mat'"):
        read_au_matrix(path, "normed_OF_pred", [1, 2, 12])


def test_read_au_matrix_rejects_an_au_list_that_does_not_fit_the_columns(au_matrix_mat, message_numbers):
    """Verify two AU ids for a 3-column matrix raise ValueError naming the shape and the id count."""
    path, _ = au_matrix_mat

    with pytest.raises(ValueError) as error:
        read_au_matrix(path, "actual_mat", [1, 2])
    assert {5, 3, 2} <= message_numbers(error.value)


def _mapping_mat(path, rows):
    """Write an n x 3 cell array of label, name and 1-based landmark indices as ``AU_landm_mapping``."""
    cells = np.empty((len(rows), 3), dtype=object)
    for row, (label, name, indices) in enumerate(rows):
        cells[row, 0] = np.array([label])
        cells[row, 1] = np.array([name])
        cells[row, 2] = np.array([indices], dtype=np.uint8)
    savemat(str(path), {"AU_landm_mapping": cells})


def test_read_landmark_mapping_returns_zero_based_indices_by_label(tmp_path):
    """Verify each label maps to its landmark indices shifted from 1-based to 0-based."""
    path = tmp_path / "AU_landm_mapping.mat"
    _mapping_mat(path, [("AU01", "inner-EB-raiser", [1, 2, 3]), ("AU12", "lip-corner-puller", [32, 51])])

    mapping = read_landmark_mapping(path)

    assert list(mapping) == ["AU01", "AU12"]
    np.testing.assert_array_equal(mapping["AU01"], [0, 1, 2])
    np.testing.assert_array_equal(mapping["AU12"], [31, 50])


def test_read_landmark_mapping_requires_the_mapping_variable(au_matrix_mat):
    """Verify a file without ``AU_landm_mapping`` raises ValueError naming the variable."""
    path, _ = au_matrix_mat

    with pytest.raises(ValueError, match="AU_landm_mapping"):
        read_landmark_mapping(path)
