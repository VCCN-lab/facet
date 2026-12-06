"""
End-to-end integration tests for the AU detection pipeline.

Downloads the publication stimuli from Zenodo, runs each detector on the
clips, and checks the structure, columns and value ranges of the derivative
outputs.

Requires:
    - the detectors, which the container images carry; a detector's own tests
      skip wherever that detector is absent
    - network access for the download, or FACET_TEST_DATASET naming a local
      BIDS root to read

The tests carry the ``integration`` marker and are deselected by default.

Run:
    uv run pytest tests/test_integration_detection.py -v -m integration
"""

import importlib.util
import os
import pathlib
import shutil

import pandas as pd
import pytest

from facet.au_detection.bids_processing import process_bids_openface
from facet.au_detection.config import PYAFAR_INTENSITY_AUS, STANDARD_AU_SETS
from facet.data.stimuli import download_publication_stimuli

pytestmark = pytest.mark.integration

# ============================================================================
# Helpers
# ============================================================================


def _find_derivative_tsvs(bids_root, detector, desc_label):
    """Return the sorted paths matching derivatives/facet-<detector>/**/beh/*_desc-<label>_beh.tsv."""
    pattern = f"derivatives/facet-{detector}/**/beh/*_desc-{desc_label}_beh.tsv"
    return sorted(bids_root.glob(pattern))


def _read_first_tsv(bids_root, detector, desc_label):
    """Read the first matching TSV as a DataFrame; fail when none matches."""
    matches = _find_derivative_tsvs(bids_root, detector, desc_label)
    assert len(matches) > 0, f"No TSV files found for detector={detector}, desc={desc_label}"
    return pd.read_csv(matches[0], sep="\t")


def _au_column_ids(df):
    """Extract sorted integer AU IDs from AU-prefixed columns."""
    ids = []
    for col in df.columns:
        if col.startswith("AU"):
            stripped = col.replace("AU", "")
            if stripped.isdigit():
                ids.append(int(stripped))
    return sorted(ids)


# ============================================================================
# Session-scoped fixtures
# ============================================================================


@pytest.fixture(scope="session")
def integration_bids_root(tmp_path_factory):
    """Return the publication stimuli as a BIDS dataset for the detectors to read.

    The Zenodo record is published; the download needs no credentials. When
    ``FACET_TEST_DATASET`` names an existing BIDS root, that root is copied and
    the 147 MB download, about 210 MB once unpacked, is skipped.

    The copy leaves ``derivatives`` behind, and the detector fixtures write
    into the temporary tree; the derivatives of the source dataset stay
    untouched.
    """
    base = tmp_path_factory.mktemp("integration")

    existing = os.environ.get("FACET_TEST_DATASET")
    if existing:
        source = pathlib.Path(existing)
        assert source.is_dir(), f"FACET_TEST_DATASET names {existing}, which is not a directory"
        root = base / "ds-facet"
        shutil.copytree(source, root, ignore=shutil.ignore_patterns("derivatives"))
        return root

    return download_publication_stimuli(
        save_dir=base / "raw",
        convert_to_bids=True,
        bids_root=base / "ds-facet",
    )


@pytest.fixture(scope="session")
def integration_subjects(integration_bids_root):
    """Return the first two subjects."""
    subs = sorted(d.name[4:] for d in integration_bids_root.iterdir() if d.name.startswith("sub-"))
    return subs[:2]


# -- Per-detector result fixtures -------------------------------------------


@pytest.fixture(scope="session")
def openface2_result(integration_bids_root, integration_subjects):
    """Run OpenFace 2.x on the integration subjects."""
    if shutil.which("FeatureExtraction") is None:
        pytest.skip("FeatureExtraction binary not found")
    return process_bids_openface(
        bids_root=integration_bids_root,
        subjects=integration_subjects,
        detector_version="openface2",
    )


@pytest.fixture(scope="session")
def openface3_result(integration_bids_root, integration_subjects):
    """Run OpenFace 3.0 on the integration subjects."""
    if importlib.util.find_spec("openface") is None:
        pytest.skip("openface package not installed")
    return process_bids_openface(
        bids_root=integration_bids_root,
        subjects=integration_subjects,
        detector_version="openface3",
    )


@pytest.fixture(scope="session")
def pyafar_result(integration_bids_root, integration_subjects):
    """Run PyAFAR on the integration subjects."""
    if importlib.util.find_spec("PyAFAR_GUI") is None:
        pytest.skip("PyAFAR_GUI package not installed")
    return process_bids_openface(
        bids_root=integration_bids_root,
        subjects=integration_subjects,
        detector_version="pyafar",
    )


@pytest.fixture(scope="session")
def pyfeat_result(integration_bids_root, integration_subjects):
    """Run py-feat on the integration subjects, on the CPU."""
    if importlib.util.find_spec("feat") is None:
        pytest.skip("feat (py-feat) package not installed")
    return process_bids_openface(
        bids_root=integration_bids_root,
        subjects=integration_subjects,
        detector_version="pyfeat",
        config_overrides={"device": "cpu"},
    )


# ============================================================================
# Download validation
# ============================================================================


def test_download_gives_a_bids_dataset_of_videos_with_sidecars(integration_bids_root):
    """Verify the BIDS root has its description, participants, subjects, videos and a sidecar per video."""
    assert (integration_bids_root / "dataset_description.json").exists()
    assert (integration_bids_root / "participants.tsv").exists()
    sub_dirs = [d for d in integration_bids_root.iterdir() if d.name.startswith("sub-")]
    assert len(sub_dirs) > 0, "no sub-* directory"
    for sub_dir in sub_dirs:
        beh_dir = sub_dir / "beh"
        if not beh_dir.exists():
            # Fall back to the session-level beh directories.
            beh_dirs = list(sub_dir.glob("ses-*/beh"))
            assert len(beh_dirs) > 0, f"No beh/ dir for {sub_dir.name}"
            beh_dir = beh_dirs[0]
        avis = list(beh_dir.glob("*.avi"))
        assert len(avis) > 0, f"No .avi files for {sub_dir.name}"
    for pattern in ("sub-*/beh/*.avi", "sub-*/ses-*/beh/*.avi"):
        for avi in integration_bids_root.rglob(pattern):
            assert avi.with_suffix(".json").exists(), f"Missing sidecar for {avi.name}"


# ============================================================================
# Per-detector AU outputs (parametrized)
# ============================================================================


ALL_DETECTORS = ["openface2", "openface3", "pyafar", "pyfeat"]


@pytest.fixture(params=ALL_DETECTORS)
def detector_with_result(request):
    """Return ``(detector_name, result_dict)`` for one detector at a time.

    The result is resolved by the parameter's own name. A parametrization skips
    when its own detector is absent and for no other detector; no environment
    carries all four detectors.
    """
    return request.param, request.getfixturevalue(f"{request.param}_result")


def test_presence_output(integration_bids_root, integration_subjects, detector_with_result):
    """Verify the run's derivative dataset and its presence TSV.

    The requested subjects are processed into derivatives/facet-<detector>
    with a dataset_description.json. The presence TSV has the detector's AU
    set, increasing frame ids, and values that are 0/1, or probabilities in
    [0, 1] for PyAFAR's unthresholded occurrence. Every clip of these stimuli
    animates an action unit, so some AU is present in some frame.
    """
    detector, result = detector_with_result
    assert result["videos_processed"] > 0
    assert result["subjects"] == sorted(integration_subjects)
    derivatives = integration_bids_root / "derivatives" / f"facet-{detector}"
    assert (derivatives / "dataset_description.json").exists()

    df = _read_first_tsv(integration_bids_root, detector, "presence")
    assert len(df) > 0, f"{detector} presence TSV is empty"
    expected = sorted(STANDARD_AU_SETS[detector])
    actual = _au_column_ids(df)
    assert actual == expected, f"{detector} presence AUs: expected {expected}, got {actual}"
    assert "frame_id" in df.columns, f"{detector}: no frame_id column"
    frame_ids = df["frame_id"].values
    assert all(
        frame_ids[i] < frame_ids[i + 1] for i in range(len(frame_ids) - 1)
    ), f"{detector}: frame_id is not monotonically increasing"
    au_cols = [c for c in df.columns if c.startswith("AU")]
    for col in au_cols:
        vals = df[col].dropna()
        if detector == "pyafar":
            assert vals.min() >= 0.0, f"{detector} {col} presence < 0: {vals.min()}"
            assert vals.max() <= 1.0, f"{detector} {col} presence > 1: {vals.max()}"
        else:
            unique_vals = set(vals.unique())
            assert unique_vals <= {0.0, 1.0}, f"{detector} {col} has non-binary values: {unique_vals}"
    active = {col: float(df[col].max()) for col in au_cols}
    assert any(value > 0.0 for value in active.values()), (
        f"{detector} reported no AU present in any frame of this clip; " f"per-AU maxima were {active}"
    )


def test_intensity_output(integration_bids_root, detector_with_result):
    """Verify the intensity TSV's AU columns per detector and its values in [0, 5].

    PyAFAR provides intensity for 5 AUs, OpenFace 2.x for 17 (AU28 is
    presence-only), and the others for their full STANDARD_AU_SETS.
    """
    detector, _ = detector_with_result
    df = _read_first_tsv(integration_bids_root, detector, "intensity")
    if detector == "pyafar":
        expected = sorted(PYAFAR_INTENSITY_AUS)
    elif detector == "openface2":
        expected = sorted(au for au in STANDARD_AU_SETS["openface2"] if au != 28)
    else:
        expected = sorted(STANDARD_AU_SETS[detector])
    actual = _au_column_ids(df)
    assert actual == expected, f"{detector} intensity AUs: expected {expected}, got {actual}"
    for col in [c for c in df.columns if c.startswith("AU")]:
        vals = df[col].dropna()
        assert vals.min() >= 0.0, f"{detector} {col} has negative intensity: {vals.min()}"
        assert vals.max() <= 5.0, f"{detector} {col} has intensity > 5: {vals.max()}"


def test_rescaled_intensity_output(integration_bids_root, detector_with_result):
    """Verify every rescaled intensity value lies in [0, 1]."""
    detector, _ = detector_with_result
    df = _read_first_tsv(integration_bids_root, detector, "intensityRescaled")
    for col in [c for c in df.columns if c.startswith("AU")]:
        vals = df[col].dropna()
        assert vals.min() >= 0.0, f"{detector} {col} rescaled < 0: {vals.min()}"
        assert vals.max() <= 1.0, f"{detector} {col} rescaled > 1: {vals.max()}"


# ============================================================================
# Detector-specific outputs
# ============================================================================


# -- OpenFace 2.x landmarks & pose -----------------------------------------


def test_openface2_landmarks_columns(integration_bids_root, openface2_result):
    """Verify the 2D landmarks TSV holds frame_id and 68x2 landmark columns, 137 in all."""
    df = _read_first_tsv(integration_bids_root, "openface2", "landmarks")
    assert len(df.columns) == 137, f"Expected 137 columns, got {len(df.columns)}"


def test_openface2_headpose_columns(integration_bids_root, openface2_result):
    """Verify the head pose TSV holds frame_id, pitch, yaw and roll."""
    df = _read_first_tsv(integration_bids_root, "openface2", "headpose")
    expected = {"frame_id", "pitch", "yaw", "roll"}
    assert set(df.columns) == expected, f"Expected {expected}, got {set(df.columns)}"


def test_openface2_landmarks3d_columns(integration_bids_root, openface2_result):
    """Verify the 3D landmarks TSV holds frame_id and 68x3 landmark columns, 205 in all."""
    df = _read_first_tsv(integration_bids_root, "openface2", "landmarks3d")
    assert len(df.columns) == 205, f"Expected 205 columns, got {len(df.columns)}"


def test_openface2_pose6dof_columns(integration_bids_root, openface2_result):
    """Verify the 6-DoF pose TSV holds frame_id, Tx, Ty, Tz, Rx, Ry and Rz."""
    df = _read_first_tsv(integration_bids_root, "openface2", "pose6dof")
    expected = {"frame_id", "Tx", "Ty", "Tz", "Rx", "Ry", "Rz"}
    assert set(df.columns) == expected, f"Expected {expected}, got {set(df.columns)}"


# -- OpenFace 3.0 landmarks & emotions ---------------------------------------

# The landmark model is Landmark_98.pkl and nothing converts its points.
OPENFACE3_LANDMARK_POINTS = 98

# The emotion head is a linear layer over eight classes that upstream does not
# name, so they are written as indexed logits.
OPENFACE3_EMOTION_CLASSES = 8


def test_openface3_landmarks_columns(integration_bids_root, openface3_result):
    """Verify one 2D landmarks TSV per presence TSV, holding frame_id and 98x2 landmark columns, 197 in all."""
    landmarks = _find_derivative_tsvs(integration_bids_root, "openface3", "landmarks")
    presence = _find_derivative_tsvs(integration_bids_root, "openface3", "presence")
    assert len(landmarks) == len(presence) > 0, (
        f"{len(landmarks)} landmarks TSVs for {len(presence)} presence TSVs; "
        "every clip with AU output must also have its landmarks written"
    )
    expected = 1 + 2 * OPENFACE3_LANDMARK_POINTS
    for path in landmarks:
        df = pd.read_csv(path, sep="\t")
        assert len(df.columns) == expected, f"{path.name}: expected {expected} columns, got {len(df.columns)}"


def test_openface3_emotions_output(integration_bids_root, openface3_result):
    """Verify the emotions TSV holds frame_id, emotion_logit_0..7 and emotion_index, each frame's top logit."""
    df = _read_first_tsv(integration_bids_root, "openface3", "emotions")
    logit_columns = [f"emotion_logit_{index}" for index in range(OPENFACE3_EMOTION_CLASSES)]
    expected = {"frame_id", "emotion_index", *logit_columns}
    assert set(df.columns) == expected, f"Expected {sorted(expected)}, got {sorted(df.columns)}"
    assert df["emotion_index"].between(0, OPENFACE3_EMOTION_CLASSES - 1).all()
    largest = df[logit_columns].to_numpy().argmax(axis=1)
    assert (df["emotion_index"].to_numpy() == largest).all(), "emotion_index differs from the argmax of the logits"


# -- py-feat emotions & landmarks ------------------------------------------


def test_pyfeat_emotions_output(integration_bids_root, pyfeat_result):
    """Verify the emotions TSV holds frame_id and the 7 emotions, each a probability in [0, 1]."""
    df = _read_first_tsv(integration_bids_root, "pyfeat", "emotions")
    expected_cols = {"frame_id", "anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral"}
    assert set(df.columns) == expected_cols, f"Expected {expected_cols}, got {set(df.columns)}"
    for col in [c for c in df.columns if c != "frame_id"]:
        vals = df[col].dropna()
        assert vals.min() >= 0.0, f"pyfeat {col} < 0: {vals.min()}"
        assert vals.max() <= 1.0, f"pyfeat {col} > 1: {vals.max()}"


def test_pyfeat_landmarks_columns(integration_bids_root, pyfeat_result):
    """Verify the 2D landmarks TSV holds frame_id and 68x2 landmark columns, 137 in all."""
    df = _read_first_tsv(integration_bids_root, "pyfeat", "landmarks")
    assert len(df.columns) == 137, f"Expected 137 columns, got {len(df.columns)}"
