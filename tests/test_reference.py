"""Tests of ``facet.data.reference`` and of the paper's analyses against its reference results.

Covers fetching and loading the reference analysis of AU_detection_MH_project,
converting its rig ground truth into a BIDS dataset, and golden comparisons of
``frame_classification_metrics``, ``zero_lag_correlation_with_truth``,
``compute_pairwise_displacement_correlations`` and
``compute_expected_motion_ratio`` with the results that project reports. The
values in ``tests/data/reference`` come from that project; ``NOTICE`` there
names the files and their license.
"""

import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests
from scipy.io import savemat

from facet.au_detection.displacement_analysis import (
    REGION_LANDMARK_MAPPING,
    animation_au_ids,
    compute_expected_motion_ratio,
    compute_pairwise_displacement_correlations,
)
from facet.au_detection.metrics import frame_classification_metrics
from facet.au_detection.temporal import zero_lag_correlation_with_truth
from facet.data import reference
from facet.data.reference import (
    REFERENCE_COMMIT,
    convert_reference_to_bids,
    fetch_reference_analysis,
    load_reference_displacements,
    load_reference_matrices,
    reference_animation,
    reference_entities,
)
from facet.utils.au_io import read_landmark_mapping

FIXTURE = Path(__file__).parent / "data" / "reference"
AUS = ["AU01", "AU02", "AU04", "AU06", "AU07", "AU10", "AU12", "AU14", "AU15", "AU17", "AU23"]
FILE_PARTS = {
    "rig": ("actualValues", "actual_mat"),
    "openface": ("OFpred", "normed_OF_pred"),
    "afar": ("AFARpred", "AFAR_pred"),
    "pyfeat": ("PYFEATpred", "PYFEAT_pred"),
}
CLASSIFICATION = pd.read_csv(FIXTURE / "golden_classification.csv")
CROSSCORR = pd.read_csv(FIXTURE / "golden_crosscorr.csv")
RATIO = pd.read_csv(FIXTURE / "golden_ratio.csv")


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture(scope="module")
def matrices():
    """Return the rig and prediction matrices of the fixture clips, one row per frame and source."""
    return pd.read_csv(FIXTURE / "matrices.csv.gz")


@pytest.fixture(scope="module")
def displacements():
    """Return the reference displacement matrices of the fixture clips, one row per frame."""
    return pd.read_csv(FIXTURE / "displacements.csv.gz")


@pytest.fixture(scope="module")
def mapping():
    """Return the published landmark map: label, name and 1-based landmark indices."""
    return pd.read_csv(FIXTURE / "landmark_mapping.csv")


def _clip(table, avatar, animation, source=None):
    """Select one clip's values from a fixture table, as an array of frames by columns."""
    rows = table[(table.avatar == avatar) & (table.animation == animation)]
    if source is not None:
        return rows[rows.source == source][AUS].to_numpy()
    return rows.drop(columns=["avatar", "animation", "frame"]).to_numpy()


def _mapping_cells(mapping):
    """Build the cell array of ``AU_landm_mapping.mat`` from the fixture map."""
    cells = np.empty((len(mapping), 3), dtype=object)
    for row, entry in enumerate(mapping.itertuples()):
        cells[row, 0] = np.array([entry.label])
        cells[row, 1] = np.array([entry.name])
        cells[row, 2] = np.array([[int(index) for index in entry.indices.split()]], dtype=np.uint8)
    return cells


@pytest.fixture
def reference_root(tmp_path, matrices, displacements, mapping):
    """Write the fixture clips in the layout of ``ds-au_detection_mh`` and return its directory."""
    root = tmp_path / "ds-au_detection_mh"
    sourcedata = root / "sourcedata"
    landmark_dir = root / "derivatives" / "landmark-displacement"
    sourcedata.mkdir(parents=True)
    landmark_dir.mkdir(parents=True)
    for (avatar, animation, source), rows in matrices.groupby(["avatar", "animation", "source"]):
        infix, variable = FILE_PARTS[source]
        savemat(str(sourcedata / f"{avatar}_{infix}_anim_{animation}.mat"), {variable: rows[AUS].to_numpy()})
    savemat(str(sourcedata / "AU_landm_mapping.mat"), {"AU_landm_mapping": _mapping_cells(mapping)})
    for (avatar, animation), rows in displacements.groupby(["avatar", "animation"]):
        values = rows.drop(columns=["avatar", "animation", "frame"])
        values.to_csv(landmark_dir / f"{avatar}_{animation}_landmark_displacement.csv", header=False, index=False)
    return root


@pytest.fixture
def bids_root(tmp_path):
    """Return an empty BIDS dataset directory holding only its description."""
    root = tmp_path / "ds-facet"
    root.mkdir()
    (root / "dataset_description.json").write_text(json.dumps({"Name": "ds-facet", "BIDSVersion": "1.8.0"}))
    return root


# ============================================================================
# Names and loading
# ============================================================================


@pytest.mark.parametrize(
    "animation, entities",
    [("AU12", ("AU12", None)), ("browsAU12", ("AU12", "brows")), ("browsAll", ("AUall", "brows"))],
)
def test_reference_names_map_to_the_bids_entities_of_the_stimuli(animation, entities):
    """Verify an animation name gives the task and variant of its stimulus video, and back."""
    assert reference_entities(animation) == entities
    assert reference_animation(*entities) == animation


def test_load_reference_matrices_keys_each_clip_by_its_bids_entities(reference_root, matrices):
    """Verify each clip's rig matrix loads as frames by the 11 AUs, keyed by subject, task and variant."""
    loaded = load_reference_matrices(reference_root, "rig")

    assert sorted(loaded) == [
        ("Ada", "AU12", None),
        ("Ada", "AUall", "brows"),
        ("Cooper", "AU06", None),
        ("Pia", "AU10", "brows"),
    ]
    assert list(loaded[("Ada", "AUall", "brows")].columns) == AUS
    np.testing.assert_array_equal(
        loaded[("Ada", "AUall", "brows")].to_numpy(), _clip(matrices, "Ada", "browsAll", "rig")
    )


def test_load_reference_matrices_rejects_an_unknown_source(reference_root):
    """Verify a source other than rig, openface, afar and pyfeat raises ValueError naming it."""
    with pytest.raises(ValueError, match="'openface3'"):
        load_reference_matrices(reference_root, "openface3")


def test_load_reference_matrices_raises_when_the_directory_holds_no_matrix(tmp_path):
    """Verify a directory without matrices of the source raises FileNotFoundError naming the directory."""
    (tmp_path / "sourcedata").mkdir()
    with pytest.raises(FileNotFoundError, match="sourcedata"):
        load_reference_matrices(tmp_path, "afar")


def test_load_reference_displacements_returns_each_frames_by_landmarks_matrix(reference_root, displacements):
    """Verify each displacement matrix loads as 60 frames by 51 landmarks, keyed like the matrices."""
    loaded = load_reference_displacements(reference_root)

    assert len(loaded) == 8
    assert loaded[("Pia", "AU10", "brows")].shape == (60, 51)
    np.testing.assert_array_equal(loaded[("Garry", "AU12", None)], _clip(displacements, "Garry", "AU12"))


# ============================================================================
# Golden comparisons with the reference results
# ============================================================================


@pytest.mark.parametrize(
    "row", list(CLASSIFICATION.itertuples()), ids=lambda r: f"{r.detector}-{r.avatar}-{r.animation}"
)
def test_frame_classification_reproduces_the_reference_metrics(row, matrices):
    """Verify the counts, rates, F1 and AUC of one video match the reference metrics to 1e-9.

    The reference scores all 60 x 11 cells of a video at once, with both
    thresholds at 0.2. Its py-feat table carries no F1 score.
    """
    truth = _clip(matrices, row.avatar, row.animation, "rig")
    prediction = _clip(matrices, row.avatar, row.animation, row.detector)

    result = frame_classification_metrics(truth, prediction, truth_threshold=0.2, prediction_threshold=0.2)

    assert (result["TP"], result["FP"], result["TN"], result["FN"]) == (row.TP, row.FP, row.TN, row.FN)
    for key, golden in (("TPR", row.TPR), ("FPR", row.FPR), ("AUC", row.AUC)):
        assert result[key] == pytest.approx(golden, abs=1e-9)
    if not np.isnan(row.F1_score):
        assert result["F1"] == pytest.approx(row.F1_score, abs=1e-9)


@pytest.mark.parametrize(
    "row", list(CROSSCORR.itertuples()), ids=lambda r: f"{r.detector}-{r.avatar}-{r.animation}"
)
def test_zero_lag_correlation_reproduces_the_reference_alignment(row, matrices):
    """Verify the zero-lag correlation of a video's trace with the rig matches the reference to 1e-6."""
    truth = _clip(matrices, row.avatar, row.animation, "rig")
    prediction = _clip(matrices, row.avatar, row.animation, row.detector)

    assert zero_lag_correlation_with_truth(truth, prediction) == pytest.approx(row.r, abs=1e-6)


def test_pairwise_correlations_reproduce_the_reference_avatar_pairs(reference_root):
    """Verify every avatar pair's displacement correlation matches the reference to 1e-12."""
    golden = pd.read_csv(FIXTURE / "golden_pairwise.csv")
    # Cooper's AU06 and Ada's browsAll have no second avatar in the fixture
    with pytest.warns(UserWarning, match="fewer than two avatars"):
        table = compute_pairwise_displacement_correlations(load_reference_displacements(reference_root))
    computed = {
        (entry.Animation, frozenset((entry.Avatar_0, entry.Avatar_1))): entry.pearsonr
        for entry in table.itertuples()
    }

    labels = {"AU12": "AU12", "browsAU10": "AU10_variant-brows"}
    assert len(computed) == len(golden)
    for row in golden.itertuples():
        key = (labels[row.animation], frozenset((row.avatar_0, row.avatar_1)))
        assert computed[key] == pytest.approx(row.pearsonr, abs=1e-12)


@pytest.mark.parametrize("row", list(RATIO.itertuples()), ids=lambda r: f"{r.avatar}-{r.animation}")
def test_region_ratio_reproduces_the_reference_expected_motion(row, displacements):
    """Verify the region-map ratio of the animated AU set matches the reference percentage / 100 to 1e-9."""
    matrix = _clip(displacements, row.avatar, row.animation)
    task, variant = reference_entities(row.animation)

    result = compute_expected_motion_ratio(matrix, animation_au_ids(task, variant), mapping="region")

    assert result["ratio"] == pytest.approx(row.ratio_percent / 100, abs=1e-9)


def test_region_map_and_au_sets_give_the_published_landmarks(reference_root):
    """Verify each animation's AU set, mapped through the region map, gives the landmarks of the published map."""
    published = read_landmark_mapping(reference_root / "sourcedata" / "AU_landm_mapping.mat")

    assert len(published) == 18
    for label, indices in published.items():
        au_ids = animation_au_ids(*reference_entities(label))
        mapped = sorted(set().union(*(REGION_LANDMARK_MAPPING[au] for au in au_ids)))
        assert mapped == sorted(indices.tolist()), label


# ============================================================================
# Rig ground truth as a BIDS derivative
# ============================================================================


def test_convert_reference_to_bids_writes_one_rig_table_per_clip(reference_root, bids_root, matrices):
    """Verify each clip's rig matrix lands under derivatives/groundtruth with a sidecar and a description."""
    count = convert_reference_to_bids(reference_root, bids_root)

    out = bids_root / "derivatives" / "groundtruth"
    table_path = out / "sub-Pia" / "beh" / "sub-Pia_task-AU10_recording-video_variant-brows_desc-rig_beh.tsv"
    table = pd.read_csv(table_path, sep="\t")
    description = json.loads((out / "dataset_description.json").read_text())

    assert count == 4
    assert list(table.columns) == ["frame_id"] + AUS
    assert table.frame_id.tolist() == list(range(60))
    np.testing.assert_array_equal(table[AUS].to_numpy(), _clip(matrices, "Pia", "browsAU10", "rig"))
    assert table_path.with_suffix(".json").is_file()
    assert description["DatasetType"] == "derivative"
    assert REFERENCE_COMMIT in json.dumps(description["SourceDatasets"])


def test_convert_reference_to_bids_requires_a_bids_dataset(reference_root, tmp_path):
    """Verify a target without dataset_description.json raises ValueError naming it."""
    with pytest.raises(ValueError, match="dataset_description.json"):
        convert_reference_to_bids(reference_root, tmp_path / "plain")


def test_convert_reference_to_bids_refuses_an_existing_ground_truth(reference_root, bids_root):
    """Verify a second conversion into the same dataset raises ValueError naming the groundtruth directory."""
    convert_reference_to_bids(reference_root, bids_root)
    with pytest.raises(ValueError, match="groundtruth"):
        convert_reference_to_bids(reference_root, bids_root)


# ============================================================================
# Fetching from GitHub
#
# GitHub serves the repository at a commit as a tarball, and its tree API lists
# the git blob SHA-1 of every file at that commit. Each extracted file is
# checked against its blob SHA-1.
# ============================================================================


def _blob_sha(content):
    """Return the git blob SHA-1 of a file's bytes."""
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


def _tarball(files, prefix=f"AU_detection_MH_project-{REFERENCE_COMMIT}"):
    """Build a gzip tarball whose members sit under one top directory, as GitHub serves them."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for path, content in files.items():
            info = tarfile.TarInfo(f"{prefix}/{path}" if prefix else path)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


def _tree(files, truncated=False):
    """Build the tree API answer listing each file's path and blob SHA-1."""
    return {
        "truncated": truncated,
        "tree": [{"path": path, "type": "blob", "sha": _blob_sha(content)} for path, content in files.items()],
    }


def _fake_github(tree, tarball, calls=None):
    """Return a requests.get replacement answering the tree API and the tarball download."""

    def getter(url, **kwargs):
        """Record the call and answer the tree API with JSON and the tarball URL with its bytes."""
        if calls is not None:
            calls.append(url)
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(tree).encode() if "/git/trees/" in url else tarball
        response._content_consumed = True
        return response

    return getter


REPO_FILES = {
    "ds-au_detection_mh/sourcedata/Ada_actualValues_anim_AU12.mat": b"rig-bytes",
    "ds-au_detection_mh/derivatives/landmark-displacement/Ada_AU12_landmark_displacement.csv": b"0,0\n1,2\n",
    "analyses/01_classification_metrics.ipynb": b"{}",
}


def test_fetch_reference_analysis_extracts_the_verified_dataset_only(tmp_path, monkeypatch):
    """Verify the dataset files land under save_dir at the pinned commit, and files outside it do not."""
    calls = []
    monkeypatch.setattr(reference.requests, "get", _fake_github(_tree(REPO_FILES), _tarball(REPO_FILES), calls))

    dataset = fetch_reference_analysis(tmp_path / "reference")

    assert dataset == tmp_path / "reference" / "ds-au_detection_mh"
    assert (dataset / "sourcedata" / "Ada_actualValues_anim_AU12.mat").read_bytes() == b"rig-bytes"
    assert not (tmp_path / "reference" / "analyses").exists()
    assert all(REFERENCE_COMMIT in url for url in calls)


def test_fetch_reference_analysis_rejects_a_file_that_fails_its_blob_sha(tmp_path, monkeypatch):
    """Verify a file whose bytes differ from the listed blob raises ValueError naming it, leaving no dataset."""
    served = {**REPO_FILES, "ds-au_detection_mh/sourcedata/Ada_actualValues_anim_AU12.mat": b"changed"}
    monkeypatch.setattr(reference.requests, "get", _fake_github(_tree(REPO_FILES), _tarball(served)))

    with pytest.raises(ValueError, match="Ada_actualValues_anim_AU12.mat"):
        fetch_reference_analysis(tmp_path / "reference")
    assert not (tmp_path / "reference" / "ds-au_detection_mh").exists()


def test_fetch_reference_analysis_rejects_a_listed_file_missing_from_the_archive(tmp_path, monkeypatch):
    """Verify a dataset file the tree lists but the tarball lacks raises ValueError naming it."""
    served = {path: content for path, content in REPO_FILES.items() if "landmark" not in path}
    monkeypatch.setattr(reference.requests, "get", _fake_github(_tree(REPO_FILES), _tarball(served)))

    with pytest.raises(ValueError, match="Ada_AU12_landmark_displacement.csv"):
        fetch_reference_analysis(tmp_path / "reference")


def test_fetch_reference_analysis_rejects_a_truncated_tree(tmp_path, monkeypatch):
    """Verify a tree listing GitHub marks as truncated raises ValueError, since files would go unchecked."""
    monkeypatch.setattr(
        reference.requests, "get", _fake_github(_tree(REPO_FILES, truncated=True), _tarball(REPO_FILES))
    )

    with pytest.raises(ValueError, match="truncated"):
        fetch_reference_analysis(tmp_path / "reference")


def test_fetch_reference_analysis_refuses_an_occupied_target_before_downloading(tmp_path, monkeypatch):
    """Verify a save directory that holds files raises ValueError before any request is sent."""
    target = tmp_path / "reference"
    target.mkdir()
    (target / "mine.txt").write_text("keep")
    calls = []
    monkeypatch.setattr(reference.requests, "get", _fake_github(_tree(REPO_FILES), _tarball(REPO_FILES), calls))

    with pytest.raises(ValueError, match="not empty"):
        fetch_reference_analysis(target)
    assert calls == []
    assert (target / "mine.txt").read_text() == "keep"


def test_fetch_reference_analysis_refuses_a_member_that_leaves_the_dataset(tmp_path, monkeypatch):
    """Verify an archive member whose path climbs out of the dataset raises ValueError naming it."""
    escaping = {"ds-au_detection_mh/../../outside.txt": b"x"}
    monkeypatch.setattr(reference.requests, "get", _fake_github(_tree(escaping), _tarball(escaping)))

    with pytest.raises(ValueError, match="outside.txt"):
        fetch_reference_analysis(tmp_path / "reference")
    assert not (tmp_path / "outside.txt").exists()


# ============================================================================
# Integration: the full reference dataset
# ============================================================================


@pytest.mark.integration
def test_the_full_reference_results_are_reproduced(tmp_path):
    """Verify every video, alignment value and ratio of the fetched reference results is reproduced."""
    root = fetch_reference_analysis(tmp_path / "reference")
    metrics_dir = root / "derivatives" / "au-detection-metrics"
    rig = load_reference_matrices(root, "rig")
    files = {"openface": "OF", "afar": "AFAR", "pyfeat": "pyFEAT"}
    comparisons = {"openface": "crosscorr_0_act-OF", "afar": "crosscorr_0_act-AFAR"}

    for detector, stem in files.items():
        predicted = load_reference_matrices(root, detector)
        golden = pd.read_csv(metrics_dir / f"{stem}_classification_metrics_all_threshold_0.2.csv", index_col=0)
        assert len(golden) == len(rig) == 72
        for row in golden.itertuples():
            key = (row.avatar, *reference_entities(row.animation))
            result = frame_classification_metrics(rig[key], predicted[key])
            assert (result["TP"], result["FP"], result["TN"], result["FN"]) == (row.TP, row.FP, row.TN, row.FN)
            assert result["AUC"] == pytest.approx(row.AUC, abs=1e-9)
            assert result["FPR"] == pytest.approx(row.FPR, abs=1e-9)

    crosscorr = pd.read_csv(metrics_dir / "crosscorr_long_df.csv", index_col=0)
    crosscorr = crosscorr.rename(columns={"Cross-correlation": "r"})
    for detector, comparison in comparisons.items():
        predicted = load_reference_matrices(root, detector)
        for row in crosscorr[crosscorr.comparison == comparison].itertuples():
            key = (row.Avatar, *reference_entities(row.Animation))
            assert zero_lag_correlation_with_truth(rig[key], predicted[key]) == pytest.approx(row.r, abs=1e-6)

    ratios = pd.read_csv(metrics_dir / "mean_scaled_act_inactv_percentage_landm_ratio.csv")
    matrices = load_reference_displacements(root)
    assert len(ratios) == len(matrices) == 72
    for row in ratios.itertuples():
        task, variant = reference_entities(row.Animation)
        result = compute_expected_motion_ratio(
            matrices[(row.Avatar, task, variant)], animation_au_ids(task, variant), mapping="region"
        )
        assert result["ratio"] == pytest.approx(row.Mean_accuracy_perc / 100, abs=1e-9)
