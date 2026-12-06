"""
Tests of the landmark displacement pipeline.

Covers the 3D landmark and 6-DoF pose derivatives written by
``facet.au_detection.bids_processing``, ``facet.au_detection.displacement_analysis``
(loading the derivatives, displacement matrices, pairwise correlations between
avatars, the expected-motion ratio under the FACS and the region map, the AU set
of each animation) and ``facet analyze displacement``.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from facet.au_detection.bids_processing import (
    generate_output_filename,
    landmarks_3d_to_dataframe,
    pose_6dof_to_dataframe,
)
from facet.au_detection.detectors import AUResult
from facet.au_detection.displacement_analysis import (
    REGION_LANDMARK_MAPPING,
    animation_au_ids,
    compute_displacement_matrices,
    compute_expected_motion_ratio,
    compute_expected_motion_ratios,
    compute_pairwise_displacement_correlations,
    load_landmarks_3d_from_derivatives,
)
from facet.cli import _compute_group_summary, _save_displacement_plots, _save_displacement_tsvs, build_parser

ANIMATIONS = [("AU10", None), ("AU10", "brows"), ("AUall", "brows")]

# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def openface_results():
    """Return five frames of OpenFace 2.x results carrying 3D landmarks, head pose and translation."""
    results = []
    for frame_id in range(5):
        landmarks_3d = np.array([[i * 0.5, i * 0.3 + frame_id, i * 0.1] for i in range(68)])
        results.append(
            AUResult(
                au_presence={1: 1.0},
                landmarks=landmarks_3d[:, :2].copy(),
                frame_id=frame_id,
                head_pose={"pitch": 0.01 * frame_id, "yaw": 0.005 * frame_id, "roll": 0.002 * frame_id},
                metadata={
                    "detector": "openface2",
                    "landmarks_3d": landmarks_3d,
                    "pose_translation": np.array([0.1 * frame_id, 0.05, 0.0]),
                },
            )
        )
    return results


def _write_3d_clip(deriv_dir, base, scale, n_frames=10):
    """Write a clip's landmarks3d and pose6dof TSVs.

    Every landmark moves by a different amount per frame, multiplied by
    ``scale``, and the head stays still, so each clip has its own displacement.
    """
    deriv_dir.mkdir(parents=True, exist_ok=True)
    lm3d_rows = []
    for f in range(n_frames):
        row = {"frame_id": f}
        for i in range(68):
            row[f"X_{i}"] = float(i * 0.5)
            row[f"Y_{i}"] = float(i * 0.3 + f * 0.01 * scale * (1 + i % 5))
            row[f"Z_{i}"] = float(i * 0.1)
        lm3d_rows.append(row)
    pd.DataFrame(lm3d_rows).to_csv(deriv_dir / f"{base}_desc-landmarks3d_beh.tsv", sep="\t", index=False)
    pose = {"frame_id": range(n_frames), "Tx": 0.0, "Ty": 0.0, "Tz": 0.0, "Rx": 0.0, "Ry": 0.0, "Rz": 0.0}
    pd.DataFrame(pose).to_csv(deriv_dir / f"{base}_desc-pose6dof_beh.tsv", sep="\t", index=False)


def _lose_frames(deriv_dir, base, desc, frames=None):
    """Rewrite a clip's ``desc-<desc>`` TSV with ``n/a`` in every value column of the given frames.

    ``frames`` lists row positions; None loses every frame. ``frame_id``
    keeps its values.
    """
    path = deriv_dir / f"{base}_desc-{desc}_beh.tsv"
    table = pd.read_csv(path, sep="\t")
    rows = table.index if frames is None else list(frames)
    table.loc[rows, table.columns != "frame_id"] = np.nan
    table.to_csv(path, sep="\t", index=False, na_rep="n/a")


@pytest.fixture
def bids_with_variant_derivatives(temp_dir):
    """Create OpenFace 2.x derivatives of two subjects with variant and non-variant clips.

    Each subject has task-AU10 without a variant, task-AU10 with variant
    ``brows`` and task-AUall with variant ``brows``; every clip moves by its
    own amount.
    """
    bids_root = temp_dir / "ds-variant"
    deriv_root = bids_root / "derivatives" / "facet-openface2"
    scale = 0
    for sub in ["Ada", "Cooper"]:
        for task, variant in ANIMATIONS:
            scale += 1
            variant_part = f"_variant-{variant}" if variant else ""
            base = f"sub-{sub}_task-{task}_recording-video{variant_part}"
            _write_3d_clip(deriv_root / f"sub-{sub}" / "beh", base, scale)
    return bids_root


@pytest.fixture
def bids_with_session_derivatives(temp_dir):
    """Create OpenFace 2.x derivatives of two subjects, each recorded in two sessions.

    Each clip is named with its ``ses`` entity and stored under
    ``sub-<label>/ses-<label>/beh``, and each moves by its own amount.
    """
    bids_root = temp_dir / "ds-sessions"
    bids_root.mkdir()
    (bids_root / "dataset_description.json").write_text(json.dumps({"Name": "Sessions", "BIDSVersion": "1.8.0"}))
    deriv_root = bids_root / "derivatives" / "facet-openface2"
    for scale, (sub, ses) in enumerate([("Ada", "01"), ("Ada", "02"), ("Cooper", "01"), ("Cooper", "02")], 1):
        base = f"sub-{sub}_ses-{ses}_task-AU01_recording-video"
        _write_3d_clip(deriv_root / f"sub-{sub}" / f"ses-{ses}" / "beh", base, scale)
    return bids_root


@pytest.fixture
def displacement_matrices():
    """Return displacement matrices of four avatars for three animations, two of them variants.

    Keys are ``(subject, task, variant)``, with ``None`` as the variant of the
    non-variant animation; every matrix is a shared bell curve plus noise.
    """
    rng = np.random.default_rng(42)
    t = np.linspace(0, 1, 60)
    base_pattern = np.exp(-((t - 0.5) ** 2) / 0.05)
    matrices = {}
    for subject in ["Ada", "Cooper", "Garry", "Pia"]:
        for task, variant in ANIMATIONS:
            noise = rng.normal(size=(60, 51)) * 0.1
            matrices[(subject, task, variant)] = np.abs(base_pattern[:, np.newaxis] + noise)
    return matrices


# ============================================================================
# 3D landmark and 6-DoF pose derivatives
# ============================================================================


def test_landmarks_3d_to_dataframe(openface_results):
    """Verify one row per frame with frame_id and X, Y, Z of all 68 landmarks, holding the coordinates."""
    df = landmarks_3d_to_dataframe(openface_results)

    expected_columns = ["frame_id"] + [f"{axis}_{i}" for i in range(68) for axis in "XYZ"]
    assert list(df.columns) == expected_columns
    assert len(df) == 5
    assert df.iloc[0][["X_0", "Y_0", "Z_0"]].tolist() == pytest.approx([0.0, 0.0, 0.0])
    assert df.iloc[2][["X_67", "Y_67", "Z_67"]].tolist() == pytest.approx([33.5, 22.1, 6.7])


def test_pose_6dof_to_dataframe(openface_results):
    """Verify one row per frame with frame_id, Tx, Ty, Tz, Rx, Ry and Rz holding the pose."""
    df = pose_6dof_to_dataframe(openface_results)

    assert list(df.columns) == ["frame_id", "Tx", "Ty", "Tz", "Rx", "Ry", "Rz"]
    assert len(df) == 5
    assert df.iloc[0]["Tx"] == pytest.approx(0.0)
    assert df.iloc[0]["Ty"] == pytest.approx(0.05)
    assert df.iloc[1][["Rx", "Ry", "Rz"]].tolist() == pytest.approx([0.01, 0.005, 0.002])


def test_pose_6dof_to_dataframe_none_when_missing():
    """Verify pose_6dof_to_dataframe returns None when head pose data is absent."""
    results = [AUResult(frame_id=0, head_pose=None, metadata={})]

    assert pose_6dof_to_dataframe(results) is None


def test_generate_output_filename_for_3d_landmarks_and_pose():
    """Verify the landmarks3d and pose6dof modes insert their desc entity into the BIDS filename."""
    video = "sub-Ada_task-AU01_recording-video_beh.avi"

    assert (
        generate_output_filename(video, "landmarks3d")
        == "sub-Ada_task-AU01_recording-video_desc-landmarks3d_beh.tsv"
    )
    assert generate_output_filename(video, "pose6dof") == "sub-Ada_task-AU01_recording-video_desc-pose6dof_beh.tsv"


# ============================================================================
# load_landmarks_3d_from_derivatives and compute_displacement_matrices
# ============================================================================


def test_load_landmarks_3d_keys_variant_and_non_variant_clips_apart(bids_with_variant_derivatives):
    """Verify one (subject, task, variant) entry per clip with its arrays; a non-variant clip's variant is None."""
    data = load_landmarks_3d_from_derivatives(bids_with_variant_derivatives)

    assert set(data) == {(sub, task, variant) for sub in ["Ada", "Cooper"] for task, variant in ANIMATIONS}
    entry = data[("Ada", "AU10", None)]
    assert entry["landmarks_3d"].shape == (10, 68, 3)
    assert entry["rotation"].shape == (10, 3)
    assert entry["translation"].shape == (10, 3)
    assert not np.allclose(entry["landmarks_3d"], data[("Ada", "AU10", "brows")]["landmarks_3d"])


def test_load_landmarks_3d_keeps_each_session_apart(bids_with_session_derivatives):
    """Verify clips under ``sub-*/ses-*/beh`` load one entry per session, alongside clips under ``sub-*/beh``."""
    data = load_landmarks_3d_from_derivatives(bids_with_session_derivatives)
    landmarks = [entry["landmarks_3d"] for entry in data.values()]

    assert len(landmarks) == 4
    for first in range(len(landmarks)):
        for second in range(first + 1, len(landmarks)):
            assert not np.allclose(landmarks[first], landmarks[second])

    deriv_dir = bids_with_session_derivatives / "derivatives" / "facet-openface2" / "sub-Pia" / "beh"
    _write_3d_clip(deriv_dir, "sub-Pia_task-AU01_recording-video", 5)

    assert len(load_landmarks_3d_from_derivatives(bids_with_session_derivatives)) == 5


def test_compute_displacement_matrices(bids_with_variant_derivatives):
    """Verify one (n_frames, 51) matrix per clip, keyed by (subject, task, variant)."""
    matrices = compute_displacement_matrices(bids_with_variant_derivatives)

    assert set(matrices) == {(sub, task, variant) for sub in ["Ada", "Cooper"] for task, variant in ANIMATIONS}
    assert {matrix.shape for matrix in matrices.values()} == {(10, 51)}


@pytest.mark.parametrize(
    "desc,frames",
    [("landmarks3d", None), ("pose6dof", None), ("landmarks3d", [0])],
    ids=["landmarks_lost", "pose_lost", "reference_frame_lost"],
)
def test_compute_displacement_matrices_leaves_out_a_lost_clip_with_a_warning(
    bids_with_variant_derivatives, desc, frames
):
    """Verify a clip without landmarks or head pose, or with a NaN reference frame, is left out with a warning.

    Cooper's AU10 clip lost every frame of its landmarks or of its head
    pose, or the landmarks of reference frame 0. A UserWarning names the
    clip, and the other five clips get their matrices. Ada's AU10 clip lost
    the head pose of frame 4 alone and stays, NaN in that frame.
    """
    deriv_root = bids_with_variant_derivatives / "derivatives" / "facet-openface2"
    _lose_frames(deriv_root / "sub-Cooper" / "beh", "sub-Cooper_task-AU10_recording-video", desc, frames)
    _lose_frames(deriv_root / "sub-Ada" / "beh", "sub-Ada_task-AU10_recording-video", "pose6dof", [4])

    with pytest.warns(UserWarning) as record:
        matrices = compute_displacement_matrices(bids_with_variant_derivatives)

    messages = [str(warning.message) for warning in record if issubclass(warning.category, UserWarning)]
    clips = {(sub, task, variant) for sub in ["Ada", "Cooper"] for task, variant in ANIMATIONS}
    assert set(matrices) == clips - {("Cooper", "AU10", None)}
    assert any("Cooper" in message and "AU10" in message for message in messages), messages
    partial = matrices[("Ada", "AU10", None)]
    assert np.isnan(partial[4]).all()
    assert np.isfinite(np.delete(partial, 4, axis=0)).all()


def test_compute_displacement_matrices_raises_when_every_clip_is_lost(bids_with_session_derivatives):
    """Verify a dataset whose every clip lost its landmarks warns for each clip and raises a ValueError.

    Each of the four clips, two subjects in two sessions, is named in a
    UserWarning, and the ValueError says that no clip is left.
    """
    deriv_root = bids_with_session_derivatives / "derivatives" / "facet-openface2"
    sessions = [("Ada", "01"), ("Ada", "02"), ("Cooper", "01"), ("Cooper", "02")]
    for sub, ses in sessions:
        base = f"sub-{sub}_ses-{ses}_task-AU01_recording-video"
        _lose_frames(deriv_root / f"sub-{sub}" / f"ses-{ses}" / "beh", base, "landmarks3d")

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        with pytest.raises(ValueError) as raised:
            compute_displacement_matrices(bids_with_session_derivatives)

    messages = [str(warning.message) for warning in record if issubclass(warning.category, UserWarning)]
    for sub, ses in sessions:
        assert any(sub in message and f"ses-{ses}" in message for message in messages), (sub, ses, messages)
    assert "clip" in str(raised.value).lower()


# ============================================================================
# compute_pairwise_displacement_correlations
# ============================================================================


def test_pairwise_correlations_table(displacement_matrices):
    """Verify one row per animation and unordered avatar pair, with Pearson r of the flattened matrices.

    Avatar_0 sorts before Avatar_1, Pairs joins them with an underscore, a
    variant animation is labeled ``<task>_variant-<variant>``, and grouping by
    Pairs or by Animation gives one group per avatar pair or per animation.
    """
    table = compute_pairwise_displacement_correlations(displacement_matrices)

    assert isinstance(table, pd.DataFrame)
    assert list(table.columns) == ["Animation", "Avatar_0", "Avatar_1", "pearsonr", "Pairs"]
    assert len(table) == 3 * 6
    assert all(a < b for a, b in zip(table["Avatar_0"], table["Avatar_1"]))
    for animation, rows in table.groupby("Animation", observed=True):
        pairs = list(zip(rows["Avatar_0"], rows["Avatar_1"]))
        assert len(pairs) == len({frozenset(p) for p in pairs}), animation
    assert list(table["Pairs"]) == [f"{a}_{b}" for a, b in zip(table["Avatar_0"], table["Avatar_1"])]
    assert table["pearsonr"].dtype.kind == "f"
    labels = {
        "AU10": ("AU10", None),
        "AU10_variant-brows": ("AU10", "brows"),
        "AUall_variant-brows": ("AUall", "brows"),
    }
    for row in table.itertuples():
        task, variant = labels[row.Animation]
        left = displacement_matrices[(row.Avatar_0, task, variant)].flatten()
        right = displacement_matrices[(row.Avatar_1, task, variant)].flatten()
        assert row.pearsonr == pytest.approx(np.corrcoef(left, right)[0, 1])
    per_pair = table.groupby("Pairs", observed=True)["pearsonr"].count()
    assert len(per_pair) == 6
    assert set(per_pair) == {3}
    per_animation = table.groupby("Animation", observed=True)["pearsonr"].count()
    assert set(per_animation.index) == set(labels)
    assert set(per_animation) == {6}


def test_pairwise_correlations_skips_an_animation_with_one_avatar(displacement_matrices):
    """Verify an animation with a single avatar warns and is left out."""
    matrices = dict(displacement_matrices)
    matrices[("Ada", "AU99", None)] = matrices[("Ada", "AU10", None)].copy()

    with pytest.warns(UserWarning, match="AU99"):
        table = compute_pairwise_displacement_correlations(matrices)

    assert "AU99" not in set(table["Animation"])


def test_pairwise_correlations_raises_when_no_animation_has_a_pair(displacement_matrices):
    """Verify a single-avatar dataset raises ValueError."""
    only_one = {("Ada", "AU10", None): displacement_matrices[("Ada", "AU10", None)]}

    with pytest.raises(ValueError, match="at least two avatars"):
        compute_pairwise_displacement_correlations(only_one)


def test_pairwise_correlations_raises_on_zero_variance(displacement_matrices):
    """Verify a constant displacement matrix raises a zero-variance ValueError."""
    matrices = dict(displacement_matrices)
    matrices[("Ada", "AU10", None)] = np.ones_like(matrices[("Ada", "AU10", None)])

    with pytest.raises(ValueError, match="zero variance"):
        compute_pairwise_displacement_correlations(matrices)


def test_pairwise_correlations_refuse_matrices_of_different_sizes():
    """Verify avatars with different frame counts raise ValueError naming the animation."""
    rng = np.random.default_rng(3)
    matrices = {
        ("Ada", "AU01", None): np.abs(rng.normal(size=(60, 51))),
        ("Cooper", "AU01", None): np.abs(rng.normal(size=(50, 51))),
    }

    with pytest.raises(ValueError, match="AU01"):
        compute_pairwise_displacement_correlations(matrices)


def _two_avatars(seed=5, shape=(10, 51)):
    """Return displacement matrices of avatars Ada and Cooper for animation AU01."""
    rng = np.random.default_rng(seed)
    return {
        ("Ada", "AU01", None): np.abs(rng.normal(size=shape)),
        ("Cooper", "AU01", None): np.abs(rng.normal(size=shape)),
    }


def test_pairwise_correlations_use_the_values_both_matrices_report():
    """Verify the correlation of two avatars is the Pearson r over the entries neither leaves NaN.

    Ada lost frame 2 and Cooper one landmark of frame 5.
    """
    matrices = _two_avatars()
    ada, cooper = matrices[("Ada", "AU01", None)], matrices[("Cooper", "AU01", None)]
    ada[2] = np.nan
    cooper[5, 7] = np.nan
    both = ~np.isnan(ada.flatten()) & ~np.isnan(cooper.flatten())

    table = compute_pairwise_displacement_correlations(matrices)

    expected = np.corrcoef(ada.flatten()[both], cooper.flatten()[both])[0, 1]
    assert table["pearsonr"].tolist() == [pytest.approx(expected)]


def test_pairwise_correlations_raise_for_a_pair_without_shared_values():
    """Verify two matrices with no entry both report raise ValueError naming both avatars.

    Ada lost frames 0-4 and Cooper frames 5-9.
    """
    matrices = _two_avatars()
    matrices[("Ada", "AU01", None)][:5] = np.nan
    matrices[("Cooper", "AU01", None)][5:] = np.nan

    with pytest.raises(ValueError) as raised:
        compute_pairwise_displacement_correlations(matrices)

    assert "Ada" in str(raised.value)
    assert "Cooper" in str(raised.value)


# ============================================================================
# compute_expected_motion_ratio
# ============================================================================


def test_expected_motion_ratio_divides_the_aus_mean_by_the_rest():
    """Verify the ratio of AU1's landmarks 20-23 (within-face columns 3-6) to all others, with no warning."""
    disp = np.full((60, 51), 0.1)
    disp[:, 3:7] = 5.0

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = compute_expected_motion_ratio(disp, au_id=1)

    assert result == pytest.approx({"mean_active": 5.0, "mean_inactive": 0.1, "ratio": 50.0})


def test_expected_motion_ratio_leaves_out_a_lost_frame():
    """Verify a NaN frame is left out of both means, so the ratio is that of the frames with values."""
    disp = np.full((60, 51), 0.1)
    disp[:, 3:7] = 5.0
    disp[12] = np.nan

    result = compute_expected_motion_ratio(disp, au_id=1)

    assert result == pytest.approx({"mean_active": 5.0, "mean_inactive": 0.1, "ratio": 50.0})


def test_expected_motion_ratio_raises_without_motion():
    """Verify an all-zero displacement matrix raises ValueError."""
    with pytest.raises(ValueError, match="no displacement"):
        compute_expected_motion_ratio(np.zeros((60, 51)), au_id=1)


def test_expected_motion_ratio_raises_for_an_unmapped_au():
    """Verify an AU with no landmark mapping raises ValueError."""
    with pytest.raises(ValueError, match="no landmark mapping"):
        compute_expected_motion_ratio(np.ones((60, 51)), au_id=999)


def test_expected_motion_ratio_warns_when_contour_landmarks_are_dropped():
    """Verify AU17 warns that part of its landmark set lies outside the within-face matrix.

    Three of AU17's six mapped landmarks are face-contour points; the ratio
    covers the remaining three, columns 39-41.
    """
    disp = np.ones((60, 51))
    disp[:, 39:42] = 5.0

    with pytest.warns(UserWarning, match="outside the within-face"):
        result = compute_expected_motion_ratio(disp, au_id=17)

    assert result["ratio"] > 1.0


# ============================================================================
# The region map, AU sets and the per-recording ratio table
# ============================================================================


def test_region_map_assigns_the_brows_or_the_mouth_to_each_paper_au():
    """Verify the region map gives within-face columns 0-9 to AU01-AU07 and 31-50 to AU10-AU23."""
    brows, mouth = list(range(0, 10)), list(range(31, 51))

    assert sorted(REGION_LANDMARK_MAPPING) == [1, 2, 4, 6, 7, 10, 12, 14, 15, 17, 23]
    for au_id in (1, 2, 4, 6, 7):
        assert list(REGION_LANDMARK_MAPPING[au_id]) == brows
    for au_id in (10, 12, 14, 15, 17, 23):
        assert list(REGION_LANDMARK_MAPPING[au_id]) == mouth


@pytest.mark.parametrize(
    "task, variant, au_ids",
    [("AU12", None, (12,)), ("AU12", "brows", (1, 2, 4, 12)), ("AUall", "brows", (1, 2, 4))],
)
def test_animation_au_ids_lists_the_animated_aus(task, variant, au_ids):
    """Verify a single-AU animation gives its AU, and a brows variant adds AU1, AU2 and AU4."""
    assert animation_au_ids(task, variant) == au_ids


@pytest.mark.parametrize("task, variant", [("AUall", None), ("AU12", "mouth"), ("smile", None)])
def test_animation_au_ids_rejects_an_animation_without_a_defined_set(task, variant):
    """Verify AUall without brows, an unknown variant and a non-AU task raise ValueError naming the task."""
    with pytest.raises(ValueError, match=task):
        animation_au_ids(task, variant)


def test_expected_motion_ratio_with_the_region_map_uses_the_whole_region():
    """Verify AU1 under the region map takes all ten brow columns, where the FACS map takes four."""
    disp = np.full((60, 51), 1.0)
    disp[:, 0:10] = 3.0

    region = compute_expected_motion_ratio(disp, au_id=1, mapping="region")
    facs = compute_expected_motion_ratio(disp, au_id=1)

    assert region == pytest.approx({"mean_active": 3.0, "mean_inactive": 1.0, "ratio": 3.0})
    assert facs["mean_active"] == pytest.approx(3.0)
    assert facs["mean_inactive"] == pytest.approx((6 * 3.0 + 41 * 1.0) / 47)


def test_expected_motion_ratio_takes_the_union_of_an_au_set():
    """Verify AUs 1 and 12 under the region map count the brows and the mouth as active."""
    disp = np.full((60, 51), 1.0)
    disp[:, 0:10] = 2.0
    disp[:, 31:51] = 4.0

    result = compute_expected_motion_ratio(disp, au_id=(1, 12), mapping="region")

    assert result == pytest.approx(
        {"mean_active": (10 * 2.0 + 20 * 4.0) / 30, "mean_inactive": 1.0, "ratio": 100 / 30}
    )


def test_expected_motion_ratio_unions_the_facs_landmarks_of_an_au_set():
    """Verify AUs 1 and 2 under the FACS map count columns 0, 1, 3-6, 8 and 9 as active."""
    disp = np.full((60, 51), 1.0)
    disp[:, [0, 1, 3, 4, 5, 6, 8, 9]] = 6.0

    result = compute_expected_motion_ratio(disp, au_id=[1, 2])

    assert result == pytest.approx({"mean_active": 6.0, "mean_inactive": 1.0, "ratio": 6.0})


def test_expected_motion_ratio_rejects_an_unknown_mapping():
    """Verify a mapping other than facs and region raises ValueError naming it."""
    with pytest.raises(ValueError, match="'brows'"):
        compute_expected_motion_ratio(np.ones((60, 51)), au_id=1, mapping="brows")


def test_expected_motion_ratio_rejects_an_au_outside_the_region_map():
    """Verify an AU the region map leaves out, such as AU25, raises ValueError naming it."""
    with pytest.raises(ValueError, match="25"):
        compute_expected_motion_ratio(np.ones((60, 51)), au_id=25, mapping="region")


def test_expected_motion_ratios_tabulates_each_recording_with_its_au_set():
    """Verify one row per recording, each scored over the AU set of its animation."""
    brows = np.full((60, 51), 1.0)
    brows[:, 0:10] = 2.0
    mouth_and_brows = np.full((60, 51), 1.0)
    mouth_and_brows[:, 0:10] = 3.0
    mouth_and_brows[:, 31:51] = 3.0
    matrices = {("Ada", "AUall", "brows"): brows, ("Pia", "AU12", "brows"): mouth_and_brows}

    table = compute_expected_motion_ratios(matrices, mapping="region")

    assert list(table.columns) == ["Avatar", "Animation", "mean_active", "mean_inactive", "ratio"]
    assert table[["Avatar", "Animation"]].values.tolist() == [
        ["Ada", "AUall_variant-brows"],
        ["Pia", "AU12_variant-brows"],
    ]
    assert table.ratio.tolist() == pytest.approx([2.0, 3.0])


# ============================================================================
# facet analyze displacement
# ============================================================================


def test_parse_analyze_displacement():
    """Verify the defaults of ``analyze displacement`` and that every option is parsed."""
    parser = build_parser()
    defaults = parser.parse_args(["analyze", "displacement", "--bids-dir", "/data/ds-test"])
    options = parser.parse_args(
        [
            "analyze",
            "displacement",
            "--bids-dir",
            "/data/ds-test",
            "--detector",
            "openface3",
            "--reference-frame",
            "5",
            "--no-mean-scale",
            "--output",
            "/data/results",
        ]
    )

    assert defaults.bids_dir == Path("/data/ds-test")
    assert hasattr(defaults, "func")
    assert (defaults.detector, defaults.reference_frame, defaults.mean_scale, defaults.output) == (
        "openface2",
        0,
        True,
        None,
    )
    assert (options.detector, options.reference_frame, options.mean_scale, options.output) == (
        "openface3",
        5,
        False,
        Path("/data/results"),
    )


def test_displacement_outputs_name_the_variant(temp_dir):
    """Verify the TSV and heatmap filenames carry the variant entity of a variant clip."""
    matrices = {
        ("Ada", "AU10", None): np.ones((5, 51)),
        ("Ada", "AU10", "brows"): np.ones((5, 51)) * 2,
    }

    _save_displacement_tsvs(matrices, temp_dir, overwrite=True)
    _save_displacement_plots(matrices, temp_dir, overwrite=True)

    for ext in (".tsv", ".png"):
        assert (temp_dir / "sub-Ada" / f"sub-Ada_task-AU10_desc-displacement_beh{ext}").exists()
        assert (temp_dir / "sub-Ada" / f"sub-Ada_task-AU10_variant-brows_desc-displacement_beh{ext}").exists()


def test_group_summary_includes_variant_tasks():
    """Verify the group summary lists a variant animation as its own entry."""
    rng = np.random.default_rng(0)
    ada = np.abs(rng.normal(size=(5, 51)))
    cooper = np.abs(rng.normal(size=(5, 51)))
    matrices = {
        ("Ada", "AU10", None): ada,
        ("Ada", "AU10", "brows"): ada * 2,
        ("Cooper", "AU10", None): cooper,
        ("Cooper", "AU10", "brows"): cooper * 2,
    }

    summary = _compute_group_summary(matrices, [("AU10", None), ("AU10", "brows")], ["Ada", "Cooper"])

    assert "AU10" in summary["cross_avatar_consistency"]
    assert "AU10_variant-brows" in summary["cross_avatar_consistency"]


def test_group_summary_refuses_matrices_of_different_sizes():
    """Verify the group summary raises ValueError naming the animation for unequal frame counts."""
    rng = np.random.default_rng(4)
    matrices = {
        ("Ada", "AU10", None): np.abs(rng.normal(size=(60, 51))),
        ("Cooper", "AU10", None): np.abs(rng.normal(size=(50, 51))),
    }

    with pytest.raises(ValueError, match="AU10"):
        _compute_group_summary(matrices, [("AU10", None)], ["Ada", "Cooper"])


def test_group_summary_averages_each_frame_over_the_avatars_that_report_it():
    """Verify the animation's mean matrix leaves out an avatar's lost frame.

    Ada lost frame 0. The mean matrix takes frame 0 from Cooper alone, whose
    AU1 landmarks (columns 3-6) moved 50 there, and frames 1-4 from both
    avatars, whose AU1 landmarks moved 5. The other landmarks moved 0.1, so
    AU01's ratio is (50 + 4 * 5) / 5 / 0.1 = 140.
    """
    ada = np.full((5, 51), 0.1)
    ada[:, 3:7] = 5.0
    cooper = ada.copy()
    ada[0] = np.nan
    cooper[0, 3:7] = 50.0
    matrices = {("Ada", "AU01", None): ada, ("Cooper", "AU01", None): cooper}

    summary = _compute_group_summary(matrices, [("AU01", None)], ["Ada", "Cooper"])

    assert summary["expected_motion_ratios"]["AU01"]["AU01"] == pytest.approx(140.0)


def test_cli_displacement_writes_every_session(bids_with_session_derivatives):
    """Verify ``analyze displacement`` writes one matrix per clip across sessions."""
    root = bids_with_session_derivatives
    args = build_parser().parse_args(["analyze", "displacement", "--bids-dir", str(root)])

    assert args.func(args) == 0
    written = sorted((root / "derivatives" / "facet-displacement-openface2").rglob("*_desc-displacement_beh.tsv"))
    assert len(written) == 4
