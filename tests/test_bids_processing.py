"""
Tests for AU detection over a BIDS dataset or a directory of videos.

Covers video discovery, derivative paths and filenames, intensity
rescaling, the per-frame tables and their TSV files, the JSON sidecars
written beside each table for every detector, the BIDS and directory
pipelines with stand-in detectors, ``OpenFace3Detector.detect_video``, and
the parsing of ``facet detect bids``, ``video`` and ``directory``.
"""

import json
import re
from argparse import Namespace
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from facet import cli
from facet.au_detection import bids_processing
from facet.au_detection.bids_processing import (
    _write_directory_video_outputs,
    _write_video_outputs,
    au_results_to_dataframe,
    build_derivatives_path,
    create_derivatives_description,
    create_output_sidecar,
    discover_bids_videos,
    discover_video_files,
    emotions_to_dataframe,
    generate_output_filename,
    head_pose_to_dataframe,
    landmarks_3d_to_dataframe,
    landmarks_to_dataframe,
    pose_6dof_to_dataframe,
    process_bids_openface,
    process_video_directory,
    rescale_intensities,
    write_au_tsv,
)
from facet.au_detection.config import PYFEAT_CONFIG
from facet.au_detection.detectors import AUResult, OpenFace3Detector

CLIP = "sub-Ada_task-AU12_recording-video_beh.avi"
STEM = "sub-Ada_task-AU12_recording-video_beh"
N_FRAMES = 3

NATIVE_SCALE = {"openface2": 5.0, "openface3": 1.0, "pyafar": 5.0, "pyfeat": 1.0, "afar_matlab": 1.0}
INTENSITY_UNITS = {5.0: "FACS (0-5)", 1.0: "0-1"}
PIPELINE_NAMES = {"openface2": "OpenFace", "openface3": "OpenFace 3.0", "pyfeat": "py-feat", "afar_matlab": "AFAR"}
LANDMARK_POINTS = {"openface2": 68, "openface3": 98, "pyafar": 468, "pyfeat": 68}
HEADPOSE_UNITS = {"openface2": "radians", "openface3": "radians", "pyafar": "degrees", "pyfeat": "degrees"}
PRESENCE_UNITS = {
    "openface2": "binary (0/1)",
    "openface3": "binary (0/1)",
    "pyafar": "probability (0-1)",
    "pyfeat": "binary (0/1)",
}
PRESENCE_DESCRIPTIONS = {
    "openface2": "Binary AU occurrence (0/1) per frame",
    "pyafar": "AU occurrence probability (0-1) per frame",
}
DERIVED_PRESENCE_DETECTORS = ("openface3", "pyfeat")
NAMED_EMOTIONS = ("anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral")
EMOTION_UNITS = {
    "openface3": {**{f"emotion_logit_{index}": "logit" for index in range(8)}, "emotion_index": "index"},
    "pyfeat": {name: "probability (0-1)" for name in NAMED_EMOTIONS},
}
# Detectors whose output carries landmarks and head pose, as _detector_results builds it
DETECTORS = sorted(LANDMARK_POINTS)

# ============================================================================
# Fixtures and stand-ins
# ============================================================================


@pytest.fixture
def bids_dataset(temp_dir):
    """Create a BIDS dataset with two subjects and two placeholder .avi recordings each."""
    bids_root = temp_dir / "ds-test"
    bids_root.mkdir()

    desc = {"Name": "Test Dataset", "BIDSVersion": "1.8.0", "DatasetType": "raw"}
    (bids_root / "dataset_description.json").write_text(json.dumps(desc))

    for sub in ["Ada", "Cooper"]:
        beh_dir = bids_root / f"sub-{sub}" / "beh"
        beh_dir.mkdir(parents=True)
        for task in ["AU01", "AU12"]:
            stem = f"sub-{sub}_task-{task}_recording-video_beh"
            (beh_dir / f"{stem}.avi").write_bytes(b"\x00" * 64)
            (beh_dir / f"{stem}.json").write_text(json.dumps({"TaskName": task}))

    return bids_root


@pytest.fixture
def video_directory(tmp_path):
    """Create a directory with three placeholder videos of different formats and a text file."""
    vid_dir = tmp_path / "videos"
    vid_dir.mkdir()
    (vid_dir / "clip1.avi").write_bytes(b"\x00" * 100)
    (vid_dir / "clip2.mp4").write_bytes(b"\x00" * 100)
    (vid_dir / "clip3.mov").write_bytes(b"\x00" * 100)
    (vid_dir / "notes.txt").write_text("not a video")
    return vid_dir


@pytest.fixture
def directory_without_videos(tmp_path):
    """Create a directory holding only a text file."""
    directory = tmp_path / "recordings"
    directory.mkdir()
    (directory / "notes.txt").write_text("no video here")
    return directory


@pytest.fixture
def sample_au_results():
    """Return three OpenFace 2.x-like frames with AU presence, 0-5 intensity, 68 landmarks and head pose."""
    return [
        AUResult(
            au_presence={12: 0.0, 1: 1.0, 45: 1.0},
            au_intensity={12: 0.0, 1: 2.5, 45: 3.0},
            landmarks=np.random.rand(68, 2),
            confidence=0.95,
            frame_id=frame_id,
            timestamp=frame_id / 30.0,
            head_pose={"pitch": 0.1, "yaw": 0.2, "roll": 0.3},
            metadata={},
        )
        for frame_id in range(3)
    ]


@pytest.fixture
def sample_pyfeat_results():
    """Return three py-feat-like frames with landmarks, head pose and seven emotion probabilities."""
    emotions = {
        "anger": 0.01,
        "disgust": 0.02,
        "fear": 0.01,
        "happiness": 0.80,
        "sadness": 0.05,
        "surprise": 0.10,
        "neutral": 0.01,
    }
    return [
        AUResult(
            au_presence={1: 1.0, 12: 0.0},
            au_intensity={1: 2.5, 12: 0.0},
            landmarks=np.random.rand(68, 2) * 100,
            confidence=0.95,
            frame_id=frame_id,
            head_pose={"pitch": 5.0, "yaw": -3.0, "roll": 1.0},
            metadata={"detector": "pyfeat", "emotions": dict(emotions)},
        )
        for frame_id in range(3)
    ]


def _au_only_results():
    """Return three frames carrying AU01 presence and a 0.4 intensity, and no landmarks, pose or emotions."""
    return [AUResult(au_presence={1: 1.0, 12: 0.0}, au_intensity={1: 0.4, 12: 0.0}, frame_id=i) for i in range(3)]


class _FakeDetector:
    """Detector stand-in that returns preset results for every video."""

    def __init__(self, results, config):
        """Keep the results to return and the given configuration, or py-feat's preset."""
        self.results = results
        self.config = PYFEAT_CONFIG if config is None else config
        self.is_initialized = True

    def detect_video(self, video_path):
        """Return the preset results for any video."""
        return list(self.results)


class _OneLostDetector(_FakeDetector):
    """Detector stand-in that finds no face in one named video and returns AU-only frames for every other."""

    def __init__(self, lost_name, config=None):
        """Keep the name of the video whose detection returns no result."""
        super().__init__(_au_only_results(), config)
        self.lost_name = lost_name

    def detect_video(self, video_path):
        """Return no result for the lost video and the preset frames for any other."""
        return [] if Path(video_path).name == self.lost_name else list(self.results)


class _FakeDetectorClass:
    """Stands in for one detector class, building and recording ``_FakeDetector`` instances."""

    def __init__(self, detector_version, results):
        """Hold the detector name and the results each built detector returns."""
        self.detector_version = detector_version
        self.results = results
        self.built = []

    def __call__(self, config=None):
        """Build a ``_FakeDetector`` with the current results and record it."""
        detector = _FakeDetector(self.results, config)
        self.built.append(detector)
        return detector


_DETECTOR_CLASS_NAMES = {
    "afar_matlab": "AFARMatlabDetector",
    "openface2": "OpenFace2Detector",
    "openface3": "OpenFace3Detector",
    "pyfeat": "PyFeatDetector",
}


@pytest.fixture(params=sorted(_DETECTOR_CLASS_NAMES))
def fake_detector(request, monkeypatch):
    """Replace one detector class in ``bids_processing`` with a ``_FakeDetectorClass`` returning AU-only frames."""
    fake = _FakeDetectorClass(request.param, _au_only_results())
    monkeypatch.setattr(bids_processing, _DETECTOR_CLASS_NAMES[request.param], fake)
    return fake


# ============================================================================
# discover_bids_videos / build_derivatives_path
# ============================================================================


def test_discover_bids_videos_finds_every_video_sorted(bids_dataset):
    """Verify discover_bids_videos returns all four .avi recordings in sorted order."""
    videos = discover_bids_videos(bids_dataset)

    assert len(videos) == 4
    assert all(v.suffix == ".avi" for v in videos)
    assert videos == sorted(videos)


def test_discover_bids_videos_not_bids_raises(temp_dir):
    """Verify discover_bids_videos raises ValueError for a directory without dataset_description.json."""
    empty_dir = temp_dir / "not-bids"
    empty_dir.mkdir()

    with pytest.raises(ValueError, match="not a valid BIDS"):
        discover_bids_videos(empty_dir)


def test_a_bids_dataset_without_videos_raises(bids_dataset):
    """Verify discovering no video in a BIDS dataset raises ValueError naming the dataset."""
    for avi in bids_dataset.rglob("*.avi"):
        avi.unlink()

    with pytest.raises(ValueError, match="[Nn]o video") as raised:
        discover_bids_videos(bids_dataset)

    assert str(bids_dataset) in str(raised.value)


def test_a_subject_filter_matching_no_video_raises(bids_dataset):
    """Verify a subject list selecting no recording raises ValueError."""
    with pytest.raises(ValueError, match="[Nn]o video"):
        discover_bids_videos(bids_dataset, subjects=["Pia"])


def test_a_bids_video_without_the_beh_suffix_raises_naming_it(bids_dataset):
    """Verify a video under beh/ whose name does not end in ``_beh`` raises ValueError naming it.

    The analyses look for derivatives named after ``_beh`` videos, so they
    would not find this video's.
    """
    stray = bids_dataset / "sub-Cooper" / "beh" / "sub-Cooper_task-AU06_recording-video.mp4"
    stray.write_bytes(b"\x00" * 64)

    with pytest.raises(ValueError, match=re.escape(stray.name)):
        discover_bids_videos(bids_dataset)


def test_build_derivatives_path_mirrors_the_recording_directory():
    """Verify the path is derivatives/facet-<detector>/ plus the subject, session and beh levels."""
    bids_root = Path("/data/ds-test")
    with_session = bids_root / "sub-Ada" / "ses-01" / "beh" / "sub-Ada_ses-01_task-AU01_recording-video_beh.avi"
    without_session = bids_root / "sub-Ada" / "beh" / "sub-Ada_task-AU01_recording-video_beh.avi"

    assert build_derivatives_path(bids_root, with_session) == (
        bids_root / "derivatives" / "facet-openface2" / "sub-Ada" / "ses-01" / "beh"
    )
    assert build_derivatives_path(bids_root, without_session, detector_version="pyfeat") == (
        bids_root / "derivatives" / "facet-pyfeat" / "sub-Ada" / "beh"
    )


# ============================================================================
# rescale_intensities / au_results_to_dataframe
# ============================================================================


def test_rescale_intensities_divides_by_the_scale_maximum():
    """Verify the default 0-5 range maps to 0-1 and every AU key is kept."""
    result = rescale_intensities({1: 2.5, 12: 5.0, 45: 0.0})

    assert result == pytest.approx({1: 0.5, 12: 1.0, 45: 0.0})


def test_rescale_intensities_raises_naming_au_and_value():
    """Verify a value above the scale maximum is refused, naming the AU and the value."""
    with pytest.raises(ValueError, match="AU12") as raised:
        rescale_intensities({1: 2.0, 12: 6.5}, max_value=5.0)

    assert "6.5" in str(raised.value)


def test_au_results_to_presence_dataframe(sample_au_results):
    """Verify presence mode returns frame_id then sorted AU columns holding binary values."""
    df = au_results_to_dataframe(sample_au_results, mode="presence")

    assert len(df) == 3
    assert list(df.columns) == ["frame_id", "AU01", "AU12", "AU45"]
    assert set(df[["AU01", "AU12", "AU45"]].values.flatten()).issubset({0.0, 1.0})


def test_au_results_to_intensity_dataframe(sample_au_results):
    """Verify intensity mode returns the raw AU intensities."""
    df = au_results_to_dataframe(sample_au_results, mode="intensity")

    assert len(df) == 3
    assert df["AU01"].iloc[0] == 2.5
    assert df["AU45"].iloc[0] == 3.0


def test_au_results_to_intensity_rescaled_dataframe(sample_au_results):
    """Verify intensity_rescaled mode divides each intensity by intensity_max."""
    df = au_results_to_dataframe(sample_au_results, mode="intensity_rescaled", intensity_max=5.0)

    assert len(df) == 3
    assert df["AU01"].iloc[0] == pytest.approx(0.5)
    assert df["AU45"].iloc[0] == pytest.approx(0.6)
    assert df["AU12"].iloc[0] == pytest.approx(0.0)


def test_au_results_to_dataframe_invalid_mode(sample_au_results):
    """Verify au_results_to_dataframe raises ValueError for an unknown mode."""
    with pytest.raises(ValueError, match="Unknown mode"):
        au_results_to_dataframe(sample_au_results, mode="invalid")


def test_au_results_to_dataframe_empty_results():
    """Verify au_results_to_dataframe raises ValueError when given an empty list."""
    with pytest.raises(ValueError, match="empty"):
        au_results_to_dataframe([], mode="presence")


def test_rescaled_dataframe_needs_the_detectors_scale(sample_au_results):
    """Verify the rescaled mode raises ValueError when intensity_max is missing."""
    with pytest.raises(ValueError, match="intensity_max"):
        au_results_to_dataframe(sample_au_results, mode="intensity_rescaled")


# ============================================================================
# landmarks / head pose / emotions tables, TSV writing, filenames
# ============================================================================


def test_extra_outputs_become_per_frame_tables(sample_pyfeat_results):
    """Verify landmarks, head pose and emotions each become a table with one row per frame."""
    landmarks = landmarks_to_dataframe(sample_pyfeat_results)
    head_pose = head_pose_to_dataframe(sample_pyfeat_results)
    emotions = emotions_to_dataframe(sample_pyfeat_results)

    assert len(landmarks) == 3
    assert len(landmarks.columns) == 137, "68 x and 68 y columns plus frame_id"
    assert {"frame_id", "x_0", "y_67"} <= set(landmarks.columns)
    assert list(head_pose.columns) == ["frame_id", "pitch", "yaw", "roll"]
    assert head_pose.iloc[0]["pitch"] == 5.0
    assert head_pose.iloc[0]["yaw"] == -3.0
    assert len(emotions) == 3
    assert {"frame_id", "anger", "happiness", "neutral"} <= set(emotions.columns)
    assert emotions.iloc[0]["happiness"] == 0.80


GAP_FRAME_IDS = (10, 20, 30)
POSE_6DOF_COLUMNS = ["Tx", "Ty", "Tz", "Rx", "Ry", "Rz"]
EXTRA_OUTPUT_COLUMNS = {
    "landmarks": [f"{axis}_{index}" for index in range(68) for axis in "xy"],
    "landmarks3d": [f"{axis}_{index}" for index in range(68) for axis in "XYZ"],
    "headpose": ["pitch", "yaw", "roll"],
    "pose6dof": POSE_6DOF_COLUMNS,
    "emotions": ["anger", "happiness"],
}
CONVERTERS_BY_KIND = {
    "landmarks": landmarks_to_dataframe,
    "landmarks3d": landmarks_3d_to_dataframe,
    "headpose": head_pose_to_dataframe,
    "pose6dof": pose_6dof_to_dataframe,
    "emotions": emotions_to_dataframe,
}


def _frame_with_output(kind, frame_id):
    """Return a frame carrying one extra output kind, with every value of that output equal to ``frame_id``."""
    value = float(frame_id)
    pose = {"pitch": value, "yaw": value, "roll": value}
    fields = {
        "landmarks": {"landmarks": np.full((68, 2), value)},
        "landmarks3d": {"metadata": {"landmarks_3d": np.full((68, 3), value)}},
        "headpose": {"head_pose": pose},
        "pose6dof": {"head_pose": pose, "metadata": {"pose_translation": np.full(3, value)}},
        "emotions": {"metadata": {"emotions": {"anger": value, "happiness": value}}},
    }[kind]
    return AUResult(au_presence={12: 1.0}, au_intensity={12: 0.5}, frame_id=frame_id, **fields)


def _frame_without_output(kind, frame_id):
    """Return a frame lacking one extra output kind; a pose6dof gap has a head pose and lacks the translation."""
    pose = {"pitch": 1.0, "yaw": 1.0, "roll": 1.0} if kind == "pose6dof" else None
    return AUResult(au_presence={12: 1.0}, au_intensity={12: 0.5}, frame_id=frame_id, head_pose=pose)


@pytest.mark.parametrize("kind", sorted(CONVERTERS_BY_KIND))
def test_a_frame_without_an_extra_output_keeps_its_row_with_nan_values(kind):
    """Verify a middle frame lacking the output keeps its row and frame_id with NaN in every value column."""
    first, gap, last = GAP_FRAME_IDS
    results = [_frame_with_output(kind, first), _frame_without_output(kind, gap), _frame_with_output(kind, last)]

    table = CONVERTERS_BY_KIND[kind](results)

    values = table.drop(columns="frame_id")
    assert table["frame_id"].tolist() == list(GAP_FRAME_IDS)
    assert list(values.columns) == EXTRA_OUTPUT_COLUMNS[kind]
    assert values.iloc[1].isna().all(), "the gap frame has n/a in every value column"
    assert values.iloc[0].tolist() == pytest.approx([float(first)] * len(values.columns))
    assert values.iloc[2].tolist() == pytest.approx([float(last)] * len(values.columns))


@pytest.mark.parametrize("kind", sorted(CONVERTERS_BY_KIND))
def test_frames_all_without_an_extra_output_give_no_table(kind):
    """Verify the converter returns None when no frame carries its output."""
    results = [_frame_without_output(kind, frame_id) for frame_id in GAP_FRAME_IDS]

    assert CONVERTERS_BY_KIND[kind](results) is None


def test_write_au_tsv_writes_tab_separated_n_a_and_round_trips(temp_dir):
    """Verify write_au_tsv creates parent directories, writes NaN as n/a, and reads back unchanged."""
    df = pd.DataFrame({"frame_id": [0, 1], "AU12": [0.5, np.nan]})
    output_path = temp_dir / "nested" / "deep" / "missing.tsv"

    write_au_tsv(df, output_path)

    assert output_path.read_text().splitlines() == ["frame_id\tAU12", "0\t0.5", "1\tn/a"]
    pd.testing.assert_frame_equal(pd.read_csv(output_path, sep="\t"), df)


def test_generate_output_filename_inserts_the_description_before_beh():
    """Verify desc-<label> goes before _beh, with the camelCase label and the variant entity kept."""
    video = "sub-Ada_task-AU01_recording-video_beh.avi"
    variant = "sub-Ada_task-AU12_recording-video_variant-brows_beh.avi"

    assert generate_output_filename(video, "presence") == "sub-Ada_task-AU01_recording-video_desc-presence_beh.tsv"
    assert generate_output_filename(video, "intensity_rescaled") == (
        "sub-Ada_task-AU01_recording-video_desc-intensityRescaled_beh.tsv"
    )
    assert generate_output_filename(variant, "presence") == (
        "sub-Ada_task-AU12_recording-video_variant-brows_desc-presence_beh.tsv"
    )


def test_an_unknown_detector_gets_no_derivatives_description(tmp_path):
    """Verify a detector without a pipeline entry raises ValueError naming it and writes nothing."""
    with pytest.raises(ValueError, match="openface"):
        create_derivatives_description(tmp_path, detector_version="openface")

    assert not (tmp_path / "dataset_description.json").exists()


# ============================================================================
# process_bids_openface
# ============================================================================


def test_process_bids_openface_writes_derivatives(bids_dataset, fake_detector):
    """Verify each detector's run writes its described derivatives, three AU tables per recording."""
    detector = fake_detector.detector_version

    summary = process_bids_openface(bids_dataset, detector_version=detector)

    deriv = bids_dataset / "derivatives" / f"facet-{detector}"
    description = json.loads((deriv / "dataset_description.json").read_text())
    ada = deriv / "sub-Ada" / "beh"
    rescaled = sorted(ada.glob("*_desc-intensityRescaled_beh.tsv"))
    assert description["PipelineDescription"]["Name"] == PIPELINE_NAMES[detector]
    if detector == "pyfeat":
        assert description["PipelineDescription"]["Version"] == version("py-feat"), "installed py-feat version"
    assert "GeneratedBy" in description
    assert len(list(ada.glob("*.tsv"))) == 6, "two recordings with three AU tables each"
    assert len(rescaled) == 2
    rescaled_value = pd.read_csv(rescaled[0], sep="\t")["AU01"].iloc[0]
    assert rescaled_value == pytest.approx(
        0.4 / NATIVE_SCALE[detector]
    ), "intensity divided by the detector's scale"
    assert summary["videos_processed"] == 4
    assert summary["subjects"] == ["Ada", "Cooper"]
    assert len(summary["output_files"]) == 12


def test_afar_matlab_outputs_describe_probabilities_and_derived_presence(tmp_path):
    """Verify AFAR's probabilities are written as 0-1 intensity, with presence derived at the threshold.

    The toolbox reports AUs alone, so only the three AU tables are written.
    """
    _write_directory_video_outputs(_au_only_results(), tmp_path / CLIP, tmp_path, "afar_matlab", False, 0.5)

    presence = json.loads((tmp_path / f"{STEM}_desc-presence_beh.json").read_text())
    intensity = json.loads((tmp_path / f"{STEM}_desc-intensity_beh.json").read_text())

    assert "intensity threshold 0.5" in presence["Description"]
    assert intensity["Columns"]["AU01"]["Units"] == "0-1"
    assert sorted(path.name[len(STEM) + 1 :] for path in tmp_path.glob("*.tsv")) == [
        "desc-intensityRescaled_beh.tsv",
        "desc-intensity_beh.tsv",
        "desc-presence_beh.tsv",
    ]


@pytest.mark.parametrize("fake_detector", ["openface2"], indirect=True)
def test_process_bids_openface_processes_only_the_selected_subjects(bids_dataset, fake_detector):
    """Verify a subject filter limits the run, and its summary, to that subject."""
    summary = process_bids_openface(bids_dataset, subjects=["Ada"])

    assert summary["videos_processed"] == 2
    assert summary["subjects"] == ["Ada"]
    assert not (bids_dataset / "derivatives" / "facet-openface2" / "sub-Cooper").exists()


def test_process_bids_invalid_detector_raises(bids_dataset):
    """Verify process_bids_openface raises ValueError for an unknown detector version."""
    with pytest.raises(ValueError, match="Unknown detector_version"):
        process_bids_openface(bids_dataset, detector_version="invalid")


@pytest.mark.parametrize("fake_detector", ["pyfeat"], indirect=True)
def test_process_bids_openface_applies_config_and_extra_params_overrides(bids_dataset, fake_detector):
    """Verify config and extra_params overrides reach the detector, keeping the preset's other entries."""
    process_bids_openface(
        bids_root=bids_dataset,
        detector_version="pyfeat",
        config_overrides={"batch_size": 128, "device": "cpu"},
        extra_params_overrides={"output_size": 400, "detector": "faceboxes"},
    )

    config = fake_detector.built[0].config
    assert config.batch_size == 128
    assert config.device == "cpu"
    assert config.extra_params["output_size"] == 400
    assert config.extra_params["detector"] == "faceboxes"
    assert config.extra_params["au_model"] == "xgb"
    assert config.extra_params["landmark_model"] == "mobilefacenet"


def test_a_video_without_results_is_skipped_with_a_warning_in_both_modes(
    monkeypatch, bids_dataset, video_directory, tmp_path
):
    """Verify a video whose detection returns nothing warns naming it, gets no output, and the run continues.

    BIDS mode and directory mode handle it alike.
    """
    lost = "sub-Ada_task-AU12_recording-video_beh.avi"
    monkeypatch.setattr(bids_processing, "OpenFace2Detector", partial(_OneLostDetector, lost))

    with pytest.warns(UserWarning, match=re.escape(lost)):
        process_bids_openface(bids_dataset)

    ada = bids_dataset / "derivatives" / "facet-openface2" / "sub-Ada" / "beh"
    assert not list(ada.glob("sub-Ada_task-AU12_*"))
    assert len(list(ada.glob("sub-Ada_task-AU01_*_beh.tsv"))) == 3

    monkeypatch.setattr(bids_processing, "OpenFace2Detector", partial(_OneLostDetector, "clip2.mp4"))

    with pytest.warns(UserWarning, match=re.escape("clip2.mp4")):
        summary = process_video_directory(video_directory, output_dir=tmp_path / "out")

    derivatives = tmp_path / "out" / "ds-FacetAUDetection" / "derivatives" / "facet-openface2"
    assert not list(derivatives.glob("clip2_*"))
    assert not any(path.name.startswith("clip2_") for path in summary["output_files"])
    for stem in ("clip1", "clip3"):
        assert len(list(derivatives.glob(f"{stem}_desc-*_beh.tsv"))) == 3, stem


@pytest.mark.parametrize("fake_detector", ["openface2"], indirect=True)
def test_two_videos_sharing_a_stem_raise_before_detection(bids_dataset, video_directory, tmp_path, fake_detector):
    """Verify two videos with one stem and different extensions raise ValueError naming both, writing nothing.

    Their outputs would share one name. The check covers a beh/ directory of
    a BIDS dataset and the input directory of a directory run.
    """
    twin = bids_dataset / "sub-Ada" / "beh" / "sub-Ada_task-AU01_recording-video_beh.mp4"
    twin.write_bytes(b"\x00" * 64)

    with pytest.raises(ValueError) as raised:
        process_bids_openface(bids_dataset)

    assert "sub-Ada_task-AU01_recording-video_beh.avi" in str(raised.value)
    assert twin.name in str(raised.value)
    assert not list(bids_dataset.rglob("*.tsv"))

    (video_directory / "clip1.mp4").write_bytes(b"\x00" * 100)

    with pytest.raises(ValueError) as raised:
        process_video_directory(video_directory, output_dir=tmp_path / "out")

    assert "clip1.avi" in str(raised.value)
    assert "clip1.mp4" in str(raised.value)
    assert not list((tmp_path / "out").rglob("*.tsv"))


def test_rescaling_refuses_a_detector_with_no_known_scale(tmp_path):
    """Verify writing outputs for a detector without a declared scale raises ValueError."""
    with pytest.raises(ValueError, match="scale"):
        _write_video_outputs(_au_only_results(), tmp_path, CLIP, "openface4")


# ============================================================================
# discover_video_files / process_video_directory
# ============================================================================


def test_discover_video_files_finds_top_level_videos_sorted(video_directory):
    """Verify .avi, .mp4 and .mov files are found sorted, skipping other files and subdirectories."""
    sub = video_directory / "subdir"
    sub.mkdir()
    (sub / "nested.avi").write_bytes(b"\x00" * 100)

    videos = discover_video_files(video_directory)

    assert {v.name for v in videos} == {"clip1.avi", "clip2.mp4", "clip3.mov"}
    assert videos == sorted(videos)


def test_discover_invalid_directory_raises(tmp_path):
    """Verify discover_video_files raises ValueError for a nonexistent directory."""
    with pytest.raises(ValueError, match="not a directory"):
        discover_video_files(tmp_path / "nonexistent")


def test_a_directory_without_videos_raises(directory_without_videos):
    """Verify discovering no video in a directory raises ValueError naming the directory."""
    with pytest.raises(ValueError, match="[Nn]o video") as raised:
        discover_video_files(directory_without_videos)

    assert str(directory_without_videos) in str(raised.value)


def test_processing_a_directory_without_videos_raises(directory_without_videos, tmp_path):
    """Verify a directory run with nothing to detect raises and writes no project."""
    output = tmp_path / "out"

    with pytest.raises(ValueError, match="[Nn]o video"):
        process_video_directory(directory_without_videos, output_dir=output)

    assert not output.exists()


@pytest.mark.parametrize("fake_detector", ["openface2"], indirect=True)
def test_process_video_directory_builds_the_project(video_directory, tmp_path, fake_detector, sample_au_results):
    """Verify the default run builds ds-FacetAUDetection with linked stimuli and a sidecar per TSV."""
    fake_detector.results = sample_au_results

    summary = process_video_directory(input_dir=video_directory, output_dir=tmp_path / "output")

    project = tmp_path / "output" / "ds-FacetAUDetection"
    stimuli = project / "stimuli"
    deriv = project / "derivatives" / "facet-openface2"
    assert summary["project_dir"] == project
    assert summary["videos_processed"] == 3
    assert (project / "dataset_description.json").exists()
    assert (deriv / "dataset_description.json").exists()
    assert all((stimuli / name).is_symlink() for name in ("clip1.avi", "clip2.mp4", "clip3.mov"))
    assert (stimuli / "clip1.avi").resolve() == (video_directory / "clip1.avi").resolve()
    for label in ("presence", "intensity", "intensityRescaled"):
        assert (deriv / f"clip1_desc-{label}_beh.tsv").exists(), label
    tsv_stems = {p.stem for p in deriv.glob("*.tsv")}
    json_stems = {p.stem for p in deriv.glob("*.json") if p.name != "dataset_description.json"}
    assert tsv_stems == json_stems


@pytest.mark.parametrize("fake_detector", ["openface2"], indirect=True)
def test_process_video_directory_skips_existing_outputs_with_a_warning(
    video_directory, tmp_path, fake_detector, sample_au_results
):
    """Verify a second run without overwrite warns, keeps the first run's files and writes none.

    The second run detects other values, so a file it rewrote would differ
    from the first run's.
    """
    fake_detector.results = sample_au_results
    arguments = {"input_dir": video_directory, "output_dir": tmp_path / "output", "dataset_name": "ds-Test"}
    process_video_directory(**arguments)
    derivatives = tmp_path / "output" / "ds-Test" / "derivatives" / "facet-openface2"
    first_run = {path.name: path.read_bytes() for path in derivatives.iterdir()}
    fake_detector.results = _au_only_results()

    with pytest.warns(UserWarning, match="Skipping existing"):
        summary = process_video_directory(**arguments, overwrite=False)

    assert summary["output_files"] == []
    assert {path.name: path.read_bytes() for path in derivatives.iterdir()} == first_run


# ============================================================================
# Output sidecars, for every detector
# ============================================================================


def _emotions(detector):
    """Return the emotion entries a detector puts in ``metadata``, or None."""
    if detector == "pyfeat":
        return {name: 1.0 / len(NAMED_EMOTIONS) for name in NAMED_EMOTIONS}
    if detector == "openface3":
        logits = {f"emotion_logit_{index}": float(index) - 3.5 for index in range(8)}
        return {**logits, "emotion_index": 7}
    return None


def _detector_results(detector):
    """Return frames shaped like the detector's own output, with AU12 intensity rising to its scale maximum."""
    presence = 0.7 if detector == "pyafar" else 1.0
    metadata = {"emotions": _emotions(detector)} if _emotions(detector) else {}
    scale = NATIVE_SCALE[detector]
    return [
        AUResult(
            au_presence={12: presence},
            au_intensity={12: scale * frame / (N_FRAMES - 1)},
            landmarks=np.full((LANDMARK_POINTS[detector], 2), float(frame)),
            head_pose={"pitch": 0.1, "yaw": 0.2, "roll": 0.0},
            frame_id=frame,
            metadata=dict(metadata),
        )
        for frame in range(N_FRAMES)
    ]


@pytest.fixture(params=DETECTORS)
def written(request, tmp_path):
    """Return ``(detector, output directory)`` after a directory-mode write of one clip."""
    detector = request.param
    _write_directory_video_outputs(_detector_results(detector), tmp_path / CLIP, tmp_path, detector, False)
    return detector, tmp_path


def _sidecar(directory, kind):
    """Return the parsed sidecar of one output kind."""
    return json.loads((directory / f"{STEM}_desc-{kind}_beh.json").read_text())


def _column_units(directory, kind):
    """Return the units of each data column in one output kind's sidecar, or None when none was written."""
    path = directory / f"{STEM}_desc-{kind}_beh.json"
    if not path.exists():
        return None
    columns = json.loads(path.read_text())["Columns"]
    return {name: column["Units"] for name, column in columns.items() if name != "frame_id"}


def _sidecar_target(directory, kind):
    """Return the TSV path a sidecar of one output kind is written beside."""
    return directory / f"{STEM}_desc-{kind}_beh.tsv"


def test_sidecars_describe_the_detectors_columns_and_units(written):
    """Verify each TSV's sidecar names exactly its columns, with the detector's counts, units and provenance."""
    detector, directory = written
    tables = sorted(directory.glob(f"{STEM}_desc-*_beh.tsv"))
    presence = _sidecar(directory, "presence")

    assert tables, f"{detector} wrote no TSV"
    for table in tables:
        kind = table.name[len(STEM) + len("_desc-") : -len("_beh.tsv")]
        columns = pd.read_csv(table, sep="\t").columns
        assert set(_sidecar(directory, kind)["Columns"]) == set(columns), kind
    assert presence["SourceVideo"] == CLIP
    assert presence["Detector"] == detector
    assert presence["GeneratedBy"] == "FACET"
    if detector in DERIVED_PRESENCE_DETECTORS:
        assert "intensity" in presence["Description"].lower(), "presence derived from intensity"
    else:
        assert presence["Description"] == PRESENCE_DESCRIPTIONS[detector]
    assert _column_units(directory, "presence") == {"AU12": PRESENCE_UNITS[detector]}
    assert f"{LANDMARK_POINTS[detector]}-point" in _sidecar(directory, "landmarks")["Description"]
    units = HEADPOSE_UNITS[detector]
    assert _column_units(directory, "headpose") == {"pitch": units, "yaw": units, "roll": units}
    assert _column_units(directory, "emotions") == EMOTION_UNITS.get(detector), "emotion columns, or no emotions"


def test_landmark_units_are_normalized_coordinates_for_pyafar(written):
    """Verify PyAFAR's landmark sidecar gives normalized image coordinates (0-1), and the others pixels."""
    detector, directory = written
    units = set(_column_units(directory, "landmarks").values())

    if detector == "pyafar":
        (unit,) = units
        assert "normalized" in unit.lower()
        assert "0-1" in unit
        assert "pixel" not in unit.lower()
    else:
        assert units == {"pixels"}


def test_intensity_is_rescaled_by_and_labeled_with_the_detectors_scale(written):
    """Verify the detector's top intensity becomes 1 and both intensity sidecars record its scale."""
    detector, directory = written
    scale = NATIVE_SCALE[detector]
    rescaled = pd.read_csv(directory / f"{STEM}_desc-intensityRescaled_beh.tsv", sep="\t")
    raw = _sidecar(directory, "intensity")

    assert rescaled["AU12"].tolist() == pytest.approx([0.0, 0.5, 1.0])
    assert raw["Columns"]["AU12"]["Units"] == INTENSITY_UNITS[scale]
    assert raw["IntensityScaleMax"] == scale
    assert _sidecar(directory, "intensityRescaled")["IntensityScaleMax"] == scale


def _sidecar_values(entry):
    """Return every leaf value of a parsed sidecar, descending into its mappings and lists."""
    if isinstance(entry, dict):
        return [value for item in entry.values() for value in _sidecar_values(item)]
    if isinstance(entry, list):
        return [value for item in entry for value in _sidecar_values(item)]
    return [entry]


def _records(sidecar, number):
    """Return whether a sidecar holds ``number`` as a value or within a text."""
    return any(
        (isinstance(value, float) and value == pytest.approx(number))
        or (isinstance(value, str) and f"{number:g}" in value)
        for value in _sidecar_values(sidecar)
    )


@pytest.mark.parametrize("fake_detector", list(DERIVED_PRESENCE_DETECTORS), indirect=True)
def test_derived_presence_sidecars_describe_intensity_at_the_configured_threshold(
    video_directory, tmp_path, fake_detector
):
    """Verify py-feat and OpenFace 3.0 presence sidecars describe presence derived from intensity at the threshold.

    The run sets ``intensity_threshold`` to 0.3, a value no preset holds.
    The presence sidecar of every clip describes intensity and records 0.3,
    and describes presence differently from OpenFace 2.x's binary occurrence
    and PyAFAR's occurrence probability.
    """
    detector = fake_detector.detector_version

    process_video_directory(
        video_directory,
        output_dir=tmp_path / "out",
        detector_version=detector,
        config_overrides={"intensity_threshold": 0.3},
    )

    derivatives = tmp_path / "out" / "ds-FacetAUDetection" / "derivatives" / f"facet-{detector}"
    for clip in ("clip1", "clip2", "clip3"):
        sidecar = json.loads((derivatives / f"{clip}_desc-presence_beh.json").read_text())
        assert "intensity" in sidecar["Description"].lower(), clip
        assert sidecar["Description"] not in PRESENCE_DESCRIPTIONS.values(), clip
        assert _records(sidecar, 0.3), f"{clip}: the sidecar does not record the threshold 0.3"


def test_a_sidecar_without_columns_describes_the_detectors_default_layout(tmp_path):
    """Verify sidecars written without columns list frame_id and the detector's own landmarks or emotions."""
    landmarks = _sidecar_target(tmp_path, "landmarks")
    emotions = _sidecar_target(tmp_path, "emotions")

    create_output_sidecar(landmarks, "landmarks", CLIP, "openface2")
    create_output_sidecar(emotions, "emotions", CLIP, "pyfeat")

    landmark_meta = json.loads(landmarks.with_suffix(".json").read_text())
    expected_points = {f"{axis}_{index}" for index in range(68) for axis in "xy"}
    assert "68-point" in landmark_meta["Description"]
    assert set(landmark_meta["Columns"]) == {"frame_id"} | expected_points
    assert set(json.loads(emotions.with_suffix(".json").read_text())["Columns"]) == {"frame_id", *NAMED_EMOTIONS}


def test_an_unknown_mode_is_refused_by_name(tmp_path):
    """Verify a sidecar for an unknown mode raises ValueError naming the mode and writes nothing."""
    target = _sidecar_target(tmp_path, "bogus")

    with pytest.raises(ValueError, match="bogus"):
        create_output_sidecar(target, "bogus", CLIP, "openface2")

    assert not target.with_suffix(".json").exists()


def test_an_emotion_sidecar_for_a_detector_without_emotions_raises(tmp_path):
    """Verify an emotion sidecar for a detector that writes no emotions raises ValueError and is not written."""
    target = _sidecar_target(tmp_path, "emotions")

    with pytest.raises(ValueError, match="openface2"):
        create_output_sidecar(target, "emotions", CLIP, "openface2")

    assert not target.with_suffix(".json").exists()


def test_a_3d_landmark_sidecar_for_a_detector_without_them_raises(tmp_path):
    """Verify a 3D landmark sidecar for a detector other than OpenFace 2.x raises ValueError and is not written."""
    target = _sidecar_target(tmp_path, "landmarks3d")

    with pytest.raises(ValueError, match="pyfeat"):
        create_output_sidecar(target, "landmarks3d", CLIP, "pyfeat")

    assert not target.with_suffix(".json").exists()


# ============================================================================
# OpenFace3Detector.detect_video
# ============================================================================


class _TwoFrameExtractor:
    """Stands in for VideoFrameExtractor on a 30 fps video, yielding frames 0 and 30."""

    def __init__(self, video_path, **window):
        """Accept the video path and frame window."""
        self.fps = 30.0

    def __enter__(self):
        """Return this extractor for use in a ``with`` block."""
        return self

    def __exit__(self, *exc_info):
        """Leave the ``with`` block without suppressing an exception."""
        return False

    def extract_frames(self):
        """Return frames 0 and 30 with placeholder images."""
        return [(0, "frame_0"), (30, "frame_30")]


def test_openface3_detect_video_numbers_and_times_each_frame(monkeypatch):
    """Verify detect_video returns one AUResult per frame with its index and index/fps timestamp."""
    detector = OpenFace3Detector.__new__(OpenFace3Detector)
    detector.is_initialized = True

    def detect(frame):
        """Return the same single-frame result for any frame."""
        return AUResult(au_presence={1: 1.0}, au_intensity={1: 2.0}, confidence=1.0)

    monkeypatch.setattr("facet.utils.video_utils.VideoFrameExtractor", _TwoFrameExtractor)
    monkeypatch.setattr(detector, "detect", detect)

    results = detector.detect_video("/fake/video.avi")

    assert all(isinstance(r, AUResult) for r in results)
    assert [r.frame_id for r in results] == [0, 30]
    assert [r.timestamp for r in results] == pytest.approx([0.0, 1.0])
    assert results[1].au_intensity == {1: 2.0}


# ============================================================================
# facet detect bids / video / directory
# ============================================================================


def test_parse_detect_bids():
    """Verify ``detect bids`` parses its defaults and every option it takes."""
    parser = cli.build_parser()
    default = parser.parse_args(["detect", "bids", "--bids-dir", "/data/ds-test"])
    full = parser.parse_args(
        ["detect", "bids", "--bids-dir", "/data/ds-test", "--subjects", "Ada", "Cooper", "--detector", "pyfeat"]
        + ["--batch-size", "128", "--num-workers", "2", "--device", "cuda", "--output-size", "300"]
    )

    assert default.bids_dir == Path("/data/ds-test")
    assert default.func is cli._run_detect_bids
    assert default.detector == "openface2"
    assert full.subjects == ["Ada", "Cooper"]
    assert full.detector == "pyfeat"
    assert (full.batch_size, full.num_workers, full.device) == (128, 2, "cuda")
    assert full.output_size == 300


def test_parse_detect_video():
    """Verify ``detect video`` leaves the performance options unset by default and parses each one."""
    parser = cli.build_parser()
    default = parser.parse_args(["detect", "video", "/data/video.avi"])
    full = parser.parse_args(
        ["detect", "video", "/data/video.avi", "--detector", "pyfeat", "--batch-size", "64", "--num-workers", "8"]
        + ["--device", "cpu", "--output-size", "400", "--face-model", "faceboxes"]
    )

    assert (default.batch_size, default.num_workers, default.device) == (None, None, None)
    assert full.detector == "pyfeat"
    assert (full.batch_size, full.num_workers, full.device) == (64, 8, "cpu")
    assert full.output_size == 400
    assert full.face_model == "faceboxes"


def test_parse_detect_directory():
    """Verify ``detect directory`` parses its defaults and every option it takes."""
    parser = cli.build_parser()
    default = parser.parse_args(["detect", "directory", "--input-dir", "/data/videos"])
    full = parser.parse_args(
        ["detect", "directory", "--input-dir", "/data/videos", "--detector", "pyfeat", "--output", "/data/output"]
        + ["--name", "ds-MyProject", "--overwrite", "--device", "cpu"]
    )

    assert default.input_dir.as_posix() == "/data/videos"
    assert default.func is cli._run_detect_directory
    assert default.detector == "openface2"
    assert default.name == "ds-FacetAUDetection"
    assert default.overwrite is False
    assert full.detector == "pyfeat"
    assert full.output.as_posix() == "/data/output"
    assert full.name == "ds-MyProject"
    assert full.overwrite is True
    assert full.device == "cpu"


def test_collect_config_overrides_keeps_only_given_values():
    """Verify _collect_config_overrides returns every given performance option and none of the unset ones."""
    given = Namespace(batch_size=64, num_workers=8, device="cpu")
    unset = Namespace(batch_size=None, num_workers=None, device=None)

    assert cli._collect_config_overrides(given) == {"batch_size": 64, "num_workers": 8, "device": "cpu"}
    assert cli._collect_config_overrides(unset) == {}


def test_collect_extra_params_keeps_only_given_values():
    """Verify _collect_extra_params maps --face-model to ``detector`` and leaves out unset options."""
    given = Namespace(output_size=400, face_model="faceboxes")
    unset = Namespace(output_size=None, face_model=None)

    assert cli._collect_extra_params(given) == {"output_size": 400, "detector": "faceboxes"}
    assert cli._collect_extra_params(unset) == {}
