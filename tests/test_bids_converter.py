"""
Tests for BIDS project creation and conversion of face videos to BIDS.

Covers ``create_bids_project``, ``create_participants_file``, the
``facet dataset create`` command, ``_to_camel_case``, ``_find_video``,
``convert_directory_to_bids``, ``BIDSConverter``, ``convert_to_bids`` and
``create_sidecar_json`` in ``facet.data.bids_converter``.
"""

import json
import re
import warnings

import cv2
import numpy as np
import pytest

from facet.au_detection.bids_processing import VIDEO_EXTENSIONS
from facet.cli import build_parser
from facet.data.bids_converter import (
    BIDSConverter,
    _find_video,
    _to_camel_case,
    convert_directory_to_bids,
    convert_to_bids,
    create_bids_project,
    create_participants_file,
    create_sidecar_json,
    parse_filename,
)

ADA_AGREE = "sub-Ada_task-agreePure_recording-video_beh"


def _write_video(path, fps, n_frames=5, size=(32, 24)):
    """Write a short video OpenCV can read at ``fps``."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for frame in range(n_frames):
        writer.write(np.full((size[1], size[0], 3), frame * 40, dtype=np.uint8))
    writer.release()


def _make_tree(root, layout):
    """Create a subject/expression/video directory tree.

    Parameters
    ----------
    root : Path
        Directory to build the tree under.
    layout : dict of {str: dict of {str: list of str}}
        Mapping of subject name to expression name to video filenames. An
        empty filename list creates the expression directory with no video.

    Returns
    -------
    Path
        The created ``root``.
    """
    root.mkdir(parents=True, exist_ok=True)
    for subject, expressions in layout.items():
        for expression, videos in expressions.items():
            expression_dir = root / subject / expression
            expression_dir.mkdir(parents=True, exist_ok=True)
            for video in videos:
                (expression_dir / video).write_bytes(b"\x00" * 64)
    return root


@pytest.fixture
def source_tree(tmp_path):
    """Create a two-subject tree with two expressions each and loose files at the subject and expression levels."""
    root = _make_tree(
        tmp_path / "source",
        {
            "Ada": {"agree_pure": ["ada_agree.avi"], "brows_all": ["ada_brows.mp4"]},
            "Cooper": {"agree_pure": ["cooper_agree.avi"], "brows_all": ["cooper_brows.mp4"]},
        },
    )
    (root / "README.txt").write_text("not a subject")
    (root / "Ada" / "notes.txt").write_text("not an expression")
    return root


@pytest.fixture
def stimuli(tmp_path):
    """Create a directory with one readable stimulus video recorded at 25 fps."""
    source = tmp_path / "stimuli"
    source.mkdir()
    _write_video(source / "Pia_AU01.avi", fps=25)
    return source


def _sidecar(bids_root):
    """Return the one recording sidecar in a converted dataset."""
    (path,) = sorted(bids_root.glob("sub-*/**/*_beh.json"))
    return json.loads(path.read_text())


def _description(bids_root):
    """Return the dataset's dataset_description.json."""
    return json.loads((bids_root / "dataset_description.json").read_text())


def _beh_names(bids_root, subject="Ada"):
    """Return the sorted filenames in one subject's beh directory."""
    return sorted(p.name for p in (bids_root / f"sub-{subject}" / "beh").iterdir())


# ============================================================================
# create_bids_project
# ============================================================================


def test_create_bids_project_writes_every_option(temp_dir):
    """Verify the project's directories, description fields and README, and that its root is returned."""
    root = temp_dir / "ds-full"

    result = create_bids_project(
        project_root=root,
        name="Full Study",
        description="All params set",
        license="MIT",
        authors=["Alice", "Bob"],
        funding=["Grant123"],
        ethics_approvals=["IRB-2026-01"],
        references=["https://example.com"],
        doi="10.1234/example",
        bids_version="1.9.0",
    )

    assert result == root
    for directory in ("derivatives", "sourcedata", "stimuli"):
        assert (root / directory).is_dir(), directory
    assert _description(root) == {
        "Name": "Full Study",
        "BIDSVersion": "1.9.0",
        "DatasetType": "raw",
        "License": "MIT",
        "Description": "All params set",
        "Authors": ["Alice", "Bob"],
        "Funding": ["Grant123"],
        "EthicsApprovals": ["IRB-2026-01"],
        "ReferencesAndLinks": ["https://example.com"],
        "DatasetDOI": "10.1234/example",
    }
    readme = (root / "README").read_text()
    assert "Full Study" in readme
    assert "All params set" in readme


def test_create_bids_project_defaults(temp_dir):
    """Verify omitted options default to empty values, BIDS 1.8.0 and CC-BY-4.0, with a name-only README."""
    root = temp_dir / "ds-defaults"
    create_bids_project(project_root=root, name="Minimal")

    desc = _description(root)
    assert desc["Name"] == "Minimal"
    assert desc["BIDSVersion"] == "1.8.0"
    assert desc["Description"] == ""
    assert desc["License"] == "CC-BY-4.0"
    assert desc["Authors"] == desc["Funding"] == desc["EthicsApprovals"] == desc["ReferencesAndLinks"] == []
    assert desc["DatasetDOI"] == ""
    assert (root / "README").read_text() == "Minimal\n"


def test_create_bids_project_existing_dir_raises(temp_dir):
    """Verify create_bids_project raises ValueError when the target directory already exists."""
    root = temp_dir / "ds-exists"
    root.mkdir()

    with pytest.raises(ValueError, match="already exists"):
        create_bids_project(project_root=root, name="Duplicate")


# ============================================================================
# create_participants_file
# ============================================================================


def test_participants_files_list_the_subjects_sorted_by_id_only(temp_dir):
    """Verify a new participants.tsv holds a participant_id column with one sorted row per subject."""
    create_participants_file(temp_dir, ["Pia", "Ada", "Cooper"])

    tsv = (temp_dir / "participants.tsv").read_text()
    sidecar_text = (temp_dir / "participants.json").read_text()
    columns = json.loads(sidecar_text)
    assert tsv.splitlines() == ["participant_id", "sub-Ada", "sub-Cooper", "sub-Pia"]
    assert list(columns) == ["participant_id"]
    assert "Description" in columns["participant_id"]
    for field in ("age", "sex", "male", "female", "years"):
        assert field not in tsv, field
        assert field not in sidecar_text, field


def test_participants_file_extends_an_existing_table(temp_dir):
    """Verify existing rows and columns stay, new subjects get n/a, and the existing sidecar is kept."""
    (temp_dir / "participants.tsv").write_text("participant_id\tgroup\nsub-Ada\tpilot\nsub-Cooper\tmain\n")
    sidecar = {
        "participant_id": {"Description": "Participant identifier"},
        "group": {"Description": "Study arm"},
    }
    (temp_dir / "participants.json").write_text(json.dumps(sidecar))

    create_participants_file(temp_dir, ["Pia", "Ada"])

    rows = (temp_dir / "participants.tsv").read_text().splitlines()
    assert rows == ["participant_id\tgroup", "sub-Ada\tpilot", "sub-Cooper\tmain", "sub-Pia\tn/a"]
    assert json.loads((temp_dir / "participants.json").read_text()) == sidecar


# ============================================================================
# facet dataset create
# ============================================================================


def test_dataset_create_command_writes_every_option(temp_dir):
    """Verify ``dataset create`` passes each option, comma lists split, to the project it creates."""
    output = temp_dir / "ds-Full"
    args = build_parser().parse_args(
        ["dataset", "create", "--name", "ds-Full", "--description", "A test", "--license", "MIT"]
        + ["--authors", "Alice, Bob", "--funding", "Grant1", "--ethics", "IRB-01"]
        + ["--references", "https://example.com", "--doi", "10.1234/test", "--output", str(output)]
    )

    assert args.func(args) == 0

    desc = _description(output)
    assert desc["Name"] == "ds-Full"
    assert desc["Description"] == "A test"
    assert desc["License"] == "MIT"
    assert desc["Authors"] == ["Alice", "Bob"]
    assert desc["Funding"] == ["Grant1"]
    assert desc["EthicsApprovals"] == ["IRB-01"]
    assert desc["ReferencesAndLinks"] == ["https://example.com"]
    assert desc["DatasetDOI"] == "10.1234/test"


def test_dataset_create_command_defaults_to_a_directory_named_after_the_dataset(tmp_path, monkeypatch):
    """Verify ``dataset create --name`` alone creates ./<name> with the default description fields."""
    monkeypatch.chdir(tmp_path)
    args = build_parser().parse_args(["dataset", "create", "--name", "ds-Test"])

    assert args.func(args) == 0

    desc = _description(tmp_path / "ds-Test")
    assert desc["Name"] == "ds-Test"
    assert desc["Authors"] == []


# ============================================================================
# _to_camel_case / _find_video
# ============================================================================


def test_to_camel_case_joins_words_and_keeps_their_case():
    """Verify any non-alphanumeric run splits words, later words are capitalized, and casing is kept."""
    expected = {
        "agree_pure": "agreePure",
        "thinking_problem-solving": "thinkingProblemSolving",
        "AU01": "AU01",
        "brows_AU10": "browsAU10",
        "brows all": "browsAll",
        "a.b": "aB",
        "a__b": "aB",
        "  leading space": "leadingSpace",
    }

    assert {raw: _to_camel_case(raw) for raw in expected} == expected


def test_to_camel_case_rejects_names_with_no_alphanumerics():
    """Verify a name with no alphanumeric characters raises ValueError."""
    for raw in ("", "_-. "):
        with pytest.raises(ValueError, match="alphanumeric"):
            _to_camel_case(raw)


def test_find_video_skips_variants_and_unlisted_extensions(tmp_path):
    """Verify *_30fps* renders and files outside the extension list are passed over."""
    clips = tmp_path / "clips"
    clips.mkdir()
    (clips / "clip_30fps.avi").write_bytes(b"\x00")
    (clips / "take.avi").write_bytes(b"\x00")
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "notes.txt").write_text("nope")

    assert _find_video(clips, (".avi",)) == clips / "take.avi"
    assert _find_video(notes, (".avi", ".mp4")) is None


# ============================================================================
# convert_directory_to_bids
# ============================================================================


def test_convert_rejects_missing_source(tmp_path):
    """Verify a non-existent source directory raises ValueError."""
    with pytest.raises(ValueError, match="Source directory does not exist"):
        convert_directory_to_bids(tmp_path / "absent", tmp_path / "bids")


def test_convert_builds_a_bids_dataset_from_the_tree(source_tree, tmp_path):
    """Verify each subject directory becomes sub-<name>/beh with linked videos named by camelCase task."""
    bids_root = tmp_path / "bids"

    assert convert_directory_to_bids(source_tree, bids_root, dataset_name="Avatars") == bids_root

    beh = bids_root / "sub-Ada" / "beh"
    video = beh / f"{ADA_AGREE}.avi"
    assert _description(bids_root)["Name"] == "Avatars"
    assert (bids_root / "derivatives").is_dir()
    assert (bids_root / "sub-Cooper" / "beh").is_dir()
    assert not (bids_root / "sub-README.txt").exists()
    assert _beh_names(bids_root) == [
        f"{ADA_AGREE}.avi",
        f"{ADA_AGREE}.json",
        "sub-Ada_task-browsAll_recording-video_beh.json",
        "sub-Ada_task-browsAll_recording-video_beh.mp4",
    ]
    assert json.loads((beh / f"{ADA_AGREE}.json").read_text())["SourceFilename"] == "ada_agree.avi"
    assert video.is_symlink()
    assert video.resolve() == (source_tree / "Ada" / "agree_pure" / "ada_agree.avi").resolve()
    assert (bids_root / "participants.tsv").read_text().splitlines() == ["participant_id", "sub-Ada", "sub-Cooper"]


def test_convert_copies_when_symlink_is_false(source_tree, tmp_path):
    """Verify symlink=False copies each file as a regular file with the source bytes."""
    bids_root = tmp_path / "bids"
    convert_directory_to_bids(source_tree, bids_root, symlink=False)

    dest = bids_root / "sub-Ada" / "beh" / f"{ADA_AGREE}.avi"
    assert dest.is_file()
    assert not dest.is_symlink()
    assert dest.read_bytes() == b"\x00" * 64


def test_convert_warns_and_skips_expression_without_video(tmp_path):
    """Verify an expression directory holding no video warns and is skipped."""
    source = _make_tree(tmp_path / "source", {"Ada": {"agree_pure": ["ada.avi"], "no_video": []}})
    bids_root = tmp_path / "bids"

    with pytest.warns(UserWarning, match="No video found"):
        convert_directory_to_bids(source, bids_root)

    assert not any("noVideo" in name for name in _beh_names(bids_root))


def test_convert_into_an_existing_dataset(source_tree, tmp_path):
    """Verify a repeat run changes nothing, and a second tree joins the dataset and keeps its participants."""
    bids_root = tmp_path / "bids"
    convert_directory_to_bids(source_tree, bids_root, dataset_name="First")
    first = _beh_names(bids_root)

    convert_directory_to_bids(source_tree, bids_root)
    extra = _make_tree(tmp_path / "more", {"Pia": {"agree_pure": ["pia.avi"]}})
    convert_directory_to_bids(extra, bids_root, dataset_name="Ignored")

    assert _beh_names(bids_root) == first
    assert _description(bids_root)["Name"] == "First"
    assert (bids_root / "sub-Pia" / "beh").is_dir()
    rows = (bids_root / "participants.tsv").read_text().splitlines()
    assert rows == ["participant_id", "sub-Ada", "sub-Cooper", "sub-Pia"]


def test_convert_raises_when_a_flat_directory_yields_nothing(tmp_path):
    """Verify a layout with no subject directories raises ValueError and writes no subject."""
    source = tmp_path / "recordings"
    source.mkdir()
    for name in ("Ada_AU01.avi", "Ada_AU12.avi"):
        (source / name).write_bytes(b"\x00" * 16)

    with pytest.raises(ValueError, match="no subject directories"):
        convert_directory_to_bids(source, tmp_path / "bids")

    assert not list((tmp_path / "bids").glob("sub-*"))


def test_convert_raises_when_subject_directories_hold_no_video(tmp_path):
    """Verify a tree whose expression directories hold no video raises ValueError."""
    source = _make_tree(tmp_path / "src", {"Ada": {"smile": []}})

    with pytest.raises(ValueError, match="no video"):
        convert_directory_to_bids(source, tmp_path / "bids")


def test_convert_makes_subject_labels_alphanumeric_and_refuses_two_sources_for_one(tmp_path):
    """Verify a subject directory name becomes a camelCase label, and two names giving one label raise.

    ``subject_a`` becomes ``subjectA`` in the paths, filenames and
    participants.tsv. ``subject_a`` and ``subject-a`` both map to
    ``subjectA``, so converting a tree holding both raises ValueError naming
    the two directories.
    """
    source = _make_tree(tmp_path / "source", {"subject_a": {"agree_pure": ["take.avi"]}})
    bids_root = tmp_path / "bids"

    convert_directory_to_bids(source, bids_root)

    stem = "sub-subjectA_task-agreePure_recording-video_beh"
    assert _beh_names(bids_root, "subjectA") == [f"{stem}.avi", f"{stem}.json"]
    assert (bids_root / "participants.tsv").read_text().splitlines() == ["participant_id", "sub-subjectA"]

    clashing = _make_tree(
        tmp_path / "clashing",
        {"subject_a": {"agree_pure": ["take.avi"]}, "subject-a": {"agree_pure": ["take.avi"]}},
    )

    with pytest.raises(ValueError) as raised:
        convert_directory_to_bids(clashing, tmp_path / "bids-clash")

    assert "subject_a" in str(raised.value)
    assert "subject-a" in str(raised.value)


def test_convert_refuses_two_expression_directories_giving_one_task_label(tmp_path):
    """Verify two expression directories whose names give one task label raise ValueError naming both.

    Cooper's ``agree_pure`` and ``agree-pure`` both map to the task label
    ``agreePure``. Ada's tree is sound and comes first, and no subject of
    either is written.
    """
    source = _make_tree(
        tmp_path / "source",
        {
            "Ada": {"smile": ["ada_smile.avi"]},
            "Cooper": {"agree_pure": ["first.avi"], "agree-pure": ["second.avi"]},
        },
    )
    bids_root = tmp_path / "bids"

    with pytest.raises(ValueError) as raised:
        convert_directory_to_bids(source, bids_root)

    assert "agree_pure" in str(raised.value)
    assert "agree-pure" in str(raised.value)
    assert not list(bids_root.glob("sub-*"))


def test_convert_of_readable_videos_is_silent_and_describes_the_expression(tmp_path):
    """Verify converting readable videos raises no warning and describes a non-AU task by its label."""
    source = _make_tree(tmp_path / "source", {"Ada": {"agree_pure": []}, "Cooper": {"agree_pure": []}})
    for subject in ("Ada", "Cooper"):
        _write_video(source / subject / "agree_pure" / "take.avi", fps=30, n_frames=3)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        convert_directory_to_bids(source, tmp_path / "bids")

    sidecar = tmp_path / "bids" / "sub-Ada" / "beh" / f"{ADA_AGREE}.json"
    description = json.loads(sidecar.read_text())["TaskDescription"]
    assert "Action Unit" not in description
    assert "agreePure" in description


# ============================================================================
# BIDSConverter / convert_to_bids / create_sidecar_json
# ============================================================================


def test_bids_converter_records_the_version_and_each_videos_metadata(stimuli, tmp_path):
    """Verify the sidecar records the BIDS version, the video's frame rate, its AU task and an n/a manufacturer."""
    root = tmp_path / "ds"

    BIDSConverter(bids_version="1.9.0").convert(stimuli, root)

    sidecar = _sidecar(root)
    assert _description(root)["BIDSVersion"] == "1.9.0"
    assert sidecar["SamplingFrequency"] == pytest.approx(25.0)
    assert "Action Unit AU01" in sidecar["TaskDescription"]
    assert sidecar["Manufacturer"] == "n/a"


def test_an_unknown_parser_name_is_refused():
    """Verify a parser name the converter does not have raises ValueError."""
    with pytest.raises(ValueError, match="parser"):
        BIDSConverter(parser="auto")


def test_convert_to_bids_rejects_an_option_it_does_not_take(stimuli, tmp_path):
    """Verify an unsupported keyword raises TypeError."""
    with pytest.raises(TypeError):
        convert_to_bids(stimuli, tmp_path / "ds", overwrite=True)


def test_convert_to_bids_takes_every_video_extension(tmp_path):
    """Verify a source video of each extension in VIDEO_EXTENSIONS, .webm included, is converted."""
    source = tmp_path / "stimuli"
    source.mkdir()
    names = {f"Pia_AU{index + 1:02d}{extension}": extension for index, extension in enumerate(VIDEO_EXTENSIONS)}
    for name in names:
        (source / name).write_bytes(b"\x00" * 64)

    with pytest.warns(UserWarning, match="frame rate"):
        convert_to_bids(source, tmp_path / "ds")

    videos = {path.suffix for path in (tmp_path / "ds" / "sub-Pia" / "beh").iterdir() if path.suffix != ".json"}
    assert videos == set(VIDEO_EXTENSIONS)


def _one_clip_parser(filename):
    """Map every filename to subject Pia's AU01 recording."""
    return {"subject": "Pia", "task": "AU01", "recording": "video"}


def test_a_source_name_maps_to_one_clip_and_one_target_to_one_source(tmp_path):
    """Verify a name with text after the publication pattern is not parsed, and two sources for one target raise.

    ``Pia_AU01_extra`` is not the clip ``Pia_AU01``. A parser mapping
    ``take1.avi`` and ``take2.avi`` to the same BIDS name makes
    convert_to_bids raise ValueError naming both sources.
    """
    for name in ("Pia_AU01_extra.avi", "Garry_browsAU14b.avi", "Garry_browsAllTake2.avi"):
        with pytest.raises(ValueError, match=re.escape(name)):
            parse_filename(name)

    source = tmp_path / "takes"
    source.mkdir()
    for name in ("take1.avi", "take2.avi"):
        (source / name).write_bytes(b"\x00" * 64)

    with pytest.raises(ValueError) as raised:
        convert_to_bids(source, tmp_path / "ds", filename_parser=_one_clip_parser)

    assert "take1.avi" in str(raised.value)
    assert "take2.avi" in str(raised.value)


def test_an_unreadable_video_records_no_frame_rate_and_warns(tmp_path):
    """Verify a video OpenCV cannot read gets ``n/a`` and a warning."""
    source = tmp_path / "stimuli"
    source.mkdir()
    (source / "Pia_AU01.avi").write_bytes(b"\x00" * 64)

    with pytest.warns(UserWarning, match="frame rate"):
        convert_to_bids(source, tmp_path / "ds")

    assert _sidecar(tmp_path / "ds")["SamplingFrequency"] == "n/a"


def test_a_recording_without_a_task_has_no_sidecar(tmp_path):
    """Verify entities lacking a task raise ValueError naming the file, and write nothing."""
    target = tmp_path / "sub-Ada_recording-video_beh.json"

    with pytest.raises(ValueError, match="task") as raised:
        create_sidecar_json(target, {"subject": "Ada", "recording": "video"}, "Ada_take1.avi")

    assert "Ada_take1.avi" in str(raised.value)
    assert not target.exists()
