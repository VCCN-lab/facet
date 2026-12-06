"""
Tests for the publication stimuli: naming, conversion to BIDS, and download.

Covers:
- Filename parsing (publication stimuli naming convention)
- BIDS filename generation
- BIDS conversion (directory structure, metadata files)
- BIDS-aware conversion (detect existing BIDS, add subjects into it)
- Zenodo record access and download_publication_stimuli
- ``facet dataset download``
"""

import hashlib
import io
import json
import zipfile

import pytest
import requests

from facet.data.bids_converter import (
    convert_to_bids,
    create_bids_filename,
    is_bids_directory,
    parse_filename,
)

# ============================================================================
# Filename Parsing
# ============================================================================


def test_parse_filename_reads_subject_task_and_variant():
    """Verify parse_filename extracts subject, task and recording, with the 'brows' variant when present."""
    assert parse_filename("Pia_AU01.avi") == {
        "subject": "Pia",
        "task": "AU01",
        "variant": None,
        "recording": "video",
    }
    assert parse_filename("Garry_browsAU14.avi") == {
        "subject": "Garry",
        "task": "AU14",
        "variant": "brows",
        "recording": "video",
    }


def test_parse_filename_brows_all():
    """Verify that parse_filename maps 'browsAll' to task 'AUall' with 'brows' variant."""
    result = parse_filename("Garry_browsAll.avi")
    assert result["subject"] == "Garry"
    assert result["task"] == "AUall"
    assert result["variant"] == "brows"


def test_parse_filename_invalid_raises():
    """Verify that parse_filename raises ValueError for filenames that do not match the convention."""
    with pytest.raises(ValueError, match="Could not parse filename"):
        parse_filename("not_a_valid_file.txt")


# ============================================================================
# BIDS Filename Generation
# ============================================================================


def test_create_bids_filename_orders_the_entities():
    """Verify create_bids_filename assembles sub, ses, task, recording and variant in BIDS order."""
    entities = {"subject": "Pia", "task": "AU01", "recording": "video"}

    assert create_bids_filename(entities, suffix="beh", extension=".avi") == (
        "sub-Pia_task-AU01_recording-video_beh.avi"
    )
    assert create_bids_filename({**entities, "session": "01"}, suffix="beh", extension=".avi") == (
        "sub-Pia_ses-01_task-AU01_recording-video_beh.avi"
    )
    assert create_bids_filename({**entities, "variant": "brows"}, suffix="beh", extension=".avi") == (
        "sub-Pia_task-AU01_recording-video_variant-brows_beh.avi"
    )


# ============================================================================
# BIDS Conversion
# ============================================================================


@pytest.fixture
def mock_stimuli_dir(temp_dir):
    """Create a directory with mock .avi stimuli files."""
    stimuli_dir = temp_dir / "stimuli"
    stimuli_dir.mkdir()
    filenames = [
        "Pia_AU01.avi",
        "Pia_AU02.avi",
        "Garry_AU01.avi",
        "Garry_browsAU14.avi",
    ]
    for name in filenames:
        (stimuli_dir / name).write_bytes(b"\x00" * 64)
    return stimuli_dir


def test_convert_to_bids(mock_stimuli_dir, temp_dir):
    """Verify that convert_to_bids creates full BIDS structure with subject dirs, metadata, and sidecars."""
    bids_root = temp_dir / "ds-test"
    result = convert_to_bids(
        source_dir=mock_stimuli_dir,
        bids_root=bids_root,
        session="01",
        dataset_name="Test Dataset",
    )
    assert result == bids_root

    # Check dataset-level files
    assert (bids_root / "dataset_description.json").exists()
    assert (bids_root / "participants.tsv").exists()
    assert (bids_root / "participants.json").exists()
    assert (bids_root / "README").exists()

    desc = json.loads((bids_root / "dataset_description.json").read_text())
    assert desc["Name"] == "Test Dataset"

    # Check subject directories exist
    assert (bids_root / "sub-Pia" / "ses-01" / "beh").is_dir()
    assert (bids_root / "sub-Garry" / "ses-01" / "beh").is_dir()

    # Check that video + sidecar pairs exist
    pia_beh = bids_root / "sub-Pia" / "ses-01" / "beh"
    avi_files = list(pia_beh.glob("*.avi"))
    json_files = list(pia_beh.glob("*.json"))
    assert len(avi_files) == 2
    assert len(json_files) == 2


def test_convert_to_bids_no_videos_raises(temp_dir):
    """Verify that convert_to_bids raises ValueError when the source directory contains no videos."""
    empty_dir = temp_dir / "empty"
    empty_dir.mkdir()
    bids_root = temp_dir / "ds-empty"
    with pytest.raises(ValueError, match="No video files found"):
        convert_to_bids(
            source_dir=empty_dir,
            bids_root=bids_root,
            dataset_name="Empty",
        )


# ============================================================================
# BIDS Directory Detection
# ============================================================================


def test_is_bids_directory(temp_dir):
    """Verify is_bids_directory is True only for an existing directory holding dataset_description.json."""
    bids_dir = temp_dir / "ds-test"
    bids_dir.mkdir()
    desc = {"Name": "Test", "BIDSVersion": "1.8.0", "DatasetType": "raw"}
    (bids_dir / "dataset_description.json").write_text(json.dumps(desc))
    not_bids = temp_dir / "not-bids"
    not_bids.mkdir()
    (not_bids / "README").write_text("Hello")

    assert is_bids_directory(bids_dir) is True
    assert is_bids_directory(not_bids) is False, "a directory without dataset_description.json"
    assert is_bids_directory(temp_dir / "nonexistent") is False, "a path that does not exist"


# ============================================================================
# BIDS-Aware Conversion (into existing BIDS directory)
# ============================================================================


@pytest.fixture
def existing_bids_dir(temp_dir):
    """Create a BIDS project directory as ``facet dataset create`` writes one."""
    from facet.data.bids_converter import create_bids_project

    bids_dir = temp_dir / "ds-existing"
    create_bids_project(
        project_root=bids_dir,
        name="Existing Project",
        description="A pre-existing BIDS project",
        license="CC-BY-4.0",
        authors=["Alice"],
    )
    return bids_dir


def test_convert_to_bids_into_existing_bids(mock_stimuli_dir, existing_bids_dir):
    """Verify subjects are added into an existing project without a session level, keeping what it holds.

    The project's description, README, extra directories and earlier
    participants stay as they were, and the added subjects are appended to
    participants.tsv.
    """
    (existing_bids_dir / "participants.tsv").write_text("participant_id\nsub-Ada\n")
    original_desc = json.loads((existing_bids_dir / "dataset_description.json").read_text())
    original_readme = (existing_bids_dir / "README").read_text()

    result = convert_to_bids(
        source_dir=mock_stimuli_dir,
        bids_root=existing_bids_dir,
        session=None,
        dataset_name="Should Not Overwrite",
    )
    assert result == existing_bids_dir

    assert (existing_bids_dir / "sub-Pia" / "beh").is_dir()
    assert (existing_bids_dir / "sub-Garry" / "beh").is_dir()
    assert not (existing_bids_dir / "sub-Pia" / "ses-01").exists(), "no session level without a session"
    pia_beh = existing_bids_dir / "sub-Pia" / "beh"
    assert len(list(pia_beh.glob("*.avi"))) == 2
    assert len(list(pia_beh.glob("*.json"))) == 2

    updated_desc = json.loads((existing_bids_dir / "dataset_description.json").read_text())
    assert updated_desc["Name"] == original_desc["Name"]
    assert updated_desc["Authors"] == original_desc["Authors"]
    assert updated_desc["Description"] == original_desc["Description"]
    assert (existing_bids_dir / "README").read_text() == original_readme
    for kept in ("derivatives", "sourcedata", "stimuli"):
        assert (existing_bids_dir / kept).is_dir(), f"{kept}/ is kept"

    rows = (existing_bids_dir / "participants.tsv").read_text().splitlines()
    assert rows == ["participant_id", "sub-Ada", "sub-Garry", "sub-Pia"]


# ============================================================================
# Zenodo record access
#
# Zenodo serves published records over a public REST API; no token is
# involved. Every file carries a size and an md5 checksum that a download is
# checked against.
# ============================================================================


def _zenodo_record(files, record_id=1):
    """Build a Zenodo record payload from (key, content) pairs."""
    entries = [
        {
            "key": key,
            "size": len(content),
            "checksum": "md5:" + hashlib.md5(content).hexdigest(),
            "links": {"self": f"https://zenodo.org/api/records/{record_id}/files/{key}/content"},
        }
        for key, content in files
    ]
    return {
        "id": record_id,
        "doi": f"10.5281/zenodo.{record_id}",
        "state": "done",
        "metadata": {"access_right": "open"},
        "files": entries,
    }


class _FakeResponse:
    """Stand-in for a requests response, for both JSON and file bodies."""

    def __init__(self, json_data=None, content=b"", status_code=200):
        """Hold the JSON body, file content and HTTP status the fake response returns."""
        self._json = json_data
        self.content = content
        self.status_code = status_code
        self.headers = {}

    def raise_for_status(self):
        """Raise ``requests.HTTPError`` for a status of 400 or above."""
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} for url")

    def json(self):
        """Return the JSON body."""
        return self._json

    def iter_content(self, chunk_size=None):
        """Yield the whole file content as one chunk."""
        yield self.content

    def __enter__(self):
        """Return this response for use in a ``with`` block."""
        return self

    def __exit__(self, *exc_info):
        """Leave the ``with`` block without suppressing an exception."""
        return False


def _fake_get(record, *, bodies=None, calls=None):
    """Return a requests.get replacement serving one record and its files."""
    bodies = bodies if bodies is not None else {}

    def getter(url, **kwargs):
        """Record the call; return the record for a record URL, or the file body for a ``/files/`` URL."""
        if calls is not None:
            calls.append((url, kwargs))
        if "/files/" not in url:
            return _FakeResponse(json_data=record)
        key = url.split("/files/", 1)[1].rsplit("/content", 1)[0]
        return _FakeResponse(content=bodies[key])

    return getter


def test_download_record_writes_every_file_without_credentials(temp_dir, monkeypatch):
    """Verify the record is read from the public records API by id and each file lands, with no token sent."""
    from facet.data import stimuli

    files = [("Ada.zip", b"ada-bytes"), ("Cooper.zip", b"cooper-bytes")]
    record = _zenodo_record(files)
    calls = []
    monkeypatch.setattr(stimuli.requests, "get", _fake_get(record, bodies=dict(files), calls=calls))

    count = stimuli.download_record("1", temp_dir)

    assert calls[0][0] == "https://zenodo.org/api/records/1"
    assert count == 2
    assert (temp_dir / "Ada.zip").read_bytes() == b"ada-bytes"
    assert (temp_dir / "Cooper.zip").read_bytes() == b"cooper-bytes"
    for url, kwargs in calls:
        assert "headers" not in kwargs or "Authorization" not in kwargs.get("headers", {})
        assert "params" not in kwargs or "access_token" not in kwargs.get("params", {})


def test_fetch_record_raises_when_the_record_is_not_published(monkeypatch):
    """Verify an unresolvable record raises HTTPError.

    A reserved-but-unpublished Zenodo DOI answers 404 with "The persistent
    identifier is not registered".
    """
    from facet.data import stimuli

    monkeypatch.setattr(
        stimuli.requests,
        "get",
        lambda url, **kw: _FakeResponse(status_code=404),
    )

    with pytest.raises(requests.HTTPError):
        stimuli._fetch_record("23536557")


@pytest.mark.parametrize(
    "served, declared_size, reason",
    [(b"ada-BYTES", None, "checksum"), (b"ada-bytes", 999, "size")],
    ids=["checksum", "size"],
)
def test_a_file_that_fails_verification_raises_and_is_removed(
    temp_dir, monkeypatch, served, declared_size, reason
):
    """Verify a corrupt or truncated download raises a ValueError naming the check, and is deleted.

    The corrupt bytes have the length the record declares; the size check
    passes and the checksum check fails.
    """
    from facet.data import stimuli

    record = _zenodo_record([("Ada.zip", b"ada-bytes")])
    if declared_size is not None:
        record["files"][0]["size"] = declared_size
    monkeypatch.setattr(stimuli.requests, "get", _fake_get(record, bodies={"Ada.zip": served}))

    with pytest.raises(ValueError, match=reason):
        stimuli.download_record("1", temp_dir)

    assert not (temp_dir / "Ada.zip").exists()


def test_download_record_raises_on_colliding_names(temp_dir, monkeypatch):
    """Verify two record entries writing the same filename is an error.

    Zenodo keys may contain slashes, and distinct keys can reduce to one
    basename.
    """
    from facet.data import stimuli

    record = _zenodo_record([("a/Ada.zip", b"one"), ("b/Ada.zip", b"two")])
    monkeypatch.setattr(
        stimuli.requests,
        "get",
        _fake_get(record, bodies={"a/Ada.zip": b"one", "b/Ada.zip": b"two"}),
    )

    with pytest.raises(ValueError, match="collid"):
        stimuli.download_record("1", temp_dir)


def test_download_record_refuses_a_file_without_a_checksum(temp_dir, monkeypatch):
    """Verify a record entry with an absent or empty checksum raises ValueError naming the file.

    Without a checksum the download cannot be verified and is not kept.
    """
    from facet.data import stimuli

    for checksum in (None, ""):
        record = _zenodo_record([("Ada.zip", b"ada-bytes")])
        if checksum is None:
            del record["files"][0]["checksum"]
        else:
            record["files"][0]["checksum"] = checksum
        monkeypatch.setattr(stimuli.requests, "get", _fake_get(record, bodies={"Ada.zip": b"ada-bytes"}))

        with pytest.raises(ValueError, match="Ada.zip"):
            stimuli.download_record("1", temp_dir)

        assert not (temp_dir / "Ada.zip").exists(), f"checksum {checksum!r}"


def test_download_record_refuses_a_record_without_files(temp_dir, monkeypatch):
    """Verify a record whose file list is empty or absent raises ValueError naming the record."""
    from facet.data import stimuli

    for files in ([], None):
        record = _zenodo_record([], record_id=23536557)
        if files is None:
            del record["files"]
        monkeypatch.setattr(stimuli.requests, "get", _fake_get(record))

        with pytest.raises(ValueError, match="23536557"):
            stimuli.download_record("23536557", temp_dir)


def test_an_archive_member_cannot_escape_into_a_sibling_directory(temp_dir):
    """Verify the escape check compares resolved path components.

    ``raw-sibling`` starts with the same characters as ``raw``; a prefix
    comparison lets ``../raw-sibling/`` through.
    """
    from facet.data import stimuli

    save_dir = temp_dir / "raw"
    save_dir.mkdir()
    with zipfile.ZipFile(save_dir / "Ada.zip", "w") as bundle:
        bundle.writestr("../raw-sibling/escaped.txt", "outside")

    with pytest.raises(ValueError, match="outside"):
        stimuli._extract_archives(save_dir)

    assert not (temp_dir / "raw-sibling" / "escaped.txt").exists()


# ============================================================================
# download_publication_stimuli
# ============================================================================


def test_download_publication_stimuli_converts_to_bids(temp_dir, monkeypatch):
    """Verify the downloaded stimuli are converted and the raw copy removed."""
    from facet.data import stimuli

    payload = {}
    for subject in ("Ada", "Cooper"):
        payload[f"{subject}_AU01.avi"] = f"{subject}-video".encode()
    record = _zenodo_record(list(payload.items()))
    monkeypatch.setattr(stimuli.requests, "get", _fake_get(record, bodies=payload))

    save_dir = temp_dir / "raw"
    bids_root = temp_dir / "ds-facet"

    result = stimuli.download_publication_stimuli(save_dir=save_dir, convert_to_bids=True, bids_root=bids_root)

    assert result == bids_root
    assert (bids_root / "dataset_description.json").is_file()
    assert (bids_root / "sub-Ada").is_dir()
    assert not save_dir.exists()


def _bids_record():
    """Build a record shaped like the published deposit.

    The deposit holds one zip per subject, each unpacking to ``sub-<label>/``,
    alongside the loose BIDS top-level files. Extracted, the deposit is a
    complete BIDS dataset and needs no conversion.
    """
    payload = {}
    for subject in ("Ada", "Cooper"):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as bundle:
            bundle.writestr(
                f"sub-{subject}/beh/sub-{subject}_task-AU01_recording-video_beh.avi",
                f"{subject}-video",
            )
            bundle.writestr(
                f"sub-{subject}/beh/sub-{subject}_task-AU01_recording-video_beh.json",
                '{"TaskName": "AU01"}',
            )
        payload[f"sub-{subject}.zip"] = buffer.getvalue()
    payload["dataset_description.json"] = b'{"Name": "ds-Test", "BIDSVersion": "1.8.0"}'
    payload["participants.tsv"] = b"participant_id\nsub-Ada\nsub-Cooper\n"
    payload["README"] = b"a deposited dataset\n"
    return payload


def test_a_record_that_is_already_bids_is_not_converted(temp_dir, monkeypatch):
    """Verify a deposited BIDS dataset is unpacked, placed as-is, and skips conversion.

    The published record is a BIDS dataset split into per-subject archives.
    Conversion expects flat ``Subject_AU##.avi`` stimuli and fails on this
    layout with "No video files found". The archives are removed once unpacked.
    """
    from facet.data import stimuli

    payload = _bids_record()
    record = _zenodo_record(list(payload.items()))
    monkeypatch.setattr(stimuli.requests, "get", _fake_get(record, bodies=payload))

    bids_root = temp_dir / "ds-facet"
    result = stimuli.download_publication_stimuli(
        save_dir=temp_dir / "raw", convert_to_bids=True, bids_root=bids_root
    )

    assert result == bids_root
    assert (bids_root / "dataset_description.json").is_file()
    assert (bids_root / "participants.tsv").is_file()
    assert (bids_root / "sub-Ada" / "beh").is_dir()
    assert (bids_root / "sub-Cooper" / "beh").is_dir()
    assert list(bids_root.glob("*.zip")) == [], "the unpacked archives are removed"
    assert not (temp_dir / "raw").exists()


def test_an_occupied_target_is_refused_before_any_file_is_downloaded(temp_dir, monkeypatch):
    """Verify a deposited BIDS dataset refuses a populated target, before any file is downloaded.

    The record carries its own participants.tsv and dataset_description.json.
    The deposit is a 147 MB download, about 210 MB once unpacked, and the
    check runs before any file is fetched.
    """
    from facet.data import stimuli

    calls = []
    payload = _bids_record()
    record = _zenodo_record(list(payload.items()))
    monkeypatch.setattr(stimuli.requests, "get", _fake_get(record, bodies=payload, calls=calls))

    occupied = temp_dir / "ds-existing"
    occupied.mkdir()
    (occupied / "dataset_description.json").write_text("{}")

    with pytest.raises(ValueError, match="already contains"):
        stimuli.download_publication_stimuli(save_dir=temp_dir / "raw", convert_to_bids=True, bids_root=occupied)

    assert not [url for url, _ in calls if "/files/" in url]


def test_a_save_directory_holding_files_is_refused(temp_dir, monkeypatch):
    """Verify files already in the download directory are never unpacked or removed.

    Every zip in the download directory is unpacked and then deleted.
    """
    from facet.data import stimuli

    calls = []
    payload = {"Ada_AU01.avi": b"ada-video"}
    record = _zenodo_record(list(payload.items()))
    monkeypatch.setattr(stimuli.requests, "get", _fake_get(record, bodies=payload, calls=calls))

    save_dir = temp_dir / "downloads"
    save_dir.mkdir()
    own = save_dir / "mine.zip"
    with zipfile.ZipFile(own, "w") as bundle:
        bundle.writestr("mine.txt", "not facet's")

    with pytest.raises(ValueError, match="already contains"):
        stimuli.download_publication_stimuli(save_dir=save_dir, convert_to_bids=False)

    assert own.is_file()
    assert not (save_dir / "mine.txt").exists()
    assert calls == []


# ============================================================================
# facet dataset download
# ============================================================================


def _dataset_download(argv):
    """Run ``facet dataset download`` with the given options."""
    from facet.cli import build_parser

    args = build_parser().parse_args(["dataset", "download", *argv])
    return args.func(args)


def test_cli_download_without_output_places_the_dataset_in_a_new_directory(temp_dir, monkeypatch):
    """Verify the dataset lands in ``data/ds-facet`` under the working directory when no output is given."""
    from facet.data import stimuli

    payload = _bids_record()
    record = _zenodo_record(list(payload.items()))
    monkeypatch.setattr(stimuli.requests, "get", _fake_get(record, bodies=payload))
    monkeypatch.chdir(temp_dir)

    assert _dataset_download([]) == 0

    dataset = temp_dir / "data" / "ds-facet"
    assert (dataset / "dataset_description.json").is_file()
    assert (dataset / "sub-Ada" / "beh").is_dir()
    assert (dataset / "sub-Cooper" / "beh").is_dir()


def test_cli_download_without_bids_keeps_the_raw_download(temp_dir, monkeypatch):
    """Verify ``--no-bids`` keeps the raw files and touches no file it did not write."""
    from facet.data import stimuli

    payload = {"Ada_AU01.avi": b"ada-video"}
    record = _zenodo_record(list(payload.items()))
    monkeypatch.setattr(stimuli.requests, "get", _fake_get(record, bodies=payload))
    monkeypatch.chdir(temp_dir)

    own = temp_dir / "mine.zip"
    with zipfile.ZipFile(own, "w") as bundle:
        bundle.writestr("mine.txt", "not facet's")

    assert _dataset_download(["--no-bids"]) == 0

    assert own.is_file()
    assert not (temp_dir / "mine.txt").exists()
    assert (temp_dir / "data" / "publication_stimuli" / "Ada_AU01.avi").read_bytes() == b"ada-video"


@pytest.mark.integration
def test_download_publication_stimuli_real(temp_dir):
    """Verify the published Zenodo record downloads into a BIDS dataset of four subjects with their videos."""
    from facet.data import stimuli

    result = stimuli.download_publication_stimuli(
        save_dir=temp_dir / "raw", convert_to_bids=True, bids_root=temp_dir / "ds-facet"
    )

    assert (result / "dataset_description.json").is_file()
    assert (result / "participants.tsv").is_file()
    subjects = sorted(p.name for p in result.glob("sub-*") if p.is_dir())
    assert subjects == ["sub-Ada", "sub-Cooper", "sub-Garry", "sub-Pia"]
    assert any(result.glob("sub-*/beh/*_recording-video_beh.avi"))
