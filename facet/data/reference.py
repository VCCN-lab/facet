"""Fetch and read the reference analysis of the publication.

The analysis code of Nizamoğlu, Herholz & Dobs (2026), AU_detection_MH_project,
holds in its ``ds-au_detection_mh`` dataset the rig ground truth of every
stimulus, the predictions of OpenFace 2.2.0, AFAR and py-feat, the landmark
displacement matrices and the results the paper reports. This module fetches
that dataset from GitHub at a fixed commit, reads its matrices keyed by the BIDS
entities of the stimulus videos, and writes the rig ground truth into a BIDS
dataset as a derivative.

GitHub serves the repository at a commit as a tarball, and its tree API lists
the git blob SHA-1 of every file at that commit. Each file of the dataset is
checked against its blob SHA-1 before anything is written.
"""

import hashlib
import io
import json
import tarfile
from pathlib import Path, PurePosixPath
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from ..au_detection.config import NIZAMOGLU2026
from ..utils.au_io import read_au_matrix
from .bids_converter import create_bids_filename, parse_filename

REFERENCE_REPOSITORY = "VCCN-lab/AU_detection_MH_project"
REFERENCE_COMMIT = "cf4b3e34afa0dff822a4f91de2d2550e28b13f91"
REFERENCE_DATASET = "ds-au_detection_mh"

# Each source: the infix of its file names and the variable holding its matrix
REFERENCE_SOURCES = {
    "rig": ("actualValues", "actual_mat"),
    "openface": ("OFpred", "normed_OF_pred"),
    "afar": ("AFARpred", "AFAR_pred"),
    "pyfeat": ("PYFEATpred", "PYFEAT_pred"),
}

GITHUB_API_REPOS = "https://api.github.com/repos"
GITHUB_CODELOAD = "https://codeload.github.com"
_TIMEOUT = 60
_LANDMARK_SUFFIX = "_landmark_displacement"


def _blob_sha(content: bytes) -> str:
    """Return the git blob SHA-1 of a file's bytes.

    Parameters
    ----------
    content : bytes
        The file's bytes.

    Returns
    -------
    str
        The hex digest git records for the file.
    """
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


def _get(url: str) -> requests.Response:
    """Send a GET request and raise on an error status.

    Parameters
    ----------
    url : str
        The URL.

    Returns
    -------
    requests.Response
        The response.

    Raises
    ------
    requests.HTTPError
        If the server answers with an error status.
    """
    response = requests.get(url, timeout=_TIMEOUT)
    response.raise_for_status()
    return response


def _dataset_blobs(commit: str) -> Dict[str, str]:
    """List the blob SHA-1 of every dataset file at a commit.

    Parameters
    ----------
    commit : str
        Full commit SHA of the reference repository.

    Returns
    -------
    dict of str to str
        Path relative to the repository root, under the dataset, to blob SHA-1.

    Raises
    ------
    ValueError
        If GitHub marks the listing as truncated, which would leave files
        unchecked.
    """
    tree = _get(f"{GITHUB_API_REPOS}/{REFERENCE_REPOSITORY}/git/trees/{commit}?recursive=1").json()
    if tree.get("truncated"):
        raise ValueError(f"GitHub's file listing of {REFERENCE_REPOSITORY} at {commit} is truncated.")
    return {
        entry["path"]: entry["sha"]
        for entry in tree["tree"]
        if entry["type"] == "blob" and entry["path"].startswith(f"{REFERENCE_DATASET}/")
    }


def _archive_files(commit: str) -> Dict[str, bytes]:
    """Download the repository tarball at a commit and return its regular files.

    Parameters
    ----------
    commit : str
        Full commit SHA of the reference repository.

    Returns
    -------
    dict of str to bytes
        Path relative to the repository root, without the tarball's top
        directory, to file content.
    """
    content = _get(f"{GITHUB_CODELOAD}/{REFERENCE_REPOSITORY}/tar.gz/{commit}").content
    files = {}
    with tarfile.open(fileobj=io.BytesIO(content), mode="r:gz") as archive:
        for member in archive.getmembers():
            if member.isfile():
                path = PurePosixPath(member.name)
                files[str(PurePosixPath(*path.parts[1:]))] = archive.extractfile(member).read()
    return files


def _target(save_dir: Path, path: str) -> Path:
    """Return where a dataset file goes, refusing a path that leaves the dataset.

    Parameters
    ----------
    save_dir : Path
        Directory the dataset is placed in.
    path : str
        The file's path relative to the repository root.

    Returns
    -------
    Path
        The file's location under ``save_dir``.

    Raises
    ------
    ValueError
        If the path resolves outside the dataset directory, naming it.
    """
    dataset = (save_dir / REFERENCE_DATASET).resolve()
    target = (save_dir / path).resolve()
    if dataset not in target.parents:
        raise ValueError(f"The reference file {path!r} resolves outside {dataset}.")
    return target


def _verified_files(save_dir: Path, blobs: Dict[str, str], files: Dict[str, bytes]) -> Dict[Path, bytes]:
    """Check every listed dataset file against the archive and its blob SHA-1.

    Parameters
    ----------
    save_dir : Path
        Directory the dataset is placed in.
    blobs : dict of str to str
        Listed path to blob SHA-1.
    files : dict of str to bytes
        Archive path to content.

    Returns
    -------
    dict of Path to bytes
        Target location to content, for every listed file.

    Raises
    ------
    ValueError
        If a path leaves the dataset, if a listed file is missing from the
        archive, or if its content differs from its blob SHA-1, naming it.
    """
    verified = {}
    for path, sha in blobs.items():
        target = _target(save_dir, path)
        if path not in files:
            raise ValueError(f"The reference file {path!r} is listed at the commit but missing from its archive.")
        if _blob_sha(files[path]) != sha:
            raise ValueError(
                f"The reference file {path!r} does not match its blob SHA-1 {sha}; the download is corrupt."
            )
        verified[target] = files[path]
    return verified


def fetch_reference_analysis(
    save_dir: Path = Path("./data/AU_detection_MH_project"),
    commit: str = REFERENCE_COMMIT,
) -> Path:
    """
    Download the reference dataset of the publication's analysis code from GitHub.

    Places ``ds-au_detection_mh`` of AU_detection_MH_project, at ``commit``,
    under ``save_dir``. Every file is checked against the git blob SHA-1
    GitHub lists for it at that commit, and nothing is written unless all
    files pass. The rest of the repository is left out.

    Parameters
    ----------
    save_dir : Path
        Directory to place the dataset in. It must be empty or absent.
    commit : str
        Full commit SHA of the reference repository. The default is the
        commit the paper's results come from.

    Returns
    -------
    Path
        The dataset directory, ``save_dir / "ds-au_detection_mh"``.

    Raises
    ------
    ValueError
        If ``save_dir`` holds files, before any request is sent; if GitHub
        truncates the file listing; or if a dataset file leaves the dataset,
        is missing from the archive or fails its blob SHA-1, naming it.
    requests.HTTPError
        If GitHub answers a request with an error status.
    """
    save_dir = Path(save_dir)
    if save_dir.exists() and any(save_dir.iterdir()):
        raise ValueError(f"{save_dir} is not empty; the reference dataset needs an empty or absent directory.")
    verified = _verified_files(save_dir, _dataset_blobs(commit), _archive_files(commit))
    for target, content in verified.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    return save_dir / REFERENCE_DATASET


def reference_entities(animation: str) -> Tuple[str, Optional[str]]:
    """Return the BIDS task and variant of a reference animation name.

    Parameters
    ----------
    animation : str
        Animation name as the reference files use it, e.g. ``"AU12"``,
        ``"browsAU12"`` or ``"browsAll"``.

    Returns
    -------
    tuple
        ``(task, variant)``, e.g. ``("AU12", "brows")`` for ``"browsAU12"``
        and ``("AUall", "brows")`` for ``"browsAll"``, as the stimulus videos
        are named.

    Raises
    ------
    ValueError
        If the name is not an animation of the publication stimuli.
    """
    entities = parse_filename(f"Avatar_{animation}.avi")
    return entities["task"], entities["variant"]


def reference_animation(task: str, variant: Optional[str] = None) -> str:
    """Return the reference animation name of a BIDS task and variant.

    Parameters
    ----------
    task : str
        Task label, e.g. ``"AU12"`` or ``"AUall"``.
    variant : str or None, optional
        ``"brows"`` or ``None``.

    Returns
    -------
    str
        The name the reference files use, e.g. ``"browsAU12"``.
    """
    if variant == "brows":
        return "browsAll" if task == "AUall" else f"brows{task}"
    return task


def _clip_key(avatar: str, animation: str) -> Tuple[str, str, Optional[str]]:
    """Return the (subject, task, variant) key of a reference clip."""
    return (avatar, *reference_entities(animation))


def load_reference_matrices(
    reference_root: Path, source: str
) -> Dict[Tuple[str, str, Optional[str]], pd.DataFrame]:
    """
    Load the rig ground truth or one detector's predictions of every reference clip.

    Parameters
    ----------
    reference_root : Path
        The ``ds-au_detection_mh`` directory.
    source : {"rig", "openface", "afar", "pyfeat"}
        The rig ground truth, or the predictions of OpenFace 2.2.0 (divided
        by 5), AFAR or py-feat.

    Returns
    -------
    dict
        (subject, task, variant) to a DataFrame of 60 frames by the 11 AUs of
        ``NIZAMOGLU2026["aus"]``, columns ``AU01`` to ``AU23``.

    Raises
    ------
    ValueError
        If ``source`` is unknown, naming it.
    FileNotFoundError
        If ``sourcedata`` holds no matrix of the source, naming it.
    """
    if source not in REFERENCE_SOURCES:
        raise ValueError(f"Unknown reference source {source!r}; expected one of {sorted(REFERENCE_SOURCES)}.")
    infix, variable = REFERENCE_SOURCES[source]
    sourcedata = Path(reference_root) / "sourcedata"
    paths = sorted(sourcedata.glob(f"*_{infix}_anim_*.mat"))
    if not paths:
        raise FileNotFoundError(f"{sourcedata} holds no {source} matrix (*_{infix}_anim_*.mat).")
    return {
        _clip_key(*path.stem.split(f"_{infix}_anim_")): read_au_matrix(path, variable, NIZAMOGLU2026["aus"])
        for path in paths
    }


def load_reference_displacements(reference_root: Path) -> Dict[Tuple[str, str, Optional[str]], np.ndarray]:
    """
    Load the landmark displacement matrix of every reference clip.

    The files are read as labeled. Each holds 60 frames by 51 within-face
    landmarks, ordered as the reference's MATLAB script concatenates them:
    brows, eyes, nose, mouth.

    Parameters
    ----------
    reference_root : Path
        The ``ds-au_detection_mh`` directory.

    Returns
    -------
    dict
        (subject, task, variant) to a (60, 51) array.

    Raises
    ------
    FileNotFoundError
        If ``derivatives/landmark-displacement`` holds no matrix, naming it.
    """
    directory = Path(reference_root) / "derivatives" / "landmark-displacement"
    paths = sorted(directory.glob(f"*{_LANDMARK_SUFFIX}.csv"))
    if not paths:
        raise FileNotFoundError(f"{directory} holds no displacement matrix (*{_LANDMARK_SUFFIX}.csv).")
    return {
        _clip_key(*path.stem[: -len(_LANDMARK_SUFFIX)].split("_", 1)): pd.read_csv(path, header=None).to_numpy(
            dtype=float
        )
        for path in paths
    }


def _groundtruth_description() -> Dict:
    """Return the dataset_description.json of the ground-truth derivative."""
    return {
        "Name": "Rig ground truth of the publication stimuli",
        "BIDSVersion": "1.8.0",
        "DatasetType": "derivative",
        "GeneratedBy": [{"Name": "facet", "Description": "facet.data.reference.convert_reference_to_bids"}],
        "SourceDatasets": [
            {"URL": f"https://github.com/{REFERENCE_REPOSITORY}/tree/{REFERENCE_COMMIT}/{REFERENCE_DATASET}"}
        ],
    }


def _write_rig_table(out: Path, key: Tuple[str, str, Optional[str]], table: pd.DataFrame) -> None:
    """Write one clip's rig matrix and its sidecar under the ground-truth derivative.

    Parameters
    ----------
    out : Path
        The ``derivatives/groundtruth`` directory.
    key : tuple
        The clip's (subject, task, variant).
    table : pandas.DataFrame
        Frames by AUs.
    """
    subject, task, variant = key
    entities = {"subject": subject, "task": task, "recording": "video", "variant": variant}
    path = out / f"sub-{subject}" / "beh" / create_bids_filename(entities, suffix="desc-rig_beh", extension=".tsv")
    path.parent.mkdir(parents=True, exist_ok=True)
    table.rename_axis("frame_id").reset_index().to_csv(path, sep="\t", index=False)
    sidecar = {
        "Description": "Rig activation of each animated AU per frame, on 0-1, the ground truth of the stimulus.",
        "frame_id": {"Description": "Frame index, from 0."},
    }
    path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2))


def convert_reference_to_bids(reference_root: Path, bids_root: Path) -> int:
    """
    Write the rig ground truth of every reference clip into a BIDS dataset.

    Each clip becomes
    ``derivatives/groundtruth/sub-<subject>/beh/<stem>_desc-rig_beh.tsv``,
    where ``<stem>`` is the name of its stimulus video, such as
    ``sub-Pia_task-AU10_recording-video_variant-brows``. The table holds
    ``frame_id`` and one column per AU, on 0-1, with a JSON sidecar beside
    it. ``derivatives/groundtruth/dataset_description.json`` names the
    reference commit as the source.

    Parameters
    ----------
    reference_root : Path
        The ``ds-au_detection_mh`` directory.
    bids_root : Path
        The BIDS dataset to write into.

    Returns
    -------
    int
        The number of clips written.

    Raises
    ------
    ValueError
        If ``bids_root`` holds no ``dataset_description.json``, or if its
        ``derivatives/groundtruth`` already holds tables, naming the
        directory.
    FileNotFoundError
        If the reference holds no rig matrix.
    """
    bids_root = Path(bids_root)
    if not (bids_root / "dataset_description.json").is_file():
        raise ValueError(f"{bids_root} holds no dataset_description.json; a BIDS dataset needs one.")
    out = bids_root / "derivatives" / "groundtruth"
    if any(out.glob("sub-*/beh/*.tsv")):
        raise ValueError(f"{out} already holds ground-truth tables; remove them to convert again.")
    matrices = load_reference_matrices(reference_root, "rig")
    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset_description.json").write_text(json.dumps(_groundtruth_description(), indent=2))
    for key, table in matrices.items():
        _write_rig_table(out, key, table)
    return len(matrices)
