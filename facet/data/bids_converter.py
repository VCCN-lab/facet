"""
BIDS (Brain Imaging Data Structure) conversion of face-video datasets.

The layout written, with the session level present only when a session is
given::

    dataset/
    ├── dataset_description.json
    ├── participants.tsv
    ├── participants.json
    └── sub-<label>/
        └── [ses-<session>/]
            └── beh/
                ├── sub-<label>[_ses-<session>]_task-<task>_recording-<recording>_beh.avi
                └── sub-<label>[_ses-<session>]_task-<task>_recording-<recording>_beh.json
"""

import csv
import json
import logging
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union
import shutil
import re

logger = logging.getLogger(__name__)


def is_bids_directory(path: Path) -> bool:
    """
    Check whether a directory is a BIDS-like dataset.

    A directory is considered BIDS-like if it exists and contains
    a dataset_description.json file.

    Parameters
    ----------
    path : Path
        Directory path to check.

    Returns
    -------
    bool
        True if path is a BIDS-like directory.
    """
    path = Path(path)
    return path.is_dir() and (path / "dataset_description.json").is_file()


class BIDSConverter:
    """
    Convert a directory of face videos to a BIDS dataset.

    :meth:`convert` reads the BIDS entities of each video from its filename,
    with a parser from :data:`FILENAME_PARSERS` or a function passed in.
    """

    def __init__(self, dataset_name: str = "AU Dataset", bids_version: str = "1.8.0", parser: str = "publication"):
        """
        Initialize BIDS converter.

        Parameters
        ----------
        dataset_name : str
            Name of the dataset.
        bids_version : str
            BIDSVersion written to ``dataset_description.json``.
        parser : str
            Name of the filename parser :meth:`convert` uses when it is given
            no ``filename_parser``; one of :data:`FILENAME_PARSERS`.

        Raises
        ------
        ValueError
            If ``parser`` is not one of :data:`FILENAME_PARSERS`.
        """
        if parser not in FILENAME_PARSERS:
            raise ValueError(f"Unknown filename parser {parser!r}; use one of {', '.join(FILENAME_PARSERS)}.")
        self.dataset_name = dataset_name
        self.bids_version = bids_version
        self.parser = parser

    def convert(
        self,
        source_dir: Path,
        bids_root: Path,
        session: str = "01",
        filename_parser: Optional[Callable] = None,
        overwrite: bool = False,
    ) -> Path:
        """
        Convert a directory of videos to a BIDS dataset.

        Parameters
        ----------
        source_dir : Path
            Directory holding the source videos.
        bids_root : Path
            Output BIDS dataset directory.
        session : str
            Session label.
        filename_parser : callable or None
            Function mapping a filename to its BIDS entities; None uses the
            parser named by ``parser``.
        overwrite : bool
            Write into ``bids_root`` even if it exists; existing files there
            are kept unless a converted file replaces them.

        Returns
        -------
        Path
            Root of the BIDS dataset.

        Raises
        ------
        ValueError
            If ``bids_root`` exists and ``overwrite`` is False.
        """
        source_dir = Path(source_dir)
        bids_root = Path(bids_root)

        if bids_root.exists() and not overwrite:
            raise ValueError(f"BIDS directory already exists: {bids_root}. Set overwrite=True to write into it.")

        if filename_parser is None:
            filename_parser = FILENAME_PARSERS[self.parser]

        return convert_to_bids(
            source_dir=source_dir,
            bids_root=bids_root,
            session=session,
            dataset_name=self.dataset_name,
            filename_parser=filename_parser,
            bids_version=self.bids_version,
        )


def parse_filename(filename: str) -> Dict[str, str]:
    """
    Parse a publication clip filename into BIDS entities.

    The whole stem must match ``<Subject>_[brows]AU<number>`` or
    ``<Subject>_browsAll``.

    Parameters
    ----------
    filename : str
        Filename of the clip.

    Returns
    -------
    dict
        ``subject``, ``task``, ``variant`` and ``recording``.

    Raises
    ------
    ValueError
        If the stem of ``filename`` matches neither publication naming
        pattern in full, naming the file.

    Examples
    --------
    >>> parse_filename("Pia_AU01.avi")
    {'subject': 'Pia', 'task': 'AU01', 'variant': None, 'recording': 'video'}
    >>> parse_filename("Garry_browsAU14.avi")
    {'subject': 'Garry', 'task': 'AU14', 'variant': 'brows', 'recording': 'video'}
    """
    stem = Path(filename).stem

    # Pattern: Subject_[variant]AUxx
    match = re.fullmatch(r"([A-Za-z]+)_(?:(brows))?AU(\d+)", stem)

    if match:
        subject = match.group(1)
        variant = match.group(2)  # 'brows' or None
        au_number = match.group(3)

        return {"subject": subject, "task": f"AU{au_number}", "variant": variant, "recording": "video"}

    # Pattern: Subject_browsAll
    match = re.fullmatch(r"([A-Za-z]+)_browsAll", stem)
    if match:
        return {"subject": match.group(1), "task": "AUall", "variant": "brows", "recording": "video"}

    raise ValueError(f"Could not parse filename: {filename}")


# Filename parsers BIDSConverter can name with its ``parser`` argument.
FILENAME_PARSERS = {"publication": parse_filename}


def create_bids_filename(entities: Dict[str, str], suffix: str = "beh", extension: str = ".avi") -> str:
    """
    Build a BIDS filename from entities.

    Parameters
    ----------
    entities : dict
        BIDS entities (subject, session, task, etc.).
    suffix : str
        BIDS suffix (beh, events, etc.).
    extension : str
        File extension.

    Returns
    -------
    str
        BIDS filename.
    """
    parts = []

    # Entities in BIDS order
    if "subject" in entities:
        parts.append(f"sub-{entities['subject']}")

    if entities.get("session"):
        parts.append(f"ses-{entities['session']}")

    if "task" in entities:
        parts.append(f"task-{entities['task']}")

    if "recording" in entities:
        parts.append(f"recording-{entities['recording']}")

    # Optional variant
    if entities.get("variant"):
        parts.append(f"variant-{entities['variant']}")

    parts.append(suffix)

    return "_".join(parts) + extension


def create_dataset_description(
    bids_root: Path, dataset_name: str = "FACET Publication Stimuli", bids_version: str = "1.8.0"
) -> None:
    """
    Write ``dataset_description.json``.

    Parameters
    ----------
    bids_root : Path
        BIDS dataset root directory.
    dataset_name : str
        Name of the dataset.
    bids_version : str, optional
        BIDSVersion recorded (default ``"1.8.0"``).
    """
    description = {
        "Name": dataset_name,
        "BIDSVersion": bids_version,
        "DatasetType": "raw",
        "License": "CC-BY-4.0",
        "Authors": ["VCCN Lab"],
        "Acknowledgements": "Stimuli from FACET publication",
        "HowToAcknowledge": "Please cite the FACET publication",
        "Funding": [],
        "EthicsApprovals": [],
        "ReferencesAndLinks": [
            "https://doi.org/10.31234/osf.io/jpa6v_v2",
            "https://doi.org/10.5281/zenodo.23536556",
            "https://github.com/VCCN-lab/facet",
        ],
        "DatasetDOI": "",
    }

    desc_file = bids_root / "dataset_description.json"
    with open(desc_file, "w") as f:
        json.dump(description, f, indent=2)

    logger.info(f"Created: {desc_file}")


def create_participants_file(bids_root: Path, subjects: List[str]) -> None:
    """
    Create or extend participants.tsv and participants.json.

    Without a participants.tsv, the table written lists the subjects,
    sorted. An existing table keeps every row and column; subjects missing
    from it are appended, sorted, with ``n/a`` in the other columns. An
    existing participants.json is left unchanged.

    Parameters
    ----------
    bids_root : Path
        BIDS dataset root directory.
    subjects : list of str
        Subject labels, without the ``sub-`` prefix.
    """
    participants_tsv = bids_root / "participants.tsv"
    header, rows = _read_participants(participants_tsv)
    listed = {row[0] for row in rows}
    for subject in sorted(subjects):
        if f"sub-{subject}" not in listed:
            rows.append([f"sub-{subject}"] + ["n/a"] * (len(header) - 1))

    with open(participants_tsv, "w", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    logger.info(f"Wrote {len(rows)} participants to: {participants_tsv}")

    participants_json = bids_root / "participants.json"
    if not participants_json.exists():
        columns = {"participant_id": {"Description": "Participant identifier"}}
        with open(participants_json, "w") as f:
            json.dump(columns, f, indent=2)
        logger.info(f"Created: {participants_json}")


def _read_participants(participants_tsv: Path):
    """Read an existing participants table, or start an empty one.

    Parameters
    ----------
    participants_tsv : Path
        Path to participants.tsv, which need not exist.

    Returns
    -------
    tuple
        The header as a list of column names, and the rows as lists of
        values. An absent file gives ``["participant_id"]`` and no rows.
    """
    if not participants_tsv.exists():
        return ["participant_id"], []
    with open(participants_tsv, newline="") as f:
        table = [row for row in csv.reader(f, delimiter="\t") if row]
    return table[0], table[1:]


def video_frame_rate(video_path: Path) -> Union[float, str]:
    """Read a video's frame rate.

    Parameters
    ----------
    video_path : Path
        Video to open with OpenCV.

    Returns
    -------
    float or str
        Frames per second, or ``"n/a"`` when OpenCV reports none.

    Warns
    -----
    UserWarning
        When the frame rate cannot be read.
    """
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    fps = capture.get(cv2.CAP_PROP_FPS) if capture.isOpened() else 0.0
    capture.release()
    if fps > 0:
        return float(fps)
    warnings.warn(
        f"Could not read the frame rate of {video_path}; SamplingFrequency is recorded as n/a.", UserWarning
    )
    return "n/a"


def _task_description(task: str) -> str:
    """Describe a recording's task; only an ``AU<n>`` task is called an action unit.

    Parameters
    ----------
    task : str
        The BIDS task label.

    Returns
    -------
    str
        The sidecar's ``TaskDescription``.
    """
    if task.startswith("AU"):
        return f"Facial expression with Action Unit {task}"
    return f"Facial expression '{task}'"


def create_sidecar_json(
    output_path: Path,
    entities: Dict[str, str],
    original_filename: str,
    sampling_frequency: Union[float, str] = "n/a",
) -> None:
    """
    Write the sidecar JSON of a behavioral video.

    Parameters
    ----------
    output_path : Path
        JSON file to write.
    entities : dict
        BIDS entities.
    original_filename : str
        Source filename, recorded as ``SourceFilename``.
    sampling_frequency : float or str, optional
        Frame rate of the video, as :func:`video_frame_rate` reads it, or
        ``"n/a"`` (the default) when it is unknown.

    Raises
    ------
    ValueError
        If ``entities`` holds no ``task``; nothing is written.
    """
    if not entities.get("task"):
        raise ValueError(
            f"The entities of {original_filename} hold no task, so its recording cannot be described."
        )
    task = entities["task"]
    sidecar = {
        "TaskName": task,
        "TaskDescription": _task_description(task),
        "Manufacturer": "n/a",
        "SamplingFrequency": sampling_frequency,
        "RecordingDuration": "n/a",
        "RecordingType": "video",
        "Modality": "behavioral",
        "SourceFilename": original_filename,
        "Notes": "",
    }

    if entities.get("variant") == "brows":
        sidecar["Notes"] = "Variant with eyebrow movement"

    with open(output_path, "w") as f:
        json.dump(sidecar, f, indent=2)


def _source_videos(source_dir):
    """Return the video files directly inside a directory.

    Parameters
    ----------
    source_dir : Path
        Directory holding the source videos.

    Returns
    -------
    list of Path
        Files with an extension in
        :data:`~facet.au_detection.bids_processing.VIDEO_EXTENSIONS`, sorted.
    """
    from facet.au_detection.bids_processing import VIDEO_EXTENSIONS

    return sorted(path for ext in VIDEO_EXTENSIONS for path in source_dir.glob(f"*{ext}"))


def _plan_video_targets(videos, bids_root, session, filename_parser):
    """Map each source video to its BIDS entities and destination basename.

    Parameters
    ----------
    videos : list of Path
        Source video files.
    bids_root : Path
        Root directory of the output BIDS dataset.
    session : str or None
        Session label, or None to omit the session level.
    filename_parser : callable
        Function mapping a filename to a dict of BIDS entities that
        includes ``'subject'``.

    Returns
    -------
    list of tuple
        ``(video, entities, beh_dir, basename)`` per video, where the
        destination video is ``beh_dir / (basename + video.suffix)``.

    Raises
    ------
    ValueError
        If two videos map to the same BIDS name, naming both.
    """
    planned, targets = [], {}
    for video in videos:
        entities = filename_parser(video.name)
        if session:
            entities["session"] = session
        beh_dir = bids_root / f"sub-{entities['subject']}"
        beh_dir = (beh_dir / f"ses-{session}" if session else beh_dir) / "beh"
        basename = create_bids_filename(entities, suffix="beh", extension="")
        target = beh_dir / basename
        if target in targets:
            raise ValueError(
                f"{targets[target].name} and {video.name} both map to the BIDS name {basename}, so one "
                f"would overwrite the other. Rename one of them, or pass a filename_parser that tells them apart."
            )
        targets[target] = video
        planned.append((video, entities, beh_dir, basename))
    return planned


def _convert_video_files(source_dir, bids_root, session, filename_parser):
    """Copy video files into BIDS structure and create sidecar JSONs.

    Every source video is mapped to its BIDS name before any file is
    written.

    Parameters
    ----------
    source_dir : Path
        Directory containing the original video files.
    bids_root : Path
        Root directory of the output BIDS dataset.
    session : str or None
        Session label (e.g. ``'01'``). If ``None``, the session level
        is omitted from the BIDS hierarchy.
    filename_parser : callable
        Function mapping a filename to a dict of BIDS entities that
        includes ``'subject'``.

    Returns
    -------
    tuple of (set of str, list of Path)
        The subject labels found and the BIDS video files written.

    Raises
    ------
    ValueError
        If two videos map to the same BIDS name, naming both; nothing is
        written then.
    """
    planned = _plan_video_targets(_source_videos(source_dir), bids_root, session, filename_parser)
    subjects = set()
    converted_files = []

    for video_file, entities, beh_dir, bids_basename in planned:
        subjects.add(entities["subject"])
        beh_dir.mkdir(parents=True, exist_ok=True)

        video_output = beh_dir / f"{bids_basename}{video_file.suffix}"
        shutil.copy2(video_file, video_output)
        converted_files.append(video_output)
        logger.info(f"Converted: {video_file.name}")
        logger.info(f"       -> {video_output.relative_to(bids_root)}")

        json_output = beh_dir / f"{bids_basename}.json"
        create_sidecar_json(json_output, entities, video_file.name, video_frame_rate(video_file))
        logger.info(f"       -> {json_output.relative_to(bids_root)}")

    return subjects, converted_files


def _finalize_bids_metadata(bids_root, subjects, dataset_name, existing_bids, bids_version="1.8.0"):
    """Create or update BIDS metadata files (description, participants, README).

    Parameters
    ----------
    bids_root : Path
        Root directory of the BIDS dataset.
    subjects : set of str
        Subject labels to list in ``participants.tsv``.
    dataset_name : str
        Name written to ``dataset_description.json`` when ``existing_bids``
        is False.
    existing_bids : bool
        If ``True``, only the participants file is extended; if
        ``False``, ``dataset_description.json``, ``participants.tsv``
        and a ``README`` are created.
    bids_version : str, optional
        BIDSVersion written when ``existing_bids`` is False (default
        ``"1.8.0"``).

    Returns
    -------
    None
    """
    if existing_bids:
        create_participants_file(bids_root, subjects)
        logger.info("Updated participants metadata")
    else:
        create_dataset_description(bids_root, dataset_name, bids_version)
        create_participants_file(bids_root, subjects)

        readme = bids_root / "README"
        readme.write_text(
            f"{dataset_name}\n\n"
            "This dataset contains facial expression videos organized in BIDS format.\n"
            "Each video shows a specific Action Unit (AU) expression.\n\n"
            "For more information, see:\n"
            "- https://doi.org/10.31234/osf.io/jpa6v_v2\n"
            "- https://doi.org/10.5281/zenodo.23536556\n"
            "- https://github.com/VCCN-lab/facet\n"
        )
        logger.info(f"Created: {readme}")


def convert_to_bids(
    source_dir: Path,
    bids_root: Path,
    session: str = None,
    dataset_name: str = "AU Dataset",
    filename_parser: Optional[Callable] = None,
    bids_version: str = "1.8.0",
) -> Path:
    """
    Convert a directory of videos to BIDS, or add them to an existing BIDS dataset.

    The videos are the files in ``source_dir`` with an extension in
    :data:`~facet.au_detection.bids_processing.VIDEO_EXTENSIONS`.

    Parameters
    ----------
    source_dir : Path
        Directory holding the source videos.
    bids_root : Path
        Output BIDS dataset directory.
    session : str or None
        Session label; None omits the session level.
    dataset_name : str
        Name written to ``dataset_description.json``; ignored for an
        existing dataset.
    filename_parser : callable or None
        Function mapping a filename to its BIDS entities; None uses
        :func:`parse_filename`.
    bids_version : str, optional
        BIDSVersion written to ``dataset_description.json`` when
        ``bids_root`` holds no dataset (default ``"1.8.0"``).

    Returns
    -------
    Path
        Root of the BIDS dataset.

    Raises
    ------
    ValueError
        If ``source_dir`` holds no video file, if ``filename_parser`` cannot
        parse a video's name, or if two videos map to the same BIDS name,
        naming both. In the last case no video is written.
    """
    source_dir = Path(source_dir)
    bids_root = Path(bids_root)
    existing_bids = is_bids_directory(bids_root)

    if filename_parser is None:
        filename_parser = parse_filename

    if existing_bids:
        logger.info("Adding data to existing BIDS directory")
    else:
        logger.info("Converting to BIDS format")
    logger.info(f"Source: {source_dir}")
    logger.info(f"BIDS root: {bids_root}")
    logger.info(f"Session: {session or 'None (no session level)'}")

    bids_root.mkdir(parents=True, exist_ok=True)

    subjects, converted_files = _convert_video_files(
        source_dir,
        bids_root,
        session,
        filename_parser,
    )

    if not converted_files:
        raise ValueError(f"No video files found in {source_dir}.")

    _finalize_bids_metadata(bids_root, subjects, dataset_name, existing_bids, bids_version)

    logger.info("BIDS conversion complete")
    logger.info(f"Dataset: {bids_root}")
    logger.info(f"Subjects: {len(subjects)}")
    logger.info(f"Files: {len(converted_files)} videos + metadata")

    return bids_root


def create_bids_project(
    project_root: Path,
    name: str,
    description: str = "",
    license: str = "CC-BY-4.0",
    authors: List[str] = None,
    funding: List[str] = None,
    ethics_approvals: List[str] = None,
    references: List[str] = None,
    doi: str = "",
    bids_version: str = "1.8.0",
) -> Path:
    """
    Create a BIDS-like project directory with metadata files.

    The directory holds::

        project_root/
            dataset_description.json
            README
            derivatives/
            sourcedata/
            stimuli/

    Parameters
    ----------
    project_root : Path
        Project directory to create; it must not exist.
    name : str
        Dataset name, written to ``dataset_description.json`` and the README.
    description : str
        Short description of the dataset.
    license : str
        License identifier, such as 'CC-BY-4.0' or 'MIT'.
    authors : list of str or None
        Author names.
    funding : list of str or None
        Funding sources.
    ethics_approvals : list of str or None
        Ethics approval identifiers.
    references : list of str or None
        Reference URLs or citations.
    doi : str
        DOI of the dataset.
    bids_version : str
        BIDS specification version.

    Returns
    -------
    Path
        The project root.

    Raises
    ------
    ValueError
        If ``project_root`` exists.
    """
    project_root = Path(project_root)

    if project_root.exists():
        raise ValueError(
            f"Project directory already exists: {project_root}. "
            "Choose a different path or remove the existing directory."
        )

    project_root.mkdir(parents=True)
    (project_root / "derivatives").mkdir()
    (project_root / "sourcedata").mkdir()
    (project_root / "stimuli").mkdir()

    dataset_description = {
        "Name": name,
        "BIDSVersion": bids_version,
        "DatasetType": "raw",
        "License": license,
        "Description": description,
        "Authors": authors if authors is not None else [],
        "Funding": funding if funding is not None else [],
        "EthicsApprovals": ethics_approvals if ethics_approvals is not None else [],
        "ReferencesAndLinks": references if references is not None else [],
        "DatasetDOI": doi,
    }

    desc_path = project_root / "dataset_description.json"
    with open(desc_path, "w") as f:
        json.dump(dataset_description, f, indent=2)

    readme_path = project_root / "README"
    readme_lines = [name]
    if description:
        readme_lines.append("")
        readme_lines.append(description)
    readme_path.write_text("\n".join(readme_lines) + "\n")

    return project_root


def _to_camel_case(name: str) -> str:
    """Join a delimited name into a single alphanumeric BIDS label.

    Words are delimited by any run of non-alphanumeric characters, so
    underscores, hyphens, whitespace and punctuation all separate words.
    The first word keeps its case; each later word has its first character
    upper-cased and the rest left alone, so acronyms survive.

    Examples::

        'agree_pure'               -> 'agreePure'
        'thinking_problem-solving' -> 'thinkingProblemSolving'
        'brows all'                -> 'browsAll'
        'AU01'                     -> 'AU01'
        'brows_AU10'               -> 'browsAU10'

    Parameters
    ----------
    name : str
        Directory name to convert.

    Returns
    -------
    str
        Alphanumeric label suitable for a BIDS ``sub`` or ``task`` entity.

    Raises
    ------
    ValueError
        If ``name`` holds no alphanumeric characters, since no valid BIDS
        label can be formed from it.
    """
    parts = [p for p in re.split(r"[^A-Za-z0-9]+", name) if p]
    if not parts:
        raise ValueError(f"Cannot build a BIDS label from {name!r}: it contains no alphanumeric characters.")
    return parts[0] + "".join(p[0].upper() + p[1:] for p in parts[1:])


def _place_video(video: Path, dest: Path, symlink: bool) -> None:
    """Put one source video at its BIDS destination.

    Parameters
    ----------
    video : Path
        Source video file.
    dest : Path
        Destination path inside the BIDS dataset.
    symlink : bool
        If True create a symlink to the resolved source, otherwise copy.
    """
    if symlink:
        dest.symlink_to(video.resolve())
    else:
        shutil.copy2(video, dest)


def _convert_expression_dir(expression_dir, beh_dir, subject, extensions, symlink):
    """Convert one expression directory into a BIDS recording.

    Parameters
    ----------
    expression_dir : Path
        Directory holding the expression's video.
    beh_dir : Path
        Destination ``beh`` directory for the subject.
    subject : str
        Subject label, without the ``sub-`` prefix.
    extensions : tuple of str
        Recognized video file extensions.
    symlink : bool
        If True link to the source video, otherwise copy it.

    Returns
    -------
    bool
        True if a video was placed; False if the directory held no video or
        the destination already existed.
    """
    video = _find_video(expression_dir, extensions)
    if video is None:
        warnings.warn(f"No video found in {expression_dir}; skipping it.")
        return False

    entities = {
        "subject": subject,
        "task": _to_camel_case(expression_dir.name),
        "recording": "video",
    }
    bids_basename = create_bids_filename(entities, suffix="beh", extension="")
    dest = beh_dir / f"{bids_basename}{video.suffix}"

    if dest.exists() or dest.is_symlink():
        return False

    _place_video(video, dest, symlink)
    create_sidecar_json(beh_dir / f"{bids_basename}.json", entities, video.name, video_frame_rate(video))
    return True


def _convert_subject_tree(subject_dir, subject, bids_root, extensions, symlink):
    """Convert every expression directory of one subject.

    Parameters
    ----------
    subject_dir : Path
        Directory holding the subject's expression subdirectories.
    subject : str
        The subject's BIDS label, without the ``sub-`` prefix.
    bids_root : Path
        Root of the output BIDS dataset.
    extensions : tuple of str
        Recognized video file extensions.
    symlink : bool
        If True link to the source videos, otherwise copy them.

    Returns
    -------
    tuple of int
        ``(placed, passed_over)`` counts for this subject.
    """
    beh_dir = bids_root / f"sub-{subject}" / "beh"
    beh_dir.mkdir(parents=True, exist_ok=True)

    placed = 0
    passed_over = 0
    for expression_dir in sorted(subject_dir.iterdir()):
        if not expression_dir.is_dir():
            continue
        if _convert_expression_dir(expression_dir, beh_dir, subject, extensions, symlink):
            placed += 1
        else:
            passed_over += 1

    return placed, passed_over


def convert_directory_to_bids(
    source_dir: Path,
    bids_root: Path,
    dataset_name: str = "AU Dataset",
    description: str = "",
    symlink: bool = True,
) -> Path:
    """Convert a subject/expression/video directory tree to BIDS.

    Expects the following layout::

        source_dir/
        ├── subject_a/
        │   ├── expression_one/
        │   │   └── video_file.avi   (or .mp4, .mov, .mkv, .webm)
        │   ├── expression_two/
        │   │   └── video_file.mp4

    Each first-level subdirectory is a **subject** and each second-level
    subdirectory an **expression**. The subject directory's name in
    camelCase becomes the BIDS subject label, so ``subject_a`` becomes
    ``subjectA``, and the expression directory's name in camelCase the BIDS
    task label. The first video in each expression directory is used; files
    with ``_30fps`` in their name are skipped. Subject and task labels are
    checked for every directory before anything is written.

    When ``bids_root`` holds a ``dataset_description.json``, the videos are
    added to that dataset; otherwise :func:`create_bids_project` creates it.

    Parameters
    ----------
    source_dir : Path
        Root of the subject/expression/video tree.
    bids_root : Path
        Output BIDS dataset directory.
    dataset_name : str
        Name written to ``dataset_description.json``.
    description : str
        Short dataset description.
    symlink : bool
        If True create symlinks to source videos, otherwise copy.

    Returns
    -------
    Path
        Path to the BIDS dataset root.

    Raises
    ------
    ValueError
        If ``source_dir`` does not exist, holds no subject directories,
        holds no recognized video in any expression directory, holds two
        subject directories whose names give the same subject label, or a
        subject holds two expression directories with a video whose names
        give the same task label, naming both directories. Nothing is
        written in these cases.

    Warns
    -----
    UserWarning
        For each expression directory that holds no video; it is skipped.
    """
    from facet.au_detection.bids_processing import VIDEO_EXTENSIONS

    source_dir = Path(source_dir)
    bids_root = Path(bids_root)

    if not source_dir.is_dir():
        raise ValueError(f"Source directory does not exist: {source_dir}")

    subject_dirs = _subject_dirs_with_videos(source_dir, VIDEO_EXTENSIONS)
    labels = _subject_labels(subject_dirs)
    for subject_dir in subject_dirs:
        _task_labels(subject_dir, VIDEO_EXTENSIONS)
    if not is_bids_directory(bids_root):
        create_bids_project(project_root=bids_root, name=dataset_name, description=description)

    subjects = list(labels.values())
    linked = 0
    skipped = 0

    for subject_dir, subject in labels.items():
        placed, passed_over = _convert_subject_tree(subject_dir, subject, bids_root, VIDEO_EXTENSIONS, symlink)
        linked += placed
        skipped += passed_over

    create_participants_file(bids_root, subjects)

    logger.info(f"Converted {linked} videos into the BIDS dataset at {bids_root}")
    if skipped:
        logger.info(f"Skipped {skipped} expression directories: destination exists or no video found")
    logger.info(f"Subjects: {len(subjects)}")

    return bids_root


def _subject_labels(subject_dirs: List[Path]) -> Dict[Path, str]:
    """Return the BIDS subject label of each subject directory.

    Parameters
    ----------
    subject_dirs : list of Path
        Subject directories of a source tree.

    Returns
    -------
    dict
        Each directory mapped to its name in camelCase, as
        :func:`_to_camel_case` forms it.

    Raises
    ------
    ValueError
        If two directories give the same label, naming both, or a name holds
        no alphanumeric character.
    """
    return _unique_labels(subject_dirs, "Subject", "subject")


def _task_labels(subject_dir: Path, extensions: tuple) -> Dict[Path, str]:
    """Return the BIDS task label of each expression directory of a subject that holds a video.

    Parameters
    ----------
    subject_dir : Path
        Subject directory of a source tree.
    extensions : tuple of str
        Recognized video file extensions.

    Returns
    -------
    dict
        Each expression directory that holds a recognized video mapped to
        its name in camelCase, as :func:`_to_camel_case` forms it.

    Raises
    ------
    ValueError
        If two of these directories give the same label, naming both and
        the subject directory, or a name holds no alphanumeric character.
    """
    expression_dirs = [
        path for path in sorted(subject_dir.iterdir()) if path.is_dir() and _find_video(path, extensions)
    ]
    return _unique_labels(expression_dirs, "Expression", "task", f" in {subject_dir.name!r}")


def _unique_labels(directories: List[Path], kind: str, entity: str, where: str = "") -> Dict[Path, str]:
    """Map each directory to its camelCase name, refusing two directories with one label.

    Parameters
    ----------
    directories : list of Path
        Directories whose names give the labels.
    kind : str
        Kind of the directories in an error message, such as ``"Subject"``.
    entity : str
        BIDS entity the labels are for, such as ``"subject"`` or ``"task"``.
    where : str, optional
        Text placed after the two directory names in an error message, such
        as ``" in 'Cooper'"``. Default is no text.

    Returns
    -------
    dict
        Each directory mapped to its name in camelCase.

    Raises
    ------
    ValueError
        If two directories give the same label, naming both, or a name holds
        no alphanumeric character.
    """
    labels, owners = {}, {}
    for directory in directories:
        label = _to_camel_case(directory.name)
        if label in owners:
            raise ValueError(
                f"{kind} directories {owners[label].name!r} and {directory.name!r}{where} both give the "
                f"{entity} label {label!r}. Rename one of them."
            )
        owners[label] = directory
        labels[directory] = label
    return labels


def _subject_dirs_with_videos(source_dir: Path, extensions: tuple) -> List[Path]:
    """Return the subject directories of a source tree, checking that the tree holds a video.

    Parameters
    ----------
    source_dir : Path
        Root of the subject/expression/video tree.
    extensions : tuple of str
        Recognized video file extensions.

    Returns
    -------
    list of Path
        The first-level subdirectories of ``source_dir``, sorted.

    Raises
    ------
    ValueError
        If ``source_dir`` holds no subject directory, or none of their
        expression directories holds a recognized video.
    """
    subject_dirs = [path for path in sorted(source_dir.iterdir()) if path.is_dir()]
    if not subject_dirs:
        raise ValueError(
            f"{source_dir} holds no subject directories. The expected layout is "
            f"subject/expression/video; a flat directory of videos has no subject level."
        )
    expression_dirs = [path for subject in subject_dirs for path in subject.iterdir() if path.is_dir()]
    if not any(_find_video(path, extensions) for path in expression_dirs):
        raise ValueError(
            f"Found {len(subject_dirs)} subject directories under {source_dir} "
            f"but no video in any of their expression directories. "
            f"Recognized extensions are {', '.join(extensions)}."
        )
    return subject_dirs


def _find_video(directory: Path, extensions: tuple) -> Optional[Path]:
    """Find the first video file in *directory*, skipping known variants.

    Parameters
    ----------
    directory : Path
        Directory to search (non-recursive).
    extensions : tuple
        Allowed video extensions, such as ``('.avi', '.mp4')``.

    Returns
    -------
    Path or None
        Path to the video file, or None if none found.
    """
    for ext in extensions:
        for path in sorted(directory.glob(f"*{ext}")):
            if "_30fps" in path.stem:
                continue
            return path
    return None
