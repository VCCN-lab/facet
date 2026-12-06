"""Command-line interface for facet."""

import argparse
import json
import logging
import re
import sys
import warnings
from importlib.metadata import version as _pkg_version
from pathlib import Path

import numpy as np
import pandas as pd

DETECTOR_NAMES = ["openface2", "openface3", "pyafar", "pyfeat", "afar_matlab"]

# Flags only py-feat reads, by their argparse destination.
PYFEAT_ONLY_FLAGS = {"num_workers": "--num-workers", "output_size": "--output-size", "face_model": "--face-model"}


def _add_common_detect_args(parser: argparse.ArgumentParser) -> None:
    """Add ``--detector`` and ``--output`` to a detection subcommand.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The detection subcommand the arguments are added to.
    """
    parser.add_argument(
        "--detector",
        choices=DETECTOR_NAMES,
        default="openface2",
        metavar="NAME",
        help="Detector to run: openface2, openface3, pyafar, pyfeat or afar_matlab (default: openface2)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        metavar="PATH",
        help="File to write the results to: .csv, .json, .h5, .hdf5 or .mat (default: no file)",
    )


def _add_performance_args(parser: argparse.ArgumentParser) -> None:
    """Add ``--batch-size``, ``--num-workers``, ``--device``, ``--output-size`` and ``--face-model``.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The detection subcommand the arguments are added to.
    """
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        metavar="N",
        help="Frames per batch; read by py-feat and PyAFAR (default: 32, or 100 for PyAFAR)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        metavar="N",
        help="Data-loading workers for frame decoding; py-feat only (default: 4)",
    )
    parser.add_argument(
        "--device",
        default=None,
        metavar="DEV",
        choices=["cuda", "cpu", "mps"],
        help=(
            "Compute device: cuda, cpu or mps; read by py-feat, OpenFace 3.0 and PyAFAR, "
            "ignored by OpenFace 2.x (default: cuda)"
        ),
    )
    parser.add_argument(
        "--output-size",
        type=int,
        default=None,
        metavar="PX",
        help="Size in pixels frames are rescaled to before detection; py-feat only (default: 700). "
        "Smaller sizes such as 400 run faster and less accurately",
    )
    parser.add_argument(
        "--face-model",
        default=None,
        metavar="MODEL",
        choices=["retinaface", "faceboxes", "mtcnn", "img2pose"],
        help="Face detection model; py-feat only (default: retinaface). "
        "faceboxes runs faster, retinaface more accurately",
    )


def _add_afar_toolbox_arg(parser: argparse.ArgumentParser) -> None:
    """Add ``--afar-toolbox``, the AFAR toolbox directory the afar_matlab detector runs.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The detection subcommand the argument is added to.
    """
    parser.add_argument(
        "--afar-toolbox",
        default=None,
        metavar="DIR",
        help="Directory of the AFAR MATLAB toolbox; afar_matlab only, which needs it",
    )


def _build_video_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the 'detect video' subcommand, which runs ``_run_detect_video``.

    Parameters
    ----------
    subparsers : argparse._SubParsersAction
        The subcommand group the parser is added to.
    """
    parser = subparsers.add_parser("video", help="Detect AUs in a video")
    parser.add_argument("video", type=Path, metavar="VIDEO", help="Video file to process")
    _add_common_detect_args(parser)
    parser.add_argument(
        "--start-frame",
        type=int,
        default=0,
        metavar="N",
        help="First frame to process (default: 0)",
    )
    parser.add_argument(
        "--end-frame",
        type=int,
        default=None,
        metavar="N",
        help="Frame to stop before (default: read to the last frame)",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        metavar="N",
        help="Process every Nth frame (default: 1)",
    )
    _add_performance_args(parser)
    _add_afar_toolbox_arg(parser)
    parser.set_defaults(func=_run_detect_video)


def _build_images_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the 'detect images' subcommand, which runs ``_run_detect_images``.

    Parameters
    ----------
    subparsers : argparse._SubParsersAction
        The subcommand group the parser is added to.
    """
    parser = subparsers.add_parser("images", help="Detect AUs in images")
    parser.add_argument(
        "images",
        type=Path,
        nargs="+",
        metavar="IMAGE",
        help="Image files to process",
    )
    _add_common_detect_args(parser)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        metavar="N",
        help="Images per batch (default: all images in one batch)",
    )
    _add_afar_toolbox_arg(parser)
    parser.set_defaults(func=_run_detect_images)


def _build_dataset_download_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the 'dataset download' subcommand, which runs ``_run_dataset_download``.

    Parameters
    ----------
    subparsers : argparse._SubParsersAction
        The subcommand group the parser is added to.
    """
    parser = subparsers.add_parser("download", help="Download publication stimuli from Zenodo")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        metavar="DIR",
        help="Empty or absent directory to download into (default: ./data/ds-facet, "
        "or ./data/publication_stimuli with --no-bids)",
    )
    parser.add_argument(
        "--no-bids",
        dest="bids",
        action="store_false",
        help="Unpack the record into --output and skip placing or converting it as a BIDS dataset",
    )
    parser.set_defaults(func=_run_dataset_download, bids=True)


def _build_dataset_create_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the 'dataset create' subcommand, which runs ``_run_dataset_create``.

    Parameters
    ----------
    subparsers : argparse._SubParsersAction
        The subcommand group the parser is added to.
    """
    parser = subparsers.add_parser("create", help="Create an empty BIDS project directory")
    parser.add_argument("--name", required=True, metavar="NAME", help="Dataset name for dataset_description.json")
    parser.add_argument("--description", default="", metavar="TEXT", help="Short dataset description")
    parser.add_argument(
        "--license", default="CC-BY-4.0", metavar="ID", help="License identifier (default: CC-BY-4.0)"
    )
    parser.add_argument("--authors", default=None, metavar="A,B", help="Comma-separated author names")
    parser.add_argument("--funding", default=None, metavar="F1,F2", help="Comma-separated funding sources")
    parser.add_argument("--ethics", default=None, metavar="E1,E2", help="Comma-separated ethics approvals")
    parser.add_argument("--references", default=None, metavar="R1,R2", help="Comma-separated references or URLs")
    parser.add_argument("--doi", default="", metavar="DOI", help="DOI of the dataset")
    parser.add_argument(
        "--output", type=Path, default=None, metavar="DIR", help="Project directory (default: ./<name>)"
    )
    parser.set_defaults(func=_run_dataset_create)


def _build_dataset_convert_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the 'dataset convert' subcommand, which runs ``_run_dataset_convert``.

    Parameters
    ----------
    subparsers : argparse._SubParsersAction
        The subcommand group the parser is added to.
    """
    parser = subparsers.add_parser(
        "convert",
        help="Convert a subject/expression/video directory tree to BIDS",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        metavar="PATH",
        help="Source directory laid out as subject/expression/video",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        metavar="PATH",
        help="Directory the dataset is created in, as <output>/<name> (default: current directory)",
    )
    parser.add_argument(
        "--name",
        default="ds-FacetConversion",
        metavar="NAME",
        help="Dataset name for dataset_description.json (default: ds-FacetConversion)",
    )
    parser.add_argument(
        "--description",
        default="",
        metavar="TEXT",
        help="Short dataset description",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy the video files (default: symlink them)",
    )
    parser.set_defaults(func=_run_dataset_convert)


def _build_bids_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the 'detect bids' subcommand, which runs ``_run_detect_bids``.

    Parameters
    ----------
    subparsers : argparse._SubParsersAction
        The subcommand group the parser is added to.
    """
    parser = subparsers.add_parser(
        "bids",
        help="Detect AUs in every video of a BIDS dataset",
    )
    parser.add_argument(
        "--bids-dir",
        type=Path,
        required=True,
        metavar="PATH",
        help="Root directory of the BIDS dataset",
    )
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=None,
        metavar="LABEL",
        help="Subject labels to process, without the 'sub-' prefix (default: all)",
    )
    parser.add_argument(
        "--detector",
        choices=DETECTOR_NAMES,
        default="openface2",
        metavar="NAME",
        help="Detector to run: openface2, openface3, pyafar, pyfeat or afar_matlab (default: openface2)",
    )
    _add_performance_args(parser)
    _add_afar_toolbox_arg(parser)
    parser.set_defaults(func=_run_detect_bids)


def _build_directory_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the 'detect directory' subcommand, which runs ``_run_detect_directory``.

    Parameters
    ----------
    subparsers : argparse._SubParsersAction
        The subcommand group the parser is added to.
    """
    parser = subparsers.add_parser(
        "directory",
        help="Detect AUs in every video of a directory not laid out as BIDS",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        metavar="PATH",
        help="Directory holding the videos",
    )
    parser.add_argument(
        "--detector",
        choices=DETECTOR_NAMES,
        default="openface2",
        metavar="NAME",
        help="Detector to run: openface2, openface3, pyafar, pyfeat or afar_matlab (default: openface2)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        metavar="DIR",
        help="Directory the project directory is created in (default: current directory)",
    )
    parser.add_argument(
        "--name",
        default="ds-FacetAUDetection",
        metavar="NAME",
        help="Name of the project directory (default: ds-FacetAUDetection)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files (default: skip them with a warning)",
    )
    _add_performance_args(parser)
    _add_afar_toolbox_arg(parser)
    parser.set_defaults(func=_run_detect_directory)


def _collect_config_overrides(args: argparse.Namespace) -> dict:
    """Collect non-None performance overrides from CLI args.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments.

    Returns
    -------
    dict
        Dictionary of performance overrides with keys ``batch_size``,
        ``num_workers``, and/or ``device`` when present.
    """
    overrides = {}
    if getattr(args, "batch_size", None) is not None:
        overrides["batch_size"] = args.batch_size
    if getattr(args, "num_workers", None) is not None:
        overrides["num_workers"] = args.num_workers
    if getattr(args, "device", None) is not None:
        overrides["device"] = args.device
    return overrides


def _collect_extra_params(args: argparse.Namespace) -> dict:
    """Collect non-None extra_params overrides from CLI args.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments.

    Returns
    -------
    dict
        Dictionary of extra parameter overrides with keys ``output_size``,
        ``detector`` and/or ``toolbox_path`` when present.
    """
    extra = {}
    if getattr(args, "output_size", None) is not None:
        extra["output_size"] = args.output_size
    if getattr(args, "face_model", None) is not None:
        extra["detector"] = args.face_model
    if getattr(args, "afar_toolbox", None) is not None:
        extra["toolbox_path"] = args.afar_toolbox
    return extra


def _run_detect_bids(args: argparse.Namespace) -> int:
    """Detect AUs in every video of a BIDS dataset and print how many were processed.

    Writes the derivatives of each video under
    ``<bids-dir>/derivatives/facet-<detector>``.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed command, for ``bids_dir``, ``subjects``, ``detector`` and the performance options.

    Returns
    -------
    int
        Exit code: 0.
    """
    from facet.au_detection.bids_processing import process_bids_openface

    summary = process_bids_openface(
        bids_root=args.bids_dir,
        subjects=args.subjects,
        detector_version=args.detector,
        config_overrides=_collect_config_overrides(args),
        extra_params_overrides=_collect_extra_params(args),
    )
    print(f"Processed {summary['videos_processed']} videos " f"for {len(summary['subjects'])} subjects.")
    print(f"Output files: {len(summary['output_files'])}")
    return 0


def _run_detect_directory(args: argparse.Namespace) -> int:
    """Detect AUs in every video of a directory and print how many were processed.

    Creates a project directory laid out as BIDS and writes the derivatives
    of each video into it.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed command, for ``input_dir``, ``output``, ``name``, ``detector``, ``overwrite`` and the
        performance options.

    Returns
    -------
    int
        Exit code: 0.
    """
    from facet.au_detection.bids_processing import process_video_directory

    summary = process_video_directory(
        input_dir=args.input_dir,
        output_dir=args.output,
        dataset_name=args.name,
        detector_version=args.detector,
        config_overrides=_collect_config_overrides(args),
        extra_params_overrides=_collect_extra_params(args),
        overwrite=getattr(args, "overwrite", False),
    )
    print(f"Processed {summary['videos_processed']} videos.")
    print(f"Output files: {len(summary['output_files'])}")
    if summary.get("project_dir"):
        print(f"Project directory: {summary['project_dir']}")
    return 0


def _run_detect_video(args: argparse.Namespace) -> int:
    """Detect AUs in the frames of one video and print how many were detected.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed command, for ``video``, ``detector``, the frame range, ``stride``, ``output`` and
        the performance options.

    Returns
    -------
    int
        Exit code: 0.
    """
    from facet.au_detection.api import detect_aus_from_video

    results = detect_aus_from_video(
        video_path=args.video,
        detector=args.detector,
        config_overrides=_collect_config_overrides(args),
        extra_params_overrides=_collect_extra_params(args),
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        stride=args.stride,
        output_path=args.output,
    )
    print(f"Detected AUs in {len(results)} frames from {args.video}")
    return 0


def _run_detect_images(args: argparse.Namespace) -> int:
    """Detect AUs in a list of images and print how many were detected.

    Each image's result, and its row in the ``--output`` file, carries the
    image's position in the list as ``frame_id``, starting at 0, across
    batches.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed command, for ``images``, ``detector``, ``batch_size`` and ``output``.

    Returns
    -------
    int
        Exit code: 0.
    """
    from facet.au_detection.api import detect_aus_from_images

    results = detect_aus_from_images(
        image_paths=list(args.images),
        detector=args.detector,
        config=_afar_images_config(args),
        batch_size=args.batch_size,
        output_path=args.output,
    )
    print(f"Detected AUs in {len(results)} images")
    return 0


def _afar_images_config(args: argparse.Namespace):
    """Return the AFAR configuration with the toolbox of ``--afar-toolbox``, or None without it.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed command, for ``afar_toolbox``.

    Returns
    -------
    DetectorConfig or None
        ``AFAR_MATLAB_CONFIG`` with ``extra_params["toolbox_path"]`` set, or
        None, which leaves the detector's own preset in force.
    """
    if args.afar_toolbox is None:
        return None
    from dataclasses import replace

    from facet.au_detection.config import AFAR_MATLAB_CONFIG

    extra_params = {**AFAR_MATLAB_CONFIG.extra_params, "toolbox_path": args.afar_toolbox}
    return replace(AFAR_MATLAB_CONFIG, extra_params=extra_params)


def _run_dataset_download(args: argparse.Namespace) -> int:
    """Download the publication stimuli from Zenodo and print where they were put.

    With ``--no-bids`` the record is unpacked into ``--output``; otherwise
    it is placed or converted as a BIDS dataset.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed command, for ``bids`` and ``output``.

    Returns
    -------
    int
        Exit code: 0.
    """
    from facet.data.stimuli import download_publication_stimuli

    if args.bids:
        result = download_publication_stimuli(convert_to_bids=True, bids_root=args.output)
    else:
        result = download_publication_stimuli(save_dir=args.output, convert_to_bids=False)

    print(f"Downloaded publication stimuli to {result}")
    return 0


def _build_dataset_reference_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the 'dataset reference' subcommand, which runs ``_run_dataset_reference``.

    Parameters
    ----------
    subparsers : argparse._SubParsersAction
        The subcommand group the parser is added to.
    """
    parser = subparsers.add_parser(
        "reference",
        help="Fetch the publication's reference results and rig ground truth from GitHub",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/AU_detection_MH_project"),
        metavar="DIR",
        help="Empty or absent directory the reference dataset is placed in "
        "(default: ./data/AU_detection_MH_project)",
    )
    parser.add_argument(
        "--bids-dir",
        type=Path,
        default=None,
        metavar="PATH",
        help="BIDS dataset to write the rig ground truth into, under derivatives/groundtruth (default: none)",
    )
    parser.set_defaults(func=_run_dataset_reference)


def _run_dataset_reference(args: argparse.Namespace) -> int:
    """Fetch the reference dataset of the publication and, with ``--bids-dir``, write its rig ground truth.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed command, for ``output`` and ``bids_dir``.

    Returns
    -------
    int
        Exit code: 0.
    """
    from facet.data import reference

    dataset = reference.fetch_reference_analysis(args.output)
    print(f"Fetched the reference results of the publication to {dataset}")
    if args.bids_dir is not None:
        count = reference.convert_reference_to_bids(dataset, args.bids_dir)
        print(f"Wrote the rig ground truth of {count} clips to {args.bids_dir / 'derivatives' / 'groundtruth'}")
    return 0


def _split_csv(value):
    """Split a comma-separated string into a list, or return None.

    Parameters
    ----------
    value : str or None
        Comma-separated string to split, or ``None``.

    Returns
    -------
    list of str or None
        List of stripped items when *value* is a string, ``None`` otherwise.
    """
    if value is None:
        return None
    return [item.strip() for item in value.split(",")]


def _build_displacement_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the 'analyze displacement' subcommand, which runs ``_run_analyze_displacement``.

    Parameters
    ----------
    subparsers : argparse._SubParsersAction
        The subcommand group the parser is added to.
    """
    parser = subparsers.add_parser(
        "displacement",
        help="Compute landmark displacement from AU derivatives",
    )
    parser.add_argument(
        "--bids-dir",
        type=Path,
        required=True,
        metavar="PATH",
        help="Root directory of the BIDS dataset",
    )
    parser.add_argument(
        "--detector",
        default="openface2",
        metavar="NAME",
        choices=["openface2", "openface3"],
        help="Detector whose derivatives to read: openface2 or openface3 (default: openface2). "
        "Only openface2 writes the 3D landmarks and 6-DoF pose the analysis reads; "
        "openface3 derivatives yield no matrices",
    )
    parser.add_argument(
        "--reference-frame",
        type=int,
        default=0,
        metavar="N",
        help="Neutral reference frame index (default: 0)",
    )
    parser.add_argument(
        "--no-mean-scale",
        dest="mean_scale",
        action="store_false",
        help="Skip dividing each clip's displacement matrix by its own mean",
    )
    parser.add_argument(
        "--mapping",
        default="facs",
        choices=["facs", "region"],
        help="Landmark map of each recording's expected-motion ratio: 'facs', the landmarks each AU moves "
        "in FACS, or 'region', the brow and mouth regions of the publication (default: facs)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        metavar="PATH",
        help="Output directory (default: <bids-dir>/derivatives/facet-displacement-<detector>)",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Save a displacement heatmap PNG per clip",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files (default: skip them with a warning)",
    )
    parser.set_defaults(func=_run_analyze_displacement, mean_scale=True)


def _recording_dir(output_dir, subject):
    """Return the directory a recording's displacement outputs go in.

    Parameters
    ----------
    output_dir : pathlib.Path
        Root directory of the outputs.
    subject : str
        Recording label as :func:`~facet.au_detection.displacement_analysis.load_landmarks_3d_from_derivatives`
        keys it: the subject label, followed by ``_ses-<label>`` for a clip
        recorded in a session.

    Returns
    -------
    pathlib.Path
        ``output_dir/sub-<label>``, or ``output_dir/sub-<label>/ses-<label>``.
    """
    label, _, session = subject.partition("_ses-")
    directory = output_dir / f"sub-{label}"
    return directory / f"ses-{session}" if session else directory


def _displacement_filename(subject, task, variant, desc, ext):
    """Build a BIDS-style filename with optional variant entity.

    Parameters
    ----------
    subject : str
        Recording label (without ``sub-`` prefix), carrying ``_ses-<label>``
        for a clip recorded in a session.
    task : str
        Task label (e.g. ``"AU10"``).
    variant : str or None
        Variant label, or ``None`` for non-variant files.
    desc : str
        Description label (e.g. ``"displacement"``).
    ext : str
        File extension including the leading dot (e.g. ``".tsv"``).

    Returns
    -------
    str
        BIDS-compliant filename.
    """
    variant_part = f"_variant-{variant}" if variant else ""
    return f"sub-{subject}_task-{task}{variant_part}" f"_desc-{desc}_beh{ext}"


def _save_displacement_tsvs(matrices, output_dir, overwrite):
    """Save per-subject displacement matrices as TSV files.

    Parameters
    ----------
    matrices : dict of (str, str, str or None) to numpy.ndarray
        Mapping of ``(subject, task, variant)`` keys to displacement
        matrices.
    output_dir : pathlib.Path
        Root directory for output TSV files.
    overwrite : bool
        If ``True``, overwrite existing files; otherwise skip with a warning.
    """
    from facet.au_detection.landmarks import WITHIN_FACE_INDICES

    landmark_cols = [f"landmark_{i}" for i in WITHIN_FACE_INDICES]
    saved, skipped = 0, 0
    for (subject, task, variant), mat in matrices.items():
        sub_dir = _recording_dir(output_dir, subject)
        sub_dir.mkdir(parents=True, exist_ok=True)
        fname = _displacement_filename(subject, task, variant, "displacement", ".tsv")
        fpath = sub_dir / fname
        if fpath.exists() and not overwrite:
            warnings.warn(f"Skipping existing file: {fpath}")
            skipped += 1
            continue
        df = pd.DataFrame(mat, columns=landmark_cols)
        df.insert(0, "frame_id", range(len(df)))
        df.to_csv(fpath, sep="\t", index=False, na_rep="n/a")
        saved += 1

    print(f"Saved {saved} displacement matrices to {output_dir}")
    if skipped:
        print(f"Skipped {skipped} existing files (use --overwrite to replace)")


def _save_displacement_plots(matrices, output_dir, overwrite):
    """Generate and save displacement heatmap plots.

    Parameters
    ----------
    matrices : dict of (str, str, str or None) to numpy.ndarray
        Mapping of ``(subject, task, variant)`` keys to displacement
        matrices.
    output_dir : pathlib.Path
        Root directory for output PNG files.
    overwrite : bool
        If ``True``, overwrite existing files; otherwise skip with a warning.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from facet.au_detection.visualization import AUVisualizer

    viz = AUVisualizer()
    saved, skipped = 0, 0
    for (subject, task, variant), mat in matrices.items():
        sub_dir = _recording_dir(output_dir, subject)
        sub_dir.mkdir(parents=True, exist_ok=True)
        fname = _displacement_filename(subject, task, variant, "displacement", ".png")
        plot_path = sub_dir / fname
        if plot_path.exists() and not overwrite:
            warnings.warn(f"Skipping existing file: {plot_path}")
            skipped += 1
            continue
        variant_label = f" variant-{variant}" if variant else ""
        title = f"sub-{subject.replace('_ses-', ' ses-')} task-{task}{variant_label}"
        fig = viz.plot_displacement_heatmap(mat, title=title)
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        saved += 1
    print(f"Saved {saved} heatmap plots to {output_dir}")
    if skipped:
        print(f"Skipped {skipped} existing plots (use --overwrite to replace)")


def _compute_group_summary(matrices, task_variant_pairs, subjects):
    """Compute pairwise avatar correlations and expected motion ratios.

    Parameters
    ----------
    matrices : dict of (str, str, str or None) to numpy.ndarray
        Mapping of ``(subject, task, variant)`` keys to displacement
        matrices.
    task_variant_pairs : list of (str, str or None)
        Sorted list of unique ``(task, variant)`` tuples.
    subjects : list of str
        Sorted list of unique subject labels.

    Returns
    -------
    dict
        Summary dictionary containing ``n_clips``, the number of clips with
        a matrix, ``subjects``, ``tasks``, ``cross_avatar_consistency``,
        ``pairwise_displacement_correlations``, and
        ``expected_motion_ratios``. Each animation's ratios are computed
        on its mean matrix, which averages every entry over the avatars that
        hold a value for it, so an avatar's lost frame is left out.

    Raises
    ------
    ValueError
        If the matrices of one animation differ in size, naming the animation.
    """
    from facet.au_detection.displacement_analysis import (
        animation_label,
        compute_expected_motion_ratio,
        compute_pairwise_displacement_correlations,
    )
    from facet.au_detection.landmarks import AU_LANDMARK_MAPPING

    correlations = compute_pairwise_displacement_correlations(matrices)
    consistency = correlations.groupby("Animation", observed=True)["pearsonr"].mean().to_dict()

    motion_ratios = {}
    for task, variant in task_variant_pairs:
        label = animation_label(task, variant)
        task_mats = [mat for (s, t, v), mat in matrices.items() if t == task and v == variant]
        _require_equal_shapes(label, task_mats)
        mean_mat = np.nanmean(task_mats, axis=0)
        ratios = {}
        for au_id in sorted(AU_LANDMARK_MAPPING.keys()):
            result = compute_expected_motion_ratio(mean_mat, au_id)
            ratios[f"AU{au_id:02d}"] = result["ratio"]
        motion_ratios[label] = ratios

    tv_labels = [animation_label(t, v) for t, v in task_variant_pairs]

    return {
        "n_clips": len(matrices),
        "subjects": subjects,
        "tasks": tv_labels,
        "cross_avatar_consistency": consistency,
        "pairwise_displacement_correlations": correlations.to_dict(orient="records"),
        "expected_motion_ratios": motion_ratios,
    }


def _require_equal_shapes(label, task_mats):
    """Raise unless every displacement matrix of one animation has the same shape.

    Parameters
    ----------
    label : str
        The animation, as :func:`~facet.au_detection.displacement_analysis.animation_label` names it.
    task_mats : list of numpy.ndarray
        The animation's matrices, one per recording.

    Raises
    ------
    ValueError
        If two matrices differ in shape, since their frames do not correspond.
    """
    shapes = sorted({mat.shape for mat in task_mats})
    if len(shapes) > 1:
        raise ValueError(
            f"Displacement matrices of animation {label!r} differ in size {shapes}, so their frames "
            f"do not correspond and cannot be averaged."
        )


def _run_analyze_displacement(args: argparse.Namespace) -> int:
    """Compute each clip's landmark displacement matrix and the group summary from BIDS derivatives.

    Writes one displacement TSV per clip, a heatmap PNG per clip with
    ``--plot``, ``group_summary.json``, whose ``n_clips`` counts the clips
    analyzed, and ``expected_motion_ratios.tsv``, the expected-motion ratio
    of each recording over the AUs its animation moves, under ``--mapping``.
    A clip whose landmarks or head pose hold no value in any frame, or whose
    reference frame holds NaN, is left out by
    :func:`~facet.au_detection.displacement_analysis.compute_displacement_matrices`
    with a warning naming it.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed command, for ``bids_dir``, ``detector``,
        ``reference_frame``, ``mean_scale``, ``mapping``, ``output``,
        ``plot`` and ``overwrite``.

    Returns
    -------
    int
        Exit code: 0, or 1 when no displacement matrix was computed, after
        printing so.

    Raises
    ------
    ValueError
        If ``reference_frame`` lies outside a clip or every clip found is
        left out, as
        :func:`~facet.au_detection.displacement_analysis.compute_displacement_matrices`
        raises it, or if the matrices of one animation differ in size.

    Warns
    -----
    UserWarning
        Naming each clip left out, each recording whose task names no AU
        set the map covers, and each existing output file kept when
        ``overwrite`` is off.
    """
    from facet.au_detection.displacement_analysis import compute_displacement_matrices

    overwrite = getattr(args, "overwrite", False)

    print(f"Computing displacement matrices from {args.bids_dir} ...")
    matrices = compute_displacement_matrices(
        bids_root=args.bids_dir,
        detector_version=args.detector,
        reference_frame=args.reference_frame,
        mean_scale=args.mean_scale,
    )

    if not matrices:
        print(f"No displacement matrices computed from {args.bids_dir}; check that its derivatives exist.")
        return 1

    output_dir = args.output or args.bids_dir / "derivatives" / f"facet-displacement-{args.detector}"
    output_dir.mkdir(parents=True, exist_ok=True)

    task_variant_pairs = sorted(
        set((t, v) for _, t, v in matrices.keys()),
        key=lambda x: (x[0], x[1] or ""),
    )
    subjects = sorted(set(s for s, _, _ in matrices.keys()))

    _save_displacement_tsvs(matrices, output_dir, overwrite)

    if args.plot:
        _save_displacement_plots(matrices, output_dir, overwrite)

    summary = _compute_group_summary(matrices, task_variant_pairs, subjects)

    summary_path = output_dir / "group_summary.json"
    if summary_path.exists() and not overwrite:
        warnings.warn(f"Skipping existing file: {summary_path}")
        print("Group summary already exists (use --overwrite to replace)")
    else:
        from facet.utils.au_io import nan_to_none

        with open(summary_path, "w") as f:
            json.dump(nan_to_none(summary), f, indent=2, allow_nan=False)
        print(f"Group summary saved to {summary_path}")

    _save_expected_motion_ratios(matrices, getattr(args, "mapping", "facs"), output_dir, overwrite)
    return 0


def _au_set_in_map(task: str, variant, mapping: str) -> bool:
    """Return whether a recording's task names an AU set whose AUs all have landmarks in a map.

    Parameters
    ----------
    task : str
        Task label, e.g. ``"AU12"``.
    variant : str or None
        Variant label.
    mapping : str
        ``"facs"`` or ``"region"``.

    Returns
    -------
    bool
        True for ``AU<n>``, optionally with the ``brows`` variant, and
        ``AUall`` with the ``brows`` variant, when the map covers every AU.
    """
    from facet.au_detection.displacement_analysis import REGION_LANDMARK_MAPPING, animation_au_ids
    from facet.au_detection.landmarks import AU_LANDMARK_MAPPING

    single = re.fullmatch(r"AU\d+", task) is not None
    if variant not in (None, "brows") or not (single or (task == "AUall" and variant == "brows")):
        return False
    covered = REGION_LANDMARK_MAPPING if mapping == "region" else AU_LANDMARK_MAPPING
    return all(au_id in covered for au_id in animation_au_ids(task, variant))


def _save_expected_motion_ratios(matrices: dict, mapping: str, output_dir: Path, overwrite: bool) -> None:
    """Write the expected-motion ratio of each recording whose AU set the map covers.

    Parameters
    ----------
    matrices : dict
        (subject, task, variant) to displacement matrix.
    mapping : str
        ``"facs"`` or ``"region"``.
    output_dir : Path
        Directory ``expected_motion_ratios.tsv`` is written to.
    overwrite : bool
        True to replace an existing file.

    Warns
    -----
    UserWarning
        Naming the recordings left out, whose task names no AU set the map
        covers.
    """
    from facet.au_detection.displacement_analysis import animation_label, compute_expected_motion_ratios

    covered = {key: matrix for key, matrix in matrices.items() if _au_set_in_map(key[1], key[2], mapping)}
    left_out = sorted(f"sub-{s}_task-{animation_label(t, v)}" for s, t, v in matrices if (s, t, v) not in covered)
    if left_out:
        warnings.warn(
            f"{', '.join(left_out)}: the task names no AU set the {mapping} map covers. These recordings get "
            f"no expected-motion ratio.",
            UserWarning,
        )
    if covered:
        table = compute_expected_motion_ratios(covered, mapping=mapping)
        _write_analysis_tsv(table, output_dir / "expected_motion_ratios.tsv", overwrite)


def _run_dataset_create(args: argparse.Namespace) -> int:
    """Create an empty BIDS project directory and print its path.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed command, for ``name``, ``output`` and the ``dataset_description.json``
        fields.

    Returns
    -------
    int
        Exit code: 0.
    """
    from facet.data.bids_converter import create_bids_project

    output = args.output or Path(args.name)
    result = create_bids_project(
        project_root=output,
        name=args.name,
        description=args.description,
        license=args.license,
        authors=_split_csv(args.authors),
        funding=_split_csv(args.funding),
        ethics_approvals=_split_csv(args.ethics),
        references=_split_csv(args.references),
        doi=args.doi,
    )
    print(f"Created BIDS project at {result}")
    return 0


def _run_dataset_convert(args: argparse.Namespace) -> int:
    """Convert a subject/expression/video directory tree into a BIDS dataset.

    The dataset is created as ``<output>/<name>``, with the videos linked,
    or copied with ``--copy``.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed command, for ``input_dir``, ``output``, ``name``, ``description`` and ``copy``.

    Returns
    -------
    int
        Exit code: 0.
    """
    from facet.data.bids_converter import convert_directory_to_bids

    output = args.output or Path.cwd()
    convert_directory_to_bids(
        source_dir=args.input_dir,
        bids_root=output / args.name,
        dataset_name=args.name,
        description=args.description,
        symlink=not getattr(args, "copy", False),
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser for the facet CLI.

    Returns
    -------
    argparse.ArgumentParser
        Configured argument parser with all subcommands.
    """
    parser = argparse.ArgumentParser(
        prog="facet",
        description="FACET: Facial Action Coding and Evaluation Toolbox",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {_pkg_version('facet-au')}",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Show warnings and errors only, without progress messages",
    )
    subparsers = parser.add_subparsers(title="commands", dest="command")

    detect_parser = subparsers.add_parser("detect", help="Detect AUs in videos or images")
    detect_subparsers = detect_parser.add_subparsers(title="input type", dest="input_type")
    _build_video_parser(detect_subparsers)
    _build_images_parser(detect_subparsers)
    _build_bids_parser(detect_subparsers)
    _build_directory_parser(detect_subparsers)

    dataset_parser = subparsers.add_parser(
        "dataset", help="Download, create or convert a dataset, or fetch the reference results"
    )
    dataset_subparsers = dataset_parser.add_subparsers(title="actions", dest="action")
    _build_dataset_download_parser(dataset_subparsers)
    _build_dataset_create_parser(dataset_subparsers)
    _build_dataset_convert_parser(dataset_subparsers)
    _build_dataset_reference_parser(dataset_subparsers)

    analyze_parser = subparsers.add_parser("analyze", help="Analyze the derivatives of a BIDS dataset")
    analyze_subparsers = analyze_parser.add_subparsers(title="analysis type", dest="analysis_type")
    _build_displacement_parser(analyze_subparsers)
    _build_temporal_parser(analyze_subparsers)
    _build_compare_parser(analyze_subparsers)
    _build_metrics_parser(analyze_subparsers)
    _build_alignment_parser(analyze_subparsers)

    return parser


def _configure_logging(quiet: bool = False) -> None:
    """Route the ``facet`` logger's progress messages to stdout.

    Parameters
    ----------
    quiet : bool, optional
        If ``True``, raise the threshold to WARNING so only warnings and
        errors are shown (default ``False``).
    """
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    package_logger = logging.getLogger("facet")
    package_logger.handlers.clear()
    package_logger.addHandler(handler)
    package_logger.setLevel(logging.WARNING if quiet else logging.INFO)


def _pyfeat_only_flags_given(args: argparse.Namespace) -> list:
    """Return the py-feat-only flags a command sets for a detector other than py-feat.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments.

    Returns
    -------
    list of str
        Flags from :data:`PYFEAT_ONLY_FLAGS` given a value, empty when the
        command runs py-feat or names no detector.
    """
    if getattr(args, "detector", None) in (None, "pyfeat"):
        return []
    return [flag for dest, flag in PYFEAT_ONLY_FLAGS.items() if getattr(args, dest, None) is not None]


def main() -> None:
    """Run the ``facet`` console script.

    Builds the argument parser, parses ``sys.argv`` and calls the handler
    of the chosen subcommand. Exits with the handler's return code, or
    prints the help and exits with ``0`` when no subcommand is given. A
    py-feat-only flag given with another detector, and an offset threshold
    above the onset threshold of ``analyze temporal``, end the command with
    a usage error (exit code 2) naming the values, before any detection
    runs or derivative is read. ``python -m facet.cli`` runs the same
    command.

    Raises
    ------
    SystemExit
        Always, carrying the exit code.
    """
    parser = build_parser()
    args = parser.parse_args()
    _configure_logging(quiet=args.quiet)
    if not hasattr(args, "func"):
        parser.print_help()
        sys.exit(0)
    message = _usage_error(args)
    if message is not None:
        parser.error(message)
    sys.exit(args.func(args))


def _frame_unit_error(args: argparse.Namespace):
    """Return the usage error of ``analyze metrics`` options that need each other, or None.

    The rig ground truth is scored frame by frame, and the frame unit needs
    it. The two thresholds apply to frame scoring alone.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments.

    Returns
    -------
    str or None
        A message naming the option given without its counterpart, or None.
    """
    unit = getattr(args, "unit", None)
    if unit is None:
        return None
    if args.truth == "rig" and unit != "frame":
        return "--truth rig scores frame by frame and needs --unit frame."
    if unit == "frame" and args.truth != "rig":
        return "--unit frame scores each frame against a rig ground truth and needs --truth rig."
    given = [
        flag
        for flag, value in (
            ("--truth-threshold", args.truth_threshold),
            ("--prediction-threshold", args.prediction_threshold),
        )
        if value is not None
    ]
    if unit == "clip" and given:
        return f"{', '.join(given)} applies to --unit frame alone."
    return None


def _usage_error(args: argparse.Namespace):
    """Return the usage error a parsed command holds, or None.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments.

    Returns
    -------
    str or None
        A message naming the py-feat-only flags given for another detector,
        or the offset and onset thresholds when the offset threshold is the
        higher one. None when neither applies.
    """
    refused = _pyfeat_only_flags_given(args)
    if refused:
        return f"{', '.join(refused)} is read by py-feat only and cannot be used with --detector {args.detector}."
    if getattr(args, "afar_toolbox", None) is not None and args.detector != "afar_matlab":
        return f"--afar-toolbox is read by afar_matlab only and cannot be used with --detector {args.detector}."
    unit_error = _frame_unit_error(args)
    if unit_error is not None:
        return unit_error
    onset = getattr(args, "onset_threshold", None)
    offset = getattr(args, "offset_threshold", None)
    if onset is not None and offset is not None and offset > onset:
        return (
            f"--offset-threshold {offset} is above --onset-threshold {onset}; an activation must end at "
            f"or below the level it started above."
        )
    return None


# ---------------------------------------------------------------------------
# analyze temporal / compare / metrics
#
# All three read derivatives, as analyze displacement does, and need no
# detector installed. Each writes into a facet-<analysis>-... directory under
# <bids-dir>/derivatives unless --output names another directory.
# ---------------------------------------------------------------------------

# The eyebrow action units every ``variant-brows`` animation adds.
_BROW_AUS = (1, 2, 4)

# Truth sources ``analyze metrics`` reads, each selected by name.
# ``task-labels`` takes the animated action unit from the task label, a
# naming convention of the publication clips. ``rig`` reads each frame's rig
# activation from derivatives/groundtruth, as ``facet dataset reference``
# writes it.
_TRUTH_SOURCES = ("task-labels", "rig")

# The task labels ``task-labels`` reads: ``AU<n>`` and ``AUall``.
_AU_TASK_LABEL = re.compile(r"AU(\d+|all)")


def _animated_aus(stem: str) -> set:
    """Return the AU ids a clip's filename says were animated.

    Parameters
    ----------
    stem : str
        Filename up to ``_desc-``, carrying the ``task`` and ``variant``
        entities.

    Returns
    -------
    set of int
        The animated AU ids. ``task-AUall`` carries no number of its own and
        contributes only the eyebrow set.
    """
    task = _task_label(stem)
    brows = "variant-brows" in stem

    if task == "AUall":
        return set(_BROW_AUS)
    single = {int(task.replace("AU", ""))}
    return single | set(_BROW_AUS) if brows else single


def _task_label(stem: str) -> str:
    """Return the label of a clip's ``task`` entity.

    Parameters
    ----------
    stem : str
        The clip's filename up to ``_desc-``.

    Returns
    -------
    str
        The text between ``task-`` and the next ``_``, such as ``"AU12"``;
        an empty string for a stem without a ``task`` entity.
    """
    match = re.search(r"(?:^|_)task-([^_]+)", stem)
    return match.group(1) if match else ""


def _clips_without_au_task(clips: list) -> list:
    """Return the clips whose task label names no AU.

    Parameters
    ----------
    clips : list of tuple
        ``(subject, stem, beh_dir)`` per clip.

    Returns
    -------
    list of str
        Stems of the clips whose task label is neither ``AU<n>`` nor
        ``AUall``, such as the expression labels ``dataset convert`` writes.
    """
    return [stem for _, stem, _ in clips if not _AU_TASK_LABEL.fullmatch(_task_label(stem))]


def _write_analysis_tsv(frame, path: Path, overwrite: bool) -> bool:
    """Write a DataFrame as a TSV, with NaN as ``n/a``, unless the target exists and overwrite is off.

    Parameters
    ----------
    frame : pandas.DataFrame
        The table to write, without its index.
    path : Path
        Target file. Its parent directories are created.
    overwrite : bool
        True to replace an existing file.

    Returns
    -------
    bool
        True if the file was written, False if an existing one was kept.

    Warns
    -----
    UserWarning
        Naming the existing file kept when ``overwrite`` is off.
    """
    if path.exists() and not overwrite:
        warnings.warn(f"Skipping existing file: {path}")
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, sep="\t", index=False, na_rep="n/a")
    return True


def _write_analysis_json(payload: dict, path: Path, overwrite: bool) -> bool:
    """Write a JSON summary, with NaN as ``null``, unless the target exists and overwrite is off.

    Parameters
    ----------
    payload : dict
        The summary to write; NaN at any depth is written as ``null``.
    path : Path
        Target file. Its parent directories are created.
    overwrite : bool
        True to replace an existing file.

    Returns
    -------
    bool
        True if the file was written, False if an existing one was kept.

    Warns
    -----
    UserWarning
        Naming the existing file kept when ``overwrite`` is off.
    """
    from facet.utils.au_io import nan_to_none

    if path.exists() and not overwrite:
        warnings.warn(f"Skipping existing file: {path}")
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        json.dump(nan_to_none(payload), handle, indent=2, allow_nan=False)
    return True


def _add_bids_dir_arg(parser: argparse.ArgumentParser) -> None:
    """Add the required ``--bids-dir`` argument of an analysis.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The analysis subcommand.
    """
    parser.add_argument(
        "--bids-dir", type=Path, required=True, metavar="PATH", help="Root directory of the BIDS dataset"
    )


def _add_detector_arg(parser: argparse.ArgumentParser, verb: str) -> None:
    """Add ``--detector``, naming the derivatives the analysis will ``verb``.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The analysis subcommand.
    verb : str
        What the analysis does with the derivatives, as the help states it,
        such as ``"read"`` or ``"score"``.
    """
    parser.add_argument(
        "--detector",
        default="openface2",
        metavar="NAME",
        choices=DETECTOR_NAMES,
        help=f"Detector whose derivatives to {verb} (default: openface2)",
    )


def _add_subjects_arg(parser: argparse.ArgumentParser, verb: str) -> None:
    """Add ``--subjects``, the subject labels the analysis will ``verb``.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The analysis subcommand.
    verb : str
        What the analysis does with the subjects' derivatives, as the help
        states it, such as ``"analyze"`` or ``"compare"``.
    """
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=None,
        metavar="LABEL",
        help=f"Subject labels to {verb}, without the 'sub-' prefix (default: all)",
    )


def _add_analysis_output_args(
    parser: argparse.ArgumentParser, default_dir: str, plot_help: str | None = None
) -> None:
    """Add ``--output``, ``--plot`` when ``plot_help`` is given, and ``--overwrite``.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The analysis subcommand.
    default_dir : str
        Default output directory under ``<bids-dir>/derivatives``, as shown in the help.
    plot_help : str, optional
        Help text of ``--plot``. The analysis takes no ``--plot`` if None.
    """
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        metavar="DIR",
        help=f"Output directory (default: <bids-dir>/derivatives/{default_dir})",
    )
    if plot_help is not None:
        parser.add_argument("--plot", action="store_true", help=plot_help)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files (default: skip them with a warning)",
    )


def _build_temporal_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the 'analyze temporal' subcommand, which runs ``_run_analyze_temporal``.

    Parameters
    ----------
    subparsers : argparse._SubParsersAction
        The subcommand group the parser is added to.
    """
    parser = subparsers.add_parser(
        "temporal",
        help="Compute AU onset, offset, apex and temporal pattern from AU derivatives",
    )
    _add_bids_dir_arg(parser)
    _add_detector_arg(parser, "read")
    _add_subjects_arg(parser, "analyze")
    parser.add_argument(
        "--aus",
        nargs="+",
        type=int,
        default=None,
        metavar="ID",
        help="AU ids to analyze (default: every AU in the clip's presence file, or in its "
        "intensity file with --use-intensity)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        metavar="RATE",
        help="Frame rate of the videos, for classifying activation durations as micro, macro or "
        "sustained (default: 30)",
    )
    parser.add_argument(
        "--onset-threshold",
        type=float,
        default=0.5,
        metavar="VALUE",
        help="Value above which an AU counts as active (default: 0.5)",
    )
    parser.add_argument(
        "--offset-threshold",
        type=float,
        default=0.5,
        metavar="VALUE",
        help="Value at or below which an activation ends; a value below the onset threshold "
        "adds hysteresis (default: 0.5)",
    )
    parser.add_argument(
        "--use-intensity",
        action="store_true",
        help="Read intensity (default: presence). py-feat and OpenFace 3.0 derive presence by "
        "thresholding intensity, so intensity is the finer signal for them",
    )
    _add_analysis_output_args(
        parser,
        "facet-temporal-<detector>",
        plot_help="Save a PNG per clip and analyzed AU of the sequence its velocities come from, "
        "with the velocity of that sequence underneath",
    )
    parser.set_defaults(func=_run_analyze_temporal)


_TEMPORAL_COLUMNS = [
    "au_id",
    "onset_frame",
    "offset_frame",
    "duration_frames",
    "onset_velocity",
    "offset_velocity",
    "velocity_signal",
    "truncated_start",
    "truncated_end",
    "pattern_type",
]


def _run_analyze_temporal(args: argparse.Namespace) -> int:
    """Compute each clip's AU activations, apexes and temporal patterns from AU derivatives.

    Activations come from presence, or from intensity with
    ``--use-intensity``. Their onset and offset velocities come from the
    AU's intensity wherever a frame of the clip reports one, and from the
    analyzed signal otherwise; each activation row names that signal in
    ``velocity_signal``. A clip without a value for any AU in the analyzed
    signal is left out with a warning naming it, and the group summary's
    ``clips`` counts the clips analyzed.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed command, for ``bids_dir``, ``detector``, ``subjects``,
        ``aus``, ``fps``, the thresholds, ``use_intensity``, ``output``,
        ``plot`` and ``overwrite``.

    Returns
    -------
    int
        Exit code: 0, or 1 when the detector has no derivatives, after
        printing so.

    Raises
    ------
    ValueError
        If ``fps`` is not positive, or an AU named with ``--aus`` has no
        value in a clip analyzed.

    Warns
    -----
    UserWarning
        Naming each clip left out, each AU without values left out for a
        clip, and each existing output file kept when ``overwrite`` is off.
    """
    from facet.au_detection.bids_processing import discover_derivative_clips, read_au_results
    from facet.au_detection.temporal import TemporalAUAnalyzer

    if args.fps <= 0:
        raise ValueError(f"fps must be positive to classify activation durations, got {args.fps}.")

    derivatives = args.bids_dir / "derivatives" / f"facet-{args.detector}"
    clips = discover_derivative_clips(derivatives, subjects=args.subjects)
    if not clips:
        print(f"No {args.detector} derivatives found under {derivatives}.")
        return 1

    analyzer = TemporalAUAnalyzer(
        onset_threshold=args.onset_threshold,
        offset_threshold=args.offset_threshold,
    )
    output_dir = args.output or args.bids_dir / "derivatives" / f"facet-temporal-{args.detector}"
    per_au = {}
    written, used = 0, 0

    for _, stem, beh in clips:
        results = read_au_results(beh, stem, fps=args.fps)
        if not _aus_with_values(results, args.use_intensity):
            _warn_lost_clip(stem, "the temporal analysis", args.use_intensity)
            continue
        used += 1
        au_ids = args.aus if args.aus is not None else _analyzed_aus(results, stem, args.use_intensity)
        rows, apex_rows = _temporal_clip_rows(analyzer, results, au_ids, args, per_au)
        clip_dir = output_dir / beh.relative_to(derivatives)
        written += _write_temporal_clip(rows, apex_rows, clip_dir, stem, args.overwrite)

        if args.plot:
            _plot_temporal(analyzer, results, au_ids, clip_dir, stem, args)

    summary = _temporal_summary(per_au, used, args)
    _write_analysis_json(summary, output_dir / "group_summary.json", args.overwrite)

    print(
        f"Temporal analysis written for {written} of {used} clips analyzed, of {len(clips)} found, to {output_dir}"
    )
    return 0


def _signal_name(use_intensity: bool) -> str:
    """Return the name of the analyzed signal.

    Parameters
    ----------
    use_intensity : bool
        True for the intensity signal, False for presence.

    Returns
    -------
    str
        ``"intensity"`` or ``"presence"``.
    """
    return "intensity" if use_intensity else "presence"


def _aus_with_values(results, use_intensity: bool) -> set:
    """Return the AUs some frame of a clip reports a value for in one signal.

    Parameters
    ----------
    results : list of AUResult
        The clip's frames.
    use_intensity : bool
        True for the intensity signal, False for presence.

    Returns
    -------
    set of int
        AU ids with at least one non-NaN value.
    """
    return {
        au_id
        for r in results
        for au_id, value in (r.au_intensity if use_intensity else r.au_presence).items()
        if not np.isnan(value)
    }


def _warn_lost_clip(stem: str, analysis: str, use_intensity: bool = False) -> None:
    """Warn that a clip without a value for any AU is left out of an analysis.

    Parameters
    ----------
    stem : str
        The clip's filename up to ``_desc-``.
    analysis : str
        The analysis it is left out of, as named in the message.
    use_intensity : bool, optional
        True if the analysis reads intensity, False for presence.
    """
    warnings.warn(
        f"Clip {stem} has no {_signal_name(use_intensity)} value for any AU, as for a clip the detector "
        f"lost entirely, so it is left out of {analysis}.",
        UserWarning,
    )


def _analyzed_aus(results, stem: str, use_intensity: bool) -> list:
    """Return the AUs of a clip that hold a value in the signal the analysis reads.

    Parameters
    ----------
    results : list of AUResult
        The clip's frames.
    stem : str
        The clip's filename up to ``_desc-``, named in the warning.
    use_intensity : bool
        True for the intensity signal, False for presence.

    Returns
    -------
    list of int
        Sorted AU ids holding a column in the clip's intensity, or presence,
        file with at least one value in it.

    Warns
    -----
    UserWarning
        Naming the clip and each AU whose column holds no value; the AU is
        left out for this clip.
    """
    carried = sorted({au_id for r in results for au_id in (r.au_intensity if use_intensity else r.au_presence)})
    with_values = _aus_with_values(results, use_intensity)
    empty = [f"AU{au_id:02d}" for au_id in carried if au_id not in with_values]
    if empty:
        warnings.warn(
            f"Clip {stem} has no {_signal_name(use_intensity)} value for {', '.join(empty)}, so the "
            f"temporal analysis leaves them out for this clip.",
            UserWarning,
        )
    return [au_id for au_id in carried if au_id in with_values]


def _temporal_clip_rows(analyzer, results, au_ids, args: argparse.Namespace, per_au: dict) -> tuple:
    """Analyze each AU of one clip, adding it to the running per-AU summary.

    Parameters
    ----------
    analyzer : TemporalAUAnalyzer
        The configured analyzer.
    results : list of AUResult
        The clip's frames.
    au_ids : list of int
        AUs to analyze.
    args : argparse.Namespace
        The parsed command, for ``fps`` and ``use_intensity``.
    per_au : dict
        Running summary, updated in place.

    Returns
    -------
    tuple of (list of dict, list of dict)
        One row per activation, and one row per apex. Apexes are searched
        only for AUs some frame reports an intensity for, so a presence-only
        AU contributes activations and no apex.
    """
    from facet.au_detection.api import reports_intensity

    rows, apex_rows = [], []
    for au_id in au_ids:
        dynamics = analyzer.compute_onset_offset(results, au_id, use_intensity=args.use_intensity)
        pattern = analyzer.classify_temporal_pattern(
            results, au_id, fps=args.fps, use_intensity=args.use_intensity
        )
        _add_to_temporal_summary(per_au, au_id, dynamics, pattern.pattern_type)
        rows += _activation_rows(au_id, dynamics, pattern.pattern_type)
        if reports_intensity(results, au_id):
            apex_rows += [
                {"au_id": au_id, "frame": f, "intensity": v} for f, v in analyzer.detect_apex(results, au_id)
            ]
    return rows, apex_rows


def _activation_rows(au_id: int, dynamics, pattern_type: str) -> list:
    """Return one row per activation, with its velocities, their signal and its truncation flags.

    Parameters
    ----------
    au_id : int
        AU identifier.
    dynamics : OnsetOffsetResult
        The AU's activations in one clip, as
        :meth:`~facet.au_detection.temporal.TemporalAUAnalyzer.compute_onset_offset`
        returns them.
    pattern_type : str
        The AU's temporal pattern class in the clip.

    Returns
    -------
    list of dict
        One row per activation, keyed by :data:`_TEMPORAL_COLUMNS`. A
        truncated side's velocity is NaN, and ``velocity_signal`` names the
        signal the velocities come from, ``"intensity"`` or ``"presence"``.
    """
    return [
        {
            "au_id": au_id,
            "onset_frame": onset,
            "offset_frame": dynamics.offset_frames[index],
            "duration_frames": dynamics.durations[index],
            "onset_velocity": dynamics.onset_velocities[index],
            "offset_velocity": dynamics.offset_velocities[index],
            "velocity_signal": dynamics.velocity_signal,
            "truncated_start": dynamics.truncated_start[index],
            "truncated_end": dynamics.truncated_end[index],
            "pattern_type": pattern_type,
        }
        for index, onset in enumerate(dynamics.onset_frames)
    ]


def _add_to_temporal_summary(per_au: dict, au_id: int, dynamics, pattern_type: str) -> None:
    """Add one clip's activations, durations and pattern to an AU's summary entry.

    Parameters
    ----------
    per_au : dict
        Running summary, AU ID mapped to its entry; updated in place.
    au_id : int
        AU identifier.
    dynamics : OnsetOffsetResult
        The AU's activations in the clip.
    pattern_type : str
        The AU's temporal pattern class in the clip.
    """
    summary = per_au.setdefault(au_id, {"n_activations": 0, "durations": [], "patterns": {}})
    summary["n_activations"] += len(dynamics.onset_frames)
    summary["durations"] += [int(d) for d in dynamics.durations]
    summary["patterns"][pattern_type] = summary["patterns"].get(pattern_type, 0) + 1


def _write_temporal_clip(rows: list, apex_rows: list, beh_dir: Path, stem: str, overwrite: bool) -> int:
    """Write a clip's activation and apex TSVs.

    Parameters
    ----------
    rows : list of dict
        One row per activation, as :func:`_activation_rows` returns them.
    apex_rows : list of dict
        One row per apex, with ``au_id``, ``frame`` and ``intensity``.
    beh_dir : Path
        Directory the two TSVs are written to.
    stem : str
        The clip's filename up to ``_desc-``.
    overwrite : bool
        True to replace existing files.

    Returns
    -------
    int
        1 if the activation TSV was written, 0 if an existing one was kept.
    """
    target = beh_dir / f"{stem}_desc-temporal_beh.tsv"
    written = int(_write_analysis_tsv(pd.DataFrame(rows, columns=_TEMPORAL_COLUMNS), target, overwrite))
    _write_analysis_tsv(
        pd.DataFrame(apex_rows, columns=["au_id", "frame", "intensity"]),
        beh_dir / f"{stem}_desc-apex_beh.tsv",
        overwrite,
    )
    return written


def _temporal_summary(per_au: dict, n_clips: int, args: argparse.Namespace) -> dict:
    """Build the group summary: activations, mean duration and pattern counts per AU.

    Parameters
    ----------
    per_au : dict
        AU ID mapped to its running summary entry.
    n_clips : int
        Number of clips analyzed, recorded as ``clips``.
    args : argparse.Namespace
        The parsed command, for ``detector``, ``fps`` and ``use_intensity``.

    Returns
    -------
    dict
        ``clips``, ``detector``, ``fps``, ``signal``, the signal the
        activations come from, and ``per_au``, each AU's activation count,
        mean duration in frames (None without activations) and pattern
        counts.
    """
    return {
        "clips": n_clips,
        "detector": args.detector,
        "fps": args.fps,
        "signal": "intensity" if args.use_intensity else "presence",
        "per_au": {
            str(au_id): {
                "n_activations": entry["n_activations"],
                "mean_duration_frames": (
                    sum(entry["durations"]) / len(entry["durations"]) if entry["durations"] else None
                ),
                "patterns": entry["patterns"],
            }
            for au_id, entry in sorted(per_au.items())
        },
    }


def _plot_temporal(analyzer, results, au_ids, clip_dir, stem, args) -> None:
    """Save a figure per analyzed AU into the clip's output directory.

    Parameters
    ----------
    analyzer : TemporalAUAnalyzer
        Selects each AU's velocity signal.
    results : list of AUResult
        The clip's frames.
    au_ids : list of int
        AUs analyzed.
    clip_dir : Path
        Directory the figures ``<stem>_desc-temporal_au<NN>.png`` are saved in.
    stem : str
        The clip's filename up to ``_desc-``.
    args : argparse.Namespace
        The parsed command, for ``use_intensity`` and ``overwrite``.

    Warns
    -----
    UserWarning
        Naming each existing figure kept when ``overwrite`` is off.
    """
    import matplotlib

    matplotlib.use("Agg")

    from facet.au_detection.visualization import AUVisualizer

    visualizer = AUVisualizer()
    for au_id in au_ids:
        target = clip_dir / f"{stem}_desc-temporal_au{au_id:02d}.png"
        if target.exists() and not args.overwrite:
            warnings.warn(f"Skipping existing file: {target}")
            continue
        _save_velocity_figure(visualizer, analyzer, results, au_id, args.use_intensity, target)


def _save_velocity_figure(visualizer, analyzer, results, au_id: int, use_intensity: bool, target: Path) -> None:
    """Save one AU's velocity-signal sequence with its velocity underneath.

    The sequence is the one the AU's onset and offset velocities come from:
    its intensity when a frame reports one, and the analyzed signal
    otherwise. The top panel's axis is labeled with that signal's name.

    Parameters
    ----------
    visualizer : AUVisualizer
        Draws the figure.
    analyzer : TemporalAUAnalyzer
        Selects the velocity signal, as
        :meth:`~facet.au_detection.temporal.TemporalAUAnalyzer.extract_velocity_sequence`
        does.
    results : list of AUResult
        The clip's frames.
    au_id : int
        AU identifier.
    use_intensity : bool
        True if the activations come from intensity, False for presence.
    target : Path
        File the figure is saved to. Its parent directories are created.
    """
    import matplotlib.pyplot as plt

    sequence, signal = analyzer.extract_velocity_sequence(results, au_id, use_intensity=use_intensity)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure = visualizer.plot_temporal_dynamics(sequence, au_id=au_id, show_velocity=True)
    figure.axes[0].set_ylabel(signal.capitalize())
    figure.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(figure)


def _build_compare_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the 'analyze compare' subcommand, which runs ``_run_analyze_compare``.

    Parameters
    ----------
    subparsers : argparse._SubParsersAction
        The subcommand group the parser is added to.
    """
    parser = subparsers.add_parser(
        "compare",
        help="Correlate two detectors on the AUs both report",
    )
    _add_bids_dir_arg(parser)
    parser.add_argument(
        "--detectors",
        nargs=2,
        required=True,
        metavar="NAME",
        choices=DETECTOR_NAMES,
        help="Two detectors whose derivatives to compare",
    )
    _add_subjects_arg(parser, "compare")
    parser.add_argument(
        "--mode",
        default="intensityRescaled",
        choices=["intensity", "intensityRescaled"],
        help="Intensity file to read; the rescaled file puts detectors with different native "
        "scales on one scale (default: intensityRescaled)",
    )
    _add_analysis_output_args(parser, "facet-compare-<a>-<b>", plot_help="Save the comparison figure as a PNG")
    parser.set_defaults(func=_run_analyze_compare)


def _clip_dirs_by_stem(clips: list) -> dict:
    """Map each clip's stem to the directory holding its derivatives.

    Parameters
    ----------
    clips : list of tuple
        ``(subject, stem, beh_dir)`` per clip, as
        :func:`~facet.au_detection.bids_processing.discover_derivative_clips` returns them.

    Returns
    -------
    dict
        Stem mapped to its ``beh_dir``.

    Raises
    ------
    ValueError
        If one stem names derivative files in two directories, which its
        name alone cannot tell apart.
    """
    dirs = {}
    for _, stem, beh in clips:
        if stem in dirs:
            raise ValueError(
                f"Clip {stem!r} has derivatives in both {dirs[stem]} and {beh}, so the clip cannot be "
                f"matched across detectors by its name."
            )
        dirs[stem] = beh
    return dirs


def _clip_peaks(clip_dirs: dict, stems, mode: str) -> dict:
    """Return the peak value of each AU a detector reports in each clip.

    Parameters
    ----------
    clip_dirs : dict
        Stem mapped to the directory holding that clip's derivatives, as
        :func:`_clip_dirs_by_stem` returns it.
    stems : iterable of str
        Clip filename stems, up to ``_desc-``.
    mode : str
        TSV kind to read, such as ``"intensity"`` or ``"intensityRescaled"``.

    Returns
    -------
    dict
        Stem mapped to a dict of AU ID to the AU's largest value in the clip.
        An AU whose column is missing, or holds no value in any frame, is
        absent from its clip's dict.
    """
    peaks = {}
    for stem in stems:
        table = pd.read_csv(clip_dirs[stem] / f"{stem}_desc-{mode}_beh.tsv", sep="\t")
        columns = (name for name in table.columns if name.startswith("AU") and table[name].notna().any())
        peaks[stem] = {int(name[2:]): float(table[name].max()) for name in columns}
    return peaks


def _reported_aus(peaks: dict) -> set:
    """Return the AUs a detector reports in at least one clip.

    Parameters
    ----------
    peaks : dict
        One detector's :func:`_clip_peaks` output.

    Returns
    -------
    set of int
        AU ids with a peak in at least one clip.
    """
    return {au_id for clip in peaks.values() for au_id in clip}


def _warn_unpaired_clips(peaks: dict, comparable: list, common: list) -> None:
    """Warn naming each clip a detector reports no value for some compared AU in.

    Parameters
    ----------
    peaks : dict
        Detector name mapped to its :func:`_clip_peaks` output.
    comparable : list of int
        The AUs both detectors report.
    common : list of str
        The clips both detectors have derivatives for.
    """
    for stem in common:
        for name, clip_peaks in peaks.items():
            missing = [f"AU{au_id:02d}" for au_id in comparable if au_id not in clip_peaks[stem]]
            if missing:
                warnings.warn(
                    f"Clip {stem} has no {name} value for {', '.join(missing)}, so the clip is left out of "
                    f"the comparison of {'that AU' if len(missing) == 1 else 'those AUs'}.",
                    UserWarning,
                )


def _paired_peaks(peaks: dict, first: str, second: str, au_id: int, common: list) -> tuple:
    """Return one AU's peaks from the clips both detectors report it in, paired by clip.

    Parameters
    ----------
    peaks : dict
        Detector name mapped to its :func:`_clip_peaks` output.
    first, second : str
        The two detectors.
    au_id : int
        AU identifier.
    common : list of str
        The clips both detectors have derivatives for.

    Returns
    -------
    tuple
        The clip stems, then the first and the second detector's peaks as
        arrays; entry ``i`` of each array comes from clip ``i``.
    """
    stems = [stem for stem in common if au_id in peaks[first][stem] and au_id in peaks[second][stem]]
    return (
        stems,
        np.array([peaks[first][stem][au_id] for stem in stems]),
        np.array([peaks[second][stem][au_id] for stem in stems]),
    )


def _per_au_comparison(comparator, pairs: dict) -> dict:
    """Correlate two detectors per AU and pooled, each over the clips both report.

    Parameters
    ----------
    comparator : DetectorComparison
        Computes the Spearman correlations and the RDMs.
    pairs : dict
        AU ID mapped to the clips and the two detectors' paired peaks, as
        :func:`_paired_peaks` returns them.

    Returns
    -------
    dict
        Per AU: ``overlapping_aus``, ``correlation_au_wise``, ``rdms`` and
        ``clips``, the stems of the clips it is compared over. Pooled:
        ``correlation_full``, the Spearman correlation of every pair. The
        keys :meth:`~facet.au_detection.metrics.DetectorComparison.plot_comparison`
        reads are among them. An AU with fewer than 3 pairs has a NaN
        correlation.

    Warns
    -----
    UserWarning
        For each AU with fewer than 3 pairs, naming it.

    Raises
    ------
    ValueError
        If fewer than 3 pairs are pooled, or the pooled pairs of either
        detector have no variance.
    """
    au_wise, rdms = {}, {}
    for au_id, (_, values1, values2) in pairs.items():
        au_wise[au_id] = comparator.compute_spearman_correlation(
            values1[:, None], values2[:, None], au_ids=[au_id]
        )[0]
        rdms[au_id] = comparator.compute_rdm(values1, values2)
    pooled1 = np.concatenate([values1 for _, values1, _ in pairs.values()])
    pooled2 = np.concatenate([values2 for _, _, values2 in pairs.values()])
    return {
        "overlapping_aus": list(pairs),
        "correlation_au_wise": au_wise,
        "rdms": rdms,
        "clips": {au_id: stems for au_id, (stems, _, _) in pairs.items()},
        "correlation_full": comparator.compute_spearman_correlation(
            pooled1[:, None], pooled2[:, None], au_wise=False
        ),
    }


def _discover_compared_clips(args: argparse.Namespace):
    """Map each compared detector's clip stems to their directories.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed command, for ``bids_dir``, ``detectors`` and ``subjects``.

    Returns
    -------
    dict or None
        Detector name mapped to :func:`_clip_dirs_by_stem` output, or None
        when a detector has no derivatives, after printing so.
    """
    from facet.au_detection.bids_processing import discover_derivative_clips

    clip_dirs = {}
    for name in args.detectors:
        root = args.bids_dir / "derivatives" / f"facet-{name}"
        clips = discover_derivative_clips(root, subjects=args.subjects)
        if not clips:
            print(f"No {name} derivatives found under {root}.")
            return None
        clip_dirs[name] = _clip_dirs_by_stem(clips)
    return clip_dirs


def _run_analyze_compare(args: argparse.Namespace) -> int:
    """Execute a cross-detector comparison on AU derivatives.

    Each AU is correlated over the clips both detectors report it in,
    paired by clip name. A clip whose AU column is missing or holds no
    value does not report that AU, and a warning names it. The pooled
    correlation takes every such pair of every compared AU. With
    ``--plot``, the comparison figure labels its RDM axes ``Clip``.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed command, for ``bids_dir``, ``detectors``, ``subjects``,
        ``mode``, ``output``, ``plot`` and ``overwrite``.

    Returns
    -------
    int
        Exit code: 0; 1, after printing why, when a detector has no
        derivatives, the detectors share no clip, or they report no AU in a
        clip in common.

    Raises
    ------
    ValueError
        If one clip stem names derivatives in two directories of a
        detector, or the pooled pairs of either detector have no variance.

    Warns
    -----
    UserWarning
        Naming each clip a detector reports no value for some compared AU
        in, and each existing output file kept when ``overwrite`` is off.
    """
    from facet.au_detection.metrics import DetectorComparison

    first, second = args.detectors
    clip_dirs = _discover_compared_clips(args)
    if clip_dirs is None:
        return 1

    common = sorted(set(clip_dirs[first]) & set(clip_dirs[second]))
    if not common:
        print(f"{first} and {second} have no clip in common, so there is nothing to compare.")
        return 1

    peaks = {name: _clip_peaks(clip_dirs[name], common, args.mode) for name in (first, second)}
    reported = {name: _reported_aus(peaks[name]) for name in (first, second)}
    comparable = sorted(reported[first] & reported[second])
    pairs = {au_id: _paired_peaks(peaks, first, second, au_id, common) for au_id in comparable}
    pairs = {au_id: pair for au_id, pair in pairs.items() if pair[0]}
    _warn_unpaired_clips(peaks, comparable, common)
    if not pairs:
        print(f"{first} and {second} report no action unit in a clip in common.")
        return 1

    comparator = DetectorComparison()
    comparison = _per_au_comparison(comparator, pairs)
    output_dir = args.output or args.bids_dir / "derivatives" / f"facet-compare-{first}-{second}"
    _write_comparison(comparison, args, output_dir, reported)

    if args.plot:
        _plot_comparison(comparator, comparison, first, second, output_dir, args.overwrite)

    print(f"Compared {first} with {second} over {len(common)} clips; results in {output_dir}")
    return 0


def _write_comparison(comparison: dict, args: argparse.Namespace, output_dir: Path, reported: dict) -> None:
    """Write the per-AU correlation table and the comparison summary.

    Parameters
    ----------
    comparison : dict
        As :func:`_per_au_comparison` returns it.
    args : argparse.Namespace
        The parsed command, for ``detectors``, ``mode`` and ``overwrite``.
    output_dir : Path
        Directory the files are written to.
    reported : dict
        Detector name mapped to the AUs it reports in at least one clip.
    """
    first, second = args.detectors
    au_ids = comparison["overlapping_aus"]
    clips = comparison["clips"]
    table = pd.DataFrame(
        [
            {"au_id": au_id, "n_clips": len(clips[au_id]), "correlation": comparison["correlation_au_wise"][au_id]}
            for au_id in au_ids
        ],
        columns=["au_id", "n_clips", "correlation"],
    )
    _write_analysis_tsv(table, output_dir / "au_correlations.tsv", args.overwrite)

    summary = {
        "detectors": [first, second],
        "mode": args.mode,
        "n_clips": len(set().union(*clips.values())),
        "overlapping_aus": au_ids,
        f"{first}_only": sorted(reported[first] - reported[second]),
        f"{second}_only": sorted(reported[second] - reported[first]),
        "correlation_pooled": comparison["correlation_full"],
    }
    _write_analysis_json(summary, output_dir / "summary.json", args.overwrite)


def _plot_comparison(comparator, comparison, first, second, output_dir: Path, overwrite: bool) -> None:
    """Save the comparison figure, its RDM axes labeled ``Clip``.

    The RDMs of ``analyze compare`` are built over the clips' peak values,
    so each row and column of an RDM is one clip.

    Parameters
    ----------
    comparator : DetectorComparison
        Draws the figure.
    comparison : dict
        As :func:`_per_au_comparison` returns it.
    first, second : str
        The two detectors, named in the figure and the file name.
    output_dir : Path
        Directory the figure ``comparison-<first>-<second>.png`` is saved in.
    overwrite : bool
        True to replace an existing figure.

    Warns
    -----
    UserWarning
        Naming the existing figure kept when ``overwrite`` is off.
    """
    import matplotlib

    matplotlib.use("Agg")

    target = output_dir / f"comparison-{first}-{second}.png"
    if target.exists() and not overwrite:
        warnings.warn(f"Skipping existing file: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    comparator.plot_comparison(comparison, first, second, save_path=str(target), rdm_axis_label="Clip")


def _frame_count(value: str) -> int:
    """Parse ``--min-frames``, a frame count of at least 1.

    Parameters
    ----------
    value : str
        The value given on the command line.

    Returns
    -------
    int
        The frame count.

    Raises
    ------
    argparse.ArgumentTypeError
        If the count is below 1, naming it; argparse reports it as a usage
        error.
    """
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1 frame, got {value}")
    return count


def _build_metrics_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the 'analyze metrics' subcommand, which runs ``_run_analyze_metrics``.

    Parameters
    ----------
    subparsers : argparse._SubParsersAction
        The subcommand group the parser is added to.
    """
    parser = subparsers.add_parser(
        "metrics",
        help="Score a detector against a known ground truth",
    )
    _add_bids_dir_arg(parser)
    _add_detector_arg(parser, "score")
    _add_subjects_arg(parser, "score")
    parser.add_argument(
        "--truth",
        default="task-labels",
        choices=list(_TRUTH_SOURCES),
        help="Source of the ground truth; 'task-labels' reads the AUs each clip animated from its "
        "task entity, plus AU1, AU2 and AU4 for variant-brows, as the publication clips encode them; "
        "'rig' reads each frame's rig activation from derivatives/groundtruth and needs --unit frame "
        "(default: task-labels)",
    )
    parser.add_argument(
        "--unit",
        default="clip",
        choices=["clip", "frame"],
        help="What one observation is: 'clip' scores each AU over the clips; 'frame' scores each video "
        "over all its frames and AUs, as the publication does, and needs --truth rig (default: clip)",
    )
    parser.add_argument(
        "--truth-threshold",
        type=float,
        default=None,
        metavar="X",
        help="Rig activation above which a cell counts as active; --unit frame only (default: 0.2)",
    )
    parser.add_argument(
        "--prediction-threshold",
        type=float,
        default=None,
        metavar="X",
        help="Rescaled intensity above which a cell counts as detected; --unit frame only (default: 0.2)",
    )
    parser.add_argument(
        "--min-frames",
        type=_frame_count,
        default=1,
        metavar="N",
        help="Frames with presence of at least 0.5 an AU needs for a positive prediction in a clip "
        "(default: 1)",
    )
    _add_analysis_output_args(parser, "facet-metrics-<detector>")
    parser.set_defaults(func=_run_analyze_metrics)


# Presence at or above this counts as the AU being reported in a frame: the
# 1 of a binary detector, and an occurrence probability of at least one half.
REPORTED_PRESENCE = 0.5


def _reported_in_clip(presence, min_frames: int) -> int:
    """Return 1 if an AU's presence reaches ``REPORTED_PRESENCE`` in enough frames.

    Parameters
    ----------
    presence : pandas.Series
        One AU's presence per frame.
    min_frames : int
        Frames it must be reported in.

    Returns
    -------
    int
        1 for a positive prediction, 0 otherwise.
    """
    return int((presence >= REPORTED_PRESENCE).sum() >= min_frames)


def _has_values(table, column: str) -> bool:
    """Return whether a derivative table holds a column with at least one value.

    Parameters
    ----------
    table : pandas.DataFrame
        One clip's derivative table.
    column : str
        Column name, such as ``"AU12"``.

    Returns
    -------
    bool
        True if the column exists and holds a non-NaN value.
    """
    return column in table.columns and bool(table[column].notna().any())


def _clip_score(presence, intensity, au_id: int) -> float:
    """Return a clip's ranking score for one AU, for its ROC curve.

    Parameters
    ----------
    presence : pandas.DataFrame
        The clip's presence table.
    intensity : pandas.DataFrame
        The clip's intensity table.
    au_id : int
        AU identifier.

    Returns
    -------
    float
        The AU's peak intensity over the frames with a value, or its peak
        presence where the detector reports no intensity for it.
    """
    column = f"AU{au_id:02d}"
    table = intensity if _has_values(intensity, column) else presence
    return float(table[column].max())


_METRICS_COLUMNS = ["au_id", "au_name", "n_clips", "positives", "f1", "precision", "recall", "roc_auc"]


def _run_analyze_metrics(args: argparse.Namespace) -> int:
    """Score a detector's derivatives against the animated ground truth.

    With ``--unit frame``, :func:`_run_frame_metrics` scores each video
    against its rig ground truth. The ``task-labels`` truth source reads
    each clip's animated AU from its
    task label, ``task-AU<n>`` or ``task-AUall``. A clip with another task
    label ends the run before any output is written. Each AU is scored over
    the clips with a presence value for it; a clip without one is left out
    of that AU's scores with a warning naming it.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed command, for ``bids_dir``, ``detector``, ``subjects``,
        ``truth``, ``min_frames``, ``output`` and ``overwrite``.

    Returns
    -------
    int
        Exit code: 0; 1, after printing why, when the detector has no
        derivatives, a clip's task label names no AU, or no clip animates
        an AU the detector reports.

    Warns
    -----
    UserWarning
        Naming each clip left out of some AU's scores, and each existing
        output file kept when ``overwrite`` is off.
    """
    from facet.au_detection.bids_processing import discover_derivative_clips
    from facet.au_detection.metrics import AUMetrics

    if args.unit == "frame":
        return _run_frame_metrics(args)

    derivatives = args.bids_dir / "derivatives" / f"facet-{args.detector}"
    clips = discover_derivative_clips(derivatives, subjects=args.subjects)
    if not clips:
        print(f"No {args.detector} derivatives found under {derivatives}.")
        return 1

    refused = _clips_without_au_task(clips)
    if refused:
        print(_task_label_message(refused, args.truth))
        return 1

    truth, predicted, scores = _clip_predictions(clips, args.min_frames)

    # An AU no clip animates has no positive case, hence no recall and no ROC
    # curve, and is left unscored.
    scorable = [au for au in truth.columns if truth[au].sum() > 0]
    if not scorable:
        print("No action unit in these clips was animated, so there is nothing to score.")
        return 1

    metrics = AUMetrics()
    output_dir = args.output or args.bids_dir / "derivatives" / f"facet-metrics-{args.detector}"
    rows = _au_metric_rows(metrics, truth, predicted, scores, scorable)
    _write_analysis_tsv(
        pd.DataFrame(rows, columns=_METRICS_COLUMNS), output_dir / "au_metrics.tsv", args.overwrite
    )
    _write_analysis_json(
        _metrics_summary(metrics, truth, predicted, scorable, args), output_dir / "summary.json", args.overwrite
    )

    print(f"Scored {args.detector} over {len(truth)} clips against {args.truth}; results in {output_dir}")
    return 0


def _task_label_message(stems: list, truth: str) -> str:
    """Return the message naming the clips whose task label names no AU.

    Parameters
    ----------
    stems : list of str
        The clips' filenames up to ``_desc-``.
    truth : str
        The truth source, as ``--truth`` names it.

    Returns
    -------
    str
        The message, naming each clip and the ``task-AU<n>`` labels the
        truth source needs.
    """
    clips = f"Clip {stems[0]} has" if len(stems) == 1 else f"Clips {', '.join(stems)} have"
    return (
        f"{clips} a task label that names no AU. The {truth} truth source reads the animated AU from "
        f"the task label and needs task-AU<n> labels, such as task-AU12, or task-AUall. No metrics "
        f"were written."
    )


def _metrics_summary(metrics, truth, predicted, scorable: list, args: argparse.Namespace) -> dict:
    """Build the metrics summary, with the whole-table scores over the clips with every scored AU.

    Parameters
    ----------
    metrics : AUMetrics
        Computes the whole-table scores.
    truth, predicted : pandas.DataFrame
        One row per clip scored and one column per AU, NaN where the clip
        has no value for the AU.
    scorable : list of int
        The AUs scored.
    args : argparse.Namespace
        The parsed command, for ``detector``, ``truth`` and ``min_frames``.

    Returns
    -------
    dict
        ``n_clips`` counts the clips with a value for at least one AU, and
        ``n_clips_complete`` those with a value for every scored AU, which
        ``subset_accuracy`` and ``hamming_loss`` are computed over. Both
        scores are NaN when no clip is complete.
    """
    complete = truth[scorable].notna().all(axis=1)
    whole_truth = truth.loc[complete, scorable].to_numpy(dtype=int)
    whole_predicted = predicted.loc[complete, scorable].to_numpy(dtype=int)
    any_complete = bool(complete.any())
    return {
        "detector": args.detector,
        "truth": args.truth,
        "n_clips": len(truth),
        "n_clips_complete": int(complete.sum()),
        "min_frames": args.min_frames,
        "scored_aus": scorable,
        "unscorable_aus": [int(au) for au in truth.columns if au not in scorable],
        "subset_accuracy": metrics.subset_accuracy(whole_truth, whole_predicted) if any_complete else np.nan,
        "hamming_loss": metrics.compute_hamming_loss(whole_truth, whole_predicted) if any_complete else np.nan,
    }


def _clip_rows(stem: str, beh: Path, min_frames: int) -> tuple:
    """Read one clip's truth, prediction and ranking score for each AU it has presence values for.

    Parameters
    ----------
    stem : str
        The clip's filename up to ``_desc-``.
    beh : Path
        Directory holding the clip's derivatives.
    min_frames : int
        Frames an AU must be reported in for a positive prediction.

    Returns
    -------
    tuple of dict
        Truth, prediction and score, each mapping AU ID to the clip's
        value. An AU whose presence column is missing or holds no value is
        absent.
    """
    presence = pd.read_csv(beh / f"{stem}_desc-presence_beh.tsv", sep="\t")
    intensity = pd.read_csv(beh / f"{stem}_desc-intensity_beh.tsv", sep="\t")
    animated = _animated_aus(stem)
    au_ids = sorted(
        int(name[2:]) for name in presence.columns if name.startswith("AU") and _has_values(presence, name)
    )
    return (
        {au: int(au in animated) for au in au_ids},
        {au: _reported_in_clip(presence[f"AU{au:02d}"], min_frames) for au in au_ids},
        {au: _clip_score(presence, intensity, au) for au in au_ids},
    )


def _warn_unscored(stem: str, reported: set, all_aus: list) -> None:
    """Warn naming a clip that has no presence value for some AU the other clips report.

    Parameters
    ----------
    stem : str
        The clip's filename up to ``_desc-``.
    reported : set of int
        The AUs the clip has presence values for.
    all_aus : list of int
        The AUs any clip has presence values for.
    """
    if not reported:
        _warn_lost_clip(stem, "the scores")
        return
    missing = [f"AU{au:02d}" for au in all_aus if au not in reported]
    if missing:
        warnings.warn(
            f"Clip {stem} has no presence value for {', '.join(missing)}, so it is left out of the scores of "
            f"{'that AU' if len(missing) == 1 else 'those AUs'}.",
            UserWarning,
        )


def _clip_predictions(clips: list, min_frames: int) -> tuple:
    """Read each clip's truth, prediction and ranking score for every AU it has presence values for.

    Parameters
    ----------
    clips : list of tuple
        ``(subject, stem, beh_dir)`` per clip.
    min_frames : int
        Frames an AU must be reported in for a positive prediction.

    Returns
    -------
    tuple of pandas.DataFrame
        Truth, prediction and score, one row per clip with a presence value
        for at least one AU and one column per AU, NaN where the clip has no
        value for the AU.

    Warns
    -----
    UserWarning
        Naming each clip without a presence value for some AU, or for any
        AU; the clip is left out of those AUs' scores.
    """
    read = [(stem, *_clip_rows(stem, beh, min_frames)) for _, stem, beh in clips]
    all_aus = sorted({au for _, truth, _, _ in read for au in truth})
    for stem, truth, _, _ in read:
        _warn_unscored(stem, set(truth), all_aus)
    read = [row for row in read if row[1]]
    tables = [pd.DataFrame([row[index] for row in read], columns=all_aus) for index in (1, 2, 3)]
    return tuple(tables)


def _au_metric_rows(metrics, truth, predicted, scores, scorable: list) -> list:
    """Return the clip count, F1, precision, recall and ROC AUC of each scorable AU as table rows.

    Each AU is scored over the clips with a value for it, whose number is
    ``n_clips``.

    Parameters
    ----------
    metrics : AUMetrics
        Computes the scores.
    truth, predicted : pandas.DataFrame
        One row per clip and one column per AU, NaN where the clip has no
        value for the AU.
    scores : pandas.DataFrame
        Each clip's ranking score per AU, for the ROC curves, NaN where the
        clip has no value for the AU.
    scorable : list of int
        The AUs at least one clip animates.

    Returns
    -------
    list of dict
        One row per AU in ``scorable``, keyed by ``_METRICS_COLUMNS``.
    """
    from facet.au_detection.config import AU_NAMES

    valid = {au: truth[au].notna() for au in scorable}
    true = {au: truth.loc[valid[au], au].to_numpy(dtype=int) for au in scorable}
    pred = {au: predicted.loc[valid[au], au].to_numpy(dtype=int) for au in scorable}
    auc = metrics.auc_roc_per_au(true, {au: scores.loc[valid[au], au].to_numpy(dtype=float) for au in scorable})
    rows = []
    for au in scorable:
        precision, recall = metrics.compute_precision_recall(true[au], pred[au])
        rows.append(
            {
                "au_id": au,
                "au_name": AU_NAMES.get(au, ""),
                "n_clips": int(valid[au].sum()),
                "positives": int(true[au].sum()),
                "f1": metrics.compute_f1_score(true[au], pred[au], au_id=au),
                "precision": precision,
                "recall": recall,
                "roc_auc": auc.get(au, np.nan),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# analyze metrics --unit frame and analyze alignment
#
# Both pair each clip's rescaled intensities with its rig ground truth under
# derivatives/groundtruth, as facet dataset reference writes it.
# ---------------------------------------------------------------------------

_RIG_SUFFIX = "_desc-rig_beh.tsv"
_FRAME_METRIC_KEYS = ["TP", "FP", "TN", "FN", "TPR", "FPR", "F1", "AUC"]


def _rig_truth_paths(bids_dir: Path) -> dict:
    """Return each clip's rig ground-truth table under ``derivatives/groundtruth``, by stem.

    Parameters
    ----------
    bids_dir : Path
        Root of the BIDS dataset.

    Returns
    -------
    dict of str to Path
        The clip's filename up to ``_desc-`` to its rig table.
    """
    root = bids_dir / "derivatives" / "groundtruth"
    paths = list(root.glob(f"sub-*/beh/*{_RIG_SUFFIX}")) + list(root.glob(f"sub-*/ses-*/beh/*{_RIG_SUFFIX}"))
    return {path.name[: -len(_RIG_SUFFIX)]: path for path in sorted(paths)}


def _rig_pairs(args: argparse.Namespace):
    """Pair each detector clip's rescaled intensities with its rig ground truth.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed command, for ``bids_dir``, ``detector`` and ``subjects``.

    Returns
    -------
    list of tuple or None
        ``(stem, truth, prediction)`` per clip with a rig table, both tables
        indexed by ``frame_id``; None, after printing why, when there is no
        ground truth, no derivative, or no clip with both.

    Warns
    -----
    UserWarning
        Naming each detector clip without a rig table, which is left out.
    """
    from facet.au_detection.bids_processing import discover_derivative_clips

    truth_paths = _rig_truth_paths(args.bids_dir)
    if not truth_paths:
        print(
            f"No rig ground truth under {args.bids_dir / 'derivatives' / 'groundtruth'}. Write it with "
            f"facet dataset reference --bids-dir {args.bids_dir}."
        )
        return None
    derivatives = args.bids_dir / "derivatives" / f"facet-{args.detector}"
    clips = discover_derivative_clips(derivatives, subjects=args.subjects)
    if not clips:
        print(f"No {args.detector} derivatives found under {derivatives}.")
        return None
    pairs = []
    for _, stem, beh in clips:
        if stem not in truth_paths:
            warnings.warn(f"Clip {stem} has no rig ground truth and is left out.", UserWarning)
            continue
        truth = pd.read_csv(truth_paths[stem], sep="\t").set_index("frame_id")
        prediction = pd.read_csv(beh / f"{stem}_desc-intensityRescaled_beh.tsv", sep="\t").set_index("frame_id")
        pairs.append((stem, truth, prediction))
    if not pairs:
        print(f"No {args.detector} clip has a rig ground truth to compare with.")
        return None
    return pairs


def _shared_aus(pairs: list) -> list:
    """Return the AUs of the rig ground truth that every prediction reports, warning about the others.

    Parameters
    ----------
    pairs : list of tuple
        ``(stem, truth, prediction)`` per clip.

    Returns
    -------
    list of str
        AU column names, in the order of the first rig table.

    Warns
    -----
    UserWarning
        Naming the rig AUs some prediction does not report, which are left
        out.
    """
    rig_aus = [column for column in pairs[0][1].columns if column.startswith("AU")]
    shared = [au for au in rig_aus if all(_has_values(prediction, au) for _, _, prediction in pairs)]
    missing = [au for au in rig_aus if au not in shared]
    if missing:
        warnings.warn(
            f"The {', '.join(missing)} rig ground truth has no prediction in every clip and is left out.",
            UserWarning,
        )
    return shared


def _clip_cells(stem: str, truth, prediction, aus: list) -> tuple:
    """Return a clip's truth and prediction over the frames both tables hold, warning about the rest.

    Parameters
    ----------
    stem : str
        The clip's filename up to ``_desc-``.
    truth, prediction : pandas.DataFrame
        Indexed by ``frame_id``.
    aus : list of str
        AU columns to keep.

    Returns
    -------
    tuple of pandas.DataFrame
        The two tables over the shared frames and ``aus``.

    Warns
    -----
    UserWarning
        When the two tables cover different frames, naming the clip.
    """
    frames = truth.index.intersection(prediction.index)
    if len(frames) != len(truth.index) or len(frames) != len(prediction.index):
        warnings.warn(
            f"Clip {stem}: the ground truth covers {len(truth.index)} frames and the prediction "
            f"{len(prediction.index)}; the {len(frames)} frames both cover are compared.",
            UserWarning,
        )
    return truth.loc[frames, aus], prediction.loc[frames, aus]


def _clip_entities(stem: str) -> dict:
    """Return a clip's subject, task and variant from its filename stem.

    Parameters
    ----------
    stem : str
        The clip's filename up to ``_desc-``.

    Returns
    -------
    dict
        ``clip``, ``subject``, ``task`` and ``variant``, None where absent.
    """
    entities = dict(part.split("-", 1) for part in stem.split("_") if "-" in part)
    return {
        "clip": stem,
        "subject": entities.get("sub"),
        "task": entities.get("task"),
        "variant": entities.get("variant"),
    }


def _run_frame_metrics(args: argparse.Namespace) -> int:
    """Score each video's frames and AUs against its rig ground truth.

    Each clip is scored with
    :func:`~facet.au_detection.metrics.frame_classification_metrics` over
    the AUs both sides report, on the rescaled intensities. Writes
    ``frame_metrics.tsv``, one row per video, and ``summary.json``.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed command, for ``bids_dir``, ``detector``, ``subjects``,
        ``truth_threshold``, ``prediction_threshold``, ``output`` and
        ``overwrite``.

    Returns
    -------
    int
        Exit code: 0; 1, after printing why, when no clip pairs with a rig
        ground truth.
    """
    from facet.au_detection.metrics import frame_classification_metrics

    pairs = _rig_pairs(args)
    if pairs is None:
        return 1
    aus = _shared_aus(pairs)
    truth_threshold = 0.2 if args.truth_threshold is None else args.truth_threshold
    prediction_threshold = 0.2 if args.prediction_threshold is None else args.prediction_threshold
    rows = []
    for stem, truth, prediction in pairs:
        truth_cells, prediction_cells = _clip_cells(stem, truth, prediction, aus)
        scores = frame_classification_metrics(truth_cells, prediction_cells, truth_threshold, prediction_threshold)
        rows.append({**_clip_entities(stem), **scores})
    table = pd.DataFrame(rows, columns=["clip", "subject", "task", "variant", *_FRAME_METRIC_KEYS])
    summary = {
        "detector": args.detector,
        "truth": "rig",
        "unit": "frame",
        "truth_threshold": truth_threshold,
        "prediction_threshold": prediction_threshold,
        "n_clips": len(table),
        "aus": aus,
        **{f"mean_{key}": float(table[key].mean()) for key in ("TPR", "FPR", "F1", "AUC")},
    }
    output_dir = args.output or args.bids_dir / "derivatives" / f"facet-metrics-{args.detector}"
    _write_analysis_tsv(table, output_dir / "frame_metrics.tsv", args.overwrite)
    _write_analysis_json(summary, output_dir / "summary.json", args.overwrite)
    print(
        f"Scored {args.detector} frame by frame over {len(table)} clips against the rig; results in {output_dir}"
    )
    return 0


def _build_alignment_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the 'analyze alignment' subcommand, which runs ``_run_analyze_alignment``.

    Parameters
    ----------
    subparsers : argparse._SubParsersAction
        The subcommand group the parser is added to.
    """
    parser = subparsers.add_parser(
        "alignment",
        help="Correlate a detector's output with the rig ground truth over time",
    )
    _add_bids_dir_arg(parser)
    _add_detector_arg(parser, "correlate")
    _add_subjects_arg(parser, "correlate")
    parser.add_argument(
        "--max-lag",
        type=_frame_count_or_zero,
        default=None,
        metavar="N",
        help="Largest lag in the profiles, in cells of the trace (default: a quarter of the trace)",
    )
    _add_analysis_output_args(parser, "facet-alignment-<detector>")
    parser.set_defaults(func=_run_analyze_alignment)


def _frame_count_or_zero(value: str) -> int:
    """Parse a whole number of at least 0 for an argparse option.

    Parameters
    ----------
    value : str
        The option's value.

    Returns
    -------
    int
        The number.

    Raises
    ------
    argparse.ArgumentTypeError
        If the value is not a whole number of at least 0.
    """
    if not value.isdigit():
        raise argparse.ArgumentTypeError(f"expected a whole number of at least 0, got {value!r}")
    return int(value)


def _has_variance(truth, prediction) -> bool:
    """Return whether two tables both vary over the cells they both hold a value for.

    Parameters
    ----------
    truth, prediction : pandas.DataFrame
        Frames by AUs.

    Returns
    -------
    bool
        False when either is constant over the shared cells.
    """
    truth_values, prediction_values = truth.to_numpy(dtype=float), prediction.to_numpy(dtype=float)
    shared = ~np.isnan(truth_values) & ~np.isnan(prediction_values)
    return all(
        values.size > 0 and values.max() > values.min()
        for values in (truth_values[shared], prediction_values[shared])
    )


def _run_analyze_alignment(args: argparse.Namespace) -> int:
    """Correlate each video's prediction with its rig ground truth at every lag.

    Each clip is correlated with
    :func:`~facet.au_detection.temporal.cross_correlation_with_truth` over
    the AUs both sides report, on the rescaled intensities. Writes
    ``alignment.tsv`` with each video's zero-lag correlation,
    ``lag_profiles.tsv`` with every lag, and ``summary.json``.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed command, for ``bids_dir``, ``detector``, ``subjects``,
        ``max_lag``, ``output`` and ``overwrite``.

    Returns
    -------
    int
        Exit code: 0; 1, after printing why, when no clip pairs with a rig
        ground truth or every paired clip is left out.

    Warns
    -----
    UserWarning
        Naming each clip whose truth or prediction has no variance, which
        leaves its correlation undefined and is left out.
    """
    from facet.au_detection.temporal import cross_correlation_with_truth

    pairs = _rig_pairs(args)
    if pairs is None:
        return 1
    aus = _shared_aus(pairs)
    rows, profiles = [], []
    for stem, truth, prediction in pairs:
        truth_cells, prediction_cells = _clip_cells(stem, truth, prediction, aus)
        if not _has_variance(truth_cells, prediction_cells):
            warnings.warn(
                f"Clip {stem}: the truth or the prediction has no variance; it is left out.", UserWarning
            )
            continue
        lags, correlation = cross_correlation_with_truth(truth_cells, prediction_cells, max_lag=args.max_lag)
        rows.append({**_clip_entities(stem), "r": float(correlation[lags == 0][0])})
        profiles.append(pd.DataFrame({"clip": stem, "lag": lags, "correlation": correlation}))
    if not rows:
        print("Every clip is left out, and no alignment was computed.")
        return 1
    table = pd.DataFrame(rows, columns=["clip", "subject", "task", "variant", "r"])
    summary = {
        "detector": args.detector,
        "n_clips": len(table),
        "aus": aus,
        "max_lag": args.max_lag,
        "mean_r": float(table["r"].mean()),
        "median_r": float(table["r"].median()),
    }
    output_dir = args.output or args.bids_dir / "derivatives" / f"facet-alignment-{args.detector}"
    _write_analysis_tsv(table, output_dir / "alignment.tsv", args.overwrite)
    _write_analysis_tsv(pd.concat(profiles, ignore_index=True), output_dir / "lag_profiles.tsv", args.overwrite)
    _write_analysis_json(summary, output_dir / "summary.json", args.overwrite)
    print(f"Correlated {args.detector} with the rig over {len(table)} clips; results in {output_dir}")
    return 0


if __name__ == "__main__":
    main()
