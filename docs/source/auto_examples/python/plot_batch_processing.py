"""
Detection: batch processing and performance
===========================================

This example runs a detector over many videos at once, through the directory
route, the BIDS route and a loop over the single-video API. Use it when you
have a folder of clips or a whole dataset to process.

For a flat folder,
:func:`~facet.au_detection.bids_processing.process_video_directory` builds a
BIDS-like project around it. For an organized dataset, use
:func:`~facet.au_detection.bids_processing.process_bids_openface`. A loop over
:func:`~facet.au_detection.api.detect_aus_from_video` keeps the results in
memory. :func:`~facet.au_detection.bids_processing.discover_video_files` and
:func:`~facet.au_detection.bids_processing.discover_bids_videos` show you the
videos a route will process. The example runs py-feat on three of Ada's clips
from the publication stimuli described in :ref:`examples_data`.
"""

import importlib.util
import shutil
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from facet.au_detection.api import detect_aus_from_video
from facet.au_detection.bids_processing import (
    discover_bids_videos,
    discover_video_files,
    process_video_directory,
)

# %%
# Directory route
# ---------------
# Start by copying the three clips into a folder of their own, then run the
# directory route on it and list the start of the project it builds. Each clip
# gets one TSV per output, such as emotions, head pose and intensity, with a
# JSON sidecar beside each. :ref:`directory_detection` describes the project
# and what a rerun does with existing files.

# The dataset is the first path that exists; the gallery runs from examples/python.
_DATA_CANDIDATES = (
    Path("../data/ds-facet"),
    Path("data/ds-facet"),
    Path("examples/data/ds-facet"),
)
DATA_ROOT = next((path for path in _DATA_CANDIDATES if path.is_dir()), _DATA_CANDIDATES[0])
# The three clips of the avatar Ada that the batch runs on.
CLIPS = [
    DATA_ROOT / "sub-Ada" / "beh" / f"sub-Ada_task-{task}_recording-video_beh.avi"
    for task in ("AU01", "AU02", "AU12")
]

available = importlib.util.find_spec("feat") is not None
workspace = Path(tempfile.mkdtemp(prefix="facet-batch-"))

source = workspace / "videos"
source.mkdir()
for path in CLIPS:
    shutil.copy(path, source / path.name)

print(f"{len(discover_video_files(source))} videos found in {source.name}")

if available:
    summary = process_video_directory(
        input_dir=source,
        output_dir=workspace / "out",
        dataset_name="ds-Batch",
        detector_version="pyfeat",
    )
    print(f"processed {summary['videos_processed']} videos")
    print(f"project at {Path(summary['project_dir']).name}")

    for path in sorted(Path(summary["project_dir"]).rglob("*"))[:12]:
        print(f"  {path.relative_to(summary['project_dir'])}")

# %%
# AU12 intensity over the clip
# ----------------------------
# The directory route names each clip's files after the clip. Here you plot
# ``AU12`` from the ``desc-intensity`` file of Ada's AU12 clip. If the trace
# rises and falls with the animation, py-feat is following it.

batch_table = (
    workspace
    / "out"
    / "ds-Batch"
    / "derivatives"
    / "facet-pyfeat"
    / "sub-Ada_task-AU12_recording-video_beh_desc-intensity_beh.tsv"
)
if available:
    table = pd.read_csv(batch_table, sep="\t")
    figure, axis = plt.subplots(figsize=(8, 3.5))
    axis.plot(table["frame_id"], table["AU12"], color="#4c72b0")
    axis.set_xlabel("frame")
    axis.set_ylabel("AU12 intensity")
    axis.set_title("py-feat, sub-Ada_task-AU12_recording-video", fontsize=10)
    figure.tight_layout()

# %%
# BIDS route
# ----------
# Before you start a BIDS run, check what it covers with
# ``discover_bids_videos``, which lists the videos the route walks. The counts
# per subject differ because two animations are missing from the deposit. To
# process the dataset, call
# ``process_bids_openface(bids_root=DATA_ROOT, detector_version="pyfeat")``.
# :ref:`bids_detection` describes the ``derivatives/`` it creates in the
# dataset.

videos = discover_bids_videos(DATA_ROOT)
print(f"{len(videos)} videos discovered")

by_subject = {}
for path in videos:
    by_subject.setdefault(path.parent.parent.name, []).append(path.name)
for subject, names in sorted(by_subject.items()):
    print(f"  {subject}: {len(names)} clips")

# %%
# Single-video loop
# -----------------
# When you want the results in memory, loop over ``detect_aus_from_video``.
# You decide what to write, and you can change settings per video. Here you
# time one call per clip and plot the frames per second on your machine.
# :ref:`detector_configuration` lists the settings that change the rate.
#
# .. note::
#
#    The rates in this plot include model loading, because each call builds
#    its own detector. The BIDS and directory routes build it once per run.
#    Expect a higher rate from them.

if available:
    rows = []
    for path in CLIPS:
        started = time.perf_counter()
        frames = detect_aus_from_video(path, detector="pyfeat")
        rows.append(
            {
                "clip": path.name.split("task-")[1].split("_")[0],
                "frames": len(frames),
                "seconds": time.perf_counter() - started,
            }
        )

    timings = pd.DataFrame(rows)
    timings["fps"] = timings["frames"] / timings["seconds"]
    print(timings.to_string(index=False, float_format="{:.2f}".format))

if available and len(rows) > 1:
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(timings["clip"], timings["fps"], color="#4c72b0")
    ax.set_ylabel("frames per second")
    ax.set_xlabel("clip")
    ax.set_title("py-feat frames per second, including model loading")
    fig.tight_layout()

# %%
# Command-line equivalent
# -----------------------
# :ref:`sphx_glr_auto_examples_cli_plot_cli_batch_processing.py` runs
# ``facet detect directory`` and ``facet detect bids`` on the same material.
# The analysis examples, such as
# :ref:`sphx_glr_auto_examples_python_plot_displacement_analysis.py`, start
# from the derivatives these routes create.
