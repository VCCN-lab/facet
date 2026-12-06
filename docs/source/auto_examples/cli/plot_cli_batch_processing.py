"""
Command line: batch processing and performance
==============================================

This example runs a detector over many videos with one command, through ``facet
detect directory`` and ``facet detect bids``. Use it when you have a folder of
clips or a whole dataset to process.

If your videos sit in a flat folder, ``detect directory`` builds a BIDS-like
project around them. If they already form a BIDS dataset, use ``detect bids``.
Both routes run here with py-feat through ``subprocess``: the directory route
on three of Ada's clips and the BIDS route on all of Ada's, from the
publication stimuli described in :ref:`examples_data`.
"""

import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# %%
# Directory route
# ---------------
# First, link the three clips into a folder of their own and run the directory
# route on it:
#
# - ``--input-dir`` points to the clips.
# - ``--output`` and ``--name`` set where the project is created and its name.
# - ``--overwrite`` replaces the files of an earlier run.
#
# The command names each clip and ends with the number of videos and output
# files. The listing shows the project's directories, which
# :ref:`directory_detection` describes.

# The first path that exists holds the dataset; the gallery runs from examples/cli.
_DATA_CANDIDATES = (
    Path("../data/ds-facet"),
    Path("data/ds-facet"),
    Path("examples/data/ds-facet"),
)
DATA_ROOT = next((path for path in _DATA_CANDIDATES if path.is_dir()), _DATA_CANDIDATES[0]).resolve()
# The three clips of the avatar Ada that the batch runs on.
CLIPS = [
    DATA_ROOT / "sub-Ada" / "beh" / f"sub-Ada_task-{task}_recording-video_beh.avi"
    for task in ("AU01", "AU02", "AU12")
]
WORKSPACE = Path(tempfile.mkdtemp(prefix="facet-cli-batch-"))

source = WORKSPACE / "videos"
source.mkdir()
for clip in CLIPS:
    (source / clip.name).symlink_to(clip)
completed = subprocess.run(["ls", "-1", str(source)], capture_output=True, text=True, check=True)
print(completed.stdout + completed.stderr)

completed = subprocess.run(
    [
        "facet",
        "detect",
        "directory",
        "--input-dir",
        str(source),
        "--detector",
        "pyfeat",
        "--output",
        str(WORKSPACE / "out"),
        "--name",
        "ds-Batch",
        "--overwrite",
    ],
    capture_output=True,
    text=True,
    check=True,
)
print(completed.stdout + completed.stderr)

completed = subprocess.run(
    ["find", str(WORKSPACE / "out"), "-maxdepth", "3", "-type", "d"], capture_output=True, text=True, check=True
)
print(completed.stdout + completed.stderr)

# %%
# AU12 intensity over the clip
# ----------------------------
# Output files carry the name of their clip. Plot the ``AU12`` column of the
# ``desc-intensity`` file of Ada's AU12 clip. If py-feat follows the animation,
# the trace rises and falls with it.

batch_table = (
    WORKSPACE
    / "out"
    / "ds-Batch"
    / "derivatives"
    / "facet-pyfeat"
    / "sub-Ada_task-AU12_recording-video_beh_desc-intensity_beh.tsv"
)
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
# ``detect bids`` stores its results in the dataset's own ``derivatives/``, and
# ``--subjects`` limits the run to Ada. The command lists her 17 clips, then
# the number of videos and output files. :ref:`bids_detection` describes the
# run.

completed = subprocess.run(
    [
        "facet",
        "detect",
        "bids",
        "--bids-dir",
        str(DATA_ROOT),
        "--detector",
        "pyfeat",
        "--subjects",
        "Ada",
    ],
    capture_output=True,
    text=True,
    check=True,
)
print(completed.stdout + completed.stderr)

# %%
# JSON sidecars
# -------------
# Next to each table, the directory route saves a JSON sidecar describing its
# columns. Here's the start of the one for the plotted table.
#
# .. note::
#
#    Only the directory route creates JSON sidecars.

completed = subprocess.run(
    ["head", "-12", str(batch_table.with_suffix(".json"))], capture_output=True, text=True, check=True
)
print(completed.stdout + completed.stderr)

# %%
# Python equivalent
# -----------------
# :ref:`sphx_glr_auto_examples_python_plot_batch_processing.py` runs the same
# routes from Python. It also times a loop of single-video calls to measure the
# throughput of your machine. :ref:`detector_configuration` lists the flags
# that change it.
