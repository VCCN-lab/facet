"""
Command line: OpenFace 2.x AU detection
=======================================

This example runs OpenFace 2.x over a BIDS dataset from the command line. Use
it when you need 3D landmarks and 6-DoF head pose, the inputs of displacement
analysis that only OpenFace 2.x provides.

OpenFace 2.x is the ``FeatureExtraction`` binary that :ref:`openface2`
describes. It runs here from the ``facet-openface2.sif`` image in
:ref:`examples_images`. ``facet detect bids --detector openface2`` runs it over
one subject of the publication stimuli described in :ref:`examples_data`, and
``apptainer exec`` lets you reach the binary itself.
"""

import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# %%
# Detector and dataset
# --------------------
# Every detector image starts ``facet`` when it runs, as :ref:`running_images`
# explains.
#
# .. note::
#
#    Build ``facet-openface2.sif`` before you run this example.
#    :ref:`examples_images` shows you how.
#
# First, find the dataset and the image, and check which facet version the
# image contains:

# The first path that exists holds the dataset; the gallery runs from examples/cli.
_DATA_CANDIDATES = (
    Path("../data/ds-facet"),
    Path("data/ds-facet"),
    Path("examples/data/ds-facet"),
)
DATA_ROOT = next((path for path in _DATA_CANDIDATES if path.is_dir()), _DATA_CANDIDATES[0]).resolve()

# The first path that exists holds the image; examples/README.rst shows how to build it.
_IMAGE_CANDIDATES = (
    Path("../containers/facet-openface2.sif"),
    Path("examples/containers/facet-openface2.sif"),
)
IMAGE = next((path for path in _IMAGE_CANDIDATES if path.is_file()), _IMAGE_CANDIDATES[0]).resolve()
SUBJECT = "Ada"
ENGINE = "apptainer"

completed = subprocess.run([ENGINE, "run", IMAGE, "--version"], capture_output=True, text=True, check=True)
print(completed.stdout + completed.stderr)

# %%
# Detection
# ---------
# Next, run Ada's clips in the image:
#
# - ``--nv`` passes in the host's NVIDIA GPU.
# - ``--cleanenv`` keeps the host environment out.
# - ``--bind`` mounts the dataset's parent directory at ``/data``.
# - ``--subjects`` limits the run to Ada.
#
# :ref:`running_images` gives the Podman and Docker forms. The output lists
# each clip, then the number of videos and files written:

completed = subprocess.run(
    [
        ENGINE,
        "run",
        "--nv",
        "--cleanenv",
        "--bind",
        f"{DATA_ROOT.parent}:/data",
        IMAGE,
        "detect",
        "bids",
        "--bids-dir",
        f"/data/{DATA_ROOT.name}",
        "--detector",
        "openface2",
        "--subjects",
        SUBJECT,
    ],
    capture_output=True,
    text=True,
    check=True,
)
print(completed.stdout + completed.stderr)

# %%
# Written derivatives
# -------------------
# Group Ada's files by ``desc`` entity: seven kinds, one file per clip.
# :ref:`openface2_outputs` describes their columns:

beh = DATA_ROOT / "derivatives" / "facet-openface2" / f"sub-{SUBJECT}" / "beh"
written = sorted(beh.glob("*.tsv"))
modes = sorted({path.name.split("_desc-")[1].replace("_beh.tsv", "") for path in written})

print(f"{len(written)} files for sub-{SUBJECT}, {len(modes)} kinds:")
for mode in modes:
    print(f"  desc-{mode}: {sum(1 for p in written if f'desc-{mode}_beh.tsv' in p.name)}")

# %%
# Animated action units
# ---------------------
# Each of Ada's single-AU clips moves from neutral to a peak and back. A
# detector that tracks the animation shows one rise and one fall. Each panel
# plots the clip's animated AU as intensity, or as presence where the axis
# label says presence.

TRACE_COLORS = {"intensity": "#4c72b0", "presence": "#dd8452"}

traces = []
for intensity_path in sorted(beh.glob("*_recording-video_desc-intensity_beh.tsv")):
    # The task entity names the AU; its trace comes from the intensity file, or from presence.
    au = intensity_path.name.split("task-")[1].split("_")[0]
    for kind in TRACE_COLORS:
        path = intensity_path.with_name(intensity_path.name.replace("desc-intensity", f"desc-{kind}"))
        table = pd.read_csv(path, sep="\t")
        if au in table.columns:
            traces.append((au, kind, table))
            break

# Panels fill rows of five.
columns = min(5, len(traces))
rows = -(-len(traces) // columns)
figure, axes = plt.subplots(rows, columns, figsize=(2.6 * columns, 2.3 * rows + 0.6), sharex=True, squeeze=False)
for axis, (au, kind, table) in zip(axes.ravel(), traces):
    axis.plot(table["frame_id"], table[au], color=TRACE_COLORS[kind])
    axis.set_title(f"{au} clip", fontsize=9)
    axis.set_xlabel("frame", fontsize=8)
    axis.set_ylabel(f"{au} {kind}", fontsize=8)
for axis in axes.ravel()[len(traces) :]:
    axis.remove()
figure.suptitle(f"OpenFace 2.x, {beh.parent.name}: the animated AU of each single-AU clip")
figure.tight_layout()

# %%
# Detector binary
# ---------------
# ``apptainer exec`` bypasses the image's runscript, as :ref:`running_images`
# explains. Use it to reach ``FeatureExtraction`` and print its path and the
# start of its help text:

completed = subprocess.run(
    [
        ENGINE,
        "exec",
        "--cleanenv",
        IMAGE,
        "bash",
        "-c",
        "command -v FeatureExtraction && FeatureExtraction -help 2>&1 | head -3",
    ],
    capture_output=True,
    text=True,
    check=True,
)
print(completed.stdout + completed.stderr)

# %%
# Head-pose file
# --------------
# Print the first rows of the ``desc-headpose`` file of Ada's AU12 clip: a
# ``frame_id`` column and the head's pitch, yaw and roll in radians:

headpose = beh / f"sub-{SUBJECT}_task-AU12_recording-video_desc-headpose_beh.tsv"
completed = subprocess.run(["head", "-3", str(headpose)], capture_output=True, text=True, check=True)
print(completed.stdout + completed.stderr)

# %%
# Python equivalent
# -----------------
# :ref:`sphx_glr_auto_examples_python_plot_openface2_au_extraction.py` runs
# the same detection with
# :func:`~facet.au_detection.bids_processing.process_bids_openface` over all
# four subjects. There, a ``DetectorConfig`` can switch single outputs off,
# as :ref:`skipping_outputs` shows.
