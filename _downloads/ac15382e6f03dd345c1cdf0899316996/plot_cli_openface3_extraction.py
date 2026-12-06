"""
Command line: OpenFace 3.0 AU detection
=======================================

This example runs OpenFace 3.0 over a BIDS dataset from the command line. Use
it when you want action units, emotion and head pose from one deep-learning
model.

``facet detect bids --detector openface3`` runs OpenFace 3.0, described in
:ref:`openface3`, inside the ``facet-openface3.sif`` image from
:ref:`examples_images` over one subject of the publication stimuli in
:ref:`examples_data`. ``facet analyze temporal`` then analyzes the result on
your host.
"""

import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# %%
# Detector and dataset
# --------------------
# Find the dataset and the image, and check the image's facet version. The
# image starts ``facet`` when it runs, as :ref:`running_images` explains.

# The first path that exists holds the dataset; the gallery runs from examples/cli.
_DATA_CANDIDATES = (
    Path("../data/ds-facet"),
    Path("data/ds-facet"),
    Path("examples/data/ds-facet"),
)
DATA_ROOT = next((path for path in _DATA_CANDIDATES if path.is_dir()), _DATA_CANDIDATES[0]).resolve()

# The first path that exists holds the image.
_IMAGE_CANDIDATES = (
    Path("../containers/facet-openface3.sif"),
    Path("examples/containers/facet-openface3.sif"),
)
IMAGE = next((path for path in _IMAGE_CANDIDATES if path.is_file()), _IMAGE_CANDIDATES[0]).resolve()
SUBJECT = "Ada"
ENGINE = "apptainer"

completed = subprocess.run([ENGINE, "run", IMAGE, "--version"], capture_output=True, text=True, check=True)
print(completed.stdout + completed.stderr)

# %%
# Detection
# ---------
# Run Ada's clips in the image:
#
# - ``--nv`` passes in the host's NVIDIA GPU.
# - ``--bind`` mounts the dataset's parent directory at ``/data``.
# - ``--subjects`` limits the run to Ada.
#
# :ref:`running_images` gives the Podman and Docker forms. For each clip, the
# output shows the model's messages, which name the device used, and ends with
# the number of videos and files written. :ref:`openface3_configuration` covers
# the device.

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
        "openface3",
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
# Count Ada's files: six kinds, one file of each per clip.
# :ref:`openface3_outputs` lists their columns.

beh = DATA_ROOT / "derivatives" / "facet-openface3" / f"sub-{SUBJECT}" / "beh"
written = sorted(beh.glob("*.tsv"))
modes = sorted({path.name.split("_desc-")[1].replace("_beh.tsv", "") for path in written})

print(f"{len(written)} files for sub-{SUBJECT}, {len(modes)} kinds:")
for mode in modes:
    print(f"  desc-{mode}: {sum(1 for p in written if f'desc-{mode}_beh.tsv' in p.name)}")

# %%
# Print the first rows of the intensity file of Ada's AU12 clip: a row per
# frame and a column per AU.

completed = subprocess.run(
    ["head", "-3", str(beh / f"sub-{SUBJECT}_task-AU12_recording-video_desc-intensity_beh.tsv")],
    capture_output=True,
    text=True,
    check=True,
)
print(completed.stdout + completed.stderr)

# %%
# Animated action units
# ---------------------
# The panels show the animated AU of each of Ada's single-AU clips that
# OpenFace 3.0 reports. Each clip starts and ends neutral and peaks in the
# middle. A detector that tracks it rises and falls once per panel.
#
# .. important::
#
#    Compare the shapes of the traces. OpenFace 3.0 reports cosine scores, and
#    these do not map to FACS levels, as :ref:`detector_capabilities` explains.

TRACE_COLORS = {"intensity": "#4c72b0", "presence": "#dd8452"}

traces = []
for intensity_path in sorted(beh.glob("*_recording-video_desc-intensity_beh.tsv")):
    # The task entity names the AU; its trace comes from intensity, or else presence.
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
figure.suptitle(f"OpenFace 3.0, {beh.parent.name}: the animated AU of each single-AU clip")
figure.tight_layout()

# %%
# Temporal analysis
# -----------------
# On your host, ``facet analyze temporal`` works on the derivatives with no
# container. The log names the number of clips analyzed and where the results
# went.

completed = subprocess.run(
    [
        "facet",
        "analyze",
        "temporal",
        "--bids-dir",
        str(DATA_ROOT),
        "--detector",
        "openface3",
        "--subjects",
        SUBJECT,
        "--overwrite",
    ],
    capture_output=True,
    text=True,
    check=True,
)
print(completed.stdout + completed.stderr)

# %%
# Python equivalent
# -----------------
# :ref:`sphx_glr_auto_examples_python_plot_openface3_au_extraction.py` runs
# the same detection over all four subjects with
# :func:`~facet.au_detection.bids_processing.process_bids_openface`.
