"""
OpenFace 3.0: AU detection
==========================

This example runs OpenFace 3.0 over a BIDS dataset and loads its derivatives.
Use it when you want action units, emotion and head pose from one
deep-learning model.

You run OpenFace 3.0 with
:func:`~facet.au_detection.bids_processing.process_bids_openface` over the
publication stimuli described in :ref:`examples_data`. It runs on your host
when ``openface`` imports there, and in the ``facet-openface3.sif`` image from
:ref:`examples_images` when it does not.
"""

import importlib.util
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from facet.au_detection.bids_processing import process_bids_openface
from facet.au_detection.config import AU_NAMES, OPENFACE3_CONFIG, STANDARD_AU_SETS

# %%
# Detector and dataset
# --------------------
# Find the dataset and print the eight AUs OpenFace 3.0 reports.
# :ref:`openface3` shows you how to install the detector and gives its
# license.

# The dataset is the first path that exists; the gallery runs from examples/python.
_DATA_CANDIDATES = (
    Path("../data/ds-facet"),
    Path("data/ds-facet"),
    Path("examples/data/ds-facet"),
)
# .resolve() follows a symlinked dataset to its target.
DATA_ROOT = next((path for path in _DATA_CANDIDATES if path.is_dir()), _DATA_CANDIDATES[0]).resolve()
DERIVATIVES = DATA_ROOT / "derivatives" / "facet-openface3"

aus = STANDARD_AU_SETS["openface3"]
print(f"OpenFace 3.0 reports {len(aus)} AUs: {aus}")
for au_id in aus:
    print(f"  AU{au_id:02d} {AU_NAMES[au_id]}")

# %%
# Detection
# ---------
# Next, run the detector on every video. Where ``openface`` does not import,
# the example runs the same call with the image's Python through
# ``apptainer exec``, as :ref:`running_images` explains. The last line counts
# the videos and subjects.

available = importlib.util.find_spec("openface") is not None
print(f"openface importable on this host: {available}")

if available:
    summary = process_bids_openface(bids_root=DATA_ROOT, detector_version="openface3")
    print(f"processed {summary['videos_processed']} videos for {summary['subjects']}")
else:
    # The image is the first path that exists.
    image_candidates = (Path("../containers/facet-openface3.sif"), Path("examples/containers/facet-openface3.sif"))
    image = next((path for path in image_candidates if path.is_file()), image_candidates[0]).resolve()
    # The image's Python runs this on the dataset, bound to /data.
    code = (
        "from facet.au_detection.bids_processing import process_bids_openface\n"
        f"summary = process_bids_openface(bids_root='/data/{DATA_ROOT.name}', detector_version='openface3')\n"
        "print(f\"processed {summary['videos_processed']} videos for {summary['subjects']}\")\n"
    )
    completed = subprocess.run(
        [
            "apptainer",
            "exec",
            "--nv",
            "--cleanenv",
            "--bind",
            f"{DATA_ROOT.parent}:/data",
            str(image),
            "/opt/venv/bin/python",
            "-c",
            code,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    print(completed.stdout.strip())

# %%
# Written derivatives
# -------------------
# Count the files of each of the six kinds. You should see one per video, and
# :ref:`openface3_outputs` lists their columns.

written = sorted(DERIVATIVES.glob("sub-*/beh/*.tsv"))

if not written:
    print("No derivatives found. Run the detector in its container first:")
    print("  facet detect bids --bids-dir /data/ds-facet --detector openface3")
else:
    modes = sorted({path.name.split("_desc-")[1].replace("_beh.tsv", "") for path in written})
    print(f"{len(written)} TSVs across {len(modes)} kinds of output")
    for mode in modes:
        count = sum(1 for path in written if f"desc-{mode}_beh.tsv" in path.name)
        print(f"  desc-{mode}: {count} files")

beh = DERIVATIVES / "sub-Ada" / "beh"
stem = "sub-Ada_task-AU12_recording-video"

# %%
# Animated action units
# ---------------------
# Plot the animated AU of each of Ada's single-AU clips that OpenFace 3.0
# reports. Each clip starts and ends neutral and peaks in the middle. A
# detector that tracks it rises and falls once per panel.
#
# .. important::
#
#    OpenFace 3.0's cosine scores do not map to FACS levels. Compare the
#    shapes of the traces, and see :ref:`detector_capabilities` for the scales.

if written:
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
    figure, axes = plt.subplots(
        rows, columns, figsize=(2.6 * columns, 2.3 * rows + 0.6), sharex=True, squeeze=False
    )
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
# Device
# ------
# Print the preset's device. If you ask for CUDA on a machine without it, the
# detector warns you and runs on the CPU. To pick another device, see
# :ref:`openface3_configuration`.

print(f"preset device: {OPENFACE3_CONFIG.device}")

# %%
# Head pose
# ---------
# Print the range of each angle for Ada's AU12 clip. ``roll`` stays at 0
# because the gaze head predicts yaw and pitch only.

if written:
    headpose_file = beh / f"{stem}_desc-headpose_beh.tsv"
    if headpose_file.exists():
        headpose = pd.read_csv(headpose_file, sep="\t")
        print(headpose.describe().loc[["min", "max"]].to_string())

# %%
# Landmarks
# ---------
# Count the landmark points from their columns, one ``x_`` and one ``y_`` per
# point. The points belong to the first face found, as
# :ref:`openface3_outputs` explains.

if written:
    landmark_file = beh / f"{stem}_desc-landmarks_beh.tsv"
    print(f"kinds of file produced: {modes}")
    if landmark_file.exists():
        columns = pd.read_csv(landmark_file, sep="\t").columns
        points = len([name for name in columns if name.startswith("x_")])
        print(f"desc-landmarks: {points} points per frame, {len(columns)} columns")

# %%
# Emotion logits
# --------------
# Print the emotion columns and the classes chosen across frames. Because
# upstream names none of the eight classes, ``emotion_index`` is a bare class
# number, as :ref:`openface3_outputs` describes.

if written:
    emotion_file = beh / f"{stem}_desc-emotions_beh.tsv"
    if emotion_file.exists():
        emotions = pd.read_csv(emotion_file, sep="\t")
        print(f"columns: {list(emotions.columns)}")
        print(f"classes chosen across frames: {sorted(emotions['emotion_index'].unique())}")

# %%
# Command-line equivalent
# -----------------------
# :ref:`sphx_glr_auto_examples_cli_plot_cli_openface3_extraction.py` runs
# ``facet detect bids --detector openface3`` inside the same image.
