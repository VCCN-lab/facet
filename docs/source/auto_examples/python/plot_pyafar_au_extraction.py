"""
PyAFAR: AU detection
====================

This example runs PyAFAR over a BIDS dataset and loads its derivatives. Use
it when you need occurrence probabilities, or AU24, the lip pressor, which no
other detector here reports.

You run PyAFAR with
:func:`~facet.au_detection.bids_processing.process_bids_openface` over the
publication stimuli described in :ref:`examples_data`, and load its files
with pandas. PyAFAR runs on your host where it imports, and in the
``facet-pyafar.sif`` image otherwise.
"""

import importlib.util
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from facet.au_detection.bids_processing import process_bids_openface
from facet.au_detection.config import PYAFAR_INTENSITY_AUS, STANDARD_AU_SETS

# %%
# Installation
# ------------
# Find the dataset and print PyAFAR's AUs, with AU24 among those without
# intensity. Then check whether PyAFAR imports on this host.
#
# .. note::
#
#    You need PyAFAR on your host or the ``facet-pyafar.sif`` image.
#    :ref:`pyafar` covers the installation, and :ref:`examples_images` shows
#    how to build the image.

# The dataset is the first path that exists; the gallery runs from examples/python.
_DATA_CANDIDATES = (
    Path("../data/ds-facet"),
    Path("data/ds-facet"),
    Path("examples/data/ds-facet"),
)
# .resolve() follows a symlinked dataset for the container bind.
DATA_ROOT = next((path for path in _DATA_CANDIDATES if path.is_dir()), _DATA_CANDIDATES[0]).resolve()
DERIVATIVES = DATA_ROOT / "derivatives" / "facet-pyafar"

aus = STANDARD_AU_SETS["pyafar"]
print(f"PyAFAR reports occurrence for {len(aus)} AUs: {aus}")
print(f"and intensity for {len(PYAFAR_INTENSITY_AUS)} of them: {PYAFAR_INTENSITY_AUS}")
print(f"occurrence only: {sorted(set(aus) - set(PYAFAR_INTENSITY_AUS))}")

available = importlib.util.find_spec("PyAFAR_GUI") is not None
print(f"PyAFAR importable on this host: {available}")

# %%
# Detection
# ---------
# Next, run the detection on the host if PyAFAR imports there. Otherwise,
# ``apptainer exec`` runs the same call with the image's Python, as
# :ref:`running_images` explains. Either route ends with the number of videos
# processed and the subjects.

if available:
    summary = process_bids_openface(bids_root=DATA_ROOT, detector_version="pyafar")
    print(f"processed {summary['videos_processed']} videos for {summary['subjects']}")
else:
    # The image is the first path that exists; examples/README.rst shows how to build it.
    image_candidates = (Path("../containers/facet-pyafar.sif"), Path("examples/containers/facet-pyafar.sif"))
    image = next((path for path in image_candidates if path.is_file()), image_candidates[0]).resolve()
    # The image's Python runs this code on the dataset, bound to /data.
    code = (
        "from facet.au_detection.bids_processing import process_bids_openface\n"
        f"summary = process_bids_openface(bids_root='/data/{DATA_ROOT.name}', detector_version='pyafar')\n"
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
# Count the files per ``desc`` entity. You should find five kinds with one
# file per clip each, as :ref:`pyafar_outputs` lists.

written = sorted(DERIVATIVES.glob("sub-*/beh/*.tsv"))

if not written:
    print("No derivatives found. Run the detector in its container first:")
    print("  facet detect bids --bids-dir /data/ds-facet --detector pyafar")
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
# Each single-AU clip animates the AU its filename names, peaking mid-clip.
# Plot that AU for Ada's clips, as intensity in blue or, where PyAFAR gives
# none, as occurrence probability in orange. A detector that tracks the
# animation shows one rise and one fall.

TRACE_COLORS = {"intensity": "#4c72b0", "presence": "#dd8452"}

if written:
    # The task entity names the AU; a clip whose AU is in neither file gets no panel.
    traces = []
    for intensity_path in sorted(beh.glob("*_recording-video_desc-intensity_beh.tsv")):
        au = intensity_path.name.split("task-")[1].split("_")[0]
        for kind in TRACE_COLORS:
            path = intensity_path.with_name(intensity_path.name.replace("desc-intensity", f"desc-{kind}"))
            table = pd.read_csv(path, sep="\t")
            if au in table.columns:
                traces.append((au, kind, table))
                break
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
    figure.suptitle(f"PyAFAR, {beh.parent.name}: the animated AU of each single-AU clip")
    figure.tight_layout()

# %%
# Occurrence probabilities
# ------------------------
# Count the distinct AU12 values in the presence file of Ada's AU12 clip. Many
# values from 0 to 1 mark PyAFAR's occurrence probability, and two would mark
# a binary presence. To get presence, threshold the probability as
# :ref:`pyafar_outputs` describes.

if written:
    presence = pd.read_csv(beh / f"{stem}_desc-presence_beh.tsv", sep="\t")
    column = "AU12"
    distinct = presence[column].nunique()
    print(f"{column}: {distinct} distinct values, range {presence[column].min():.3f}")
    print(f"           to {presence[column].max():.3f}")
    print("binary" if distinct <= 2 else "continuous; thresholding gives presence")

# %%
# Intensity coverage
# ------------------
# Compare the AU columns of both files with facet's config. The last two lines
# should match, because the intensity file lists the five AUs PyAFAR estimates
# intensity for.

if written:
    intensity = pd.read_csv(beh / f"{stem}_desc-intensity_beh.tsv", sep="\t")
    intensity_aus = sorted(int(name[2:]) for name in intensity.columns if name.startswith("AU"))
    occurrence_aus = sorted(int(name[2:]) for name in presence.columns if name.startswith("AU"))
    print(f"occurrence columns: {occurrence_aus}")
    print(f"intensity columns:  {intensity_aus}")
    print(f"expected intensity: {PYAFAR_INTENSITY_AUS}")

# %%
# Face mesh landmarks
# -------------------
# Count the points in the landmark file of Ada's AU12 clip. You get the 468
# points of MediaPipe's face mesh. facet's 68-point mappings do not apply to
# them, as :ref:`pyafar_outputs` explains.

if written:
    landmark_file = beh / f"{stem}_desc-landmarks_beh.tsv"
    if landmark_file.exists():
        landmarks = pd.read_csv(landmark_file, sep="\t")
        points = len([column for column in landmarks.columns if column.startswith("x_")])
        print(f"desc-landmarks: {landmarks.shape[1]} columns, {points} landmark points")
    else:
        print("No landmarks file in this run.")

# %%
# Command-line equivalent
# -----------------------
# :ref:`sphx_glr_auto_examples_cli_plot_cli_pyafar_extraction.py` runs
# ``facet detect bids --detector pyafar`` in the same image, over one subject.
