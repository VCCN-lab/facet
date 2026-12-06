"""
OpenFace 2.x: AU detection
==========================

This example runs OpenFace 2.x over a BIDS dataset and loads its derivatives.
Use it when you need 3D landmarks and 6-DoF head pose. Displacement analysis
starts from these, and only OpenFace 2.x provides them.

OpenFace 2.x is the ``FeatureExtraction`` binary that :ref:`openface2`
describes. You run it with
:func:`~facet.au_detection.bids_processing.process_bids_openface` over the
four subjects of the publication stimuli described in :ref:`examples_data`.
"""

import shutil
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from facet.au_detection.bids_processing import process_bids_openface
from facet.au_detection.config import STANDARD_AU_SETS

# %%
# Detector and dataset
# --------------------
# Find the dataset and print the 18 AUs OpenFace 2.x reports.
#
# .. note::
#
#    You need ``FeatureExtraction`` on your host or the ``facet-openface2.sif``
#    image. :ref:`host_detector_mount` covers a build on your host, and
#    :ref:`examples_images` shows how to build the image.

# The dataset is the first path that exists; the gallery runs from examples/python.
_DATA_CANDIDATES = (
    Path("../data/ds-facet"),
    Path("data/ds-facet"),
    Path("examples/data/ds-facet"),
)
# .resolve() keeps a symlinked dataset valid inside the container below.
DATA_ROOT = next((path for path in _DATA_CANDIDATES if path.is_dir()), _DATA_CANDIDATES[0]).resolve()
DERIVATIVES = DATA_ROOT / "derivatives" / "facet-openface2"

print(f"OpenFace 2.x reports {len(STANDARD_AU_SETS['openface2'])} AUs: {STANDARD_AU_SETS['openface2']}")

# %%
# Detection
# ---------
# Next, run the detection on your host if ``FeatureExtraction`` is on your
# ``PATH``, and in the detector image through ``apptainer exec`` otherwise. The
# output tells you which route ran, then the videos and subjects processed.
# :ref:`bids_detection` describes ``derivatives/facet-openface2/``, where the
# results go.

available = shutil.which("FeatureExtraction") is not None
print(f"detector available on this host: {available}")

if available:
    summary = process_bids_openface(bids_root=DATA_ROOT, detector_version="openface2")
    print(f"processed {summary['videos_processed']} videos for {summary['subjects']}")
else:
    # The image is the first path that exists; examples/README.rst shows how to build it.
    image_candidates = (Path("../containers/facet-openface2.sif"), Path("examples/containers/facet-openface2.sif"))
    image = next((path for path in image_candidates if path.is_file()), image_candidates[0]).resolve()
    # The image's Python runs this code on the dataset, bound to /data.
    code = (
        "from facet.au_detection.bids_processing import process_bids_openface\n"
        f"summary = process_bids_openface(bids_root='/data/{DATA_ROOT.name}', detector_version='openface2')\n"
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
# Group the files by their ``desc`` entity. Each of the seven kinds lists one
# file per processed video, and :ref:`openface2_outputs` describes their
# columns.

written = sorted(DERIVATIVES.glob("sub-*/beh/*.tsv"))
modes = sorted({path.name.split("_desc-")[1].replace("_beh.tsv", "") for path in written})

print(f"{len(written)} TSVs across {len(modes)} kinds of output")
for mode in modes:
    count = sum(1 for path in written if f"desc-{mode}_beh.tsv" in path.name)
    print(f"  desc-{mode}: {count} files")

# %%
# Each of the four files of Ada's AU12 clip has one row per frame:

beh = DERIVATIVES / "sub-Ada" / "beh"
stem = "sub-Ada_task-AU12_recording-video"

for mode in ("presence", "intensity", "landmarks3d", "pose6dof"):
    table = pd.read_csv(beh / f"{stem}_desc-{mode}_beh.tsv", sep="\t")
    print(f"desc-{mode}: {table.shape[0]} frames x {table.shape[1]} columns")

# %%
# Animated action units
# ---------------------
# Plot the animated AU of each of Ada's single-AU clips, as intensity or, where
# the axis label names it, as presence. Each clip moves from neutral to a peak
# and back. A detector that tracks it shows one rise and one fall per panel,
# and :ref:`sphx_glr_auto_examples_python_plot_au_metrics.py` turns this into
# scores.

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
# AU28 presence
# -------------
# Compare the AU columns of the presence and intensity files. AU28 appears in
# presence alone. An analysis over the intensity columns misses it, as
# :ref:`openface2_outputs` explains.

presence = pd.read_csv(beh / f"{stem}_desc-presence_beh.tsv", sep="\t")
intensity = pd.read_csv(beh / f"{stem}_desc-intensity_beh.tsv", sep="\t")

presence_aus = {column for column in presence.columns if column.startswith("AU")}
intensity_aus = {column for column in intensity.columns if column.startswith("AU")}

print(f"presence:  {len(presence_aus)} AUs")
print(f"intensity: {len(intensity_aus)} AUs")
print(f"presence only: {sorted(presence_aus - intensity_aus)}")

# %%
# Intensity scale
# ---------------
# Print the peak of AU12 on the FACS 0-5 scale and in
# ``desc-intensityRescaled``. To compare OpenFace 2.x with a 0-1 detector such
# as py-feat, use the rescaled values.

rescaled = pd.read_csv(beh / f"{stem}_desc-intensityRescaled_beh.tsv", sep="\t")
column = "AU12"
print(f"{column} raw max {intensity[column].max():.2f}, rescaled max {rescaled[column].max():.3f}")

# %%
# Command-line equivalent
# -----------------------
# :ref:`sphx_glr_auto_examples_cli_plot_cli_openface2_extraction.py` runs
# ``facet detect bids --detector openface2`` inside the same image. To switch
# single outputs off from Python, see :ref:`skipping_outputs`.
# :ref:`detector_capabilities` compares the four detectors.
