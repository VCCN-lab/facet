"""
py-feat: AU detection
=====================

This example shows you how to run py-feat over a BIDS dataset and load its
derivatives. Use it when you want a detector that needs no container.

py-feat installs with facet and predicts seven named emotions next to the
action units, as :ref:`pyfeat` describes. You run it with
:func:`~facet.au_detection.bids_processing.process_bids_openface` over the
four subjects of the publication stimuli in :ref:`examples_data`, and load
the files it creates with pandas.
"""

import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from facet.au_detection.bids_processing import process_bids_openface
from facet.au_detection.config import PYFEAT_CONFIG, STANDARD_AU_SETS

# %%
# Installation
# ------------
# Find the dataset, print the AUs py-feat reports and the models its preset
# configures, and check that py-feat imports. :ref:`pyfeat_configuration`
# shows you how to swap each model.
#
# .. note::
#
#    py-feat downloads its model weights on your first run. That run needs
#    network access, as :ref:`pyfeat_installation` explains.

# The dataset is the first path that exists; the gallery runs from examples/python.
_DATA_CANDIDATES = (
    Path("../data/ds-facet"),
    Path("data/ds-facet"),
    Path("examples/data/ds-facet"),
)
DATA_ROOT = next((path for path in _DATA_CANDIDATES if path.is_dir()), _DATA_CANDIDATES[0])
DERIVATIVES = DATA_ROOT / "derivatives" / "facet-pyfeat"

print(f"py-feat reports {len(STANDARD_AU_SETS['pyfeat'])} AUs: {STANDARD_AU_SETS['pyfeat']}")
print(f"models configured: {PYFEAT_CONFIG.extra_params}")

available = importlib.util.find_spec("feat") is not None
print(f"py-feat importable: {available}")

# %%
# Detection
# ---------
# One call to
# :func:`~facet.au_detection.bids_processing.process_bids_openface` runs
# py-feat over the whole dataset in this Python environment. In its output
# you see py-feat's own warnings and progress bars, then the number of videos
# and the subjects.

summary = process_bids_openface(bids_root=DATA_ROOT, detector_version="pyfeat")
print(f"processed {summary['videos_processed']} videos for {summary['subjects']}")

# %%
# Written derivatives
# -------------------
# Count the files per ``desc`` entity. You should find six kinds with one file
# per clip each, as :ref:`pyfeat_outputs` lists.

written = sorted(DERIVATIVES.glob("sub-*/beh/*.tsv"))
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
# For each of Ada's single-AU clips, plot the 0-1 intensity of the AU its
# filename names. Each clip starts and ends neutral and peaks in the middle. A
# detector that tracks the animation shows one rise and one fall.

TRACE_COLORS = {"intensity": "#4c72b0", "presence": "#dd8452"}

# The clip's task entity names the AU; a clip whose AU is in neither file gets no panel.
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
figure, axes = plt.subplots(rows, columns, figsize=(2.6 * columns, 2.3 * rows + 0.6), sharex=True, squeeze=False)
for axis, (au, kind, table) in zip(axes.ravel(), traces):
    axis.plot(table["frame_id"], table[au], color=TRACE_COLORS[kind])
    axis.set_title(f"{au} clip", fontsize=9)
    axis.set_xlabel("frame", fontsize=8)
    axis.set_ylabel(f"{au} {kind}", fontsize=8)
for axis in axes.ravel()[len(traces) :]:
    axis.remove()
figure.suptitle(f"py-feat, {beh.parent.name}: the animated AU of each single-AU clip")
figure.tight_layout()

# %%
# Emotion probabilities
# ---------------------
# Average each of the seven classes in the emotion file of Ada's AU12 clip
# over the frames, largest first. The classes sum to 1 per frame. The largest
# means name the classes that dominate the clip.

emotion_file = beh / f"{stem}_desc-emotions_beh.tsv"

if emotion_file.exists():
    emotions = pd.read_csv(emotion_file, sep="\t")
    classes = [column for column in emotions.columns if column != "frame_id"]
    print(f"{len(classes)} classes: {classes}")
    print(emotions[classes].mean().sort_values(ascending=False).to_string())
else:
    print("No emotions file was written.")

# %%
# Derived presence
# ----------------
# facet derives presence from py-feat's intensity with the threshold
# ``DetectorConfig.intensity_threshold``. Print the threshold and the AU12
# values of Ada's AU12 clip in the presence, intensity and rescaled intensity
# files. Presence takes the values 0 and 1 here. The rescaled range equals the
# intensity range because py-feat's intensity is on 0-1 already. To choose the
# signal for your temporal analysis, see :ref:`pyfeat_outputs`.

presence = pd.read_csv(beh / f"{stem}_desc-presence_beh.tsv", sep="\t")
intensity = pd.read_csv(beh / f"{stem}_desc-intensity_beh.tsv", sep="\t")
rescaled = pd.read_csv(beh / f"{stem}_desc-intensityRescaled_beh.tsv", sep="\t")

print(f"intensity_threshold: {PYFEAT_CONFIG.intensity_threshold}")
print(f"presence values: {sorted(set(presence['AU12']))}")
print(f"intensity range: {intensity['AU12'].min():.3f} to {intensity['AU12'].max():.3f}")
print(f"rescaled range:  {rescaled['AU12'].min():.3f} to {rescaled['AU12'].max():.3f}")

# %%
# Command-line equivalent
# -----------------------
# :ref:`sphx_glr_auto_examples_cli_plot_cli_pyfeat_extraction.py` runs
# ``facet detect bids --detector pyfeat`` for one subject on the host and
# prints the first rows of the files this example loads.
