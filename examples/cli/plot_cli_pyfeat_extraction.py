"""
Command line: py-feat AU detection
==================================

This example shows you how to run py-feat over a BIDS dataset from the command
line. Use it when you want a detector that needs no container.

py-feat installs with facet and predicts seven named emotions next to the
action units, as :ref:`pyfeat` describes. ``facet detect bids --detector
pyfeat`` runs on your host over one subject of the publication stimuli
described in :ref:`examples_data`. You inspect the derivatives with ``head``,
pandas and matplotlib.
"""

import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# %%
# Installation
# ------------
# Find the dataset and name the subject to detect.
#
# .. note::
#
#    py-feat downloads its weights on your first run. That run needs network
#    access, as :ref:`pyfeat_installation` explains.

# The first path that exists holds the dataset; the gallery runs from examples/cli.
_DATA_CANDIDATES = (
    Path("../data/ds-facet"),
    Path("data/ds-facet"),
    Path("examples/data/ds-facet"),
)
DATA_ROOT = next((path for path in _DATA_CANDIDATES if path.is_dir()), _DATA_CANDIDATES[0]).resolve()
SUBJECT = "Ada"

# %%
# Detection
# ---------
# Pass the subject with ``--subjects``. The output lists each clip and the
# counts of videos and output files, followed by warnings and progress bars.
#
# If your machine has no GPU, one of the warnings tells you that py-feat runs
# on the CPU. :ref:`pyfeat_configuration` covers the device.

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
# Count Ada's files per ``desc`` entity. You find six kinds with one file per
# clip each, and :ref:`pyfeat_outputs` describes them.

beh = DATA_ROOT / "derivatives" / "facet-pyfeat" / f"sub-{SUBJECT}" / "beh"
written = sorted(beh.glob("*.tsv"))
modes = sorted({path.name.split("_desc-")[1].replace("_beh.tsv", "") for path in written})

print(f"{len(written)} files for sub-{SUBJECT}, {len(modes)} kinds:")
for mode in modes:
    print(f"  desc-{mode}: {sum(1 for p in written if f'desc-{mode}_beh.tsv' in p.name)}")

stem = f"sub-{SUBJECT}_task-AU12_recording-video"

# %%
# Animated action units
# ---------------------
# For each of Ada's single-AU clips, plot the 0-1 intensity of the AU its
# filename names. Each clip starts and ends neutral and peaks in the middle.
# A detector that tracks the animation shows one rise and one fall.

TRACE_COLORS = {"intensity": "#4c72b0", "presence": "#dd8452"}

# The clip's task entity names the AU; a clip whose AU neither file carries gets no panel.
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
# Here are the first rows of the emotion file of Ada's AU12 clip. After the
# ``frame_id`` column comes one probability per named class.

completed = subprocess.run(
    ["head", "-3", str(beh / f"{stem}_desc-emotions_beh.tsv")], capture_output=True, text=True, check=True
)
print(completed.stdout + completed.stderr)

# %%
# Derived presence
# ----------------
# facet derives presence from py-feat's intensity with a threshold. To see it
# at work, print the first row of the presence and the intensity file of Ada's
# AU12 clip.
#
# Wherever an intensity lies above the threshold, the matching presence is 1.

completed = subprocess.run(
    ["head", "-2", str(beh / f"{stem}_desc-presence_beh.tsv")], capture_output=True, text=True, check=True
)
print(completed.stdout + completed.stderr)
completed = subprocess.run(
    ["head", "-2", str(beh / f"{stem}_desc-intensity_beh.tsv")], capture_output=True, text=True, check=True
)
print(completed.stdout + completed.stderr)

# %%
# Python equivalent
# -----------------
# :ref:`sphx_glr_auto_examples_python_plot_pyfeat_au_extraction.py` runs the
# same detection over all four subjects and lists the py-feat models you can
# configure.
