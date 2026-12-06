"""
Command line: ground-truth scoring
==================================

This example scores the OpenFace 2.x derivatives against a known ground truth
with ``facet analyze metrics`` and draws the per-AU scores it computes.

For the publication stimuli described in :ref:`examples_data`, the filenames
give you the truth: ``task-AU12`` animates AU12 alone. ``facet analyze
metrics`` scores the detector's presence against it and saves a table and a
summary. You open both with pandas and :mod:`json`.
"""

import json
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# %%
# Ground truth
# ------------
# Two options decide how a clip is scored:
#
# - ``--truth task-labels`` takes the action units each clip animates from its
#   filename.
# - ``--min-frames`` sets how many frames an action unit needs for a positive
#   prediction in a clip.
#
# The help lists the options with their defaults, and :ref:`au_metrics`
# describes them.
#
# .. note::
#
#    Like the other ``facet analyze`` commands, ``metrics`` works from the
#    derivatives alone. You need no detector installed to run it.

# The first path that exists holds the dataset; the gallery runs from examples/cli.
_DATA_CANDIDATES = (
    Path("../data/ds-facet"),
    Path("data/ds-facet"),
    Path("examples/data/ds-facet"),
)
DATA_ROOT = next((path for path in _DATA_CANDIDATES if path.is_dir()), _DATA_CANDIDATES[0]).resolve()
# The command writes its table and summary here
OUTPUT = DATA_ROOT / "derivatives" / "facet-metrics-openface2"

completed = subprocess.run(["facet", "analyze", "metrics", "--help"], capture_output=True, text=True, check=True)
print(completed.stdout + completed.stderr)

# %%
# Clip-level predictions
# ----------------------
# Here you keep the default ``--min-frames`` of 1. The command reports how many
# clips it scored and where the results went.

completed = subprocess.run(
    [
        "facet",
        "analyze",
        "metrics",
        "--bids-dir",
        str(DATA_ROOT),
        "--detector",
        "openface2",
        "--truth",
        "task-labels",
        "--overwrite",
    ],
    capture_output=True,
    text=True,
    check=True,
)
print(completed.stdout + completed.stderr)

# %%
# Per-AU scores
# -------------
# In the table, F1, precision and recall score the reported presence, and ROC
# AUC scores the peak intensity. A NaN marks an undefined score, and
# :ref:`au_metrics_undefined` explains when one occurs.
#
# If you see a high ROC AUC next to a low F1, intensity separates the classes
# well while presence is thresholded badly.

completed = subprocess.run(
    ["column", "-t", "-s", "\t", str(OUTPUT / "au_metrics.tsv")], capture_output=True, text=True, check=True
)
print(completed.stdout + completed.stderr)

# %%
# Multi-label scores
# ------------------
# The summary scores all action units at once. Subset accuracy counts a clip
# only if every action unit in it is right. False positives pull it down
# quickly.
#
# The unscorable action units are the ones the dataset never animates.

summary = json.loads((OUTPUT / "summary.json").read_text())
print(f"clips scored:      {summary['n_clips']}")
print(f"subset accuracy:   {summary['subset_accuracy']:.3f}")
print(f"hamming loss:      {summary['hamming_loss']:.3f}")
print(f"scored AUs:        {summary['scored_aus']}")
print(f"unscorable AUs:    {summary['unscorable_aus']}")

# %%
# Precision and recall
# --------------------
# To compare the scores across action units, plot them ordered by F1. Where
# precision and recall diverge, the detector over- or under-reports that action
# unit.

by_f1 = pd.read_csv(OUTPUT / "au_metrics.tsv", sep="\t").sort_values("f1", ascending=False)
positions = range(len(by_f1))
figure, axis = plt.subplots(figsize=(9, 4))
for offset, column in zip((-0.27, 0.0, 0.27), ("precision", "recall", "f1")):
    axis.bar([position + offset for position in positions], by_f1[column], width=0.27, label=column)
axis.set_xticks(list(positions))
axis.set_xticklabels([f"AU{au:02d}" for au in by_f1["au_id"]], rotation=90, fontsize=8)
axis.set_ylim(0.0, 1.0)
axis.set_title("openface2 against the task labels", fontsize=10)
axis.legend(fontsize=8)
figure.tight_layout()

# %%
# Python equivalent
# -----------------
# :ref:`sphx_glr_auto_examples_python_plot_au_metrics.py` builds the same
# tables with :class:`~facet.au_detection.metrics.AUMetrics` and adds the
# confusion counts and the agreement between two detectors.
