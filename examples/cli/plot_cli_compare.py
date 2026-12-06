"""
Command line: cross-detector comparison
=======================================

This example measures how closely OpenFace 2.x and py-feat agree, action unit
by action unit, over every clip both processed, with ``facet analyze compare``.

The command operates on the derivatives each detector created for the
publication stimuli described in :ref:`examples_data`. It saves a per-AU
correlation table and a summary, plus a comparison figure with ``--plot``. You
open all three with pandas, :mod:`json` and Matplotlib.
"""

import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import pandas as pd

# %%
# Clip peaks
# ----------
# For each clip, the command takes the peak value of every action unit. It then
# correlates the two detectors over the clips both processed:
#
# - ``--mode intensityRescaled`` puts both detectors on 0-1, as
#   :ref:`cross_detector_validation` explains.
# - ``--plot`` adds the comparison figure.
# - ``--overwrite`` replaces the files of an earlier run.
#
# The command prints how many clips it compared and where the results went.

# The first path that exists holds the dataset; the gallery runs from examples/cli.
_DATA_CANDIDATES = (
    Path("../data/ds-facet"),
    Path("data/ds-facet"),
    Path("examples/data/ds-facet"),
)
DATA_ROOT = next((path for path in _DATA_CANDIDATES if path.is_dir()), _DATA_CANDIDATES[0]).resolve()
FIRST, SECOND = "openface2", "pyfeat"
# The command writes its table, summary and figure here
OUTPUT = DATA_ROOT / "derivatives" / f"facet-compare-{FIRST}-{SECOND}"

completed = subprocess.run(
    [
        "facet",
        "analyze",
        "compare",
        "--bids-dir",
        str(DATA_ROOT),
        "--detectors",
        FIRST,
        SECOND,
        "--mode",
        "intensityRescaled",
        "--plot",
        "--overwrite",
    ],
    capture_output=True,
    text=True,
    check=True,
)
print(completed.stdout + completed.stderr)

# %%
# Per-AU agreement
# ----------------
# Each row of the table gives the correlation for one action unit and the
# number of clips behind it.

completed = subprocess.run(
    ["column", "-t", "-s", "\t", str(OUTPUT / "au_correlations.tsv")], capture_output=True, text=True, check=True
)
print(completed.stdout + completed.stderr)

# %%
# Sorted correlations
# -------------------
# Sort the correlations with the highest at the top. The action units the two
# detectors disagree on end up at the bottom. A red bar means they move in
# opposite directions on this material.

table = pd.read_csv(OUTPUT / "au_correlations.tsv", sep="\t")
correlations = dict(zip(table["au_id"], table["correlation"]))
order = sorted(correlations, key=correlations.get)
values = [correlations[au_id] for au_id in order]
colors = ["tab:red" if value < 0 else "tab:blue" for value in values]
figure, axis = plt.subplots(figsize=(8, 5))
axis.barh([f"AU{au_id:02d}" for au_id in order], values, color=colors)
axis.axvline(0.0, color="black", linewidth=0.8)
axis.set_xlabel("Spearman correlation")
axis.set_title(f"{FIRST} against {SECOND}", fontsize=10)
figure.tight_layout()

# %%
# Comparison figure
# -----------------
# Here's the figure ``--plot`` saved. It shows the per-AU correlations beside
# the dissimilarity matrix of the first shared action unit. Its axes are
# labeled ``Clip`` because the matrix compares clip peaks.

image = mpimg.imread(str(OUTPUT / f"comparison-{FIRST}-{SECOND}.png"))
height, width = image.shape[:2]
figure, axis = plt.subplots(figsize=(9, 9 * height / width))
axis.imshow(image)
axis.set_axis_off()
figure.tight_layout()

# %%
# Comparison summary
# ------------------
# The summary gives the detectors, the mode, the number of clips and the pooled
# correlation. Each detector's ``_only`` key lists the action units only that
# detector reports, which the comparison leaves out.
#
# .. important::
#
#    The pooled correlation can hide an action unit the two detectors disagree
#    on completely. Look at it together with the per-AU table above.

summary = json.loads((OUTPUT / "summary.json").read_text())
print(f"clips compared:  {summary['n_clips']}")
print(f"mode:            {summary['mode']}")
print(f"pooled:          {summary['correlation_pooled']:.3f}")
print(f"overlapping AUs: {summary['overlapping_aus']}")
print(f"{FIRST} only:    {summary[f'{FIRST}_only']}")
print(f"{SECOND} only:   {summary[f'{SECOND}_only']}")

# %%
# Missing derivatives
# -------------------
# If a detector's derivatives are missing, the command names the ones it cannot
# find and exits with a non-zero code. An empty dataset shows you the message
# and the exit code.

empty = Path(tempfile.mkdtemp(prefix="facet-cli-empty-")) / "ds"
empty.mkdir()

completed = subprocess.run(
    ["facet", "analyze", "compare", "--bids-dir", str(empty), "--detectors", FIRST, SECOND],
    capture_output=True,
    text=True,
)
print(completed.stdout.strip())
print(f"exit code: {completed.returncode}")

# %%
# Python equivalent
# -----------------
# In Python,
# :ref:`sphx_glr_auto_examples_python_plot_cross_detector_comparison.py` builds
# the same comparison with
# :class:`~facet.au_detection.metrics.DetectorComparison` and draws the
# dissimilarity matrix of one action unit on its own.
