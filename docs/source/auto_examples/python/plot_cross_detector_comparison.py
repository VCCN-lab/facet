"""
Analysis: cross-detector comparison
===================================

This example measures how closely OpenFace 2.x and py-feat agree on the same
clips, action unit by action unit, without a ground truth.

The measurement error of an AU detector is unknown. Comparing two detectors
helps you tell a signal in the face from a signal of one model. You compare
their derivatives of the publication stimuli described in
:ref:`examples_data` with :class:`~facet.au_detection.metrics.DetectorComparison`.
Its ``find_overlapping_aus`` finds the shared action units,
``compare_detectors`` correlates them and builds their dissimilarity matrices,
and ``plot_comparison`` draws the result.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from facet.au_detection.config import AU_NAMES, STANDARD_AU_SETS
from facet.au_detection.metrics import DetectorComparison

# %%
# Shared action units
# -------------------
# The comparison covers the action units both detectors list in
# :data:`~facet.au_detection.config.STANDARD_AU_SETS`. AU45, the blink, comes
# from OpenFace 2.x alone and drops out.

# The dataset is the first path that exists; the gallery runs from examples/python.
_DATA_CANDIDATES = (
    Path("../data/ds-facet"),
    Path("data/ds-facet"),
    Path("examples/data/ds-facet"),
)
DATA_ROOT = next((path for path in _DATA_CANDIDATES if path.is_dir()), _DATA_CANDIDATES[0])
DERIVATIVES = DATA_ROOT / "derivatives"

FIRST, SECOND = "openface2", "pyfeat"

comparator = DetectorComparison()

shared, first_only, second_only = comparator.find_overlapping_aus(
    STANDARD_AU_SETS[FIRST],
    STANDARD_AU_SETS[SECOND],
)

print(f"{FIRST}: {len(STANDARD_AU_SETS[FIRST])} AUs, {SECOND}: {len(STANDARD_AU_SETS[SECOND])} AUs")
print(f"shared ({len(shared)}): {shared}")
print(f"{FIRST} only: {first_only}")
print(f"{SECOND} only: {second_only}")

# %%
# Clip peaks
# ----------
# Next, reduce each clip to its peak rescaled intensity. ``compare_detectors``
# then gets one value per clip and action unit, as
# :ref:`cross_detector_validation` explains. The output counts the clips and
# the action units with an intensity from both detectors. AU28 is missing
# there because OpenFace 2.x reports it as presence only.

MODE = "desc-intensityRescaled"

# Rescaled intensity tables per clip, keyed by the filename up to _desc-
clip_paths = {}
for detector in (FIRST, SECOND):
    root = DERIVATIVES / f"facet-{detector}"
    if not root.is_dir() or not any(root.glob("sub-*/beh/*.tsv")):
        raise FileNotFoundError(
            f"No {detector} derivatives under {root}. Produce them with:\n"
            f"  facet detect bids --bids-dir {DATA_ROOT} --detector {detector}"
        )
    clip_paths[detector] = {
        path.name.split("_desc-")[0]: path for path in root.glob(f"sub-*/beh/*_{MODE}_beh.tsv")
    }

first_clips = clip_paths[FIRST]
second_clips = clip_paths[SECOND]
common = sorted(set(first_clips) & set(second_clips))

print(f"{len(first_clips)} clips for {FIRST}, {len(second_clips)} for {SECOND}, {len(common)} in both")

# Peaks over the common clips, one array per AU column in the tables
peaks = {}
for detector in (FIRST, SECOND):
    columns = {au_id: [] for au_id in shared}
    for stem in common:
        table = pd.read_csv(clip_paths[detector][stem], sep="\t")
        for au_id in shared:
            name = f"AU{au_id:02d}"
            if name in table.columns:
                columns[au_id].append(float(table[name].max()))
    peaks[detector] = {au_id: np.array(values) for au_id, values in columns.items() if values}

first_data = peaks[FIRST]
second_data = peaks[SECOND]

comparable = sorted(set(first_data) & set(second_data))
print(f"{len(comparable)} AUs with intensity from both: {comparable}")
print(f"{len(next(iter(first_data.values())))} clips per AU")

# %%
# Per-AU agreement
# ----------------
# ``compare_detectors`` returns a Spearman correlation for each action unit and
# one pooled over all of them.
#
# .. important::
#
#    The pooled correlation can hide an action unit the two detectors disagree
#    on completely. Check the per-AU values before you rely on it.

comparison = comparator.compare_detectors(
    {au_id: first_data[au_id] for au_id in comparable},
    {au_id: second_data[au_id] for au_id in comparable},
    detector1_name=FIRST,
    detector2_name=SECOND,
)

print(f"pooled correlation: {comparison['correlation_full']:.3f}")
for au_id in comparable:
    value = comparison["correlation_au_wise"][au_id]
    print(f"AU{au_id:02d} {AU_NAMES[au_id]:<22} {value:+.3f}")

# %%
# Sorted correlations
# -------------------
# Sort the correlations to spot weak action units at a glance. The highest
# correlation sits at the top and the action units the detectors disagree on
# at the bottom. A red bar marks an action unit where they move in opposite
# directions on this material.

correlations = comparison["correlation_au_wise"]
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
# ``plot_comparison`` draws the per-AU correlations beside the dissimilarity
# matrix of the first shared action unit. Its axes say ``Clip`` because the
# matrix compares clip peaks.

comparator.plot_comparison(comparison, FIRST, SECOND, rdm_axis_label="Clip")

# %%
# Representational dissimilarity
# ------------------------------
# Next, draw the matrix of the action unit with the highest correlation. Each
# axis lists the first detector's clips, then the second's. If a block
# structure repeats across the quadrants, both detectors agree on which
# animations are alike, as :ref:`cross_detector_rdms` describes.

au_wise = comparison["correlation_au_wise"]
rdms = comparison["rdms"]
example_au = max(au_wise, key=au_wise.get)
rdm = rdms[example_au]
print(f"RDM for AU{example_au:02d}: {rdm.shape} for {len(common)} clips per detector")

fig, ax = plt.subplots(figsize=(5.5, 5))
image = ax.imshow(rdm, cmap="magma")
ax.axhline(len(common) - 0.5, color="white", linewidth=1)
ax.axvline(len(common) - 0.5, color="white", linewidth=1)
ax.set_title(f"AU{example_au:02d} dissimilarity, {FIRST} then {SECOND}")
fig.colorbar(image, ax=ax, shrink=0.8)
fig.tight_layout()

# %%
# Command-line equivalent
# -----------------------
# From a terminal, ``facet analyze compare`` runs the same comparison over a
# dataset, as :ref:`sphx_glr_auto_examples_cli_plot_cli_compare.py` shows. Two
# detectors can agree closely and both be wrong.
# :ref:`sphx_glr_auto_examples_python_plot_au_metrics.py` scores one against
# the animated action units.
