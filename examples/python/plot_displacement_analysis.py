"""
Analysis: landmark displacement
===============================

This example measures how much each landmark of the publication stimuli
moves once the motion of the head is taken out, and checks whether that
motion agrees across avatars and lands where each action unit should move
the face.

The analysis starts from the 3D landmarks and head pose that OpenFace 2.x
stores in the derivatives described in :ref:`examples_data`. It removes the
head motion and measures the rest from a neutral reference frame. This lets
you compare avatars whose faces differ in size and position.
:func:`~facet.au_detection.displacement_analysis.compute_displacement_matrices`
computes the matrices,
:func:`~facet.au_detection.displacement_analysis.compute_pairwise_displacement_correlations`
and :func:`~facet.au_detection.displacement_analysis.compute_expected_motion_ratio`
summarize them, and :class:`~facet.au_detection.visualization.AUVisualizer`
draws them.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from facet.au_detection.config import AU_NAMES
from facet.au_detection.displacement_analysis import (
    compute_displacement_matrices,
    compute_expected_motion_ratio,
    compute_pairwise_displacement_correlations,
)
from facet.au_detection.visualization import AUVisualizer

# %%
# Displacement matrices
# ---------------------
# First, compute one ``(n_frames, 51)`` matrix per clip, keyed by
# ``(subject, task, variant)``. ``variant`` is ``None`` for a single-AU
# animation and a name such as ``"brows"`` for a combination.
# :ref:`displacement_analysis` explains the reference frame and the scaling.
#
# .. note::
#
#    This example needs the OpenFace 2.x derivatives. If they are missing, it
#    stops with an error that names the command that creates them.

# The dataset is the first path that exists; the gallery runs from examples/python.
_DATA_CANDIDATES = (
    Path("../data/ds-facet"),
    Path("data/ds-facet"),
    Path("examples/data/ds-facet"),
)
DATA_ROOT = next((path for path in _DATA_CANDIDATES if path.is_dir()), _DATA_CANDIDATES[0])
DERIVATIVES = DATA_ROOT / "derivatives" / "facet-openface2"

SUBJECT = "Ada"
TASK = "AU12"

if not DERIVATIVES.is_dir() or not any(DERIVATIVES.glob("sub-*/beh/*.tsv")):
    raise FileNotFoundError(
        f"No openface2 derivatives under {DERIVATIVES}. Produce them with:\n"
        f"  facet detect bids --bids-dir {DATA_ROOT} --detector openface2"
    )

matrices = compute_displacement_matrices(
    bids_root=DATA_ROOT,
    detector_version="openface2",
    reference_frame=0,
    mean_scale=True,
)

print(f"{len(matrices)} clips")

# A None variant sorts as an empty string, ahead of every named variant.
ordered = [
    key
    for _, key in sorted(
        ((subject, task, variant or ""), (subject, task, variant)) for subject, task, variant in matrices
    )
]
print(f"example key: {ordered[0]}")
print(f"matrix shape: {matrices[ordered[0]].shape} (frames x landmarks)")
variants = [variant for _, variant in sorted({(key[2] or "", key[2]) for key in matrices})]
print(f"variants present: {variants}")

# %%
# Displacement heatmap
# --------------------
# To see one matrix, draw the heatmap of Ada's AU12 clip, with landmarks on one
# axis and frames on the other. The animation's rise and fall appears as a
# band. Its vertical extent shows you which landmarks take part.

visualizer = AUVisualizer()

_ = visualizer.plot_displacement_heatmap(matrices[(SUBJECT, TASK, None)], title=f"sub-{SUBJECT} task-{TASK}")

# %%
# Cross-avatar consistency
# ------------------------
# Next, correlate the matrices of every pair of avatars that share an
# animation. You get one row per animation and avatar pair, and the first rows
# print below.

correlations = compute_pairwise_displacement_correlations(matrices)

print(f"{len(correlations)} (animation, avatar pair) rows")
print(correlations.head().to_string(index=False))

# %%
# Summarized per animation, the correlations tell you which animations
# transfer across avatars. A low mean means the same animation moved different
# faces differently. Summarized per avatar pair, they tell you whether two
# avatars are more alike than the rest.

by_animation = correlations.groupby("Animation")["pearsonr"].agg(["mean", "std", "count"])
by_animation = by_animation.sort_values("mean", ascending=False)
print(by_animation.to_string(float_format="{:.3f}".format))

by_pair = correlations.groupby("Pairs")["pearsonr"].agg(["mean", "std", "count"])
print(by_pair.to_string(float_format="{:.3f}".format))

fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5))

order = by_animation.index.tolist()
left.barh(order, by_animation["mean"], xerr=by_animation["std"].fillna(0), color="#4c72b0")
left.set_xlabel("mean Pearson r across avatar pairs")
left.set_title("Cross-avatar consistency per animation")
left.invert_yaxis()

right.barh(by_pair.index.tolist(), by_pair["mean"], xerr=by_pair["std"].fillna(0), color="#dd8452")
right.set_xlabel("mean Pearson r across animations")
right.set_title("Consistency per avatar pair")
right.invert_yaxis()

fig.tight_layout()

# %%
# Expected-motion ratio
# ---------------------
# To check that the motion lands where it should, divide the displacement at
# the landmarks an action unit should move by the displacement everywhere else.
# Here you do this for six action units, each on the matrix averaged over the
# avatars' single-AU clips of that unit. A ratio above 1 means the AU's own
# landmarks moved more than the rest of the face. The warning for AU17 names
# its jawline landmarks, which the matrices leave out, as
# :ref:`displacement_analysis` explains.

TARGET_AUS = [1, 2, 4, 6, 12, 17]

ratios = {}
for au_id in TARGET_AUS:
    task = f"AU{au_id:02d}"
    clips = [matrix for (s, t, v), matrix in matrices.items() if t == task and v is None]
    if not clips:
        continue

    # Average each entry over the avatars that report it.
    mean_matrix = np.nanmean(np.stack(clips), axis=0)
    ratios[au_id] = compute_expected_motion_ratio(mean_matrix, au_id=au_id)

for au_id, ratio in ratios.items():
    print(
        f"AU{au_id:02d} {AU_NAMES[au_id]:<20} "
        f"ratio {ratio['ratio']:.2f}  "
        f"active {ratio['mean_active']:.4f}  "
        f"inactive {ratio['mean_inactive']:.4f}"
    )

fig, ax = plt.subplots(figsize=(8, 4))
labels = [f"AU{au_id:02d}" for au_id in ratios]
ax.bar(labels, [ratio["ratio"] for ratio in ratios.values()], color="#55a868")
ax.axhline(1.0, color="grey", linestyle="--", linewidth=1)
ax.set_ylabel("expected / other displacement")
ax.set_title("Expected-motion ratio, averaged over avatars")
fig.tight_layout()

# %%
# Command-line equivalent
# -----------------------
# From a terminal, ``facet analyze displacement`` runs these steps over the
# dataset and saves the files :ref:`displacement_analysis` lists.
# :ref:`sphx_glr_auto_examples_cli_plot_cli_displacement.py` shows it in use,
# and :ref:`sphx_glr_auto_examples_python_plot_visualization.py` draws this
# heatmap among the other AU figures.
