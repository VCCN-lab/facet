"""
Analysis: ground-truth scoring
==============================

This example scores OpenFace 2.x against a known ground truth, per action unit
and over all action units at once, and measures how closely it agrees with
py-feat.

Each clip of the publication stimuli described in :ref:`examples_data`
names the action units it animates. That task label is the ground truth you
score the OpenFace 2.x derivatives against, with the rule and defaults of
``facet analyze metrics``. :class:`~facet.au_detection.metrics.AUMetrics`
computes the scores and the agreement between two detectors, and
:data:`~facet.au_detection.config.AU_NAMES` names each action unit.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from facet.au_detection.config import AU_NAMES
from facet.au_detection.metrics import AUMetrics

# %%
# Ground truth
# ------------
# First, take the animated action units of each clip from its name, as
# :ref:`au_metrics` describes. Because two single-AU animations are missing,
# the number of positive clips differs between action units.
#
# .. note::
#
#    You need the OpenFace 2.x derivatives, and py-feat's for the last
#    section. For a missing set, the example names the command that creates
#    it.

# The dataset is the first path that exists; the gallery runs from examples/python.
_DATA_CANDIDATES = (
    Path("../data/ds-facet"),
    Path("data/ds-facet"),
    Path("examples/data/ds-facet"),
)
DATA_ROOT = next((path for path in _DATA_CANDIDATES if path.is_dir()), _DATA_CANDIDATES[0])
DERIVATIVES = DATA_ROOT / "derivatives" / "facet-openface2"

# The eyebrow set of ``variant-brows``
BROW_AUS = (1, 2, 4)

if not DERIVATIVES.is_dir() or not any(DERIVATIVES.glob("sub-*/beh/*.tsv")):
    raise FileNotFoundError(
        f"No openface2 derivatives under {DERIVATIVES}. Produce them with:\n"
        f"  facet detect bids --bids-dir {DATA_ROOT} --detector openface2"
    )

clips = sorted(DERIVATIVES.glob("sub-*/beh/*_desc-presence_beh.tsv"))
print(f"{len(clips)} clips with derivatives")

# task-AUall animates the eyebrow set alone
animated = {}
for clip in clips:
    stem = clip.name.split("_desc-")[0]
    task = stem.split("task-")[1].split("_")[0]
    animated[stem] = set(BROW_AUS) if task == "AUall" else {int(task.replace("AU", ""))}
    if "variant-brows" in stem:
        animated[stem] |= set(BROW_AUS)

for example in (clips[0].name, clips[-1].name):
    stem = example.split("_desc-")[0]
    print(f"  {stem} -> AUs {sorted(animated[stem])}")

by_subject = {}
for clip in clips:
    subject = clip.parent.parent.name
    by_subject.setdefault(subject, []).append(clip.name.split("_desc-")[0])

for subject, stems in sorted(by_subject.items()):
    singles = sorted(int(s.split("task-AU")[1].split("_")[0]) for s in stems if "variant" not in s)
    print(f"{subject}: {len(stems)} clips, single-AU animations {singles}")

# %%
# Clip-level predictions
# ----------------------
# Next, reduce each clip to one row with the truth per action unit, the
# detector's report and the peak intensity for ranking. The output lists the
# action units the stimuli animate, the ones you can score, with their
# positives.

REPORTED_PRESENCE = 0.5
MIN_FRAMES = 1

truth_rows = []
presence_rows = []
score_rows = []

for clip in clips:
    stem = clip.name.split("_desc-")[0]
    presence = pd.read_csv(clip, sep="\t")
    intensity = pd.read_csv(clip.parent / f"{stem}_desc-intensity_beh.tsv", sep="\t")

    au_ids = sorted(int(column[2:]) for column in presence.columns if column.startswith("AU"))
    au_ids = [au for au in au_ids if presence[f"AU{au:02d}"].notna().any()]
    if not au_ids:
        # A clip the detector lost entirely is left out
        continue

    truth_rows.append({au: int(au in animated[stem]) for au in au_ids})
    presence_rows.append(
        {au: int((presence[f"AU{au:02d}"] >= REPORTED_PRESENCE).sum() >= MIN_FRAMES) for au in au_ids}
    )
    # Peak intensity, or peak presence for an AU without intensity
    ranking = {}
    for au in au_ids:
        column = f"AU{au:02d}"
        has_intensity = column in intensity.columns and bool(intensity[column].notna().any())
        ranking[au] = float((intensity if has_intensity else presence)[column].max())
    score_rows.append(ranking)

truth_table = pd.DataFrame(truth_rows).sort_index(axis=1)
presence_table = pd.DataFrame(presence_rows).sort_index(axis=1)
score_table = pd.DataFrame(score_rows).sort_index(axis=1)

scorable = [au for au in truth_table.columns if truth_table[au].sum() > 0]
print(f"scorable action units: {scorable}")
print(f"positives per AU:\n{truth_table[scorable].sum().astype(int).to_string()}")

# %%
# Per-AU scores
# -------------
# F1, precision and recall score the reported presence, and ROC AUC scores the
# ranking. A NaN marks an undefined score, as :ref:`au_metrics_undefined`
# explains. If you see a high ROC AUC next to a low F1, intensity separates the
# classes well but presence is thresholded badly.

metrics = AUMetrics()

valid = {au: truth_table[au].notna() for au in scorable}
y_true = {au: truth_table.loc[valid[au], au].to_numpy(dtype=int) for au in scorable}
y_pred = {au: presence_table.loc[valid[au], au].to_numpy(dtype=int) for au in scorable}
y_score = {au: score_table.loc[valid[au], au].to_numpy(dtype=float) for au in scorable}
auc = metrics.auc_roc_per_au(y_true, y_score)

rows = []
for au in scorable:
    precision, recall = metrics.compute_precision_recall(y_true[au], y_pred[au])
    rows.append(
        {
            "au_id": au,
            "au_name": AU_NAMES[au],
            "n_clips": len(y_true[au]),
            "positives": int(y_true[au].sum()),
            "f1": metrics.compute_f1_score(y_true[au], y_pred[au], au_id=au),
            "precision": precision,
            "recall": recall,
            "roc_auc": auc.get(au, np.nan),
        }
    )

scores = pd.DataFrame(rows)
print(scores.to_string(index=False, float_format="{:.3f}".format))

# %%
# Multi-label scores
# ------------------
# Subset accuracy and Hamming loss score all action units at once. Subset
# accuracy counts a clip only if every action unit is right. A few false
# positives pull it down quickly.

complete = truth_table[scorable].notna().all(axis=1)
truth_matrix = truth_table.loc[complete, scorable].to_numpy(dtype=int)
presence_matrix = presence_table.loc[complete, scorable].to_numpy(dtype=int)

print(f"clips scored:    {len(truth_table)}")
print(f"subset accuracy: {metrics.subset_accuracy(truth_matrix, presence_matrix):.3f}")
print(f"hamming loss:    {metrics.compute_hamming_loss(truth_matrix, presence_matrix):.3f}")

# %%
# Precision and recall
# --------------------
# The figure orders the action units by F1. Where precision and recall
# diverge, the detector over- or under-reports that action unit.

by_f1 = scores.sort_values("f1", ascending=False)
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
# Confusion counts
# ----------------
# Each line lists true negatives, false positives, false negatives and true
# positives. Together they show where the detector over-reports or misses.

confusion = metrics.confusion_matrix_per_au(y_true, y_pred)

for au in scorable:
    matrix = confusion[au]
    print(f"AU{au:02d} {AU_NAMES[au]:<22} {matrix.ravel()}")

# %%
# Inter-detector agreement
# ------------------------
# Finally, compare OpenFace 2.x with py-feat on the peak rescaled intensity of
# each action unit and clip both report. ICC(1,1) counts a systematic offset
# between them as disagreement. The MAE is their mean absolute difference on
# the 0-1 scale.

pyfeat_root = DATA_ROOT / "derivatives" / "facet-pyfeat"

pyfeat_scores = []
openface_scores = []
for clip in clips:
    stem = clip.name.split("_desc-")[0]
    counterpart = pyfeat_root / clip.parent.parent.name / "beh" / f"{stem}_desc-intensityRescaled_beh.tsv"
    if not counterpart.exists():
        continue
    own = pd.read_csv(clip.parent / f"{stem}_desc-intensityRescaled_beh.tsv", sep="\t")
    other = pd.read_csv(counterpart, sep="\t")
    shared = [column for column in own.columns if column.startswith("AU") and column in other.columns]
    openface_scores.append(own[shared].max().to_numpy())
    pyfeat_scores.append(other[shared].max().to_numpy())

if openface_scores:
    openface_flat = np.concatenate(openface_scores)
    pyfeat_flat = np.concatenate(pyfeat_scores)
    print(f"{len(openface_scores)} clips compared, {openface_flat.size} AU peaks")
    print(f"ICC(1,1): {metrics.compute_intensity_icc(openface_flat, pyfeat_flat):.3f}")
    print(f"MAE:      {metrics.compute_intensity_mae(openface_flat, pyfeat_flat):.3f}")
else:
    print("No py-feat derivatives found; run `facet detect bids --detector pyfeat` first.")

# %%
# Command-line equivalent
# -----------------------
# From a terminal, ``facet analyze metrics`` runs the same scoring over a
# dataset, as :ref:`sphx_glr_auto_examples_cli_plot_cli_metrics.py` shows.
# :ref:`sphx_glr_auto_examples_python_plot_cross_detector_comparison.py`
# compares two detectors across every shared action unit.
