"""
Reproducing the publication
===========================

This example reproduces the analyses, statistics and figures of Nizamoğlu,
Herholz and Dobs (2026) with facet functions, and compares each result with
the results of the study's own analysis code.

The study published its inputs and results in ``ds-au_detection_mh`` of
AU_detection_MH_project: the rig ground truth of every clip, the predictions of
OpenFace 2.2.0, AFAR and py-feat, the landmark displacement matrices and the
result tables. :func:`~facet.data.reference.fetch_reference_analysis` fetches
it at the commit the paper's results come from, and
:data:`~facet.au_detection.config.NIZAMOGLU2026` holds the paper's settings.
The statistical tests run with pingouin, as in the study; install it with
``uv pip install -e ".[paper]"``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pingouin as pg
import seaborn as sns

from facet.au_detection.config import NIZAMOGLU2026
from facet.au_detection.displacement_analysis import (
    animation_label,
    compute_displacement_matrices,
    compute_expected_motion_ratios,
    compute_pairwise_displacement_correlations,
)
from facet.au_detection.metrics import frame_classification_metrics
from facet.au_detection.temporal import zero_lag_correlation_with_truth
from facet.data.reference import (
    fetch_reference_analysis,
    load_reference_displacements,
    load_reference_matrices,
    reference_animation,
)

# %%
# Reference data
# --------------
# Start from the reference dataset. If no local copy exists, the example
# fetches it from GitHub, about 10 MB, and checks every file against its git
# blob SHA-1.

# The reference dataset is the first path that exists; the gallery runs from examples/python.
_REFERENCE_CANDIDATES = (
    Path("../data/AU_detection_MH_project"),
    Path("data/AU_detection_MH_project"),
    Path("examples/data/AU_detection_MH_project"),
)
REFERENCE_DIR = next((path for path in _REFERENCE_CANDIDATES if path.is_dir()), _REFERENCE_CANDIDATES[0])
REFERENCE = REFERENCE_DIR / "ds-au_detection_mh"
if not REFERENCE.is_dir():
    REFERENCE = fetch_reference_analysis(REFERENCE_DIR)
RESULTS = REFERENCE / "derivatives" / "au-detection-metrics"

AVATARS = NIZAMOGLU2026["avatars"]
ANIMATIONS = NIZAMOGLU2026["animations"]
AUS = [f"AU{au:02d}" for au in NIZAMOGLU2026["aus"]]
rig = load_reference_matrices(REFERENCE, "rig")
predictions = {name: load_reference_matrices(REFERENCE, name) for name in ("openface", "afar", "pyfeat")}
print(f"{len(rig)} clips: {len(AVATARS)} avatars x {len(ANIMATIONS)} animations, {len(AUS)} AUs per frame")

# %%
# Rig and detector output
# -----------------------
# Each clip holds 60 frames of the 11 AUs, on 0-1. Here you see Ada's AU12 and
# browsAU10 clips as the rig drives them and as OpenFace and AFAR report them,
# the panels of Fig. 1B and 1D.

clip_keys = {"AU12": ("Ada", "AU12", None), "browsAU10": ("Ada", "AU10", "brows")}
sources = {"rig": rig, "OpenFace": predictions["openface"], "AFAR": predictions["afar"]}
figure, axes = plt.subplots(3, 2, figsize=(9, 7), sharex=True, sharey=True)
for row, (source, matrices) in enumerate(sources.items()):
    for column, (title, key) in enumerate(clip_keys.items()):
        image = axes[row, column].imshow(
            matrices[key].T, aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="nearest"
        )
        axes[row, column].set_title(f"{source}, {title}", fontsize=10)
        axes[row, column].set_yticks(range(len(AUS)), AUS, fontsize=7)
for axis in axes[-1]:
    axis.set_xlabel("frame")
figure.colorbar(image, ax=axes, label="intensity (0-1)", shrink=0.6)

# %%
# Frame-wise classification
# -------------------------
# Score every video over its 60 x 11 cells with
# :func:`~facet.au_detection.metrics.frame_classification_metrics`, both
# thresholds at 0.2. The result has one row per detector and video.

rows = []
for detector, matrices in predictions.items():
    for (avatar, task, variant), truth in rig.items():
        scores = frame_classification_metrics(
            truth,
            matrices[(avatar, task, variant)],
            truth_threshold=NIZAMOGLU2026["truth_threshold"],
            prediction_threshold=NIZAMOGLU2026["prediction_threshold"],
        )
        rows.append(
            {"model": detector, "avatar": avatar, "animation": reference_animation(task, variant), **scores}
        )
classification = pd.DataFrame(rows)
classification.head()

# %%
# Compare these scores with the study's result tables. The counts match
# exactly, and the rates and AUCs to floating-point precision.

golden_files = {"openface": "OF", "afar": "AFAR", "pyfeat": "pyFEAT"}
for detector, stem in golden_files.items():
    golden = pd.read_csv(RESULTS / f"{stem}_classification_metrics_all_threshold_0.2.csv", index_col=0)
    merged = classification[classification.model == detector].merge(golden, on=["avatar", "animation"])
    counts_match = all((merged[f"{key}_x"] == merged[f"{key}_y"]).all() for key in ("TP", "FP", "TN", "FN"))
    largest = max(np.abs(merged[f"{key}_x"] - merged[f"{key}_y"]).max() for key in ("TPR", "FPR", "AUC"))
    print(f"{detector:8s} {len(merged)} videos, counts equal: {counts_match}, largest difference {largest:.1e}")

# %%
# The paper reports OpenFace and AFAR. Their means and standard deviations
# match the values in its Results section.

paired = classification[classification.model.isin(["openface", "afar"])]
reported = {
    ("openface", "AUC"): "0.71 (0.19)",
    ("afar", "AUC"): "0.67 (0.21)",
    ("openface", "TPR"): "0.30 (0.29)",
    ("afar", "TPR"): "0.33 (0.30)",
    ("openface", "FPR"): "0.06 (0.07)",
    ("afar", "FPR"): "0.13 (0.12)",
}
summary = paired.groupby("model")[["AUC", "TPR", "FPR"]].agg(["mean", "std"])
comparison = pd.DataFrame(
    [
        {
            "model": model,
            "measure": measure,
            "facet": f"{summary.loc[model, (measure, 'mean')]:.2f} ({summary.loc[model, (measure, 'std')]:.2f})",
            "paper": paper,
        }
        for (model, measure), paper in reported.items()
    ]
)
print(comparison.to_string(index=False))
print(f"AUC of both detectors: {paired.AUC.mean():.2f} ({paired.AUC.std():.2f}); paper 0.69 (0.20)")

# %%
# Run the paper's tests on the same table: the AUC against chance, the two
# detectors against each other, and each rate across avatars and animations.
# The repeated-measures ANOVA takes the detector as its subject, as the study
# ran it. With pingouin 0.5.5, the Wilcoxon W of the two rates is 753.0 and
# 305.5, one above the paper's values from pingouin 0.7.0, with the same
# p-values.

openface, afar = (paired[paired.model == name].reset_index(drop=True) for name in ("openface", "afar"))
print(pg.ttest(paired.AUC.to_numpy(), 0.5)[["T", "dof", "p-val", "cohen-d"]].round(3))
print(
    pg.ttest(openface.AUC.to_numpy(), afar.AUC.to_numpy(), paired=True)[["T", "dof", "p-val", "cohen-d"]].round(3)
)
for within in ("avatar", "animation"):
    anova = pg.rm_anova(dv="AUC", within=within, subject="model", data=paired, detailed=True, effsize="np2")
    print(f"AUC across {within}s:", anova.loc[0, ["DF", "F", "p-unc", "np2"]].round(3).to_dict())
for rate in ("TPR", "FPR"):
    print(rate, pg.wilcoxon(openface[rate], afar[rate])[["W-val", "p-val", "RBC"]].round(3).to_dict("records"))
    for within, subject in (("avatar", "animation"), ("animation", "avatar")):
        test = pg.friedman(data=paired, dv=rate, within=within, subject=subject)
        print(f"  {rate} across {within}s:", test.loc["Friedman", ["ddof1", "Q", "p-unc", "W"]].round(3).to_dict())

# %%
# Fig. 2A shows each video's AUC, one heatmap per detector, with the
# combinations below the dashed line.

figure, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
for axis, (detector, title) in zip(axes, (("openface", "OpenFace"), ("afar", "AFAR"))):
    table = paired[paired.model == detector].pivot(index="animation", columns="avatar", values="AUC")
    image = axis.imshow(table.loc[ANIMATIONS, AVATARS], cmap="cividis", aspect="auto", vmin=0.2, vmax=1)
    axis.axhline(10.5, color="white", linestyle="--")
    axis.set_xticks(range(len(AVATARS)), AVATARS)
    axis.set_yticks(range(len(ANIMATIONS)), ANIMATIONS)
    axis.set_title(f"{title}: AUC")
figure.colorbar(image, ax=axes, label="AUC")

# %%
# Fig. 2B and 2C give the two rates per avatar and per animation, averaged
# over both detectors, with 95% confidence intervals.

rates = paired.melt(id_vars=["model", "avatar", "animation"], value_vars=["TPR", "FPR"], var_name="Score")
figure, axis = plt.subplots(figsize=(8, 4))
sns.barplot(data=rates, x="avatar", y="value", hue="Score", order=AVATARS, errorbar=("ci", 95), ax=axis)
axis.set_ylabel("score")

figure, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
for axis, rate in zip(axes, ("TPR", "FPR")):
    sns.barplot(
        data=paired, x="animation", y=rate, order=ANIMATIONS, errorbar=("ci", 95), color="#4c72b0", ax=axis
    )
    axis.axvline(10.5, color="black", linestyle="--")
axes[-1].tick_params(axis="x", rotation=45)

# %%
# Supplementary Fig. 1 adds py-feat, as the median of each measure.

figure, axes = plt.subplots(1, 3, figsize=(10, 4), sharey=True)
for axis, measure in zip(axes, ("AUC", "TPR", "FPR")):
    sns.barplot(data=classification, x="model", y=measure, estimator="median", errorbar=("ci", 95), ax=axis)
    axis.set_ylim(0, 1)
print(classification.groupby("model")[["AUC", "TPR", "FPR"]].median().round(2))

# %%
# Temporal alignment
# ------------------
# Correlate each video's prediction with its rig trace at lag 0 with
# :func:`~facet.au_detection.temporal.zero_lag_correlation_with_truth`. The
# values agree with the study's table to about 1e-7.

rows = []
for detector in ("openface", "afar"):
    for (avatar, task, variant), truth in rig.items():
        r = zero_lag_correlation_with_truth(truth, predictions[detector][(avatar, task, variant)])
        rows.append({"model": detector, "Avatar": avatar, "Animation": reference_animation(task, variant), "r": r})
alignment = pd.DataFrame(rows)

golden = pd.read_csv(RESULTS / "crosscorr_long_df.csv", index_col=0)
golden["model"] = golden.comparison.map({"crosscorr_0_act-OF": "openface", "crosscorr_0_act-AFAR": "afar"})
merged = alignment.merge(golden, on=["model", "Avatar", "Animation"])
print(f"{len(merged)} values, largest difference {np.abs(merged.r - merged['Cross-correlation']).max():.1e}")
print(
    alignment.groupby("model").r.agg(["mean", "std", "median"]).round(2),
    "\npaper: OpenFace 0.36 (0.29), AFAR 0.26 (0.32)",
)

openface, afar = (alignment[alignment.model == name].reset_index(drop=True) for name in ("openface", "afar"))
print(pg.wilcoxon(openface.r, afar.r)[["W-val", "p-val", "RBC"]].round(3).to_dict("records"))
for within, subject in (("Avatar", "Animation"), ("Animation", "Avatar")):
    test = pg.friedman(data=alignment, dv="r", within=within, subject=subject)
    print(f"r across {within}s:", test.loc["Friedman", ["ddof1", "Q", "p-unc", "W"]].round(3).to_dict())

# %%
# Fig. 3 shows the values per video and their means per avatar and per
# animation, with standard errors.

figure, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
for axis, (detector, title) in zip(axes, (("openface", "OpenFace"), ("afar", "AFAR"))):
    table = alignment[alignment.model == detector].pivot(index="Animation", columns="Avatar", values="r")
    image = axis.imshow(table.loc[ANIMATIONS, AVATARS], cmap="cividis", aspect="auto", vmin=0, vmax=1)
    axis.axhline(10.5, color="white", linestyle="--")
    axis.set_xticks(range(len(AVATARS)), AVATARS)
    axis.set_yticks(range(len(ANIMATIONS)), ANIMATIONS)
    axis.set_title(f"{title}: zero-lag r")
figure.colorbar(image, ax=axes, label="r")

figure, axes = plt.subplots(1, 2, figsize=(14, 4), gridspec_kw={"width_ratios": [1, 3]})
sns.barplot(
    data=alignment, x="Avatar", y="r", hue="model", order=AVATARS, errorbar="se", palette="cividis", ax=axes[0]
)
sns.barplot(
    data=alignment,
    x="Animation",
    y="r",
    hue="model",
    order=ANIMATIONS,
    errorbar="se",
    palette="cividis",
    ax=axes[1],
)
axes[1].tick_params(axis="x", rotation=45)

# %%
# Cross-avatar consistency
# ------------------------
# Correlate the landmark displacement of every avatar pair for each animation
# with
# :func:`~facet.au_detection.displacement_analysis.compute_pairwise_displacement_correlations`,
# on the study's displacement matrices.

displacements = load_reference_displacements(REFERENCE)
pairs = compute_pairwise_displacement_correlations(displacements)
paper_names = {animation_label(*key[1:]): reference_animation(*key[1:]) for key in displacements}
pairs["Animation"] = pairs.Animation.map(paper_names)
print(
    f"{len(pairs)} avatar pairs, r = {pairs.pearsonr.mean():.2f} ({pairs.pearsonr.std():.2f}); paper 0.87 (0.13)"
)
print(
    pairs.groupby("Animation").pearsonr.agg(["mean", "std"]).sort_values("mean", ascending=False).round(2).head(6)
)
for within, subject in (("Pairs", "Animation"), ("Animation", "Pairs")):
    test = pg.friedman(data=pairs, dv="pearsonr", within=within, subject=subject)
    print(f"r across {within}:", test.loc["Friedman", ["ddof1", "Q", "p-unc", "W"]].round(3).to_dict())

# %%
# Fig. 4B shows the mean correlation of each avatar pair, and Fig. 4C the mean
# over pairs for each animation.

pair_means = {frozenset(pair): r for pair, r in pairs.groupby(["Avatar_0", "Avatar_1"]).pearsonr.mean().items()}
grid = pd.DataFrame(np.nan, index=["Ada", "Pia", "Cooper"], columns=["Garry", "Cooper", "Pia"])
for row, column in (("Ada", "Garry"), ("Ada", "Cooper"), ("Ada", "Pia"), ("Pia", "Garry"), ("Pia", "Cooper")):
    grid.loc[row, column] = pair_means[frozenset((row, column))]
grid.loc["Cooper", "Garry"] = pair_means[frozenset(("Cooper", "Garry"))]
figure, axes = plt.subplots(1, 2, figsize=(14, 4), gridspec_kw={"width_ratios": [1, 3]})
sns.heatmap(grid, cmap="Blues", vmin=0.5, vmax=1, square=True, annot=True, fmt=".2f", ax=axes[0])
axes[0].set_title("between-avatar motion similarity")
sns.barplot(
    data=pairs, x="Animation", y="pearsonr", order=ANIMATIONS, errorbar=("ci", 95), color="#4c72b0", ax=axes[1]
)
axes[1].axvline(10.5, color="black", linestyle="--")
axes[1].tick_params(axis="x", rotation=45)

# %%
# Expected-motion ratio
# ---------------------
# Divide the displacement of the landmarks each animation moves by that of the
# others with
# :func:`~facet.au_detection.displacement_analysis.compute_expected_motion_ratios`
# and the paper's region map. The study's table holds the same values in
# percent.

ratios = compute_expected_motion_ratios(displacements, mapping=NIZAMOGLU2026["landmark_mapping"])
ratios["Animation"] = ratios.Animation.map(paper_names)
golden = pd.read_csv(RESULTS / "mean_scaled_act_inactv_percentage_landm_ratio.csv")
merged = ratios.merge(golden, on=["Avatar", "Animation"])
largest = np.abs(merged.ratio - merged.Mean_accuracy_perc / 100).max()
print(f"{len(merged)} recordings, largest difference {largest:.1e}")
print(f"ratio = {ratios.ratio.mean():.2f} ({ratios.ratio.std():.2f}); paper 1.94 (0.70)")
by_animation = ratios.groupby("Animation").ratio.agg(["mean", "std"]).round(2)
print(by_animation.loc[["AU02", "AU01", "AU04", "AU12", "browsAll", "AU07", "AU06"]])
for within, subject in (("Avatar", "Animation"), ("Animation", "Avatar")):
    test = pg.friedman(data=ratios, dv="ratio", within=within, subject=subject)
    print(f"ratio across {within}s:", test.loc["Friedman", ["ddof1", "Q", "p-unc", "W"]].round(3).to_dict())

figure, axis = plt.subplots(figsize=(14, 4))
sns.barplot(data=ratios, x="Animation", y="ratio", order=ANIMATIONS, errorbar=("ci", 95), color="#4c72b0", ax=axis)
axis.axhline(1, color="red", linestyle="--")
axis.axvline(10.5, color="black", linestyle="--")
axis.tick_params(axis="x", rotation=45)

# %%
# facet's own landmark pipeline
# -----------------------------
# Compute the displacement of the 70 Zenodo clips from facet's OpenFace 2.x
# derivatives and compare it with the study's matrices. The study's files
# order the landmarks as brows, eyes, nose and mouth, and facet orders them by
# index.
#
# .. warning::
#
#    In the study's files, each brow combination holds the displacement of the
#    next combination's video: browsAll holds browsAU10, and browsAU23 holds
#    browsAll. Compare through that shift to match each video with its own
#    matrix.

_DATA_CANDIDATES = (Path("../data/ds-facet"), Path("data/ds-facet"), Path("examples/data/ds-facet"))
DATA_ROOT = next((path for path in _DATA_CANDIDATES if path.is_dir()), _DATA_CANDIDATES[0])
own = compute_displacement_matrices(DATA_ROOT, mean_scale=False)

study_order = [i - 17 for i in [*range(17, 27), *range(36, 48), *range(27, 36), *range(48, 68)]]
study_by_name = {
    (avatar, reference_animation(task, variant)): m for (avatar, task, variant), m in displacements.items()
}
combinations = ANIMATIONS[11:]
file_of_video = {combinations[(i + 1) % 7]: combinations[i] for i in range(7)}
rows = []
for (avatar, task, variant), matrix in own.items():
    video = reference_animation(task, variant)
    reordered = matrix[:, study_order].ravel()
    for match, label in (("as labeled", video), ("through the shift", file_of_video.get(video, video))):
        study = study_by_name[(avatar, label)].ravel()
        rows.append({"match": match, "video": video, "r": np.corrcoef(reordered, study)[0, 1]})
agreement = pd.DataFrame(rows)
print(agreement.groupby("match").r.describe()[["count", "min", "50%"]].round(3))

own_ratios = compute_expected_motion_ratios(own, mapping="region")
own_ratios["Animation"] = own_ratios.Animation.map(
    {animation_label(*key[1:]): reference_animation(*key[1:]) for key in own}
)
print(own_ratios.groupby("Animation").ratio.mean().loc[combinations].round(2))
