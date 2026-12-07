"""
Command line: reproducing the publication
=========================================

This example reproduces the analyses, statistics and figures of Nizamoğlu,
Herholz and Dobs (2026) from the videos on: it downloads the publication
stimuli, runs the detectors, fetches the rig ground truth, and sets each result
next to the paper's.

``facet dataset download`` fetches the 70 clips of the Zenodo deposit described
in :ref:`examples_data`, and ``facet detect bids`` runs OpenFace 2.x from its
image and py-feat on the host. ``facet dataset reference`` writes the study's
rig ground truth into the dataset, and ``facet analyze metrics``,
``facet analyze alignment`` and ``facet analyze displacement`` run the paper's
analyses. The paper ran OpenFace 2.2.0 and AFAR on Windows over 72 clips, and
the numbers here come close to the paper's without matching them exactly. AFAR
runs in MATLAB, which this example leaves out, together with the paper's
comparisons of OpenFace and AFAR.
"""

# sphinx_gallery_thumbnail_path = "auto_examples/python/images/sphx_glr_plot_reproduce_nizamoglu2026_001.png"

import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pingouin as pg
import seaborn as sns

from facet.au_detection.config import NIZAMOGLU2026

AVATARS = NIZAMOGLU2026["avatars"]
ANIMATIONS = NIZAMOGLU2026["animations"]
AUS = [f"AU{au:02d}" for au in NIZAMOGLU2026["aus"]]

# %%
# Stimuli
# -------
# Start in an empty workspace and download the publication stimuli as a BIDS
# dataset, about 147 MB.
#
# .. note::
#
#    You need the ``facet-openface2.sif`` image, which examples/README.rst
#    shows you how to build, a GPU for py-feat, and pingouin from the
#    ``paper`` extra for the tests. Without a GPU, py-feat runs on the CPU and
#    takes longer.

WORKSPACE = Path(tempfile.mkdtemp(prefix="facet-cli-paper-"))
BIDS = WORKSPACE / "ds-facet"
DERIVATIVES = BIDS / "derivatives"

# The first path that exists holds the image; examples/README.rst shows how to build it.
_IMAGE_CANDIDATES = (
    Path("../containers/facet-openface2.sif"),
    Path("examples/containers/facet-openface2.sif"),
)
IMAGE = next((path for path in _IMAGE_CANDIDATES if path.is_file()), _IMAGE_CANDIDATES[0]).resolve()

completed = subprocess.run(
    ["facet", "dataset", "download", "--output", str(BIDS)],
    capture_output=True,
    text=True,
    check=True,
    cwd=WORKSPACE,
)
print(completed.stdout + completed.stderr)
print(f"{len(list(BIDS.glob('sub-*/beh/*.avi')))} clips")

# %%
# Detection
# ---------
# Run OpenFace 2.x over every clip from its image, with the workspace mounted
# at ``/data``. Each command prints a line per clip, and the last lines give
# the counts of videos and files written.

completed = subprocess.run(
    [
        "apptainer",
        "run",
        "--nv",
        "--cleanenv",
        "--bind",
        f"{WORKSPACE}:/data",
        IMAGE,
        "detect",
        "bids",
        "--bids-dir",
        f"/data/{BIDS.name}",
        "--detector",
        "openface2",
    ],
    capture_output=True,
    text=True,
    check=True,
)
print("\n".join(completed.stdout.splitlines()[-2:]))

# %%
# Then run py-feat on the host, the third detector of the paper.

completed = subprocess.run(
    ["facet", "detect", "bids", "--bids-dir", str(BIDS), "--detector", "pyfeat"],
    capture_output=True,
    text=True,
    check=True,
)
print("\n".join(completed.stdout.splitlines()[-2:]))

# %%
# Rig ground truth
# ----------------
# The rig values of each clip come with the study's reference results, which
# ``facet dataset reference`` fetches from GitHub. With ``--bids-dir``, it
# writes them under ``derivatives/groundtruth`` of the dataset.

completed = subprocess.run(
    ["facet", "dataset", "reference", "--output", str(WORKSPACE / "reference"), "--bids-dir", str(BIDS)],
    capture_output=True,
    text=True,
    check=True,
)
print(completed.stdout + completed.stderr)

# %%
# Rig and detector output
# -----------------------
# Each clip holds 60 frames of the 11 AUs, on 0-1. Here you see Ada's AU12 and
# browsAU10 clips as the rig drives them and as OpenFace reports them in
# ``desc-intensityRescaled``, the panels of Fig. 1B and 1D.

stems = {
    "AU12": "sub-Ada_task-AU12_recording-video",
    "browsAU10": "sub-Ada_task-AU10_recording-video_variant-brows",
}
tables = {"rig": ("groundtruth", "desc-rig"), "OpenFace": ("facet-openface2", "desc-intensityRescaled")}
figure, axes = plt.subplots(2, 2, figsize=(9, 5), sharex=True, sharey=True)
for row, (source, (directory, desc)) in enumerate(tables.items()):
    for column, (title, stem) in enumerate(stems.items()):
        table = pd.read_csv(DERIVATIVES / directory / "sub-Ada" / "beh" / f"{stem}_{desc}_beh.tsv", sep="\t")
        image = axes[row, column].imshow(
            table[AUS].T, aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="nearest"
        )
        axes[row, column].set_title(f"{source}, {title}", fontsize=10)
        axes[row, column].set_yticks(range(len(AUS)), AUS, fontsize=7)
for axis in axes[-1]:
    axis.set_xlabel("frame")
colorbar = figure.colorbar(image, ax=axes, label="intensity (0-1)", shrink=0.6)

# %%
# Frame-wise classification
# -------------------------
# Score each video over its frames and AUs, both thresholds at 0.2:
#
# - ``--truth rig`` takes the rig activation of every frame.
# - ``--unit frame`` makes each cell of a video one observation.
# - ``--truth-threshold`` and ``--prediction-threshold`` set where each side
#   counts as active.

for detector in ("openface2", "pyfeat"):
    completed = subprocess.run(
        [
            "facet",
            "analyze",
            "metrics",
            "--bids-dir",
            str(BIDS),
            "--detector",
            detector,
            "--truth",
            "rig",
            "--unit",
            "frame",
            "--truth-threshold",
            "0.2",
            "--prediction-threshold",
            "0.2",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    print(completed.stdout + completed.stderr)

# %%
# Load both ``frame_metrics.tsv`` tables, with each clip named by its avatar and
# animation as in the paper. The paper reports OpenFace at an AUC of 0.71
# (0.19), a TPR of 0.30 (0.29) and an FPR of 0.06 (0.07).

frames = []
for detector in ("openface2", "pyfeat"):
    table = pd.read_csv(DERIVATIVES / f"facet-metrics-{detector}" / "frame_metrics.tsv", sep="\t")
    frames.append(table.assign(model=detector))
classification = pd.concat(frames, ignore_index=True)
brows = np.where(classification["task"] == "AUall", "browsAll", "brows" + classification["task"])
classification["animation"] = np.where(classification["variant"].isna(), classification["task"], brows)
classification["avatar"] = classification["subject"]
print(classification.groupby("model")[["AUC", "TPR", "FPR"]].agg(["mean", "std"]).round(2))

# %%
# Run the paper's tests on OpenFace: the AUC against chance, and each rate
# across avatars and animations. The paper pooled OpenFace and AFAR for these
# tests and reports t(143) = 11.3 for the AUC. The deposit lacks Ada's AU10 and
# Cooper's AU04 clips. Every Friedman test here runs over the 16 animations all
# four avatars have.

openface = classification[classification["model"] == "openface2"]
avatars_per_animation = openface.groupby("animation")["avatar"].nunique()
SHARED = [name for name in ANIMATIONS if avatars_per_animation.get(name, 0) == len(AVATARS)]
print(f"{len(SHARED)} shared animations; left out: {[name for name in ANIMATIONS if name not in SHARED]}")
print(pg.ttest(openface["AUC"].to_numpy(), 0.5)[["T", "dof", "p-val", "cohen-d"]].round(3))
shared = openface[openface["animation"].isin(SHARED)]
for rate in ("TPR", "FPR"):
    for within, subject in (("avatar", "animation"), ("animation", "avatar")):
        test = pg.friedman(data=shared, dv=rate, within=within, subject=subject)
        print(f"{rate} across {within}s:", test.loc["Friedman", ["ddof1", "Q", "p-unc", "W"]].round(3).to_dict())

# %%
# Fig. 2A shows each video's AUC, Fig. 2B the two rates per avatar and Fig. 2C
# per animation, with 95% confidence intervals. The combinations sit below or
# right of the dashed line.

table = openface.pivot(index="animation", columns="avatar", values="AUC").reindex(
    index=ANIMATIONS, columns=AVATARS
)
figure, axis = plt.subplots(figsize=(5, 5))
image = axis.imshow(table, cmap="cividis", aspect="auto", vmin=0.2, vmax=1)
axis.axhline(10.5, color="white", linestyle="--")
axis.set_xticks(range(len(AVATARS)), AVATARS)
axis.set_yticks(range(len(ANIMATIONS)), ANIMATIONS)
axis.set_title("OpenFace: AUC")
colorbar = figure.colorbar(image, ax=axis, label="AUC")

rates = openface.melt(id_vars=["avatar", "animation"], value_vars=["TPR", "FPR"], var_name="Score")
figure, axis = plt.subplots(figsize=(8, 4))
sns.barplot(data=rates, x="avatar", y="value", hue="Score", order=AVATARS, errorbar=("ci", 95), ax=axis)
axis.set_ylabel("score")

figure, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
for axis, rate in zip(axes, ("TPR", "FPR")):
    sns.barplot(
        data=openface, x="animation", y=rate, order=ANIMATIONS, errorbar=("ci", 95), color="#4c72b0", ax=axis
    )
    axis.axvline(10.5, color="black", linestyle="--")
axes[-1].tick_params(axis="x", rotation=45)

# %%
# Supplementary Fig. 1 sets py-feat next to OpenFace, as the median of each
# measure. The paper reports py-feat with both rates above 0.5.

figure, axes = plt.subplots(1, 3, figsize=(10, 4), sharey=True)
for axis, measure in zip(axes, ("AUC", "TPR", "FPR")):
    sns.barplot(data=classification, x="model", y=measure, estimator="median", errorbar=("ci", 95), ax=axis)
    axis.set_ylim(0, 1)
print(classification.groupby("model")[["AUC", "TPR", "FPR"]].median().round(2))

# %%
# Temporal alignment
# ------------------
# Correlate each video's OpenFace output with its rig trace. ``alignment.tsv``
# holds the zero-lag r of each video, and ``lag_profiles.tsv`` every lag up to
# a quarter of the trace.

completed = subprocess.run(
    ["facet", "analyze", "alignment", "--bids-dir", str(BIDS), "--detector", "openface2"],
    capture_output=True,
    text=True,
    check=True,
)
print(completed.stdout + completed.stderr)

# %%
# The paper reports OpenFace at 0.36 (0.29), median 0.41, with χ²(3) = 12 and
# W = 0.22 across avatars, and χ²(17) = 49.84 and W = 0.73 across animations.

alignment = pd.read_csv(DERIVATIVES / "facet-alignment-openface2" / "alignment.tsv", sep="\t")
brows = np.where(alignment["task"] == "AUall", "browsAll", "brows" + alignment["task"])
alignment["Animation"] = np.where(alignment["variant"].isna(), alignment["task"], brows)
alignment["Avatar"] = alignment["subject"]
print(alignment["r"].agg(["mean", "std", "median"]).round(2).to_dict())
shared = alignment[alignment["Animation"].isin(SHARED)]
for within, subject in (("Avatar", "Animation"), ("Animation", "Avatar")):
    test = pg.friedman(data=shared, dv="r", within=within, subject=subject)
    print(f"r across {within}s:", test.loc["Friedman", ["ddof1", "Q", "p-unc", "W"]].round(3).to_dict())

# %%
# Fig. 3 shows each video's value and the means per avatar and per animation,
# with standard errors.

table = alignment.pivot(index="Animation", columns="Avatar", values="r").reindex(index=ANIMATIONS, columns=AVATARS)
figure, axes = plt.subplots(1, 3, figsize=(16, 5), gridspec_kw={"width_ratios": [1, 1, 3]})
image = axes[0].imshow(table, cmap="cividis", aspect="auto", vmin=0, vmax=1)
axes[0].axhline(10.5, color="white", linestyle="--")
axes[0].set_xticks(range(len(AVATARS)), AVATARS)
axes[0].set_yticks(range(len(ANIMATIONS)), ANIMATIONS)
axes[0].set_title("OpenFace: zero-lag r")
sns.barplot(data=alignment, x="Avatar", y="r", order=AVATARS, errorbar="se", color="#c9a227", ax=axes[1])
sns.barplot(data=alignment, x="Animation", y="r", order=ANIMATIONS, errorbar="se", color="#c9a227", ax=axes[2])
axes[2].tick_params(axis="x", rotation=45)
figure.tight_layout()

# %%
# Landmark displacement
# ---------------------
# Measure the displacement of each recording with ``--mapping region``, the
# paper's landmark map. ``group_summary.json`` holds the correlation of every
# avatar pair, and ``expected_motion_ratios.tsv`` the ratio of each recording.

completed = subprocess.run(
    ["facet", "analyze", "displacement", "--bids-dir", str(BIDS), "--mapping", "region"],
    capture_output=True,
    text=True,
    check=True,
)
print(completed.stdout + completed.stderr)

# %%
# Cross-avatar consistency
# ------------------------
# The paper reports a mean correlation of 0.87 (0.13) over the avatar pairs,
# and χ²(17) = 94.41 with W = 0.93 across animations.

summary = json.loads((DERIVATIVES / "facet-displacement-openface2" / "group_summary.json").read_text())
pairs = pd.DataFrame(summary["pairwise_displacement_correlations"])
pairs["Animation"] = (
    pairs["Animation"]
    .str.replace(r"^AUall_variant-brows$", "browsAll", regex=True)
    .str.replace(r"^(AU\d+)_variant-brows$", r"brows\1", regex=True)
)
print(f"{len(pairs)} avatar pairs, r = {pairs['pearsonr'].mean():.2f} ({pairs['pearsonr'].std():.2f})")
shared = pairs[pairs["Animation"].isin(SHARED)]
for within, subject in (("Pairs", "Animation"), ("Animation", "Pairs")):
    test = pg.friedman(data=shared, dv="pearsonr", within=within, subject=subject)
    print(f"r across {within}:", test.loc["Friedman", ["ddof1", "Q", "p-unc", "W"]].round(3).to_dict())

# %%
# Fig. 4B shows the mean correlation of each avatar pair, and Fig. 4C the mean
# over the pairs for each animation.

pair_means = {frozenset(pair): r for pair, r in pairs.groupby(["Avatar_0", "Avatar_1"])["pearsonr"].mean().items()}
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
# The paper reports a ratio of 1.94 (0.70) over its recordings, with AU02 at
# 3.72, AU01 at 2.92 and AU06 at 1.48, and χ²(17) = 58.47 with W = 0.86 across
# animations.

ratios = pd.read_csv(DERIVATIVES / "facet-displacement-openface2" / "expected_motion_ratios.tsv", sep="\t")
ratios["Animation"] = (
    ratios["Animation"]
    .str.replace(r"^AUall_variant-brows$", "browsAll", regex=True)
    .str.replace(r"^(AU\d+)_variant-brows$", r"brows\1", regex=True)
)
print(f"ratio = {ratios['ratio'].mean():.2f} ({ratios['ratio'].std():.2f}) over {len(ratios)} recordings")
print(ratios.groupby("Animation")["ratio"].mean().loc[["AU02", "AU01", "AU06"]].round(2))
shared = ratios[ratios["Animation"].isin(SHARED)]
for within, subject in (("Avatar", "Animation"), ("Animation", "Avatar")):
    test = pg.friedman(data=shared, dv="ratio", within=within, subject=subject)
    print(f"ratio across {within}s:", test.loc["Friedman", ["ddof1", "Q", "p-unc", "W"]].round(3).to_dict())

# %%
# Fig. 4D shows the ratio per animation, with 95% confidence intervals and the
# ratio of 1 as a red line.

figure, axis = plt.subplots(figsize=(14, 4))
sns.barplot(data=ratios, x="Animation", y="ratio", order=ANIMATIONS, errorbar=("ci", 95), color="#4c72b0", ax=axis)
axis.axhline(1, color="red", linestyle="--")
axis.axvline(10.5, color="black", linestyle="--")
axis.tick_params(axis="x", rotation=45)
figure.tight_layout()
