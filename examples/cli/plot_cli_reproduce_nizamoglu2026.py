"""
Command line: reproducing the publication
=========================================

This example reproduces the analyses of Nizamoğlu, Herholz and Dobs (2026)
from the videos on: it downloads the publication stimuli, runs the detectors,
fetches the rig ground truth, and sets the results next to the paper's.

``facet dataset download`` fetches the 70 clips of the Zenodo deposit described
in :ref:`examples_data`, and ``facet detect bids`` runs OpenFace 2.x from its
image and py-feat on the host. ``facet dataset reference`` writes the study's
rig ground truth into the dataset, and ``facet analyze metrics``,
``facet analyze alignment`` and ``facet analyze displacement`` run the paper's
analyses. The paper ran OpenFace 2.2.0 and AFAR on Windows over 72 clips, and
the numbers here come close to the paper's without matching them exactly.
"""

import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# %%
# Stimuli
# -------
# Start in an empty workspace and download the publication stimuli as a BIDS
# dataset, about 147 MB.
#
# .. note::
#
#    You need the ``facet-openface2.sif`` image, which examples/README.rst
#    shows you how to build, and a GPU for py-feat. Without a GPU, py-feat runs
#    on the CPU and takes longer.

WORKSPACE = Path(tempfile.mkdtemp(prefix="facet-cli-paper-"))
BIDS = WORKSPACE / "ds-facet"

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
# The summaries hold the means over the videos. The paper reports OpenFace at
# an AUC of 0.71, a TPR of 0.30 and an FPR of 0.06, and py-feat with both rates
# above 0.5.

for detector in ("openface2", "pyfeat"):
    summary = json.loads((BIDS / "derivatives" / f"facet-metrics-{detector}" / "summary.json").read_text())
    means = {key: round(summary[f"mean_{key}"], 2) for key in ("AUC", "TPR", "FPR")}
    print(f"{detector}: {summary['n_clips']} clips over {', '.join(summary['aus'])}: {means}")

openface = pd.read_csv(BIDS / "derivatives" / "facet-metrics-openface2" / "frame_metrics.tsv", sep="\t")
openface[["clip", "TP", "FP", "TN", "FN", "TPR", "FPR", "AUC"]].head()

# %%
# Temporal alignment
# ------------------
# Correlate each video's OpenFace output with its rig trace. ``alignment.tsv``
# holds the zero-lag r of each video, and ``lag_profiles.tsv`` every lag up to
# a quarter of the trace. The paper reports a mean r of 0.36 for OpenFace.

completed = subprocess.run(
    ["facet", "analyze", "alignment", "--bids-dir", str(BIDS), "--detector", "openface2"],
    capture_output=True,
    text=True,
    check=True,
)
print(completed.stdout + completed.stderr)

alignment_dir = BIDS / "derivatives" / "facet-alignment-openface2"
summary = json.loads((alignment_dir / "summary.json").read_text())
print(f"mean r {summary['mean_r']:.2f}, median r {summary['median_r']:.2f} over {summary['n_clips']} clips")

profiles = pd.read_csv(alignment_dir / "lag_profiles.tsv", sep="\t")
clip = profiles["clip"].iloc[0]
profile = profiles[profiles["clip"] == clip]
figure, axis = plt.subplots(figsize=(8, 3.5))
axis.plot(profile["lag"], profile["correlation"], color="#4c72b0")
axis.axvline(0, color="black", linestyle="--")
axis.set_xlabel("lag (cells of the trace)")
axis.set_ylabel("correlation")
axis.set_title(clip, fontsize=10)
figure.tight_layout()

# %%
# Expected-motion ratio
# ---------------------
# Measure the displacement of each recording with ``--mapping region``, the
# paper's landmark map. ``expected_motion_ratios.tsv`` holds the ratio of each
# recording over the AUs its animation moves.

completed = subprocess.run(
    ["facet", "analyze", "displacement", "--bids-dir", str(BIDS), "--mapping", "region"],
    capture_output=True,
    text=True,
    check=True,
)
print(completed.stdout + completed.stderr)

ratios = pd.read_csv(
    BIDS / "derivatives" / "facet-displacement-openface2" / "expected_motion_ratios.tsv", sep="\t"
)
by_animation = ratios.groupby("Animation")["ratio"].mean()

# %%
# The single-AU ratios come close to the paper's: AU02 at 3.72, AU01 at 2.92
# and AU06 at 1.48.

print(by_animation.loc[["AU02", "AU01", "AU06"]].round(2))

figure, axis = plt.subplots(figsize=(12, 4))
axis.bar(by_animation.index, by_animation.values, color="#4c72b0")
axis.axhline(1, color="red", linestyle="--")
axis.set_ylabel("expected-motion ratio")
axis.tick_params(axis="x", rotation=60)
figure.tight_layout()
