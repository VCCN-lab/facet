"""
Command line: reproducing the publication
=========================================

This example runs the analyses of Nizamoğlu, Herholz and Dobs (2026) from the
command line on facet's own detector runs, and sets the results next to the
paper's.

``facet dataset reference`` fetches the study's reference results and writes
its rig ground truth into a BIDS dataset. ``facet analyze metrics --truth rig
--unit frame``, ``facet analyze alignment`` and ``facet analyze displacement
--mapping region`` then score, correlate and measure the derivatives of the
publication stimuli described in :ref:`examples_data`. The paper ran OpenFace
2.2.0 and AFAR on Windows over 72 clips. Here facet's own detector runs cover
the 70 clips of the Zenodo deposit, and their numbers come close to the
paper's without matching them exactly.
"""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# %%
# Rig ground truth
# ----------------
# Make a workspace dataset that links to the detector derivatives of the
# stimuli. Then fetch the reference results into it and write the rig ground
# truth under ``derivatives/groundtruth``.
#
# .. note::
#
#    The command fetches about 10 MB from GitHub at the commit the paper's
#    results come from, and checks every file against its git blob SHA-1.

# The first path that exists holds the dataset; the gallery runs from examples/cli.
_DATA_CANDIDATES = (
    Path("../data/ds-facet"),
    Path("data/ds-facet"),
    Path("examples/data/ds-facet"),
)
DATA_ROOT = next((path for path in _DATA_CANDIDATES if path.is_dir()), _DATA_CANDIDATES[0]).resolve()
WORKSPACE = Path(tempfile.mkdtemp(prefix="facet-cli-paper-"))
BIDS = WORKSPACE / "ds"
(BIDS / "derivatives").mkdir(parents=True)
shutil.copy(DATA_ROOT / "dataset_description.json", BIDS)
for detector in ("openface2", "pyfeat"):
    (BIDS / "derivatives" / f"facet-{detector}").symlink_to(DATA_ROOT / "derivatives" / f"facet-{detector}")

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
# - ``--truth rig`` reads the rig activation of every frame.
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
print(f"ratio {ratios['ratio'].mean():.2f} ({ratios['ratio'].std():.2f}) over {len(ratios)} recordings")
by_animation = ratios.groupby("Animation")["ratio"].mean()

# %%
# The single-AU ratios come close to the paper's: AU02 at 3.72, AU01 at 2.92
# and AU06 at 1.48. For browsAll, the paper reports 1.04, because the study's
# displacement file of browsAll holds the browsAU10 video. facet measures the
# browsAll video itself.

print(by_animation.loc[["AU02", "AU01", "AU06", "AUall_variant-brows", "AU10_variant-brows"]].round(2))

figure, axis = plt.subplots(figsize=(12, 4))
axis.bar(by_animation.index, by_animation.values, color="#4c72b0")
axis.axhline(1, color="red", linestyle="--")
axis.set_ylabel("expected-motion ratio")
axis.tick_params(axis="x", rotation=60)
figure.tight_layout()
