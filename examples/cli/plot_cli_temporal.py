"""
Command line: temporal dynamics
===============================

This example runs ``facet analyze temporal`` on the publication stimuli for AU6
and AU12. You find out when each action unit starts and stops, where it peaks
and what shape the activation has, for Ada's AU12 clip and for the whole
dataset.

The command works from the OpenFace 2.x derivatives described in
:ref:`examples_data`, with no detector installed, and saves the files
:ref:`temporal_cli_output` lists.
"""

import json
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# %%
# Options
# -------
# Set the dataset, the output directory and Ada's AU12 clip, and print the
# options of the command.

# The first path that exists holds the dataset; the gallery runs from examples/cli.
_DATA_CANDIDATES = (
    Path("../data/ds-facet"),
    Path("data/ds-facet"),
    Path("examples/data/ds-facet"),
)
DATA_ROOT = next((path for path in _DATA_CANDIDATES if path.is_dir()), _DATA_CANDIDATES[0]).resolve()
OUTPUT = DATA_ROOT / "derivatives" / "facet-temporal-openface2"

SUBJECT = "Ada"
TASK = "AU12"
STEM = f"sub-{SUBJECT}_task-{TASK}_recording-video"

completed = subprocess.run(["facet", "analyze", "temporal", "--help"], capture_output=True, text=True, check=True)
print(completed.stdout + completed.stderr)

# %%
# Analysis
# --------
# Analyze AU6 and AU12 in every clip:
#
# - ``--aus`` picks the action units.
# - ``--fps`` gives the frame rate of the recordings.
# - ``--offset-threshold`` sets the offset threshold to 0.3, below the default
#   onset threshold of 0.5.
# - ``--overwrite`` replaces the files of an earlier run.
#
# :ref:`cli_reference` describes every option.
#
# .. warning::
#
#    An ``--offset-threshold`` above ``--onset-threshold`` stops the command
#    with a usage error. Keep the offset threshold at or below the onset
#    threshold.

completed = subprocess.run(
    [
        "facet",
        "analyze",
        "temporal",
        "--bids-dir",
        str(DATA_ROOT),
        "--detector",
        "openface2",
        "--aus",
        "6",
        "12",
        "--fps",
        "30",
        "--offset-threshold",
        "0.3",
        "--overwrite",
    ],
    capture_output=True,
    text=True,
    check=True,
)
print(completed.stdout + completed.stderr)

# %%
# Onset and offset
# ----------------
# Print the activation table of Ada's AU12 clip: one row per activation, with
# its onset, offset and duration, the rate of change at each transition and its
# class. ``velocity_signal`` names the signal the rates come from.

activations_tsv = OUTPUT / f"sub-{SUBJECT}" / "beh" / f"{STEM}_desc-temporal_beh.tsv"
completed = subprocess.run(
    ["column", "-t", "-s", "\t", str(activations_tsv)], capture_output=True, text=True, check=True
)
print(completed.stdout + completed.stderr)

# %%
# Apex
# ----
# The apex file lists the frame and intensity of each apex.

apex_tsv = OUTPUT / f"sub-{SUBJECT}" / "beh" / f"{STEM}_desc-apex_beh.tsv"
completed = subprocess.run(["cat", str(apex_tsv)], capture_output=True, text=True, check=True)
print(completed.stdout + completed.stderr)

# %%
# Onset, offset and apex
# ----------------------
# To check these frames by eye, mark them on AU12's stored presence. A mark
# can sit a frame or two from the step because the thresholds apply to the
# smoothed presence.

presence_dir = DATA_ROOT / "derivatives" / "facet-openface2" / f"sub-{SUBJECT}" / "beh"
presence_table = pd.read_csv(presence_dir / f"{STEM}_desc-presence_beh.tsv", sep="\t")
activations = pd.read_csv(activations_tsv, sep="\t").query("au_id == 12")
apexes = pd.read_csv(apex_tsv, sep="\t").query("au_id == 12")
marks = {
    "onset": activations["onset_frame"].tolist(),
    "offset": activations["offset_frame"].tolist(),
    "apex": apexes["frame"].tolist(),
}
styles = {"onset": ("tab:green", "-"), "offset": ("tab:red", "-"), "apex": ("black", "--")}
figure, axis = plt.subplots(figsize=(9, 3.5))
axis.plot(presence_table["frame_id"], presence_table["AU12"], color="tab:blue", linewidth=2, label="presence")
for name, frames in marks.items():
    color, style = styles[name]
    for index, frame in enumerate(frames):
        axis.axvline(frame, color=color, linestyle=style, linewidth=1.5, label=name if index == 0 else None)
axis.set_xlabel("frame")
axis.set_ylabel("AU12 presence")
axis.set_title(f"sub-{SUBJECT} task-{TASK}: onset, offset and apex", fontsize=10)
axis.legend(loc="upper right", fontsize=8)
figure.tight_layout()

# %%
# Group summary
# -------------
# Over every clip, the group summary counts activations and pattern classes per
# action unit. A high ``inactive`` count means the detector missed the AU in
# most clips.

summary = json.loads((OUTPUT / "group_summary.json").read_text())
print(f"clips: {summary['clips']}, signal: {summary['signal']}, fps: {summary['fps']}")
for au_id, entry in summary["per_au"].items():
    print(
        f"AU{int(au_id):02d}: {entry['n_activations']:3d} activations, "
        f"mean {entry['mean_duration_frames']} frames, patterns {entry['patterns']}"
    )

# %%
# Python equivalent
# -----------------
# :ref:`sphx_glr_auto_examples_python_plot_temporal_dynamics.py` works through
# the same clip with :class:`~facet.au_detection.temporal.TemporalAUAnalyzer`.
# It also adds the cross-correlation and the synchrony, which the command
# does not run.
