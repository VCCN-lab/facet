"""
Command line: landmark displacement
===================================

This example runs ``facet analyze displacement`` on the publication stimuli and
looks at the tables, heatmaps and group summary it creates.

The command measures how much each landmark moves once the motion of the head
is taken out. It needs 3D landmarks and head pose, which only OpenFace 2.x
provides. Here it uses the OpenFace 2.x derivatives described in
:ref:`examples_data`. For what it computes and saves, see
:ref:`displacement_analysis`.
"""

import json
import subprocess
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt

# %%
# Options
# -------
# First, set the dataset and the directory the command saves into. Then print
# the options of the command.

# The first path that exists holds the dataset; the gallery runs from examples/cli.
_DATA_CANDIDATES = (
    Path("../data/ds-facet"),
    Path("data/ds-facet"),
    Path("examples/data/ds-facet"),
)
DATA_ROOT = next((path for path in _DATA_CANDIDATES if path.is_dir()), _DATA_CANDIDATES[0]).resolve()
OUTPUT = DATA_ROOT / "derivatives" / "facet-displacement-openface2"

SUBJECT = "Ada"
TASK = "AU12"

completed = subprocess.run(
    ["facet", "analyze", "displacement", "--help"], capture_output=True, text=True, check=True
)
print(completed.stdout + completed.stderr)

# %%
# Analysis
# --------
# Run the analysis on the OpenFace 2.x derivatives with two extra flags:
#
# - ``--plot`` adds a heatmap per clip.
# - ``--overwrite`` replaces the files of an earlier run.
#
# The warnings name the action units whose landmarks reach into the jawline.
# The matrices leave those action units out. For every option, see
# :ref:`cli_reference`.
#
# .. important::
#
#    The command accepts ``--detector openface3``, but OpenFace 3.0 provides no
#    3D landmarks or 6-DoF head pose. Its derivatives yield no matrices.

completed = subprocess.run(
    [
        "facet",
        "analyze",
        "displacement",
        "--bids-dir",
        str(DATA_ROOT),
        "--detector",
        "openface2",
        "--plot",
        "--overwrite",
    ],
    capture_output=True,
    text=True,
    check=True,
)
print(completed.stdout + completed.stderr)

# %%
# Written derivatives
# -------------------
# Next, count the tables and heatmaps. You should find one of each per clip.
# The output directory contains one directory per subject and the group
# summary.

print(f"TSVs:     {len(list(OUTPUT.glob('sub-*/**/*.tsv')))}")
print(f"heatmaps: {len(list(OUTPUT.glob('sub-*/**/*.png')))}")
completed = subprocess.run(["ls", "-1", str(OUTPUT)], capture_output=True, text=True, check=True)
print(completed.stdout + completed.stderr)

# %%
# Displacement heatmap
# --------------------
# Here's the heatmap ``--plot`` saved for Ada's AU12 clip, with landmarks on
# one axis and frames on the other. Look for a band: it marks the animation's
# rise and fall, and its vertical extent shows which landmarks take part.

image = mpimg.imread(str(OUTPUT / f"sub-{SUBJECT}" / f"sub-{SUBJECT}_task-{TASK}_desc-displacement_beh.png"))
height, width = image.shape[:2]
figure, axis = plt.subplots(figsize=(9, 9 * height / width))
axis.imshow(image)
axis.set_axis_off()
figure.tight_layout()

# %%
# Group summary
# -------------
# Finally, print the keys of the group summary and the size of each entry.
#
# The pairwise correlations tell you whether different avatars performing the
# same animation move the same way. The motion ratios tell you whether an
# action unit moved the landmarks mapped to it.

summary = json.loads((OUTPUT / "group_summary.json").read_text())
print(f"keys: {sorted(summary)}")
print(f"clips used: {summary['n_clips']}")
for key in sorted(summary):
    value = summary[key]
    if isinstance(value, dict):
        shown = list(value)[:6]
        print(f"{key}: {len(value)} entries, e.g. {shown}")
    elif isinstance(value, list):
        print(f"{key}: {len(value)} rows")

# %%
# Python equivalent
# -----------------
# :ref:`sphx_glr_auto_examples_python_plot_displacement_analysis.py` calls
# :func:`~facet.au_detection.displacement_analysis.compute_displacement_matrices`
# and the two summary functions. They return the matrices and summaries in
# memory and save no files.
