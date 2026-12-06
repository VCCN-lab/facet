"""
Command line: AU figures
========================

This example runs the three analyses that create figures from the command line
and displays one figure of each, for Ada's AU12 clip where a figure belongs to
a clip.

With ``--plot``, ``facet analyze displacement``, ``facet analyze temporal`` and
``facet analyze compare`` save figures beside their tables. The example uses
the publication stimuli and the OpenFace 2.x and py-feat derivatives described
in :ref:`examples_data`. :ref:`visualization` describes the figures.
"""

import subprocess
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt

# %%
# Displacement heatmap
# --------------------
# Start with the displacement analysis. Once it has run, count the heatmaps,
# one per clip, and display the one of Ada's AU12 clip.
#
# .. note::
#
#    The three commands work from the derivatives alone. You need no
#    detector installed to run them.

# The first path that exists holds the dataset; the gallery runs from examples/cli.
_DATA_CANDIDATES = (
    Path("../data/ds-facet"),
    Path("data/ds-facet"),
    Path("examples/data/ds-facet"),
)
DATA_ROOT = next((path for path in _DATA_CANDIDATES if path.is_dir()), _DATA_CANDIDATES[0]).resolve()
DERIVATIVES = DATA_ROOT / "derivatives"

SUBJECT = "Ada"
TASK = "AU12"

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

displacement = DERIVATIVES / "facet-displacement-openface2"
print(f"{len(list(displacement.glob('sub-*/**/*.png')))} heatmaps written")

image = mpimg.imread(str(displacement / f"sub-{SUBJECT}" / f"sub-{SUBJECT}_task-{TASK}_desc-displacement_beh.png"))
height, width = image.shape[:2]
figure, axis = plt.subplots(figsize=(9, 9 * height / width))
axis.imshow(image)
axis.set_axis_off()
figure.tight_layout()

# %%
# Temporal dynamics
# -----------------
# Next, run the temporal analysis for AU12 and count the figures, one per
# clip and analyzed action unit. The one for Ada's AU12 clip shows the
# smoothed sequence its velocities come from, with the velocity underneath.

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
        "12",
        "--offset-threshold",
        "0.3",
        "--plot",
        "--overwrite",
    ],
    capture_output=True,
    text=True,
    check=True,
)
print(completed.stdout + completed.stderr)

temporal = DERIVATIVES / "facet-temporal-openface2"
print(f"{len(list(temporal.glob('sub-*/**/*.png')))} temporal figures written")

image = mpimg.imread(
    str(temporal / f"sub-{SUBJECT}" / "beh" / f"sub-{SUBJECT}_task-{TASK}_recording-video_desc-temporal_au12.png")
)
height, width = image.shape[:2]
figure, axis = plt.subplots(figsize=(9, 9 * height / width))
axis.imshow(image)
axis.set_axis_off()
figure.tight_layout()

# %%
# Detector comparison
# -------------------
# Finally, compare OpenFace 2.x with py-feat. The comparison saves a single
# figure, with the per-AU Spearman correlations beside the dissimilarity matrix
# of the first shared action unit.

completed = subprocess.run(
    [
        "facet",
        "analyze",
        "compare",
        "--bids-dir",
        str(DATA_ROOT),
        "--detectors",
        "openface2",
        "pyfeat",
        "--plot",
        "--overwrite",
    ],
    capture_output=True,
    text=True,
    check=True,
)
print(completed.stdout + completed.stderr)

comparison = sorted((DERIVATIVES / "facet-compare-openface2-pyfeat").glob("*.png"))
print(f"{len(comparison)} comparison figures written")

image = mpimg.imread(str(DERIVATIVES / "facet-compare-openface2-pyfeat" / "comparison-openface2-pyfeat.png"))
height, width = image.shape[:2]
figure, axis = plt.subplots(figsize=(9, 9 * height / width))
axis.imshow(image)
axis.set_axis_off()
figure.tight_layout()

# %%
# Python equivalent
# -----------------
# :ref:`sphx_glr_auto_examples_python_plot_visualization.py` draws the
# displacement heatmap and the temporal dynamics figure with the same
# functions. There you can also set their size and the heatmap's colormap,
# and the example adds the figures that come from Python only.
