"""
Visualization: AU figures
=========================

This example draws each AU figure facet makes, for Ada's AU12 clip of the
publication stimuli and for the whole dataset.

For the figures of one video, use
:class:`~facet.au_detection.visualization.AUVisualizer`. It draws from the
``AUResult`` frames a detector returns, from one array per AU or from a
matrix. The dataset-level figures come from :mod:`facet.data.au_plots`, which
works from the stimulus filenames. The example uses the publication stimuli
and the OpenFace 2.x derivatives described in :ref:`examples_data`, and
:ref:`visualization` describes every plotting function.
"""

import tempfile
from pathlib import Path

import pandas as pd

from facet.au_detection.detectors import AUResult
from facet.au_detection.displacement_analysis import compute_displacement_matrices
from facet.au_detection.temporal import TemporalAUAnalyzer
from facet.au_detection.visualization import AUVisualizer
from facet.data.au_plots import plot_au_distribution, plot_au_frequency_scatter

# %%
# Derivatives as results
# ----------------------
# First, rebuild the clip's frames from its derivative TSVs. After a detector
# run of your own, ``results`` is the list ``detect_video`` returned.
#
# .. note::
#
#    The example runs with no detector installed. If the derivatives are
#    missing, it stops with an error that names the command that creates them.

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
FPS = 30.0

visualizer = AUVisualizer()
analyzer = TemporalAUAnalyzer(onset_threshold=0.5, offset_threshold=0.3)

if not DERIVATIVES.is_dir() or not any(DERIVATIVES.glob("sub-*/beh/*.tsv")):
    raise FileNotFoundError(
        f"No openface2 derivatives under {DERIVATIVES}. Produce them with:\n"
        f"  facet detect bids --bids-dir {DATA_ROOT} --detector openface2"
    )

stem = f"sub-{SUBJECT}_task-{TASK}_recording-video"
beh = DERIVATIVES / f"sub-{SUBJECT}" / "beh"

intensity_table = pd.read_csv(beh / f"{stem}_desc-intensity_beh.tsv", sep="\t")
presence_table = pd.read_csv(beh / f"{stem}_desc-presence_beh.tsv", sep="\t")
au_columns = [column for column in intensity_table.columns if column.startswith("AU")]

results = [
    AUResult(
        au_intensity={int(column[2:]): float(row[column]) for column in au_columns},
        au_presence={
            int(column[2:]): float(presence_table.loc[position, column])
            for column in au_columns
            if column in presence_table.columns
        },
        frame_id=int(row["frame_id"]),
    )
    for position, row in intensity_table.iterrows()
]

print(f"{len(results)} frames, AUs {sorted(results[0].au_intensity)}")

# %%
# Displacement heatmap
# --------------------
# Compute the displacement matrices and draw the heatmap of the clip.
# ``facet analyze displacement --plot`` saves the same figure for it.

matrices = compute_displacement_matrices(
    bids_root=DATA_ROOT,
    detector_version="openface2",
    reference_frame=0,
    mean_scale=True,
)
matrix = matrices[(SUBJECT, TASK, None)]
print(f"sub-{SUBJECT} task-{TASK}: {matrix.shape[0]} frames x {matrix.shape[1]} landmarks")

_ = visualizer.plot_displacement_heatmap(matrix, title=f"sub-{SUBJECT} task-{TASK}")

# %%
# Temporal dynamics
# -----------------
# Next, draw the sequence AU12's velocities come from, with the velocity
# underneath. ``facet analyze temporal --plot`` saves the same figure.

sequence, signal = analyzer.extract_velocity_sequence(results, au_id=12)
print(f"velocity signal: {signal}")

_ = visualizer.plot_temporal_dynamics(sequence, au_id=12, show_velocity=True)

# %%
# AU intensities
# --------------
# To compare a few action units side by side, ``plot_au_intensities`` draws
# one panel per action unit. Here ``au_list`` picks four.

_ = visualizer.plot_au_intensities(results, au_list=[1, 2, 4, 12])

# %%
# AU heatmap
# ----------
# For an overview over time, draw six action units as a heatmap.
# ``time_axis`` labels the x-axis in seconds.

activations = {
    int(column[2:]): intensity_table[column].to_numpy()
    for column in au_columns
    if int(column[2:]) in (1, 2, 4, 6, 12, 25)
}

_ = visualizer.plot_au_heatmap(activations, time_axis=intensity_table["frame_id"].to_numpy() / FPS)

# %%
# Cross-correlation
# -----------------
# Correlate AU6 with AU12 and draw the correlation per lag, with the peak
# marked.

correlation = analyzer.cross_correlate_aus(results, au1_id=6, au2_id=12, use_intensity=True)

_ = visualizer.plot_cross_correlation(
    correlation.correlation,
    correlation.lags,
    au1_id=6,
    au2_id=12,
)

# %%
# Dataset figures
# ---------------
# The dataset figures work from the stimulus filenames. The first shows how
# often each action unit appears per avatar. Here you also save it to a
# directory.

figure_dir = Path(tempfile.mkdtemp(prefix="facet-au-plots-"))

_ = plot_au_frequency_scatter(DATA_ROOT, output_dir=figure_dir, palette="colorblind")
print(f"also written to {sorted(path.name for path in figure_dir.glob('*.png'))}")

# %%
# Each avatar has its own row, and the point size counts the clips that
# animate an action unit. Two animations are missing from the deposit.
# Cooper's row has a gap at AU04, where his clip is missing. Ada's AU10 point
# counts her ``task-AU10_variant-brows`` alone because she has no single AU10
# clip.
#
# To see which action units each avatar has, draw the subject-by-AU presence
# heatmap with ``plot_au_distribution``.

_ = plot_au_distribution(DATA_ROOT)

# %%
# Command-line equivalent
# -----------------------
# On the command line, ``facet analyze displacement``, ``facet analyze
# temporal`` and ``facet analyze compare`` save their figures when you pass
# ``--plot``, as :ref:`sphx_glr_auto_examples_cli_plot_cli_visualization.py`
# shows. The other figures come from Python only, and :ref:`saving_figures`
# shows you how to save one.
