"""
Analysis: temporal dynamics
===========================

This example analyzes an AU timeseries: when the action unit starts and
stops, where it peaks, how fast it moves and what shape the activation has.
It also relates two action units across time lags.

It works on Ada's AU12 clip of the publication stimuli described in
:ref:`examples_data`, which animates AU12 from neutral to a peak and back.
:func:`~facet.au_detection.bids_processing.read_au_results` loads its
OpenFace 2.x derivatives back into ``AUResult`` frames, and
:class:`~facet.au_detection.temporal.TemporalAUAnalyzer` runs each analysis
on them.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from facet.au_detection.bids_processing import read_au_results
from facet.au_detection.temporal import TemporalAUAnalyzer

# %%
# Derivatives as results
# ----------------------
# First, load the clip as one ``AUResult`` per frame. If the derivatives are
# missing, the error names the command that creates them.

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

if not DERIVATIVES.is_dir() or not any(DERIVATIVES.glob("sub-*/beh/*.tsv")):
    raise FileNotFoundError(
        f"No openface2 derivatives under {DERIVATIVES}. Produce them with:\n"
        f"  facet detect bids --bids-dir {DATA_ROOT} --detector openface2"
    )

stem = f"sub-{SUBJECT}_task-{TASK}_recording-video"
beh = DERIVATIVES / f"sub-{SUBJECT}" / "beh"
results = read_au_results(beh, stem, fps=FPS)

print(f"{len(results)} frames, {len(results[0].au_intensity)} AUs with intensity")
print(f"clip duration: {len(results) / FPS:.1f} s at {FPS:g} fps")

# %%
# Onset and offset
# ----------------
# To find when AU12 starts and stops, compute its onsets and offsets on
# presence and on intensity. :ref:`temporal_analysis` describes the
# thresholds, the two signals and the gaps.

analyzer = TemporalAUAnalyzer(
    onset_threshold=0.5,
    offset_threshold=0.3,
    min_duration=3,
    smoothing_sigma=1.0,
)

dynamics = analyzer.compute_onset_offset(results, au_id=12)
on_intensity = analyzer.compute_onset_offset(results, au_id=12, use_intensity=True)

print(f"from presence  -> onsets {dynamics.onset_frames}, offsets {dynamics.offset_frames}")
print(f"from intensity -> onsets {on_intensity.onset_frames}, offsets {on_intensity.offset_frames}")
print(f"AU12 durations:         {dynamics.durations} frames")
print(f"AU12 mean duration:     {dynamics.mean_duration:.1f} frames")
print(f"AU12 velocity signal:   {dynamics.velocity_signal}")

# %%
# Apex
# ----
# ``detect_apex`` finds the frames where AU12 peaks. In this single-peak clip
# you get one.

apexes = analyzer.detect_apex(results, au_id=12)
for frame, intensity in apexes:
    print(f"AU12 apex at frame {frame} ({frame / FPS:.2f} s), intensity {intensity:.2f}")

# %%
# Onset, offset and apex
# ----------------------
# Here you mark the frames found above on AU12's stored presence. Because the
# thresholds apply to the smoothed presence, a mark can sit a frame or two from
# the step.

presence_table = pd.read_csv(beh / f"{stem}_desc-presence_beh.tsv", sep="\t")
marks = {
    "onset": list(dynamics.onset_frames),
    "offset": list(dynamics.offset_frames),
    "apex": [frame for frame, _ in apexes],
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
# Presence and intensity signals
# ------------------------------
# To see the signals behind these frames, plot the smoothed presence with the
# thresholds, onsets and offsets, and the smoothed intensity with the apex.

presence = analyzer.extract_au_sequence(results, au_id=12)
intensity = analyzer.extract_au_sequence(results, au_id=12, use_intensity=True)
time = np.arange(len(intensity)) / FPS

fig, (upper, lower) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)

upper.plot(time, presence, color="#1f77b4", linewidth=2, label="AU12 presence, smoothed")
upper.axhline(0.5, color="grey", linestyle="--", linewidth=1, label="onset threshold")
upper.axhline(0.3, color="grey", linestyle=":", linewidth=1, label="offset threshold")
for frame in dynamics.onset_frames:
    upper.axvline(frame / FPS, color="#2ca02c", linewidth=1.5)
for frame in dynamics.offset_frames:
    upper.axvline(frame / FPS, color="#d62728", linewidth=1.5)
upper.set_ylabel("presence")
upper.set_title(f"sub-{SUBJECT} task-{TASK}: onset (green), offset (red), apex (star)")
upper.legend(loc="upper right", fontsize=8)

lower.plot(time, intensity, color="#8c564b", linewidth=2, label="AU12 intensity, smoothed")
for frame, value in apexes:
    lower.plot(frame / FPS, value, "k*", markersize=14)
lower.set_ylabel("intensity (FACS 0-5)")
lower.set_xlabel("time (s)")
lower.legend(loc="upper right", fontsize=8)

fig.tight_layout()

# %%
# Velocity and acceleration
# -------------------------
# Next, print the velocity's extremes and both results' mean onset velocity,
# and draw velocity and acceleration. A high velocity peak marks a fast rise.
# The dip below zero marks the relaxation.

velocity = analyzer.compute_velocity(intensity)
acceleration = analyzer.compute_acceleration(intensity)

print(f"peak intensity velocity:   {velocity.max():.3f} intensity/frame")
print(f"steepest decline:          {velocity.min():.3f} intensity/frame")
for label, result in (("presence", dynamics), ("intensity", on_intensity)):
    print(
        f"onset velocity, activations from {label}: "
        f"{np.mean(result.onset_velocities):.3f} {result.velocity_signal}/frame"
    )

fig, (upper, lower) = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
upper.plot(time, velocity, color="#ff7f0e")
upper.axhline(0, color="grey", linewidth=0.8)
upper.set_ylabel("velocity")
upper.set_title(f"sub-{SUBJECT} task-{TASK}: rate of change of AU12")
lower.plot(time, acceleration, color="#9467bd")
lower.axhline(0, color="grey", linewidth=0.8)
lower.set_ylabel("acceleration")
lower.set_xlabel("time (s)")
fig.tight_layout()

# %%
# Pattern class
# -------------
# To name the shape of the activation, classify the intensity sequence. The
# clip's frame rate converts its durations from frames to seconds, the unit of
# the class boundaries.

pattern = analyzer.classify_temporal_pattern(results, au_id=12, fps=FPS, use_intensity=True)

low, high = pattern.intensity_range
print(f"pattern type:    {pattern.pattern_type}")
print(f"duration:        {pattern.duration:.1f} frames ({pattern.duration / FPS:.2f} s)")
print(f"value range:     {low:.2f} to {high:.2f}")
for name, value in pattern.velocity_profile.items():
    print(f"  {name}: {value:.3f}")

# %%
# Cross-correlation
# -----------------
# Then correlate AU6 with AU12 across lags. AU6 was not animated in this clip.
# A high correlation at lag 0 points to co-activation the detector does not
# separate.
#
# .. important::
#
#    The ``p_value`` ignores the search across lags. It overstates the
#    evidence for the peak.

correlation = analyzer.cross_correlate_aus(results, au1_id=6, au2_id=12, use_intensity=True)

print(f"peak correlation: {correlation.max_correlation:.3f}")
print(f"at lag:           {correlation.optimal_lag} frames")
print(f"p-value:          {correlation.p_value:.4f}")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(correlation.lags, correlation.correlation, color="#17becf")
ax.axvline(0, color="grey", linewidth=0.8)
ax.axvline(correlation.optimal_lag, color="#d62728", linestyle="--", linewidth=1.2)
ax.set_xlabel("lag (frames, positive means AU6 follows AU12)")
ax.set_ylabel("correlation")
ax.set_title(f"AU6 against AU12, sub-{SUBJECT} task-{TASK}")
fig.tight_layout()

# %%
# Synchrony
# ---------
# ``temporal_synchrony`` raises an error for an AU that does not vary. Before
# you call it, keep the candidates that vary in this clip. ``n_pairs`` and
# ``n_windows`` count the AU pairs and windows behind the averages.

candidates = [6, 12, 25, 45]
reported = [au for au in candidates if any(not np.isnan(frame.au_presence.get(au, np.nan)) for frame in results)]
sequences = {au: analyzer.extract_au_sequence(results, au_id=au) for au in reported}
varying = [au for au, sequence in sequences.items() if np.nanmax(sequence) > np.nanmin(sequence)]

print(f"candidates: {candidates}; varying in this clip: {varying}")

synchrony = analyzer.temporal_synchrony(results, au_ids=varying, window_size=15)
for name, value in synchrony.items():
    print(f"{name}: {value:d}" if name.startswith("n_") else f"{name}: {value:.3f}")

# %%
# Command-line equivalent
# -----------------------
# From a terminal, ``facet analyze temporal`` runs the activation, apex and
# pattern analyses over a dataset and saves the files
# :ref:`temporal_cli_output` lists, as
# :ref:`sphx_glr_auto_examples_cli_plot_cli_temporal.py` shows. The
# cross-correlation and the synchrony are available from Python only.
