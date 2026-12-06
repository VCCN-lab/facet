"""
Command line: single video and images
=====================================

This example runs ``facet detect video`` and ``facet detect images`` with
py-feat over one clip, a frame range of it and three still frames. If you work
from the command line and are new to facet, start here.

``facet detect video`` accepts one video and ``facet detect images`` a list of
images. Each command can save a CSV with one row of action units per frame.
py-feat installs with facet and needs no container. Every command here runs
through ``subprocess`` on Ada's AU12 clip from the publication stimuli
described in :ref:`examples_data`, and
:class:`~facet.utils.video_utils.VideoFrameExtractor` pulls the still frames
out of the clip.
"""

import subprocess
import tempfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import pandas as pd

from facet.utils.video_utils import VideoFrameExtractor

# %%
# Detection
# ---------
# To check that the detector works, run ``detect video`` without ``--output``.
# The command reports how many frames it processed and stores no results.
#
# For this clip, the first line says 60 frames. py-feat's warnings and progress
# bars follow it.
#
# .. note::
#
#    py-feat runs on your host. The other detectors run from their detector
#    images, as :ref:`detecting_aus` explains.

# The first path that exists holds the dataset; the gallery runs from examples/cli.
_DATA_CANDIDATES = (
    Path("../data/ds-facet"),
    Path("data/ds-facet"),
    Path("examples/data/ds-facet"),
)
DATA_ROOT = next((path for path in _DATA_CANDIDATES if path.is_dir()), _DATA_CANDIDATES[0]).resolve()
CLIP = DATA_ROOT / "sub-Ada" / "beh" / "sub-Ada_task-AU12_recording-video_beh.avi"
WORKSPACE = Path(tempfile.mkdtemp(prefix="facet-cli-basic-"))

completed = subprocess.run(
    ["facet", "detect", "video", str(CLIP), "--detector", "pyfeat"], capture_output=True, text=True, check=True
)
print(completed.stdout + completed.stderr)

# %%
# Written file
# ------------
# Add ``--output`` to keep the results. The CSV starts with ``frame_id``,
# followed by one intensity and one presence column for every action unit: 35
# columns for py-feat's 17 action units.
#
# Landmarks, head pose and emotions are not in this file. If you need them, use
# the BIDS route that :ref:`bids_detection` describes.

aus = WORKSPACE / "aus.csv"
completed = subprocess.run(
    ["facet", "detect", "video", str(CLIP), "--detector", "pyfeat", "--output", str(aus)],
    capture_output=True,
    text=True,
    check=True,
)
print(completed.stdout + completed.stderr)
completed = subprocess.run(["head", "-3", str(aus)], capture_output=True, text=True, check=True)
print(completed.stdout + completed.stderr)
completed = subprocess.run(
    ["sh", "-c", f"head -1 {aus} | tr ',' '\\n' | wc -l"], capture_output=True, text=True, check=True
)
print(completed.stdout + completed.stderr)

# %%
# AU12 intensity over the clip
# ----------------------------
# The animation starts neutral, peaks in the middle of the clip and returns to
# neutral. If py-feat follows it, the ``AU12_intensity`` trace below rises and
# falls in the same way.

table = pd.read_csv(aus)
figure, axis = plt.subplots(figsize=(8, 3.5))
axis.plot(table["frame_id"], table["AU12_intensity"], color="#4c72b0")
axis.set_xlabel("frame")
axis.set_ylabel("AU12 intensity")
axis.set_title("py-feat, sub-Ada_task-AU12_recording-video", fontsize=10)
figure.tight_layout()

# %%
# Frame selection
# ---------------
# To detect part of a clip, give the range and the step:
#
# - ``--start-frame 20`` starts at frame 20.
# - ``--end-frame 40`` stops before frame 40.
# - ``--stride 2`` keeps every second frame.
#
# The ``frame_id`` column ends at 38, the last frame before ``--end-frame``.
# :ref:`detector_classes` lists the routes that accept a range.

strided = WORKSPACE / "strided.csv"
completed = subprocess.run(
    [
        "facet",
        "detect",
        "video",
        str(CLIP),
        "--detector",
        "pyfeat",
        "--start-frame",
        "20",
        "--end-frame",
        "40",
        "--stride",
        "2",
        "--output",
        str(strided),
    ],
    capture_output=True,
    text=True,
    check=True,
)
print(completed.stdout + completed.stderr)
completed = subprocess.run(["cut", "-d,", "-f1", str(strided)], capture_output=True, text=True, check=True)
print(completed.stdout + completed.stderr)

# %%
# Still images
# ------------
# To try ``detect images``, save every 20th frame of the clip as a PNG and pass
# all three images in one call.
#
# ``frame_id`` is each image's position in the list. AU12 is low in the first,
# neutral frame and high in the two after it.

frames = WORKSPACE / "frames"
frames.mkdir()
with VideoFrameExtractor(str(CLIP), stride=20) as extractor:
    for frame_index, frame in extractor.extract_frames():
        path = frames / f"frame_{frame_index:03d}.png"
        cv2.imwrite(str(path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

print(f"wrote frames: {sorted(path.name for path in frames.glob('*.png'))}")

image_aus = WORKSPACE / "image_aus.csv"
completed = subprocess.run(
    ["facet", "detect", "images"]
    + [str(path) for path in sorted(frames.glob("*.png"))]
    + ["--detector", "pyfeat", "--output", str(image_aus)],
    capture_output=True,
    text=True,
    check=True,
)
print(completed.stdout + completed.stderr)
completed = subprocess.run(["head", "-4", str(image_aus)], capture_output=True, text=True, check=True)
print(completed.stdout + completed.stderr)

# %%
# Python equivalent
# -----------------
# To run the same detections from Python, see
# :ref:`sphx_glr_auto_examples_python_plot_basic_au_detection.py`. It also
# looks at the landmarks, head pose and metadata that the CSV leaves out.
