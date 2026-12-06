"""
Detection: single video and images
==================================

This example runs py-feat over one clip, a frame range of it and three still
frames, and keeps the results in memory. If you are new to facet, start here.

You run a detector over a video with
:func:`~facet.au_detection.api.detect_aus_from_video` and over a list of
images with :func:`~facet.au_detection.api.detect_aus_from_images`. Both
return one :class:`~facet.au_detection.detectors.AUResult` per frame.
:class:`~facet.utils.video_utils.VideoFrameExtractor` pulls the still frames
out of the clip. py-feat installs with facet and needs no container. The clip
is Ada's AU12 clip from the publication stimuli described in
:ref:`examples_data`.
"""

import importlib.util
import tempfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import pandas as pd

from facet.au_detection.api import detect_aus_from_images, detect_aus_from_video
from facet.utils.video_utils import VideoFrameExtractor

# %%
# Detection
# ---------
# To detect action units in a video, pass it to ``detect_aus_from_video`` with
# a detector name, and add ``output_path`` to save the frames to a file.
# The other three detectors need a host installation or their detector image,
# and :ref:`detecting_aus` explains both.
#
# In the output you see the frame count, the action units in every frame, and
# the AU12 intensity and confidence of the first frame. AU12 is low there
# because the clip starts neutral.

# The dataset is the first path that exists; the gallery runs from examples/python.
_DATA_CANDIDATES = (
    Path("../data/ds-facet"),
    Path("data/ds-facet"),
    Path("examples/data/ds-facet"),
)
DATA_ROOT = next((path for path in _DATA_CANDIDATES if path.is_dir()), _DATA_CANDIDATES[0])
CLIP = DATA_ROOT / "sub-Ada" / "beh" / "sub-Ada_task-AU12_recording-video_beh.avi"

available = importlib.util.find_spec("feat") is not None
workspace = Path(tempfile.mkdtemp(prefix="facet-basic-"))

print(f"clip: {CLIP.name}")
print(f"py-feat importable: {available}")

if available:
    results = detect_aus_from_video(CLIP, detector="pyfeat", output_path=workspace / "aus.csv")
    print(f"{len(results)} frames")
    first = results[0]
    print(f"AUs per frame: {sorted(first.au_intensity)}")
    print(f"frame 0 AU12 intensity: {first.au_intensity.get(12, float('nan')):.3f}")
    print(f"confidence: {first.confidence:.3f}")
else:
    results = []
    print("py-feat is not importable; facet installs it as a dependency.")

# %%
# Written file
# ------------
# Next to ``frame_id``, the CSV has one intensity and one presence column per
# action unit. With py-feat's 17 action units that makes 35 columns. Landmarks,
# head pose and emotions are left out. The BIDS route in :ref:`bids_detection`
# saves them to files of their own.

if (workspace / "aus.csv").exists():
    written = pd.read_csv(workspace / "aus.csv")
    print(f"{written.shape[0]} rows x {written.shape[1]} columns")
    print(f"columns: {list(written.columns[:5])} ...")

# %%
# AU12 intensity over the clip
# ----------------------------
# The animation starts neutral, peaks in the middle of the clip and returns to
# neutral. If the ``AU12_intensity`` trace below rises and falls with it,
# py-feat is following the animation.

if available:
    table = pd.read_csv(workspace / "aus.csv")
    figure, axis = plt.subplots(figsize=(8, 3.5))
    axis.plot(table["frame_id"], table["AU12_intensity"], color="#4c72b0")
    axis.set_xlabel("frame")
    axis.set_ylabel("AU12 intensity")
    axis.set_title("py-feat, sub-Ada_task-AU12_recording-video", fontsize=10)
    figure.tight_layout()

# %%
# Frame selection
# ---------------
# When you need part of a clip, bound it with ``start_frame`` and
# ``end_frame``, and keep every n-th frame with ``stride``. Here py-feat runs
# over frames 20 to 40 in steps of two. The frame ids stop at 38, the frame
# before ``end_frame``.
#
# .. note::
#
#    The BIDS and directory routes take no frame range.
#    :ref:`detector_classes` lists the routes that do.

if available:
    strided = detect_aus_from_video(CLIP, detector="pyfeat", start_frame=20, end_frame=40, stride=2)
    print(f"frames 20 to 40 by 2: {len(strided)} results")
    print(f"frame ids: {[frame.frame_id for frame in strided][:10]}")

# %%
# Still images
# ------------
# Next, save every 20th frame of the clip as a PNG and detect the action units
# in the three images. AU12 should be low in the neutral first frame and high
# in frames 20 and 40, on either side of the peak.

extractor_frames = []
with VideoFrameExtractor(str(CLIP), stride=20) as extractor:
    for frame_index, frame in extractor.extract_frames():
        path = workspace / f"frame_{frame_index:03d}.png"
        cv2.imwrite(str(path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        extractor_frames.append(path)

print(f"wrote {len(extractor_frames)} frames: {[path.name for path in extractor_frames]}")

if available:
    image_results = detect_aus_from_images(extractor_frames, detector="pyfeat")
    for path, result in zip(extractor_frames, image_results):
        print(f"{path.name}: AU12 {result.au_intensity.get(12, float('nan')):.3f}")

# %%
# Frame contents
# --------------
# Each ``AUResult`` also contains landmarks, head pose and ``metadata``.
# ``get_active_aus`` lists the action units whose presence reaches a
# threshold. The frame printed here is the middle of the clip, at the AU12
# peak.

if results:
    frame = results[len(results) // 2]
    print(f"frame_id: {frame.frame_id}")
    print(f"landmarks: {None if frame.landmarks is None else frame.landmarks.shape}")
    print(f"head_pose: {frame.head_pose}")
    print(f"metadata keys: {sorted(frame.metadata)}")
    print(f"active AUs at this frame: {sorted(frame.get_active_aus(threshold=0.5))}")

# %%
# Command-line equivalent
# -----------------------
# :ref:`sphx_glr_auto_examples_cli_plot_cli_basic_detection.py` runs the same
# detections from a terminal with ``facet detect video`` and ``facet detect
# images``. For many videos, continue with
# :ref:`sphx_glr_auto_examples_python_plot_batch_processing.py`.
