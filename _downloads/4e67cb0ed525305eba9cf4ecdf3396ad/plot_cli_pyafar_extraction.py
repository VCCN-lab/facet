"""
Command line: PyAFAR AU detection
=================================

This example runs PyAFAR over a BIDS dataset from the command line. Use it when
you need occurrence probabilities, or AU24, the Lip Pressor, which no other
detector here reports.

``facet detect bids --detector pyafar`` runs PyAFAR inside the
``facet-pyafar.sif`` image, covered in :ref:`examples_images`, over one subject
of the publication stimuli described in :ref:`examples_data`. You inspect the
derivatives with ``head``, pandas and matplotlib. Then ``facet analyze
temporal`` analyzes them on the host.
"""

import re
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# %%
# Installation
# ------------
# Start by finding the dataset and the image. Then ask the image for its
# facet version: if a version line comes back, the image runs. :ref:`pyafar`
# covers installation.

# The first path that exists holds the dataset; the gallery runs from examples/cli.
_DATA_CANDIDATES = (
    Path("../data/ds-facet"),
    Path("data/ds-facet"),
    Path("examples/data/ds-facet"),
)
DATA_ROOT = next((path for path in _DATA_CANDIDATES if path.is_dir()), _DATA_CANDIDATES[0]).resolve()

# The first path that exists holds the image, which examples/README.rst builds.
_IMAGE_CANDIDATES = (
    Path("../containers/facet-pyafar.sif"),
    Path("examples/containers/facet-pyafar.sif"),
)
IMAGE = next((path for path in _IMAGE_CANDIDATES if path.is_file()), _IMAGE_CANDIDATES[0]).resolve()
SUBJECT = "Ada"
ENGINE = "apptainer"


# TensorFlow's C++ log lines: absl's ``I0000``/``W0000``/``E0000`` lines, the
# absl notice that precedes them, and TensorFlow's date-stamped lines.
NATIVE_LOG = re.compile(
    r"^([IWEF]\d{4} \d\d:\d\d:[\d.]+ +\d+ \S+:\d+\]"
    r"|WARNING: All log messages before absl::InitializeLog\(\)"
    r"|\d{4}-\d\d-\d\d \d\d:\d\d:[\d.]+: [IWEF] )"
)

completed = subprocess.run([ENGINE, "run", IMAGE, "--version"], capture_output=True, text=True, check=True)
print("\n".join(line for line in (completed.stdout + completed.stderr).splitlines() if not NATIVE_LOG.match(line)))

# %%
# Detection
# ---------
# Run ``facet detect bids`` in the image for Ada, as :ref:`running_images`
# explains:
#
# - ``--nv`` passes in the host's NVIDIA GPU.
# - ``--cleanenv`` keeps host variables out, and ``--env`` passes in
#   ``TF_CPP_MIN_LOG_LEVEL=2`` to quiet TensorFlow's own logging.
# - ``--bind`` mounts the dataset's parent directory at ``/data``.
#
# The output shows facet's line per clip, PyAFAR's progress lines and the video
# and file counts. The example drops TensorFlow's C++ log lines.
#
# .. note::
#
#    The variable leaves in the lines TensorFlow's C++ libraries print through
#    absl, as :ref:`pyafar_configuration` explains.

completed = subprocess.run(
    [
        ENGINE,
        "run",
        "--nv",
        "--cleanenv",
        "--env",
        "TF_CPP_MIN_LOG_LEVEL=2",
        "--bind",
        f"{DATA_ROOT.parent}:/data",
        IMAGE,
        "detect",
        "bids",
        "--bids-dir",
        f"/data/{DATA_ROOT.name}",
        "--detector",
        "pyafar",
        "--subjects",
        SUBJECT,
    ],
    capture_output=True,
    text=True,
    check=True,
)
print("\n".join(line for line in (completed.stdout + completed.stderr).splitlines() if not NATIVE_LOG.match(line)))

# %%
# Written derivatives
# -------------------
# Count Ada's files per ``desc`` entity, one of each kind per clip. The first
# rows of her AU12 clip's intensity file follow, with PyAFAR's five intensity
# AUs as columns. :ref:`pyafar_outputs` describes the outputs.

beh = DATA_ROOT / "derivatives" / "facet-pyafar" / f"sub-{SUBJECT}" / "beh"
written = sorted(beh.glob("*.tsv"))
modes = sorted({path.name.split("_desc-")[1].replace("_beh.tsv", "") for path in written})

print(f"{len(written)} files for sub-{SUBJECT}, {len(modes)} kinds:")
for mode in modes:
    print(f"  desc-{mode}: {sum(1 for p in written if f'desc-{mode}_beh.tsv' in p.name)}")

completed = subprocess.run(
    ["head", "-3", str(beh / f"sub-{SUBJECT}_task-AU12_recording-video_desc-intensity_beh.tsv")],
    capture_output=True,
    text=True,
    check=True,
)
print("\n".join(line for line in (completed.stdout + completed.stderr).splitlines() if not NATIVE_LOG.match(line)))

# %%
# Animated action units
# ---------------------
# Each single-AU clip animates the AU its filename names and peaks mid-clip.
# The panels plot that AU for Ada's clips as intensity in blue, or as
# occurrence probability in orange where PyAFAR provides no intensity. A
# detector that tracks the animation shows one rise and one fall.

TRACE_COLORS = {"intensity": "#4c72b0", "presence": "#dd8452"}

# The task entity names the AU; a clip whose AU neither file carries gets no panel.
traces = []
for intensity_path in sorted(beh.glob("*_recording-video_desc-intensity_beh.tsv")):
    au = intensity_path.name.split("task-")[1].split("_")[0]
    for kind in TRACE_COLORS:
        path = intensity_path.with_name(intensity_path.name.replace("desc-intensity", f"desc-{kind}"))
        table = pd.read_csv(path, sep="\t")
        if au in table.columns:
            traces.append((au, kind, table))
            break
columns = min(5, len(traces))
rows = -(-len(traces) // columns)
figure, axes = plt.subplots(rows, columns, figsize=(2.6 * columns, 2.3 * rows + 0.6), sharex=True, squeeze=False)
for axis, (au, kind, table) in zip(axes.ravel(), traces):
    axis.plot(table["frame_id"], table[au], color=TRACE_COLORS[kind])
    axis.set_title(f"{au} clip", fontsize=9)
    axis.set_xlabel("frame", fontsize=8)
    axis.set_ylabel(f"{au} {kind}", fontsize=8)
for axis in axes.ravel()[len(traces) :]:
    axis.remove()
figure.suptitle(f"PyAFAR, {beh.parent.name}: the animated AU of each single-AU clip")
figure.tight_layout()

# %%
# Temporal analysis
# -----------------
# On the host, ``facet analyze temporal`` analyzes Ada's derivatives with no
# container and reports the clip count and where the results went.
# :ref:`temporal_cli_output` lists the files it saves.

completed = subprocess.run(
    [
        "facet",
        "analyze",
        "temporal",
        "--bids-dir",
        str(DATA_ROOT),
        "--detector",
        "pyafar",
        "--subjects",
        SUBJECT,
        "--overwrite",
    ],
    capture_output=True,
    text=True,
    check=True,
)
print("\n".join(line for line in (completed.stdout + completed.stderr).splitlines() if not NATIVE_LOG.match(line)))

# %%
# Python equivalent
# -----------------
# :ref:`sphx_glr_auto_examples_python_plot_pyafar_au_extraction.py` runs the
# same detection from Python over all four subjects and inspects the outputs.
