"""
Command line: publication stimuli and BIDS datasets
===================================================

This example shows you the three subcommands of ``facet dataset``:

- ``download`` fetches the publication stimuli from Zenodo.
- ``create`` sets up an empty BIDS project.
- ``convert`` turns a tree of recordings into a dataset.

Get a dataset here before you run the other examples.

All three subcommands run on your host and need no detector or container. Each
runs here through ``subprocess``, except the download: for that step, the
example inspects the publication stimuli described in :ref:`examples_data`.
:func:`~facet.data.au_plots.plot_au_frequency_scatter` draws the dataset
figure.
"""

import json
import subprocess
import tempfile
from pathlib import Path

from facet.data.au_plots import plot_au_frequency_scatter

# %%
# Download
# --------
# You find the stimuli on Zenodo under the concept DOI `10.5281/zenodo.23536556
# <https://doi.org/10.5281/zenodo.23536556>`_. It always resolves to the most
# recent version. To download them, run:
#
# .. code-block:: bash
#
#     facet dataset download --output examples/data/ds-facet
#
# The help below lists its options. :ref:`publication_stimuli` describes them
# with the checks facet runs on every file.
#
# .. note::
#
#    The download needs network access and an empty or absent ``--output``
#    directory. A directory with files in it stops the download with an error.

# The first path that exists holds the dataset; the gallery runs from examples/cli.
_DATA_CANDIDATES = (
    Path("../data/ds-facet"),
    Path("data/ds-facet"),
    Path("examples/data/ds-facet"),
)
DATA_ROOT = next((path for path in _DATA_CANDIDATES if path.is_dir()), _DATA_CANDIDATES[0]).resolve()
WORKSPACE = Path(tempfile.mkdtemp(prefix="facet-cli-dataset-"))

completed = subprocess.run(["facet", "dataset", "download", "--help"], capture_output=True, text=True, check=True)
print(completed.stdout + completed.stderr)

# %%
# Downloaded dataset
# ------------------
# List the top level of the dataset: one directory per avatar, the metadata
# files and the ``derivatives/`` of the detector examples. The participants
# table lists the four avatars. Its columns describe the appearance each was
# designed to present.

completed = subprocess.run(["ls", "-1", str(DATA_ROOT)], capture_output=True, text=True, check=True)
print(completed.stdout + completed.stderr)
print()
completed = subprocess.run(
    ["head", "-4", str(DATA_ROOT / "participants.tsv")], capture_output=True, text=True, check=True
)
print(completed.stdout + completed.stderr)

# %%
# Project creation
# ----------------
# To start a dataset of your own, run ``dataset create``. It generates the
# metadata files of an empty dataset, here with a description, authors and a
# license. Fields you leave out stay empty, and :ref:`dataset_creation` lists
# them all.

completed = subprocess.run(
    [
        "facet",
        "dataset",
        "create",
        "--name",
        "ds-MyStudy",
        "--description",
        "Facial expression recordings for the example gallery",
        "--authors",
        "Ada Lovelace,Alan Turing",
        "--license",
        "CC-BY-4.0",
        "--output",
        str(WORKSPACE / "ds-MyStudy"),
    ],
    capture_output=True,
    text=True,
    check=True,
)
print(completed.stdout + completed.stderr)

completed = subprocess.run(["ls", "-1", str(WORKSPACE / "ds-MyStudy")], capture_output=True, text=True, check=True)
print(completed.stdout + completed.stderr)
print()
print(json.dumps(json.loads((WORKSPACE / "ds-MyStudy" / "dataset_description.json").read_text()), indent=2))

# %%
# Directory conversion
# --------------------
# If your recordings sit in a ``subject/expression/video`` tree, ``dataset
# convert`` turns them into a dataset at ``<output>/<name>``.
#
# In the listing below, Ada gets two tasks and Cooper one. Each task is a
# camelCase label named after its expression directory, and
# :ref:`dataset_creation` describes the layout.

# Each recording is a symlink to a publication clip. The conversion picks up the clip's frame rate.
source = WORKSPACE / "recordings"
for subject, expressions in {"Ada": ("agree_pure", "brows_all"), "Cooper": ("agree_pure",)}.items():
    clip = sorted((DATA_ROOT / f"sub-{subject}" / "beh").glob("*.avi"))[0]
    for expression in expressions:
        (source / subject / expression).mkdir(parents=True)
        (source / subject / expression / f"{subject}_{expression}.avi").symlink_to(clip.resolve())

completed = subprocess.run(
    [
        "facet",
        "dataset",
        "convert",
        "--input-dir",
        str(source),
        "--output",
        str(WORKSPACE),
        "--name",
        "ds-Converted",
    ],
    capture_output=True,
    text=True,
    check=True,
)
print(completed.stdout + completed.stderr)

completed = subprocess.run(
    ["find", str(WORKSPACE / "ds-Converted"), "-name", "*.avi"], capture_output=True, text=True, check=True
)
print(completed.stdout + completed.stderr)

# %%
# AU frequency
# ------------
# To see what the dataset covers, ``plot_au_frequency_scatter`` plots how many
# clips each avatar contributes per action unit, counted from the filenames.
#
# Where the avatars differ at one action unit, one of the two missing
# animations falls there. :ref:`visualization` describes the figure.

_ = plot_au_frequency_scatter(DATA_ROOT)

# %%
# Python equivalent
# -----------------
# :ref:`sphx_glr_auto_examples_python_plot_download_and_convert.py` runs the
# same steps from Python and looks more closely at the sidecars and filename
# entities.
