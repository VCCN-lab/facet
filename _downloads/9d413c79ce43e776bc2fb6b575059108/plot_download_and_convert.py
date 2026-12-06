"""
Data: publication stimuli and BIDS datasets
===========================================

This example shows you the three ways facet gives you a dataset: download the
publication stimuli from Zenodo, create an empty BIDS project, or convert a
directory of videos into a dataset. Start here, because every other example
needs a dataset.

You fetch the stimuli with
:func:`~facet.data.stimuli.download_publication_stimuli`, create datasets with
:func:`~facet.data.bids_converter.create_bids_project` and
:func:`~facet.data.bids_converter.convert_directory_to_bids`, check one with
:func:`~facet.data.bids_converter.is_bids_directory` and summarize one with
:func:`~facet.data.au_plots.plot_au_frequency_scatter`. The example uses the
publication stimuli described in :ref:`examples_data`.
"""

import json
import tempfile
from pathlib import Path

import pandas as pd

from facet.data.au_plots import plot_au_frequency_scatter
from facet.data.bids_converter import (
    convert_directory_to_bids,
    create_bids_project,
    is_bids_directory,
)

# %%
# Download
# --------
# The stimuli sit on Zenodo under the concept DOI
# `10.5281/zenodo.23536556 <https://doi.org/10.5281/zenodo.23536556>`_, which
# resolves to the most recent version. To download them, call:
#
# .. code-block:: python
#
#     from facet.data.stimuli import download_publication_stimuli
#
#     dataset = download_publication_stimuli(
#         save_dir="./data/publication_stimuli",
#         bids_root="./data/ds-facet",
#     )
#
# ``save_dir`` receives the raw download and ``bids_root`` the dataset.
# :ref:`publication_stimuli` describes both and the checks facet runs on every
# file.
#
# .. note::
#
#    The gallery skips this call and uses the dataset from
#    :ref:`examples_data`.

# The dataset is the first path that exists; the gallery runs from examples/python.
_DATA_CANDIDATES = (
    Path("../data/ds-facet"),
    Path("data/ds-facet"),
    Path("examples/data/ds-facet"),
)
DATA_ROOT = next((path for path in _DATA_CANDIDATES if path.is_dir()), _DATA_CANDIDATES[0])

# %%
# Downloaded dataset
# ------------------
# Check with ``is_bids_directory`` that facet recognizes the dataset, then
# print the main fields of its description. A field missing from the deposit
# prints as ``not declared``.

print(f"dataset at {DATA_ROOT}")
print(f"recognized as BIDS: {is_bids_directory(DATA_ROOT)}")

description = json.loads((DATA_ROOT / "dataset_description.json").read_text())
for field in ("Name", "DatasetType", "License", "BIDSVersion"):
    print(f"{field}: {description.get(field, 'not declared')}")

# %%
# The participants table lists the four avatars. Its columns describe the
# appearance each avatar was designed to present.

participants = pd.read_csv(DATA_ROOT / "participants.tsv", sep="\t")
print(participants.to_string(index=False))

# %%
# Next, list the first three clips, the sidecar of the first and the number of
# clips per avatar. Each filename encodes the design: ``sub-`` names the avatar
# and ``task-`` the animated action unit. The counts differ between avatars
# because two animations are missing.

videos = sorted(DATA_ROOT.glob("sub-*/beh/*.avi"))
subjects = sorted({path.parent.parent.name for path in videos})

print(f"{len(videos)} clips across {len(subjects)} subjects: {subjects}")
print()
for path in videos[:3]:
    print(path.relative_to(DATA_ROOT))

sidecar = json.loads(videos[0].with_suffix(".json").read_text())
print(json.dumps(sidecar, indent=2))

counts = {path.parent.parent.name: 0 for path in videos}
for path in videos:
    counts[path.parent.parent.name] += 1
print(counts)

# %%
# Project creation
# ----------------
# To start your own dataset, ``create_bids_project`` creates the metadata files
# of an empty one. Here you set the description, authors and license. The
# fields you leave out stay empty, and :ref:`dataset_creation` lists them.

workspace = Path(tempfile.mkdtemp(prefix="facet-bids-"))

project = create_bids_project(
    project_root=workspace / "ds-MyStudy",
    name="ds-MyStudy",
    description="Facial expression recordings for the example gallery",
    authors=["Ada Lovelace", "Alan Turing"],
    license="CC-BY-4.0",
)

print(f"created {project}")
for path in sorted(project.rglob("*")):
    print(f"  {path.relative_to(project)}")

print(json.dumps(json.loads((project / "dataset_description.json").read_text()), indent=2))

# %%
# Directory conversion
# --------------------
# If your videos sit in a ``subject/expression/video`` tree,
# ``convert_directory_to_bids`` turns it into a dataset. In the listing below,
# each avatar becomes a subject and each expression directory a camelCase task
# label such as ``task-agreePure``. The videos are symlinks to the sources.
# :ref:`dataset_creation` describes the layout.

# Each recording is a symlink to a publication clip. The conversion takes the frame rate from that clip.
source = workspace / "recordings"
for subject, expressions in {
    "Ada": ("agree_pure", "brows_all"),
    "Cooper": ("agree_pure",),
}.items():
    clip = sorted((DATA_ROOT / f"sub-{subject}" / "beh").glob("*.avi"))[0]
    for expression in expressions:
        (source / subject / expression).mkdir(parents=True)
        (source / subject / expression / f"{subject}_{expression}.avi").symlink_to(clip.resolve())

print("source tree:")
for path in sorted(source.rglob("*")):
    print(f"  {path.relative_to(source)}")

converted = convert_directory_to_bids(
    source_dir=source,
    bids_root=workspace / "ds-Converted",
    dataset_name="ds-Converted",
    symlink=True,
)

print(f"converted into {converted}")
for path in sorted(converted.rglob("*")):
    marker = " -> symlink" if path.is_symlink() else ""
    print(f"  {path.relative_to(converted)}{marker}")

# %%
# AU frequency
# ------------
# To see how many clips each avatar contributes per action unit, call
# ``plot_au_frequency_scatter``, which counts them from the filenames. Where the
# avatars differ at one action unit, one of the two missing animations falls
# there. :ref:`visualization` explains the figure.

_ = plot_au_frequency_scatter(DATA_ROOT)

# %%
# Command-line equivalent
# -----------------------
# :ref:`sphx_glr_auto_examples_cli_plot_cli_dataset.py` takes the same steps
# from a terminal with ``facet dataset download``, ``create`` and ``convert``.
# Detector examples such as
# :ref:`sphx_glr_auto_examples_python_plot_openface2_au_extraction.py` run a
# detector over the dataset.
