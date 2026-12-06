Stimuli and datasets
====================

This page shows you how to download the publication stimuli, create an empty
project, and convert a directory tree of videos.

Every detection and analysis in facet works on a dataset: either a BIDS
dataset with videos under ``sub-<label>/beh/`` or
``sub-<label>/ses-<label>/beh/``, or a directory of videos that facet
organizes into one. The publication stimuli are such a dataset. To turn your
own recordings into one, use ``create_bids_project`` or
``convert_directory_to_bids``. Downloading, creating and converting a dataset
need no detector. You can run them on the host, without a container.

.. _publication_stimuli:

Publication stimuli
-------------------

The stimuli described in the publication show four photorealistic MetaHuman
avatars performing single action units and AU combinations. They are
deposited on Zenodo under the concept DOI `10.5281/zenodo.23536556
<https://doi.org/10.5281/zenodo.23536556>`_. A concept DOI always resolves to
the most recent version. That is the version you download. The record is
public. You need no token or account to download it.

The gallery examples work on this dataset. If you want to run them yourself,
download it first.

To download the stimuli as a BIDS dataset, run:

.. tab-set::

   .. tab-item:: Python

      ``save_dir`` is where the raw download goes, and ``bids_root`` is the
      dataset directory. Both default to paths under ``./data``:

      .. code-block:: python

         from facet.data.stimuli import download_publication_stimuli

         dataset = download_publication_stimuli(
             save_dir="./data/publication_stimuli",
             bids_root="./data/ds-facet",
         )
         print(f"dataset at {dataset}")

   .. tab-item:: Command line

      ``--output`` is the dataset directory and defaults to
      ``./data/ds-facet``:

      .. code-block:: bash

         facet dataset download --output ./data/ds-facet

      The command downloads the record into ``./data/publication_stimuli``
      under your current directory, whatever ``--output`` names, and then
      moves it to ``--output``. Both directories must be empty or absent.

      To keep the raw download, pass ``--no-bids``: it goes to
      ``./data/publication_stimuli`` unless ``--output`` names another
      directory.

The record contains one archive per avatar, which facet unpacks after the
download. The unpacked record is a BIDS-like dataset with its own
``participants.tsv`` and ``dataset_description.json``. facet puts it at the
dataset directory as it is. To decide whether a record needs converting,
facet checks it with ``is_bids_directory``, which looks for a
``dataset_description.json``. A record without one is converted with
``convert_to_bids``.

.. warning::

   Both the download directory and the dataset directory must be empty or
   absent. An occupied one raises ``ValueError`` before any file is
   downloaded.

To keep a damaged or incomplete download out of your dataset, facet checks
every file against the size and MD5 checksum the record reports. A file that
fails either check is deleted, and ``ValueError`` is raised. A record that
lists no file, or a file without a checksum, raises ``ValueError`` as well.
A record that does not resolve raises ``requests.HTTPError``.

Dataset layout
^^^^^^^^^^^^^^

.. note::

   The dataset is BIDS-like and follows BIDS conventions where they fit. A
   BIDS validator does not apply to it, because the BIDS specification
   describes no modality for video stimuli of synthetic characters.

The four participants are rendered MetaHuman avatars. Columns of
``participants.tsv`` that describe them, such as sex and age, refer to the
appearance a character was designed to present. They are not attributes of a
human participant. Which of these columns have values depends on the deposit
version, and ``participants.json`` beside the table describes the columns
present.

Each clip sits under ``sub-<avatar>/beh/`` with a JSON sidecar beside it, and
the entities in its name encode the experimental design:

- ``sub-<avatar>``: which of the four avatars;
- ``task-AU<number>``: the action unit that was animated, or ``AUall``;
- ``recording-video``: the modality;
- ``variant-brows``: present when the eyebrow set (AU1, AU2, AU4) was
  animated together with the lower-face action unit;
- ``_beh``: the behavioral suffix.

``sub-Ada_task-AU12_recording-video_variant-brows_beh.avi``, for instance, is
AU12 combined with the eyebrow set, performed by Ada. Two animations are
missing from the deposit: Cooper's AU04 clip and Ada's AU10 clip without the
eyebrow set. The deposit contains 70 clips, with a different number per
avatar. Every clip has 60 frames, starts and ends on a neutral face,
and reaches the peak of its animation in between. Frame 0 serves as the
neutral reference.

In the gallery,
:ref:`sphx_glr_auto_examples_python_plot_download_and_convert.py` downloads
the stimuli and inspects the dataset, and
:ref:`sphx_glr_auto_examples_cli_plot_cli_dataset.py` runs
``facet dataset download``.

.. _dataset_creation:

Dataset creation and conversion
-------------------------------

Use ``create_bids_project`` to start an empty BIDS project for your own
recordings, and ``convert_directory_to_bids`` to put a directory tree of
videos into one. Here you create a project and convert a directory tree:

.. tab-set::

   .. tab-item:: Python

      .. code-block:: python

         from facet.data.bids_converter import (
             convert_directory_to_bids,
             create_bids_project,
         )

         project = create_bids_project(
             project_root="./ds-MyStudy",
             name="ds-MyStudy",
             authors=["Ada Lovelace", "Alan Turing"],
             license="CC-BY-4.0",
         )

         dataset = convert_directory_to_bids(
             source_dir="/path/to/videos",
             bids_root="./ds-Converted",
             dataset_name="ds-Converted",
             symlink=True,
         )

   .. tab-item:: Command line

      .. code-block:: bash

         facet dataset create --name ds-MyStudy \
             --authors "Ada Lovelace,Alan Turing" --license CC-BY-4.0

         facet dataset convert --input-dir /path/to/videos \
             --output . --name ds-Converted --copy

      ``dataset create`` expects comma-separated strings for its list
      options: ``--authors``, ``--funding``, ``--ethics`` and
      ``--references``. Its ``--output`` is the project directory itself,
      ``./<name>`` by default.

      ``dataset convert`` creates the dataset at ``<output>/<name>``, and its
      ``--output`` defaults to the current directory. In Python,
      ``bids_root`` names the dataset directory itself. By default the
      videos are symlinked. Pass ``--copy`` if you plan to remove the source
      videos or take the dataset to another machine.

Project layout
^^^^^^^^^^^^^^

``create_bids_project`` creates ``dataset_description.json``, a ``README`` and
the empty directories ``derivatives/``, ``sourcedata/`` and ``stimuli/``. You
add the recordings beside them later. A project directory that already
exists raises ``ValueError``.

The function needs ``project_root`` and ``name``. These arguments fill the
other fields of ``dataset_description.json``, each with its command-line
option:

- ``description``: ``--description``;
- ``authors``: ``--authors``;
- ``license``: ``--license``;
- ``funding``: ``--funding``;
- ``ethics_approvals``: ``--ethics``;
- ``references``: ``--references``;
- ``doi``: ``--doi``.

The fields you leave out stay empty, such as ``Funding`` and
``DatasetDOI``. ``License`` is the exception: it defaults to
``CC-BY-4.0``.

Conversion layout
^^^^^^^^^^^^^^^^^

``convert_directory_to_bids`` expects a ``subject/expression/video`` tree.
Each first-level directory becomes a camelCase subject label: ``subject_a``
becomes ``subjectA``. Each second-level directory becomes a camelCase task
label. facet puts the first video inside at
``sub-<subject>/beh/sub-<subject>_task-<label>_recording-video_beh.<ext>``,
with a JSON sidecar. The recognized extensions are ``.avi``, ``.mp4``,
``.mov``, ``.mkv`` and ``.webm``, and files with ``_30fps`` in their name are
skipped. The sidecar records the frame rate OpenCV reports as
``SamplingFrequency``. When OpenCV finds no frame rate, the sidecar records
``n/a`` and you get a warning. ``Manufacturer`` is recorded as ``n/a``.

.. warning::

   By default the videos are symlinked, with the originals left where they
   are. If you remove the source videos, or move the dataset to where they
   cannot be reached, its links break. To keep the dataset complete, pass
   ``symlink=False``, or ``--copy`` on the command line, to copy the videos.

To add recordings to an existing dataset, pass its directory as
``bids_root``. A ``bids_root`` that already contains
``dataset_description.json`` receives the converted recordings, and any
other ``bids_root`` becomes a project of its own. An expression directory
without a video is skipped with a warning. If the source directory does not
exist, contains no subject directory, or has no recognized video in any
expression directory, ``ValueError`` is raised and nothing is written.

Two subject directories whose names give the same label, such as
``subject_a`` and ``subject-a``, raise ``ValueError`` naming both, before
anything is written. The same happens for two expression directories of one
subject that contain a video and whose names give the same task label, such
as ``agree_pure`` and ``agree-pure``.

To convert a flat directory of videos with any of the recognized extensions,
use ``convert_to_bids``, which derives the BIDS entities from each filename.
Its default parser, ``parse_filename``, recognizes the publication names
``<Subject>_AU<number>``, ``<Subject>_browsAU<number>`` and
``<Subject>_browsAll``. The whole stem must match. A name with more text
after the pattern raises ``ValueError`` naming the file. For names of your
own, pass ``filename_parser``, a function that maps a filename to its BIDS
entities. Two videos that map to the same BIDS name raise ``ValueError``
naming both, before any video is written.

``convert_directory_to_bids`` raises ``ValueError`` for a flat directory of
videos, because such a directory has no first level to use as a subject. To
process a flat directory directly, see :ref:`directory_detection`.

In the gallery,
:ref:`sphx_glr_auto_examples_python_plot_download_and_convert.py` creates a
project and converts a directory tree, and
:ref:`sphx_glr_auto_examples_cli_plot_cli_dataset.py` runs
``facet dataset create`` and ``facet dataset convert``.
