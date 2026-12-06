.. _cli_reference:

======================
Command line reference
======================

This page describes each ``facet`` subcommand, its outputs and its exit
behavior. The ``facet`` command has three command groups: ``detect`` runs a
detector over videos or images, ``dataset`` fetches and builds datasets, and
``analyze`` runs an analysis over derivatives. The ``analyze`` subcommands
work from the derivative files alone. You can run them wherever facet is
installed, without a detector or a detector image. Every subcommand and flag
below is generated from ``facet.cli.build_parser`` when the documentation is
built.

From a checkout, run the command in the project environment with
``uv run facet``. To run it as a module, use ``python -m facet.cli``, which
accepts the same subcommands and options.

A subcommand exits with status zero on success and non-zero on failure. A
script that chains commands can use this to stop at the first one that
fails. Each section links to the section of the :ref:`usage` that runs the
same operation from Python, and to the gallery example that runs it on the
command line.

Global options
==============

``--version`` and ``--quiet`` belong to ``facet`` itself. Put them before the
subcommand, as in ``facet --quiet detect video clip.avi --detector pyfeat``.
After the subcommand, they are rejected as unrecognized arguments. Use
``--quiet`` when only warnings and errors should reach your log: it raises the
package's log level from INFO to WARNING. Without a subcommand, ``facet``
prints its help and exits zero.

.. argparse::
   :module: facet.cli
   :func: build_parser
   :prog: facet
   :nosubcommands:

Detection
=========

``facet detect`` runs one of the five detectors over a video, a list of
images, a BIDS dataset or a directory of videos. You pick the detector with
``--detector``: ``openface2``, which is the default, ``openface3``,
``pyafar``, ``pyfeat`` or ``afar_matlab``. :ref:`detector_capabilities` lists
the outputs of each one. For ``afar_matlab``, name the AFAR toolbox directory
with ``--afar-toolbox``, as :ref:`afar_matlab` describes.

Use ``--device`` to choose where py-feat, OpenFace 3.0 and PyAFAR run:
``cuda``, which is the default, ``cpu`` or ``mps``. If you ask for ``cuda``
on a machine where CUDA is not available, the detector warns you and falls
back to the CPU. OpenFace 2.x ignores the option. With ``--batch-size`` you
set how many frames py-feat and PyAFAR process at once.

.. note::

   ``--num-workers``, ``--output-size`` and ``--face-model`` apply to py-feat
   alone, and their help below says how each one affects the speed or
   accuracy of a run. Pass one of them with another detector and the command
   stops with a usage error that names the flag, before detection runs.
   ``--afar-toolbox`` works the same way for ``afar_matlab``.

In the gallery, one example covers each detector:
:ref:`sphx_glr_auto_examples_cli_plot_cli_openface2_extraction.py`,
:ref:`sphx_glr_auto_examples_cli_plot_cli_openface3_extraction.py`,
:ref:`sphx_glr_auto_examples_cli_plot_cli_pyfeat_extraction.py` and
:ref:`sphx_glr_auto_examples_cli_plot_cli_pyafar_extraction.py`.

Single video
------------

``facet detect video`` processes one video. It is the only detect subcommand
that lets you restrict which frames are processed, through an optional frame
range. To detect AUs in a whole video, or in every second frame of a frame
range, run:

.. code-block:: bash

    facet detect video clip.avi --detector pyfeat --output clip_aus.csv
    facet detect video clip.avi --detector openface2 --start-frame 30 --end-frame 90 --stride 2

In the second call, ``--start-frame 30`` and ``--end-frame 90`` select
frames 30 to 89, and ``--stride 2`` keeps every second one of them.

The file you name with ``--output`` contains ``frame_id`` and one intensity
and one presence value per AU. This subcommand leaves out landmarks, head
pose and emotion. When you need those, use ``detect bids`` or
``detect directory``.

The suffix of the file sets its format: ``.csv``, ``.json``, ``.h5`` or
``.hdf5`` (with the ``hdf5`` extra), or ``.mat``. Any other suffix ends the
command with an error before detection runs. A value a frame lacks is NaN,
and a CSV file shows it as an empty field.

Python equivalent: :ref:`detecting_aus`. The gallery example
:ref:`sphx_glr_auto_examples_cli_plot_cli_basic_detection.py` runs one video
and one image.

.. argparse::
   :module: facet.cli
   :func: build_parser
   :prog: facet
   :path: detect video

Images
------

``facet detect images`` processes one or more still images in a single call.
To detect AUs in three images and write them to one file, run:

.. code-block:: bash

    facet detect images face1.jpg face2.jpg face3.jpg --detector pyfeat --output aus.csv

Here ``--batch-size`` splits the list of images into chunks, and the other
performance flags are not available. ``--output`` follows the suffix rules of
``detect video``. To match rows to images, go by their order on the command
line: the ``frame_id`` of each row is the image's position in the list,
counted from 0 across batches.

Python equivalent: :ref:`detecting_aus`. The gallery example
:ref:`sphx_glr_auto_examples_cli_plot_cli_basic_detection.py` runs one video
and one image.

.. argparse::
   :module: facet.cli
   :func: build_parser
   :prog: facet
   :path: detect images

BIDS dataset
------------

``facet detect bids`` processes every video in a BIDS dataset and saves TSVs
into the dataset's own ``derivatives/facet-<detector>/``. To run a detector
over the whole dataset, or over two subjects on the CPU, run:

.. code-block:: bash

    facet detect bids --bids-dir ./data/ds-facet --detector pyfeat
    facet detect bids --bids-dir ./data/ds-facet --detector pyfeat --subjects Ada Cooper --device cpu

The command looks for videos in ``sub-<label>/beh/`` and in
``sub-<label>/ses-<label>/beh/``. Each session is a separate recording, and
the derivatives mirror the ``sub-<label>/ses-<label>/beh/`` hierarchy. The
command creates no JSON sidecars. If you need them, use ``detect directory``.

.. warning::

   The output location is fixed, and existing files there are replaced.
   Running the same detector again overwrites its earlier output. To keep an
   earlier run, move its ``derivatives/facet-<detector>/`` directory
   elsewhere before you run the detector again.

If the dataset has no video for the selected subjects, a video's name does
not end in ``_beh`` before its extension, or two videos in one ``beh/``
directory share a stem, the command ends with an error naming the videos and
detects nothing. When the detector returns no frame for a video, a warning
names the video, the video gets no output, and the run continues. In the
TSVs, a frame without a value appears as ``n/a``.

Python equivalent: :ref:`bids_detection`. The gallery example
:ref:`sphx_glr_auto_examples_cli_plot_cli_batch_processing.py` runs a BIDS
dataset and a flat directory.

.. argparse::
   :module: facet.cli
   :func: build_parser
   :prog: facet
   :path: detect bids

Video directory
---------------

``facet detect directory`` processes a flat directory of videos that is not a
BIDS dataset. Use it to run a detector over clips you have not converted. It
builds a BIDS-like project around them, with ``stimuli/`` symlinks,
derivatives and a JSON sidecar for every TSV. To process a directory into a
named project and replace existing outputs, run:

.. code-block:: bash

    facet detect directory --input-dir ./videos --detector openface2 \
        --output ./out --name ds-MyProject --overwrite

Here's what's in this call:

- ``--input-dir ./videos`` names the directory that contains the videos.
- ``--detector openface2`` runs OpenFace 2.x.
- ``--output ./out`` is the directory the project directory is created in.
- ``--name ds-MyProject`` names the project directory.
- ``--overwrite`` replaces existing output files.

Without ``--overwrite``, the command keeps an existing output file and warns
you about it. Pass the flag when you run a detection again and want the
earlier output replaced. A directory without a video, or with two videos that
share a stem, ends the command with an error before detection runs. When the
detector returns no frame for a video, a warning names the video, the video
gets no output, and the run continues.

Python equivalent: :ref:`directory_detection`. The gallery example
:ref:`sphx_glr_auto_examples_cli_plot_cli_batch_processing.py` runs a BIDS
dataset and a flat directory.

.. argparse::
   :module: facet.cli
   :func: build_parser
   :prog: facet
   :path: detect directory

Datasets
========

``facet dataset`` fetches the publication stimuli and creates or converts BIDS
datasets.

Publication stimuli download
----------------------------

``facet dataset download`` fetches the publication stimuli from Zenodo and
checks every file against the size and MD5 checksum the record reports. To
download the stimuli as a BIDS dataset, or to unpack the record without
placing it as one, run:

.. code-block:: bash

    facet dataset download --output ./data/ds-facet
    facet dataset download --output ./raw --no-bids

``--output`` defaults to ``./data/ds-facet``, or to
``./data/publication_stimuli`` with ``--no-bids``. Pass ``--no-bids`` when you
want to keep the raw download. The record is a BIDS dataset with its own
``participants.tsv`` and ``dataset_description.json``. The command puts it
in place as it is.

.. warning::

   ``--output`` must be empty or absent. Without ``--no-bids``, the command
   first downloads the record into ``./data/publication_stimuli`` under your
   current directory, whatever ``--output`` names, and then moves it to
   ``--output``. That download directory must be empty or absent as well. The
   command refuses an occupied directory before it downloads any file. Run it
   from a directory where ``./data/publication_stimuli`` is empty or
   absent.

Python equivalent: :ref:`publication_stimuli`. The gallery example
:ref:`sphx_glr_auto_examples_cli_plot_cli_dataset.py` shows the download and
the dataset layout.

.. argparse::
   :module: facet.cli
   :func: build_parser
   :prog: facet
   :path: dataset download

Dataset creation
----------------

``facet dataset create`` creates an empty BIDS project with a populated
``dataset_description.json``, as the start of a dataset for your own
recordings. To create a project with two authors and a license, run:

.. code-block:: bash

    facet dataset create --name ds-MyStudy \
        --authors "Ada Lovelace,Alan Turing" --license CC-BY-4.0

Where the Python function expects a list, give comma-separated values here.
``--output`` defaults to ``./<name>``.

Python equivalent: :ref:`dataset_creation`.

.. argparse::
   :module: facet.cli
   :func: build_parser
   :prog: facet
   :path: dataset create

Dataset conversion
------------------

``facet dataset convert`` turns a directory of videos into a BIDS dataset. To
convert a directory and copy the videos into the dataset, run:

.. code-block:: bash

    facet dataset convert --input-dir ./videos --output . --name ds-Converted --copy

Here's what's in this call:

- ``--input-dir ./videos`` is the source directory, laid out as
  ``subject/expression/video``.
- ``--output .`` creates the dataset in the current directory.
- ``--name ds-Converted`` names the dataset, which ends up at
  ``<output>/<name>``.
- ``--copy`` copies the videos into the dataset.

Without ``--copy``, the command symlinks the videos. If you remove the source
videos, or take the dataset to a machine where they cannot be reached, those
links break. Pass ``--copy`` to keep a complete dataset in either case.
Subject and expression directory names become camelCase labels:
``subject_a`` becomes ``sub-subjectA``. A directory without a video, or two
subject directories that give the same label, end the command with an
error.

Python equivalent: :ref:`dataset_creation`.

.. argparse::
   :module: facet.cli
   :func: build_parser
   :prog: facet
   :path: dataset convert

Reference results
-----------------

``facet dataset reference`` fetches the reference results of the publication
from GitHub, at the commit its results come from. To fetch them and write the
rig ground truth into a dataset, run:

.. code-block:: bash

    facet dataset reference --output ./data/AU_detection_MH_project \
        --bids-dir ./data/ds-facet

Here's what's in this call:

- ``--output`` is the directory the reference dataset goes to. It must be
  empty or absent.
- ``--bids-dir`` names a BIDS dataset. The command writes each clip's rig
  ground truth into its ``derivatives/groundtruth``.

The command checks every file against its git blob SHA-1 and writes nothing
unless all of them pass. If ``derivatives/groundtruth`` already holds tables,
the command ends with an error naming it.

Python equivalent: :ref:`reproducing_publication`. The gallery example
:ref:`sphx_glr_auto_examples_cli_plot_cli_reproduce_nizamoglu2026.py` runs it
before the analyses of the publication.

.. argparse::
   :module: facet.cli
   :func: build_parser
   :prog: facet
   :path: dataset reference

Analyses
========

``facet analyze`` works from the derivatives of a detect run. You need no
detector to run it. Each analysis looks for derivatives under
``sub-<label>/beh/`` and ``sub-<label>/ses-<label>/beh/``, and the outputs
mirror that hierarchy. In TSVs, a missing or undefined value appears as
``n/a``, and in JSON summaries as ``null``. An analysis that finds no
derivatives prints the directory it searched and exits non-zero. When that
happens, compare that directory with the ``--bids-dir`` and detector you
gave.

Landmark displacement
---------------------

``facet analyze displacement`` computes pose-corrected landmark displacement
across a dataset, with pairwise avatar correlations and per-AU expected-motion
ratios. To compute it from OpenFace 2.x derivatives and plot heatmaps, run:

.. code-block:: bash

    facet analyze displacement --bids-dir ./data/ds-facet --detector openface2 \
        --plot --overwrite

Here's what's in this call:

- ``--detector openface2`` uses the OpenFace 2.x derivatives.
- ``--plot`` saves a displacement heatmap PNG per clip.
- ``--overwrite`` replaces existing output files. Without it, the command
  keeps them and warns you.

``--detector`` accepts ``openface2`` or ``openface3``. The analysis needs the
``desc-landmarks3d`` and ``desc-pose6dof`` derivatives, which only OpenFace
2.x produces. With ``openface3``, the run finds nothing and exits non-zero.
:ref:`detector_capabilities` lists which detector produces which output.

The command leaves out a clip whose landmarks or head pose have no value in
any frame, or whose reference frame has no value. A warning names the clip,
and the run continues with the other clips. If every clip is left out, the
command ends with an error. A clip that lost some of its frames stays in,
with ``n/a`` in those frames.

For every recording, task and variant, the command saves one TSV. With
``--plot`` it adds the heatmap PNGs, and it always creates a
``group_summary.json``, whose ``n_clips`` is the number of clips analyzed.
``expected_motion_ratios.tsv`` holds the expected-motion ratio of each
recording over the AUs its animation moves. ``--mapping`` picks the landmark
map: ``facs``, the default, or ``region``, the brow and mouth regions of the
publication. A recording whose task names no AU set the map covers gets no
row, and a warning names it.
If displacement matrices of one animation differ in size, the command ends
with an error naming the animation. A dataset with one subject fails at the
summary step, after the TSVs are written, because a pairwise correlation
needs at least two subjects per animation.

Python equivalent: :ref:`displacement_analysis`. The gallery example
:ref:`sphx_glr_auto_examples_cli_plot_cli_displacement.py` shows displacement
matrices and the group summary.

.. argparse::
   :module: facet.cli
   :func: build_parser
   :prog: facet
   :path: analyze displacement

Temporal dynamics
-----------------

``facet analyze temporal`` finds when each action unit starts, peaks and
stops, over every clip of a dataset. To analyze AU 6 and AU 12 at 30 frames
per second, with an offset threshold of 0.3, and plot the result, run:

.. code-block:: bash

    facet analyze temporal --bids-dir ./data/ds-facet --detector openface2 \
        --aus 6 12 --fps 30 --offset-threshold 0.3 --plot

Here's what's in this call:

- ``--aus 6 12`` restricts the analysis to AU 6 and AU 12.
- ``--fps 30`` sets the frame rate of the recordings.
- ``--offset-threshold 0.3`` sets the value at or below which an activation
  ends. Below the onset threshold, which defaults to 0.5, it adds
  hysteresis.
- ``--plot`` saves the velocity figures described below.

Without ``--aus``, the command analyzes every AU in the clip's presence file,
or in its intensity file with ``--use-intensity``. An AU whose column has no
value in a clip is left out for that clip. A clip with no value for any AU,
such as a clip the detector lost entirely, is left out of the analysis. A
warning names each AU and clip left out. If no frame of a clip reports an AU
named with ``--aus``, the command ends with an error. An
``--offset-threshold`` above ``--onset-threshold`` is a usage error naming
both values, and the command reports it before it opens any derivative.

For each clip, the command generates one TSV with a row per activation and
these columns:

- ``au_id``;
- ``onset_frame``, ``offset_frame`` and ``duration_frames``;
- ``onset_velocity``, ``offset_velocity`` and ``velocity_signal``;
- ``truncated_start`` and ``truncated_end``;
- ``pattern_type``.

``offset_frame`` is the first frame after the observed activation. An
activation that is active at the first frame of the clip, or of a run of
frames after a gap, has ``truncated_start`` set and an ``n/a`` onset
velocity. One that is active at the last frame, or before a gap, has
``truncated_end`` set and an ``n/a`` offset velocity. A frame without a value
is never active and splits an activation. ``pattern_type`` is ``micro``,
``macro``, ``sustained``, or ``inactive`` for an AU without activation.

The onset and offset velocities come from the AU's intensity whenever a frame
of the clip reports an intensity for it, also when the activations come from
presence. An AU reported as presence alone, such as OpenFace 2.x's AU28, gets
its velocities from presence. ``velocity_signal`` names the signal behind
each row, ``intensity`` or ``presence``. With ``--use-intensity``, the
activations and the velocities both come from intensity. ``--plot`` saves one
PNG per clip and AU, with the sequence the velocities come from and its
velocity underneath.

A second TSV lists apex frames, for the AUs with intensity values, and
``group_summary.json`` counts activations and pattern classes per AU. Its
``clips`` entry is the number of clips analyzed.

``--fps`` sets the frame rate of the recordings and defaults to 30. The
command uses it to convert the second-based boundaries between ``micro``,
``macro`` and ``sustained`` into frames. If your recordings run at another
rate, set it to that rate. By default the command works from presence, and
``--use-intensity`` switches it to the intensity sequence. For py-feat and
OpenFace 3.0, presence is a thresholded copy of intensity. With
``--use-intensity`` you get the graded signal those detectors measure.

:ref:`temporal_cli_output` describes the output files in detail. Python
equivalent: :ref:`temporal_analysis`. The gallery example
:ref:`sphx_glr_auto_examples_cli_plot_cli_temporal.py` shows activations,
apexes and the group summary.

.. argparse::
   :module: facet.cli
   :func: build_parser
   :prog: facet
   :path: analyze temporal

Detector comparison
-------------------

``facet analyze compare`` measures how closely two detectors agree, AU by AU,
once both have run over the dataset. To compare OpenFace 2.x and py-feat on
the rescaled intensity and plot the result, run:

.. code-block:: bash

    facet analyze compare --bids-dir ./data/ds-facet \
        --detectors openface2 pyfeat --mode intensityRescaled --plot

Here's what's in this call:

- ``--detectors openface2 pyfeat`` names the two detectors. The command
  accepts exactly two.
- ``--mode intensityRescaled`` compares the rescaled intensity.
- ``--plot`` saves the comparison figure.

The command summarizes each clip by
its peak intensity, and the comparison runs over clips: each AU is correlated
over the clips both detectors report it in, paired by clip name. A clip whose
column for the AU is missing or has no value does not report it, and a
warning names the clip.

In ``au_correlations.tsv``, ``n_clips`` is the number of clips per AU. Each
correlation rests on that many pairs. The pooled correlation uses
the pairs of every compared AU. In the comparison figure, each row and
column of the RDM is one clip, and the RDM axes are labeled ``Clip``.

``--mode`` chooses between the raw and the rescaled intensity. The rescaled
copy puts detectors with different native scales on the same 0-1 range. The
command exits non-zero when the detectors share no clip, or report no AU in a
clip they share. A clip name found in two directories ends the command with
an error.

Python equivalent: :ref:`cross_detector_validation`. The gallery example
:ref:`sphx_glr_auto_examples_cli_plot_cli_compare.py` shows per-AU
correlations between two detectors.

.. argparse::
   :module: facet.cli
   :func: build_parser
   :prog: facet
   :path: analyze compare

Ground-truth metrics
--------------------

``facet analyze metrics`` scores a detector against a known ground truth. To
score OpenFace 2.x against the AU each clip animates, run:

.. code-block:: bash

    facet analyze metrics --bids-dir ./data/ds-facet --detector openface2 \
        --truth task-labels

``--truth`` names the source of the ground truth. ``task-labels`` is the AU
each clip animated, taken from its ``task`` entity, where the publication
stimuli encode it. An eyebrow variant (``variant-brows``) adds
AU1, AU2 and AU4. A ``task-AUall`` clip counts as animating AU1, AU2 and AU4
only.

The command scores the publication stimuli and datasets whose clips are named
the same way: every clip needs a ``task-AU<n>`` or ``task-AUall`` label. A
clip with another task label, such as the ``task-happy`` that
``dataset convert`` assigns to an expression directory, ends the command
with exit code 1. The message names the clip, and the command saves no
output.

The command saves ``au_metrics.tsv`` and ``summary.json``.
``au_metrics.tsv`` lists, per AU, the number of clips scored (``n_clips``),
the number of positive cases, and the F1, precision, recall and ROC AUC.
``summary.json`` contains the multi-label subset accuracy and Hamming loss,
and the AUs the dataset never animates.

A clip whose presence column for an AU is missing or has no value is left out
of that AU's scores, with a warning naming it. The summary's ``n_clips``
counts the clips with a value for at least one AU, and ``n_clips_complete``
the clips with a value for every scored AU. The subset accuracy and Hamming
loss are computed over those complete clips. A precision, recall or F1
without a defined value is ``n/a``.

``--min-frames`` sets the number of frames in which an AU must have a
presence of at least 0.5 for a clip to count as a positive prediction. Raise
it when a few stray frames should not make a clip positive. A value below 1
is a usage error naming it.

To score every frame of each video against its rig activation, as the
publication does, run:

.. code-block:: bash

    facet analyze metrics --bids-dir ./data/ds-facet --detector openface2 \
        --truth rig --unit frame

Here's what's in this call:

- ``--truth rig`` takes the ground truth from ``derivatives/groundtruth``,
  which ``facet dataset reference`` writes.
- ``--unit frame`` makes each cell of a video's frames and AUs one
  observation.
- ``--truth-threshold`` and ``--prediction-threshold``, both 0.2 by default,
  set where the rig and the rescaled intensity count as active.

The command saves ``frame_metrics.tsv``, with each video's counts, TPR, FPR,
F1 and AUC, and ``summary.json`` with their means. It scores the AUs the rig
and every prediction report, and a warning names the rig AUs it leaves out.
A clip without rig ground truth is left out with a warning. ``--truth rig``
and ``--unit frame`` need each other, and the two thresholds apply to
``--unit frame`` alone; any other combination is a usage error.

Python equivalent: :ref:`au_metrics` and :ref:`reproducing_publication`. The
gallery example :ref:`sphx_glr_auto_examples_cli_plot_cli_metrics.py` scores
a detector against the animated AUs.

.. argparse::
   :module: facet.cli
   :func: build_parser
   :prog: facet
   :path: analyze metrics

Alignment with the ground truth
-------------------------------

``facet analyze alignment`` correlates each video's rescaled intensities with
its rig activation from ``derivatives/groundtruth``, over the lags of the
whole trace. To correlate OpenFace 2.x with the rig, run:

.. code-block:: bash

    facet analyze alignment --bids-dir ./data/ds-facet --detector openface2

The command flattens both matrices column by column and saves
``alignment.tsv``, with each video's zero-lag correlation, ``lag_profiles.tsv``
with the correlation at every lag, and ``summary.json``. ``--max-lag`` sets the
lag range, a quarter of the trace by default. A clip whose truth or prediction
has no variance is left out with a warning.

Python equivalent: :ref:`reproducing_publication`. The gallery example
:ref:`sphx_glr_auto_examples_cli_plot_cli_reproduce_nizamoglu2026.py`
correlates OpenFace 2.x with the rig.

.. argparse::
   :module: facet.cli
   :func: build_parser
   :prog: facet
   :path: analyze alignment
