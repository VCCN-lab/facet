===============
Release history
===============

Version 0.1.1 (2026-12-06)
==========================

Reproduces the analyses of Nizamoğlu, Herholz and Dobs (2026) with facet
functions and compares them with the study's reference results.

Reproducing the publication
---------------------------

- ``facet.data.reference`` fetches ``ds-au_detection_mh`` of
  AU_detection_MH_project at the commit the paper's results come from,
  checks every file against its git blob SHA-1, loads its rig ground truth,
  detector predictions and displacement matrices, and writes the rig ground
  truth into a BIDS dataset as ``derivatives/groundtruth``
- ``frame_classification_metrics`` scores every frame and AU of a recording
  against its ground truth, with strict thresholds and the AUC of the
  continuous prediction; ``AUMetrics.compute_false_positive_rate`` gives the
  false positive rate
- ``cross_correlation_with_truth`` and ``zero_lag_correlation_with_truth``
  correlate the column-major trace of a prediction with its ground truth
- ``compute_expected_motion_ratio`` takes a set of AUs and the publication's
  region map, ``mapping="region"``; ``compute_expected_motion_ratios`` and
  ``animation_au_ids`` score each recording over the AUs its animation moves
- ``NIZAMOGLU2026`` holds the paper's settings, and
  ``facet.au_detection.metrics.normalize_detector_outputs`` resolves the path
  the paper cites
- ``read_au_matrix`` and ``read_landmark_mapping`` read the study's MAT files

Command line
------------

- ``facet analyze metrics --truth rig --unit frame`` scores each video against
  its rig ground truth, with ``--truth-threshold`` and
  ``--prediction-threshold``
- ``facet analyze alignment`` writes each video's zero-lag correlation with
  its rig ground truth and its lag profile
- ``facet analyze displacement --mapping facs|region`` writes the
  expected-motion ratio of each recording
- ``facet dataset reference`` fetches the reference results and, with
  ``--bids-dir``, writes the rig ground truth into a dataset

Detectors
---------

- ``afar_matlab`` runs the AFAR MATLAB toolbox from every ``facet detect``
  command, with ``--afar-toolbox``, from ``detect_aus_from_video`` and in the
  BIDS writer, which derives its presence from the toolbox's probabilities
- ``inverse_affine_transform`` builds the head rotation as OpenFace defines
  its pose angles, ``R = Rx @ Ry @ Rz``, in all three backends. Displacement
  values of clips with head rotation differ from those of 0.1.0
- The images build OpenFace from its ``OpenFace_2.2.0`` tag, the release of
  the paper, and ``OpenFaceCSVReader`` reads the ``", "``-separated CSV of
  that release

Packaging and documentation
---------------------------

- The ``paper`` extra installs pingouin 0.5.5 for the walkthrough's
  statistics
- A page on reproducing the publication, a page on AFAR (MATLAB), and a
  Python and a command-line walkthrough in the gallery

Version 0.1.0 (2026-12-06)
==========================

First release, accompanying Nizamoğlu, Herholz and Dobs (2026),
`Benchmarking and Quantifying Facial Motion With Controlled Photorealistic
Avatars <https://doi.org/10.31234/osf.io/jpa6v_v2>`_.

Detection
---------

- One interface over four AU detectors: OpenFace 2.x, OpenFace 3.0, PyAFAR
  and py-feat. Each detector is located when it is used, and a run needs
  only the detector it runs
- Per-frame AU presence and intensity, with landmarks, head pose and emotion
  where the detector provides them
- ``AFARMatlabDetector`` runs the MATLAB AFAR toolbox through the MATLAB
  Engine API, which needs a MATLAB installation. An AU is present where its
  probability is above 0.5, and ``intensity_scale_max("afar_matlab")``
  returns 1.0. A missing toolbox module raises
- ``DetectorConfig.device``, set on the command line with ``--device``, is
  the compute device of py-feat, OpenFace 3.0 and PyAFAR; OpenFace 2.x reads
  no device setting
- Every detector raises for an empty frame window, and for a window whose
  ``end_frame`` is past the video or whose ``start_frame`` is at or past its
  end. The message names the frame and the video's frame count. A negative
  ``start_frame`` or a stride below 1 raises, and the stride counts from
  ``start_frame`` for every detector, py-feat included
- OpenFace 2.x and the MATLAB AFAR toolbox raise when their output holds a
  different number of frames than the video
- py-feat, OpenFace 3.0 and ``AFARMatlabDetector`` raise for an
  ``intensity_threshold`` at or above their intensity scale maximum
- ``EnsembleDetector`` combines intensities divided by each member's scale
  maximum, on 0-1
- ``AFARMatlabDetector`` reads the MAT file named after the video, and
  runs the toolbox on a temporary directory holding only the video, or the
  image's one-frame video
- An OpenFace 2.x output switched off in ``extra_params`` leaves its
  ``AUResult`` fields None, or its AU dicts empty. ``OpenFaceCSVReader``
  reads such a CSV, and its clip-level getters raise ``ValueError`` naming a
  missing output
- py-feat frame numbers of a video come from py-feat's frame column. For a
  frame with several faces, the first face is kept, and one warning is issued
  per video
- OpenFace 3.0 raises when its AU head returns other than eight values
- OpenFace 2.x without ``output_dir`` writes each run into a temporary
  directory that is removed once its output is read
- ``AFARMatlabDetector`` passes paths containing ``'`` to MATLAB unchanged
- ``detect_aus_from_images`` and ``facet detect images`` number the results
  by the position of each image, from 0

Missing values
--------------

- An OpenFace 2.x frame with ``success`` 0 is NaN in every value and
  carries OpenFace's confidence
- A py-feat frame without ``FaceScore`` has a NaN confidence
- A NaN intensity gives a NaN derived presence
- ``LandmarkAnalyzer.extract_landmarks`` leaves a frame without landmarks
  NaN; ``fill_missing=True`` carries the previous frame forward
- TSV derivatives write NaN as ``n/a``, and JSON summaries and
  ``AUResultWriter`` JSON files as ``null``
- The landmark, head pose, emotion, 3D landmark and 6-DoF pose TSVs keep a
  row of ``n/a`` for a frame without that output
- A PyAFAR frame without a face, and an OpenFace 3.0 frame OpenCV cannot
  read, is a result with NaN values
- ``AFARMatReader`` keeps the frame axis of a one-frame or one-AU file, and
  ``AUResultWriter`` writes a missing ``frame_id`` to ``.mat`` as NaN
- An image without a face gives OpenFace 3.0 and py-feat the same result as
  any lost frame: NaN values and confidence, no landmarks or head pose

Temporal analysis
-----------------

- ``extract_au_sequence`` raises for an AU no frame reports
- A frame without a value is never active and splits an activation
- ``OnsetOffsetResult.truncated_start`` and ``truncated_end`` flag an
  activation already active at the first frame, or still active at the last
  frame, of the clip or of a run between gaps. The velocity at a truncated
  boundary is NaN
- ``offset_frames`` holds the first frame after the observed part of each
  activation
- ``classify_temporal_pattern`` returns the pattern ``inactive`` for an AU
  without activation. ``mean_duration`` and the mean onset and offset
  velocities are NaN when nothing was observed
- A row of ``transition_probabilities`` without a counted transition is NaN
- ``TemporalPattern.duration`` is the unrounded mean activation duration in
  frames, and NaN for an AU without activation
- ``cross_correlate_aus`` and ``temporal_synchrony`` use the frames both AUs
  of a pair report; fewer than 4 such frames, or a sequence constant over
  them, raises
- An ``offset_threshold`` above ``onset_threshold``, and a negative
  ``max_lag``, raise; smoothing keeps a constant sequence with gaps
  constant
- ``analyze temporal`` and ``analyze_temporal_dynamics`` leave out, with a
  warning naming it, an AU without values in a video
- ``facet analyze temporal`` writes ``truncated_start`` and
  ``truncated_end`` columns in its activation TSV. Without ``--aus`` it
  analyzes every AU in the presence file, and it searches apexes for the AUs
  with intensity values
- ``analyze_temporal_dynamics`` warns, naming the cause, when it omits
  synchrony
- Onset and offset velocities and the velocity profile come from the AU's
  intensity where a frame reports one, and from presence for a
  presence-only AU. ``OnsetOffsetResult``, ``TemporalPattern`` and the
  ``analyze temporal`` activation TSV record the source as
  ``velocity_signal``, and ``extract_velocity_sequence`` returns that
  sequence. ``--plot`` draws it with its velocity

Metrics and comparison
----------------------

- A precision, recall or F1 without a defined value is NaN
- Values outside a detector's scale raise, as do AUs missing from the
  predictions and two detectors that share no AU
- ``compare_detectors`` correlates each AU over the frames both detectors
  report and pools the pairs both report; an AU with fewer than 3 shared
  values is NaN with a warning naming it. Summary statistics leave out NaN,
  and a frame with a NaN value is a NaN row and column of the RDM
- ``plot_comparison`` takes ``rdm_axis_label``; ``analyze compare --plot``
  labels the RDM axes ``Clip``
- ``analyze metrics`` with task-label truth exits with code 1, naming the
  clips whose task label is not an AU label

Pipeline, API and command line
------------------------------

- A BIDS dataset or a directory without a video raises, and the command
  exits non-zero. An unknown detector or output mode raises
- An intensity above its scale maximum raises
- Detection and analysis find videos and derivatives under
  ``sub-<label>/ses-<label>/beh/``. Each session is a separate recording, and
  the outputs mirror
  ``sub-<label>/ses-<label>/``
- A clip name found in two directories of one derivatives tree raises
- ``--num-workers``, ``--output-size`` and ``--face-model`` are read by
  py-feat only and are refused for the other detectors
- The format of ``output_path`` and ``--output`` follows the suffix:
  ``.csv``, ``.json``, ``.h5`` or ``.hdf5``, and ``.mat``. Any other suffix
  raises before detection runs
- ``config`` together with a detector instance raises
- Displacement matrices of one animation that differ in size raise
- ``compute_active_inactive_ratio`` raises for displacement data whose rows
  do not fit its landmark mapping
- The py-feat pipeline metadata records the installed py-feat version
- Displacement analysis keeps lost frames NaN, scales each matrix by its
  mean over the frames with values, and correlates the values both matrices
  report; a lost reference frame, a reference frame outside the video,
  out-of-range peak frames and fewer than two frames raise
- ``analyze compare`` pairs each AU over the clips both detectors report,
  and ``analyze metrics`` scores each AU over the clips with values; both
  warn naming the clips left out and record ``n_clips`` per AU.
  ``--min-frames`` below 1 is a usage error
- BIDS videos without ``_beh`` and two videos sharing a stem raise before
  detection; a video without results is skipped with a warning in both
  modes
- ``convert_directory_to_bids`` camel-cases subject labels and raises for
  two directories with one label; ``convert_to_bids`` takes every video
  extension, matches whole file names and raises for two sources with one
  target
- Plots draw a frame without a value as a gap, and the velocity panel skips
  gaps; PyAFAR landmarks are recorded as normalized image coordinates
- ``VideoFrameExtractor`` raises for an ``end_frame`` past the end of the
  video, and ``get_frame_at`` for a frame it fails to read.
  ``get_metadata`` reports a NaN ``duration_sec`` when the frame rate is
  unknown
- ``BatchVideoProcessor`` raises when no video matches
- ``plot_au_distribution`` and ``plot_au_frequency_scatter`` raise when
  there is nothing to plot
- ``convert_directory_to_bids`` raises when it finds no video, and video
  sidecars record ``Manufacturer`` as ``n/a``
- A Zenodo record without files, or with a file without a checksum, raises
- ``compute_displacement_matrices`` and ``analyze displacement`` leave out a
  clip whose landmarks or head pose hold no value, or whose reference frame
  is lost, with a warning naming it; the group summary records ``n_clips``.
  No clip left raises
- ``convert_directory_to_bids`` raises for two expression directories with
  one task label
- Directory-mode presence sidecars describe py-feat's and OpenFace 3.0's
  presence as derived from intensity and record ``IntensityThreshold``
- ``plot_au_heatmap`` labels each tick with the time of its own column, and
  a ``time_axis`` of another length raises. The landmark overlay draws
  PyAFAR's normalized landmarks at their pixel positions
- ``python -m facet.cli`` runs the command-line interface

Command line
------------

- ``facet detect video|images|bids|directory`` for single videos, image
  files, BIDS datasets and flat directories of videos
- ``facet dataset download|convert|create`` to fetch the publication stimuli,
  convert recordings into a BIDS dataset and create an empty BIDS project
- ``facet analyze displacement|temporal|compare|metrics`` for landmark
  displacement, temporal dynamics, detector comparison and ground-truth
  scoring

Analysis
--------

- Temporal dynamics: onset and offset detection, apex detection, and
  cross-correlation between AU timeseries
- Landmark displacement with rigid pose correction, pairwise cross-avatar
  correlations, and expected-motion ratios per AU
- Cross-detector comparison: per-AU Spearman correlations and
  representational dissimilarity matrices
- Ground-truth scoring: F1, precision, recall, ROC AUC, and ICC(1,1) between
  intensity series

Outputs
-------

- BIDS-organized derivatives; ``detect directory`` also writes JSON
  sidecars describing each column
- CSV, JSON, HDF5 and MATLAB ``.mat`` writers, and readers for OpenFace CSV
  and AFAR ``.mat`` output produced elsewhere

Containers
----------

- Docker and Apptainer/Singularity recipes generated by
  ``generate_images.sh``, with the environment ``uv.lock`` resolves. No
  image is published
- ``facet-install-detector`` adds a detector to a container of the base
  image after displaying its license, and records the acceptance in
  ``/opt/facet-detector-licenses.txt``. It requires root for every detector,
  and re-syncs the environment to ``uv.lock`` after installing
  ``openface3`` or ``pyafar``
