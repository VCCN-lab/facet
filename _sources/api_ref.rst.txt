.. _api_ref:

.. currentmodule:: facet

API reference
=============

This page documents the modules, classes and functions of facet for facial
action unit (AU) detection and analysis. You import each name from the
module it is listed under, and each name links to a page with its full
signature and parameters.

.. contents:: **List of modules**
   :local:

.. _ref_au_detection:

:mod:`facet.au_detection`: AU detection
----------------------------------------

.. module:: facet.au_detection

AU detection with four detectors, and the analyses you run on their output.

High-level functions
~~~~~~~~~~~~~~~~~~~~

.. module:: facet.au_detection.api

Use these functions to run detection on a video or on images in one call,
with an optional output file for the results. ``analyze_temporal_dynamics``
runs the temporal analysis of a set of results in one call.

.. autosummary::
   :toctree: generated/

   detect_aus_from_video
   detect_aus_from_images
   analyze_temporal_dynamics
   reports_intensity

Detectors
~~~~~~~~~

.. module:: facet.au_detection.detectors

.. autosummary::
   :toctree: generated/

   AUDetector
   OpenFace2Detector
   OpenFace3Detector
   PyAFARDetector
   PyFeatDetector
   AFARMatlabDetector
   AUResult
   create_openface_detector
   EnsembleDetector
   presence_from_intensity

Configuration
~~~~~~~~~~~~~

.. module:: facet.au_detection.config

.. autosummary::
   :toctree: generated/

   STANDARD_AU_SETS
   DetectorConfig
   PYAFAR_INTENSITY_AUS
   AU_NAMES
   LANDMARK_REGIONS
   NIZAMOGLU2026

``NIZAMOGLU2026`` holds the settings of the publication's analyses, as
:ref:`reproducing_publication` uses them.

Each detector has a module-level :class:`DetectorConfig` preset:
``OPENFACE2_CONFIG``, ``OPENFACE3_CONFIG``, ``PYAFAR_CONFIG``,
``PYFEAT_CONFIG`` and, for :class:`~facet.au_detection.detectors.AFARMatlabDetector`,
``AFAR_MATLAB_CONFIG``. A detector uses a preset as it is. To change a
setting, derive a variant of the preset with :func:`dataclasses.replace`.

Temporal analysis
~~~~~~~~~~~~~~~~~

.. module:: facet.au_detection.temporal

.. autosummary::
   :toctree: generated/

   TemporalAUAnalyzer
   OnsetOffsetResult
   CorrelationResult
   TemporalPattern
   cross_correlation_with_truth
   zero_lag_correlation_with_truth

Landmark analysis
~~~~~~~~~~~~~~~~~

.. module:: facet.au_detection.landmarks

.. autosummary::
   :toctree: generated/

   LandmarkAnalyzer
   inverse_affine_transform
   compute_pose_corrected_displacement
   compute_active_inactive_ratio
   LandmarkRegionAnalyzer
   compute_within_face_displacement
   compute_peak_frame_displacement
   DisplacementResult
   AsymmetryMetrics
   AU_LANDMARK_MAPPING
   FACIAL_REGIONS
   WITHIN_FACE_INDICES

Metrics and detector comparison
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. module:: facet.au_detection.metrics

.. autosummary::
   :toctree: generated/

   DetectorComparison
   AUMetrics
   frame_classification_metrics
   normalize_detector_outputs
   normalize_au_name_for_comparison

BIDS and directory processing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. module:: facet.au_detection.bids_processing

.. autosummary::
   :toctree: generated/

   process_bids_openface
   process_video_directory
   discover_video_files
   generate_directory_output_filename
   create_output_sidecar
   au_results_to_dataframe
   write_au_tsv
   discover_bids_videos
   rescale_intensities
   landmarks_to_dataframe
   landmarks_3d_to_dataframe
   head_pose_to_dataframe
   pose_6dof_to_dataframe
   emotions_to_dataframe
   DETECTOR_VERSIONS
   DETECTOR_PIPELINES

Displacement analysis
~~~~~~~~~~~~~~~~~~~~~

.. module:: facet.au_detection.displacement_analysis

.. autosummary::
   :toctree: generated/

   compute_displacement_matrices
   compute_pairwise_displacement_correlations
   animation_label
   animation_au_ids
   compute_expected_motion_ratio
   compute_expected_motion_ratios
   REGION_LANDMARK_MAPPING
   load_landmarks_3d_from_derivatives

Visualization
~~~~~~~~~~~~~

.. module:: facet.au_detection.visualization

.. autosummary::
   :toctree: generated/

   AUVisualizer

.. _ref_data:

:mod:`facet.data`: Data handling
---------------------------------

.. module:: facet.data

Use these functions to convert a dataset to BIDS, download the publication
stimuli, fetch the publication's reference results, and plot the AU coverage
of a stimulus set.

BIDS integration
~~~~~~~~~~~~~~~~

.. module:: facet.data.bids_converter

.. autosummary::
   :toctree: generated/

   convert_to_bids
   convert_directory_to_bids
   create_bids_project
   BIDSConverter
   is_bids_directory
   parse_filename
   create_bids_filename
   create_dataset_description
   create_participants_file
   create_sidecar_json
   video_frame_rate
   FILENAME_PARSERS

Stimuli downloads
~~~~~~~~~~~~~~~~~

.. module:: facet.data.stimuli

.. autosummary::
   :toctree: generated/

   download_publication_stimuli
   download_record
   ZENODO_RECORD_ID

Reference results of the publication
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. module:: facet.data.reference

.. autosummary::
   :toctree: generated/

   fetch_reference_analysis
   load_reference_matrices
   load_reference_displacements
   convert_reference_to_bids
   reference_entities
   reference_animation
   REFERENCE_REPOSITORY
   REFERENCE_COMMIT

AU coverage figures
~~~~~~~~~~~~~~~~~~~

.. module:: facet.data.au_plots

.. autosummary::
   :toctree: generated/

   plot_au_distribution
   plot_au_frequency_scatter

.. _ref_utils:

:mod:`facet.utils`: Utility functions
--------------------------------------

.. module:: facet.utils

Use these functions and classes to read and write AU results and to process
videos.

I/O utilities
~~~~~~~~~~~~~

.. module:: facet.utils.au_io

.. autosummary::
   :toctree: generated/

   OpenFaceCSVReader
   AFARMatReader
   AUResultWriter
   format_for_path
   SUFFIX_FORMATS
   nan_to_none
   normalize_au_name
   create_au_mat_files
   read_au_matrix
   read_landmark_mapping

Video processing
~~~~~~~~~~~~~~~~

.. module:: facet.utils.video_utils

.. autosummary::
   :toctree: generated/

   VideoFrameExtractor
   VideoWriter
   BatchVideoProcessor
   extract_frames_to_temp
