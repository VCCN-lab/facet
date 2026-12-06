"""Configuration dataclass, per-detector presets, AU tables and the publication preset."""

from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class DetectorConfig:
    """
    Configuration for an AU detector.

    Attributes
    ----------
    model_name : str
        Name of the detector.
    device : {"cuda", "cpu", "mps"}
        Device to run on (default ``"cuda"``).
    batch_size : int
        Batch size, read by py-feat and PyAFAR (default 32).
    intensity_threshold : float
        Intensity above which an AU counts as present, for the detectors
        whose presence is derived from intensity (py-feat, OpenFace 3.0,
        the MATLAB AFAR toolbox). It must lie below the top of the
        detector's intensity scale: these detectors raise ValueError when
        it is at or above :func:`intensity_scale_max` (default 1.0, which
        their presets replace with 0.5).
    num_workers : int
        Data-loading workers, read by py-feat (default 4).
    extra_params : dict
        Detector-specific settings, described with each preset.
    """

    model_name: str
    device: str = "cuda"
    batch_size: int = 32
    intensity_threshold: float = 1.0
    num_workers: int = 4
    extra_params: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Validate the device and batch size.

        Raises
        ------
        ValueError
            If ``device`` is not one of 'cuda', 'cpu' or 'mps', or
            ``batch_size`` is less than 1.
        """
        if self.device not in ["cuda", "cpu", "mps"]:
            raise ValueError(f"Unknown device {self.device!r}; use 'cuda', 'cpu' or 'mps'.")
        if self.batch_size < 1:
            raise ValueError(f"Batch size must be at least 1, got {self.batch_size}.")


# Preset configurations, one per detector. ``dataclasses.replace()``, or the
# ``config_overrides`` parameter of ``process_bids_openface()``, overrides
# individual fields.

# OpenFace 2.x runs the C++ FeatureExtraction binary and reports 18 AUs,
# AU28 with presence only.
OPENFACE2_CONFIG = DetectorConfig(
    model_name="openface2",
    intensity_threshold=1.0,
    extra_params={
        "binary_path": None,  # Path to FeatureExtraction; None searches PATH and common locations
        "output_dir": None,  # Where OpenFace writes and keeps its CSV; None uses a temporary directory per run
        "wild": False,  # Pass -wild, for in-the-wild videos
        "2Dfp": True,  # Pass -2Dfp: 2D landmarks
        "3Dfp": True,  # Pass -3Dfp: 3D landmarks
        "pose": True,  # Pass -pose: head pose
        "aus": True,  # Pass -aus: action units
    },
)

# py-feat is a Python AU detector with configurable models; it reports 17 AUs.
# Its intensities are probabilities in [0, 1], and presence is intensity above
# the threshold, so the threshold lies in [0, 1].
PYFEAT_CONFIG = DetectorConfig(
    model_name="pyfeat",
    intensity_threshold=0.5,
    extra_params={
        "detector": "retinaface",  # Face detection: 'retinaface', 'faceboxes', 'mtcnn', 'img2pose'
        "landmark_model": "mobilefacenet",  # Landmark detection model
        "au_model": "xgb",  # AU model: 'svm', 'xgb', 'rf'
        "emotion_model": "resmasknet",  # Emotion recognition model
        "facepose_model": "img2pose",  # Face pose estimation model
    },
)

# OpenFace 3.0 is a multitask deep learning model reporting 8 of the DISFA AUs.
# Its AU head emits values in [0, 1], and presence is intensity above the
# threshold, so the threshold lies in [0, 1]. It runs on DetectorConfig.device;
# an extra_params "device" entry, such as 'cuda:1', takes precedence over it.
OPENFACE3_CONFIG = DetectorConfig(
    model_name="openface3",
    intensity_threshold=0.5,
    extra_params={
        "weights_path": None,  # Directory holding the weights; None reads /weights
    },
)

# PyAFAR v4 runs TensorFlow/Keras CNNs reporting occurrence for 12 AUs and
# intensity for 5.
# It runs on the GPU when DetectorConfig.device resolves to 'cuda'.
PYAFAR_CONFIG = DetectorConfig(
    model_name="pyafar",
    intensity_threshold=0.5,
    batch_size=100,
    extra_params={
        "max_frames": 1000,  # Frames accumulated before each prediction pass
        "pid": False,  # PyAFAR's person tracker; adds a Person_ID column
    },
)

# AUs for which PyAFAR provides intensity predictions (0-5 scale)
PYAFAR_INTENSITY_AUS = [6, 10, 12, 14, 17]

# Largest intensity each detector reports. OpenFace 2.x uses the FACS 0-5
# scale. PyAFAR's intensity models are 6-class softmax heads read by argmax,
# which gives 0-5 as well. py-feat reports probabilities, and OpenFace 3.0's
# AU head is a cosine between two ReLU-bounded vectors, so both lie in [0, 1].
# The MATLAB AFAR toolbox reports probabilities in [0, 1].
INTENSITY_SCALE_MAX = {
    "openface2": 5.0,
    "openface3": 1.0,
    "pyafar": 5.0,
    "pyfeat": 1.0,
    "afar_matlab": 1.0,
}


def intensity_scale_max(detector_version: str) -> float:
    """Return the largest intensity a detector reports.

    Parameters
    ----------
    detector_version : str
        Detector identifier, such as ``'openface2'``.

    Returns
    -------
    float
        Top of the detector's native intensity scale.

    Raises
    ------
    ValueError
        If no scale is declared for ``detector_version``.
    """
    if detector_version not in INTENSITY_SCALE_MAX:
        raise ValueError(
            f"No intensity scale is declared for detector {detector_version!r}; "
            f"known detectors are {sorted(INTENSITY_SCALE_MAX)}."
        )
    return INTENSITY_SCALE_MAX[detector_version]


def check_intensity_threshold(threshold: float, detector_version: str) -> None:
    """Raise if a presence threshold is at or above a detector's intensity scale maximum.

    Presence derived from intensity is intensity strictly above the
    threshold, so a threshold at or above the top of the scale marks no AU
    present in any frame.

    Parameters
    ----------
    threshold : float
        Intensity above which an AU counts as present.
    detector_version : str
        Detector identifier, such as ``'pyfeat'``.

    Raises
    ------
    ValueError
        If ``threshold`` is at or above ``intensity_scale_max(detector_version)``;
        the message names the threshold and the maximum. Also if no scale is
        declared for ``detector_version``.
    """
    maximum = intensity_scale_max(detector_version)
    if threshold >= maximum:
        raise ValueError(
            f"intensity_threshold={threshold} is at or above {maximum}, the top of the {detector_version!r} "
            f"intensity scale, so no AU would count as present. Pass a threshold below {maximum}."
        )


# The MATLAB AFAR toolbox, run through the MATLAB Engine API for Python.
# Its AU outputs are probabilities in [0, 1], and presence is intensity above
# the threshold, so the threshold lies in [0, 1].
AFAR_MATLAB_CONFIG = DetectorConfig(
    model_name="afar_matlab",
    intensity_threshold=0.5,
    batch_size=64,
    extra_params={
        "toolbox_path": None,  # Path to AFARtoolbox directory
        "output_dir": None,  # Where to save AFAR output .mat files
        "run_zface": True,  # Run Z-Face module
        "run_feta": True,  # Run FETA module
        "run_au": True,  # Run AU detection module
        "zface_parallel": True,  # Run Z-Face in parallel
        "feta_parallel": True,  # Run FETA in parallel
        "save_zface_video": False,  # Save Z-Face annotated video
        "de_identify": False,  # Apply de-identification
        "verbose": True,  # Print the toolbox's progress
    },
)

# FACS name of each AU ID
AU_NAMES = {
    1: "Inner Brow Raiser",
    2: "Outer Brow Raiser",
    4: "Brow Lowerer",
    5: "Upper Lid Raiser",
    6: "Cheek Raiser",
    7: "Lid Tightener",
    9: "Nose Wrinkler",
    10: "Upper Lip Raiser",
    12: "Lip Corner Puller",
    14: "Dimpler",
    15: "Lip Corner Depressor",
    17: "Chin Raiser",
    20: "Lip Stretcher",
    23: "Lip Tightener",
    24: "Lip Pressor",
    25: "Lips Part",
    26: "Jaw Drop",
    27: "Mouth Stretch",
    28: "Lip Suck",
    43: "Eyes Closed",
    45: "Blink",
}

# AU IDs each detector reports, and those coded in BP4D and DISFA
STANDARD_AU_SETS = {
    "openface": [1, 2, 4, 5, 6, 7, 9, 10, 12, 14, 15, 17, 20, 23, 25, 26, 45],
    "openface2": [1, 2, 4, 5, 6, 7, 9, 10, 12, 14, 15, 17, 20, 23, 25, 26, 28, 45],
    "openface3": [1, 2, 4, 6, 9, 12, 25, 26],  # 8 DISFA AUs, in the output order of OpenFace 3.0's demo2.py
    "pyfeat": [1, 2, 4, 5, 6, 7, 9, 10, 12, 14, 15, 17, 20, 23, 25, 26, 28],  # py-feat detects 17 AUs
    "pyafar": [1, 2, 4, 6, 7, 10, 12, 14, 15, 17, 23, 24],  # PyAFAR v4 adult model (BP4D+ trained)
    "afar_matlab": [1, 2, 4, 6, 7, 10, 12, 14, 15, 17, 23, 24],
    "bp4d": [1, 2, 4, 6, 7, 10, 12, 14, 15, 17, 23, 24],
    "disfa": [1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26],
}

# 0-based point indices of each face region in OpenFace's 68-point landmark model
LANDMARK_REGIONS = {
    "eyebrows": list(range(17, 27)),  # Points 17-26 (10 landmarks)
    "eyes": list(range(36, 48)),  # Points 36-47 (12 landmarks)
    "nose": list(range(27, 36)),  # Points 27-35 (9 landmarks)
    "mouth": list(range(48, 68)),  # Points 48-67 (20 landmarks)
    "jaw": list(range(0, 17)),  # Points 0-16 (17 landmarks)
    "all": list(range(0, 68)),  # All 68 landmarks
}

# Frames times landmarks above which device='auto' in
# facet.au_detection.landmarks looks for a GPU
DEVICE_AUTO_SELECT_THRESHOLD = 10000

# Settings of the analyses in Nizamoğlu, Herholz & Dobs (2026), doi 10.31234/osf.io/jpa6v_v2:
# - truth_threshold, prediction_threshold: a rig value or a detector output on 0-1
#   above which a cell counts as active, for both the ground truth and the prediction
# - aus: the 11 AUs the avatars animate, in the column order of the study's matrices
# - landmark_mapping: the map of compute_expected_motion_ratio, the study's region map
# - avatars, animations: the order of the avatars and animations in the paper's figures
NIZAMOGLU2026 = {
    "truth_threshold": 0.2,
    "prediction_threshold": 0.2,
    "aus": [1, 2, 4, 6, 7, 10, 12, 14, 15, 17, 23],
    "landmark_mapping": "region",
    "avatars": ["Ada", "Pia", "Cooper", "Garry"],
    "animations": [
        "AU01",
        "AU02",
        "AU04",
        "AU06",
        "AU07",
        "AU10",
        "AU12",
        "AU14",
        "AU15",
        "AU17",
        "AU23",
        "browsAll",
        "browsAU10",
        "browsAU12",
        "browsAU14",
        "browsAU15",
        "browsAU17",
        "browsAU23",
    ],
}
