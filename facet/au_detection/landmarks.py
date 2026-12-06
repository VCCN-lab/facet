"""
Facial landmark displacement analysis for Action Units.

Removes rigid head motion from 3D landmarks, measures landmark displacement
from a reference frame, and relates the displacement of each AU's landmarks
to the AU's activation.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional
import numpy as np
import warnings

from .detectors import AUResult
from .config import DEVICE_AUTO_SELECT_THRESHOLD, LANDMARK_REGIONS

import importlib.util

# Check for GPU libraries
_TORCH_SPEC = importlib.util.find_spec("torch")
_CUPY_SPEC = importlib.util.find_spec("cupy")


def inverse_affine_transform(
    landmarks_3d: np.ndarray, rotation: np.ndarray, translation: np.ndarray, device: str = "auto"
) -> np.ndarray:
    """
    Apply inverse affine transformation to correct landmarks for head pose.

    Implements the rigid inverse affine transformation from
    ``matlab/rigid_inverse_affine_transformation.m`` in the study's analysis
    code, https://github.com/VCCN-lab/AU_detection_MH_project. The
    transformation removes head rotation and translation and returns
    pose-normalized landmark coordinates. The rotation is built from the
    Euler angles as OpenFace builds it from its head pose,
    ``R = Rx @ Ry @ Rz``, and each frame's landmarks ``x`` map to
    ``R.T @ (x - t)``.

    Parameters
    ----------
    landmarks_3d : np.ndarray
        3D landmarks as array of shape (n_frames, n_landmarks, 3) or (n_landmarks, 3).
    rotation : np.ndarray
        Head rotation angles (Rx, Ry, Rz) in radians, shape (n_frames, 3) or (3,).
    translation : np.ndarray
        Head translation (Tx, Ty, Tz), shape (n_frames, 3) or (3,).
    device : str
        Computation device:

        - ``'auto'``: when frames times landmarks exceeds 10,000, PyTorch
          on the GPU if PyTorch is installed and CUDA is available, and CuPy
          if PyTorch is not installed and CuPy is; NumPy in every other case
        - ``'cpu'``: NumPy
        - ``'cuda'``: PyTorch, on the GPU when CUDA is available and on the
          CPU otherwise
        - ``'cupy'``: CuPy

    Returns
    -------
    np.ndarray
        Pose-corrected landmarks with same shape as input.

    Raises
    ------
    ValueError
        If ``device`` is not one of the values above.

    Warns
    -----
    UserWarning
        When ``'cuda'`` or ``'cupy'`` is requested and PyTorch or CuPy is not
        installed; the computation then runs on NumPy. When ``'cuda'`` is
        requested and PyTorch is installed but no CUDA device is available;
        PyTorch then computes on the CPU.
    """
    landmarks_3d = np.asarray(landmarks_3d)
    rotation = np.asarray(rotation)
    translation = np.asarray(translation)

    # Add a frame axis to a single frame
    single_frame = landmarks_3d.ndim == 2
    if single_frame:
        landmarks_3d = landmarks_3d[np.newaxis, ...]
        rotation = rotation[np.newaxis, ...] if rotation.ndim == 1 else rotation
        translation = translation[np.newaxis, ...] if translation.ndim == 1 else translation

    n_frames, n_landmarks, _ = landmarks_3d.shape

    if device == "auto":
        total_size = n_frames * n_landmarks
        if total_size > DEVICE_AUTO_SELECT_THRESHOLD:
            if _TORCH_SPEC is not None:
                import torch

                device = "cuda" if torch.cuda.is_available() else "cpu"
            elif _CUPY_SPEC is not None:
                device = "cupy"
            else:
                device = "cpu"
        else:
            device = "cpu"

    if device == "cpu":
        corrected = _inverse_affine_cpu(landmarks_3d, rotation, translation)
    elif device == "cuda":
        if _TORCH_SPEC is None:
            warnings.warn("PyTorch is not installed; NumPy computes the inverse affine transform on the CPU.")
            corrected = _inverse_affine_cpu(landmarks_3d, rotation, translation)
        else:
            corrected = _inverse_affine_torch(landmarks_3d, rotation, translation)
    elif device == "cupy":
        if _CUPY_SPEC is None:
            warnings.warn("CuPy is not installed; NumPy computes the inverse affine transform on the CPU.")
            corrected = _inverse_affine_cpu(landmarks_3d, rotation, translation)
        else:
            corrected = _inverse_affine_cupy(landmarks_3d, rotation, translation)
    else:
        raise ValueError(f"Unknown device {device!r}; expected 'auto', 'cpu', 'cuda' or 'cupy'.")

    # Drop the frame axis added to a single frame
    if single_frame:
        return corrected[0]
    return corrected


def _inverse_affine_cpu(landmarks: np.ndarray, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Remove rigid head motion from 3D landmarks using NumPy (CPU).

    Constructs per-frame rotation matrices from Euler angles in OpenFace's
    XYZ convention (Rx @ Ry @ Rz), then applies the inverse
    rigid transformation: first undo translation, then undo rotation
    via the transposed rotation matrix (R^T = R^-1 for orthogonal R).

    Parameters
    ----------
    landmarks : np.ndarray
        3D landmarks (n_frames, n_landmarks, 3).
    rotation : np.ndarray
        Euler angles (Rx, Ry, Rz) in radians (n_frames, 3).
    translation : np.ndarray
        Translation vectors (Tx, Ty, Tz) (n_frames, 3).

    Returns
    -------
    np.ndarray
        Pose-corrected landmarks (n_frames, n_landmarks, 3).
    """
    n_frames, n_landmarks, _ = landmarks.shape
    corrected = np.zeros_like(landmarks)

    for frame_idx in range(n_frames):
        theta = rotation[frame_idx, 0]  # Rx - pitch (rotation around X)
        phi = rotation[frame_idx, 1]  # Ry - yaw (rotation around Y)
        psi = rotation[frame_idx, 2]  # Rz - roll (rotation around Z)

        # Elementary rotation matrices (right-hand rule)
        Rx = np.array([[1, 0, 0], [0, np.cos(theta), -np.sin(theta)], [0, np.sin(theta), np.cos(theta)]])

        Ry = np.array([[np.cos(phi), 0, np.sin(phi)], [0, 1, 0], [-np.sin(phi), 0, np.cos(phi)]])

        Rz = np.array([[np.cos(psi), -np.sin(psi), 0], [np.sin(psi), np.cos(psi), 0], [0, 0, 1]])

        # Composite rotation: OpenFace's XYZ convention, as in its Euler2RotationMatrix
        R = Rx @ Ry @ Rz

        # Rotation matrices are orthogonal, so R^-1 = R^T
        R_inv = R.T

        t = translation[frame_idx]

        for landmark_idx in range(n_landmarks):
            marker = landmarks[frame_idx, landmark_idx]
            # Inverse affine: first undo translation, then undo rotation
            translated = marker - t
            corrected[frame_idx, landmark_idx] = R_inv @ translated

    return corrected


def _stack_matrices(rows: list) -> np.ndarray:
    """Stack per-frame matrix entries into one matrix per frame.

    Parameters
    ----------
    rows : list of list of np.ndarray
        Three rows of three entries, each entry holding one value per frame.

    Returns
    -------
    np.ndarray
        Matrices (n_frames, 3, 3).
    """
    return np.stack([np.stack(row, axis=-1) for row in rows], axis=-2)


def _rotation_matrices(rotation: np.ndarray) -> np.ndarray:
    """Build the per-frame rotation matrices of the inverse affine transform.

    Uses OpenFace's XYZ convention (Rx @ Ry @ Rz) of
    ``_inverse_affine_cpu``, in float64.

    Parameters
    ----------
    rotation : np.ndarray
        Euler angles (Rx, Ry, Rz) in radians (n_frames, 3).

    Returns
    -------
    np.ndarray
        Rotation matrices (n_frames, 3, 3).
    """
    rotation = np.asarray(rotation, dtype=np.float64)
    cos, sin = np.cos(rotation), np.sin(rotation)
    ones, zeros = np.ones(len(rotation)), np.zeros(len(rotation))

    rx = _stack_matrices([[ones, zeros, zeros], [zeros, cos[:, 0], -sin[:, 0]], [zeros, sin[:, 0], cos[:, 0]]])
    ry = _stack_matrices([[cos[:, 1], zeros, sin[:, 1]], [zeros, ones, zeros], [-sin[:, 1], zeros, cos[:, 1]]])
    rz = _stack_matrices([[cos[:, 2], -sin[:, 2], zeros], [sin[:, 2], cos[:, 2], zeros], [zeros, zeros, ones]])
    return rx @ ry @ rz


def _inverse_affine_torch(landmarks: np.ndarray, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Remove rigid head motion from 3D landmarks using PyTorch.

    Same inverse transformation, in OpenFace's XYZ convention, as the CPU version, in
    float64. Runs on the GPU when CUDA is available and on the CPU
    otherwise; all landmarks of all frames are transformed in one batched
    matrix multiply.

    Parameters
    ----------
    landmarks : np.ndarray
        3D landmarks (n_frames, n_landmarks, 3).
    rotation : np.ndarray
        Euler angles (Rx, Ry, Rz) in radians (n_frames, 3).
    translation : np.ndarray
        Translation vectors (Tx, Ty, Tz) (n_frames, 3).

    Returns
    -------
    np.ndarray
        Pose-corrected landmarks (n_frames, n_landmarks, 3), float64.

    Warns
    -----
    UserWarning
        If no CUDA device is available, saying the computation runs on the
        CPU.
    """
    import torch

    if not torch.cuda.is_available():
        warnings.warn(
            "CUDA is not available; PyTorch computes the inverse affine transform on the CPU.", UserWarning
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    landmarks_t, rotation_t, translation_t = (
        torch.as_tensor(np.asarray(array, dtype=np.float64), device=device)
        for array in (landmarks, _rotation_matrices(rotation), translation)
    )

    # Per frame, (R^-1 @ (L - t)^T)^T = (L - t) @ R, since R^-1 = R^T
    corrected_t = torch.matmul(landmarks_t - translation_t[:, None, :], rotation_t)
    return corrected_t.cpu().numpy()


def _inverse_affine_cupy(landmarks: np.ndarray, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Remove rigid head motion from 3D landmarks using CuPy (GPU).

    Applies the inverse transformation of the CPU version, in OpenFace's XYZ convention, to
    CuPy arrays on the GPU.

    Parameters
    ----------
    landmarks : np.ndarray
        3D landmarks (n_frames, n_landmarks, 3).
    rotation : np.ndarray
        Euler angles (Rx, Ry, Rz) in radians (n_frames, 3).
    translation : np.ndarray
        Translation vectors (Tx, Ty, Tz) (n_frames, 3).

    Returns
    -------
    np.ndarray
        Pose-corrected landmarks (n_frames, n_landmarks, 3).
    """
    import cupy as cp

    landmarks_c = cp.asarray(landmarks)
    rotation_c = cp.asarray(rotation)
    translation_c = cp.asarray(translation)

    n_frames, n_landmarks, _ = landmarks.shape
    corrected_c = cp.zeros_like(landmarks_c)

    for frame_idx in range(n_frames):
        theta = rotation_c[frame_idx, 0]  # pitch
        phi = rotation_c[frame_idx, 1]  # yaw
        psi = rotation_c[frame_idx, 2]  # roll

        # Elementary rotation matrices (same convention as CPU version)
        Rx = cp.array([[1, 0, 0], [0, cp.cos(theta), -cp.sin(theta)], [0, cp.sin(theta), cp.cos(theta)]])

        Ry = cp.array([[cp.cos(phi), 0, cp.sin(phi)], [0, 1, 0], [-cp.sin(phi), 0, cp.cos(phi)]])

        Rz = cp.array([[cp.cos(psi), -cp.sin(psi), 0], [cp.sin(psi), cp.cos(psi), 0], [0, 0, 1]])

        R = Rx @ Ry @ Rz
        R_inv = R.T
        t = translation_c[frame_idx]

        # Transform all landmarks of the frame in one matrix product
        markers = landmarks_c[frame_idx]
        translated = markers - t
        corrected_c[frame_idx] = (R_inv @ translated.T).T

    return cp.asnumpy(corrected_c)


def _check_reference_frame(reference_frame: int, n_frames: int) -> None:
    """Check that a reference frame index lies inside the sequence.

    Parameters
    ----------
    reference_frame : int
        Frame index used as the origin of every displacement.
    n_frames : int
        Number of frames in the sequence.

    Raises
    ------
    ValueError
        If ``reference_frame`` is negative or not below ``n_frames``,
        naming it and the frame count.
    """
    if reference_frame < 0 or reference_frame >= n_frames:
        raise ValueError(
            f"reference_frame {reference_frame} lies outside the {n_frames} frames of the "
            f"sequence; it must be from 0 to {n_frames - 1}."
        )


def _within_face_reference(corrected: np.ndarray, reference_frame: int) -> np.ndarray:
    """Return the pose-corrected landmarks of the reference frame.

    Parameters
    ----------
    corrected : np.ndarray
        Pose-corrected landmarks (n_frames, n_landmarks, 3), NaN in a lost
        frame.
    reference_frame : int
        Frame index used as the origin of every displacement.

    Returns
    -------
    np.ndarray
        Landmarks of the reference frame (n_landmarks, 3).

    Raises
    ------
    ValueError
        If ``reference_frame`` lies outside the sequence, or if its
        landmarks or head pose hold NaN, naming the frame.
    """
    _check_reference_frame(reference_frame, len(corrected))
    reference = corrected[reference_frame]
    if np.isnan(reference).any():
        raise ValueError(
            f"The reference frame {reference_frame} has NaN landmarks or head pose, so there is "
            f"no position to measure displacement from."
        )
    return reference


def _scale_by_reported_mean(displacements: np.ndarray) -> np.ndarray:
    """Divide a displacement matrix by its mean over the entries that hold a value.

    Parameters
    ----------
    displacements : np.ndarray
        Displacement matrix, NaN in a lost frame, with at least one value.

    Returns
    -------
    np.ndarray
        The matrix divided by its NaN-ignoring mean, NaN where the input is
        NaN. A matrix whose values are all 0 is returned unchanged.
    """
    reported_mean = np.nanmean(displacements)
    if reported_mean > 0:
        return displacements / reported_mean
    return displacements


def compute_pose_corrected_displacement(
    landmarks_3d: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    reference_frame: int = 0,
    device: str = "auto",
) -> np.ndarray:
    """
    Compute landmark displacement after correcting for head pose.

    Returns the Euclidean distance of each landmark from its position in the
    reference frame, after the head pose is removed.

    Parameters
    ----------
    landmarks_3d : np.ndarray
        3D landmarks (n_frames, n_landmarks, 3).
    rotation : np.ndarray
        Rotation angles in radians (n_frames, 3).
    translation : np.ndarray
        Translation vectors (n_frames, 3).
    reference_frame : int
        Index of the reference frame, usually a neutral pose.
    device : str
        Computation device, as in :func:`inverse_affine_transform`.

    Returns
    -------
    np.ndarray
        Displacement magnitude for each landmark and frame (n_frames, n_landmarks).

    Raises
    ------
    ValueError
        If ``reference_frame`` lies outside the sequence, naming it.
    """
    corrected = inverse_affine_transform(landmarks_3d, rotation, translation, device=device)
    _check_reference_frame(reference_frame, len(corrected))
    reference = corrected[reference_frame]

    # Euclidean distance from the reference frame
    n_frames, n_landmarks, _ = corrected.shape
    displacements = np.zeros((n_frames, n_landmarks))

    for frame_idx in range(n_frames):
        for landmark_idx in range(n_landmarks):
            diff = corrected[frame_idx, landmark_idx] - reference[landmark_idx]
            displacements[frame_idx, landmark_idx] = np.sqrt(np.sum(diff**2))

    return displacements


# Within-face landmark indices (68-point model, excluding jaw outline 0-16)
WITHIN_FACE_INDICES = list(range(17, 68))  # 51 landmarks


def compute_within_face_displacement(
    landmarks_3d: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    reference_frame: int = 0,
    mean_scale: bool = True,
    device: str = "auto",
) -> np.ndarray:
    """
    Compute displacement matrix for within-face landmarks after rigid motion correction.

    The computation runs in four steps:

    1. Select the 51 within-face landmarks, indices 17-67, which leave out
       the jaw outline.
    2. Remove rigid head motion with the inverse affine transformation.
    3. Compute the Euclidean displacement from the reference (neutral) frame.
    4. With ``mean_scale``, divide the displacement matrix by its mean
       over the entries that hold a value, ``raw / nanmean(raw)``. The
       scaled matrix is non-negative with a mean of 1 over those entries,
       and Pearson correlations across subjects are unchanged. A matrix of
       zeros stays zero.

    A frame with NaN landmarks or head pose, such as a frame in which the
    detector lost the face, is NaN in the returned matrix.

    Parameters
    ----------
    landmarks_3d : np.ndarray
        3D landmarks of the full 68-point set (n_frames, 68, 3).
    rotation : np.ndarray
        Head rotation angles Rx, Ry, Rz in radians (n_frames, 3).
    translation : np.ndarray
        Head translation Tx, Ty, Tz (n_frames, 3).
    reference_frame : int
        Index of the neutral reference frame (default 0). Its landmarks and
        head pose must hold values.
    mean_scale : bool
        Whether to divide the displacement matrix by its mean over the
        entries that hold a value.
    device : str
        Computation device, as in :func:`inverse_affine_transform`.

    Returns
    -------
    np.ndarray
        Displacement matrix (n_frames, 51): the Euclidean distance of each
        landmark from the reference frame, NaN in a lost frame.

    Raises
    ------
    ValueError
        If ``reference_frame`` lies outside the sequence, or if its
        landmarks or head pose hold NaN, naming the frame.
    """
    # Step 1: Select within-face landmarks
    within_face = landmarks_3d[:, WITHIN_FACE_INDICES, :]

    # Step 2: Inverse affine transformation (rigid motion correction)
    corrected = inverse_affine_transform(within_face, rotation, translation, device=device)

    # Step 3: Euclidean displacement from reference frame
    reference = _within_face_reference(corrected, reference_frame)
    diff = corrected - reference[np.newaxis, :, :]
    displacements = np.linalg.norm(diff, axis=-1)

    # Step 4: Mean-scale the output displacement matrix
    if mean_scale:
        displacements = _scale_by_reported_mean(displacements)

    return displacements


# AU-Landmark mapping based on FACS (Facial Action Coding System).
# Maps each AU ID to the 68-point landmark indices whose movement is
# most diagnostic of that AU's activation. Indices follow the iBUG
# 68-point convention used by OpenFace and dlib:
#   0-16: jaw, 17-21: left brow, 22-26: right brow, 27-35: nose,
#   36-41: left eye, 42-47: right eye, 48-67: mouth.
#
# The mapping is a qualitative approximation on the 68-point landmark
# model. It does not capture the depth and texture changes of a real
# face.
AU_LANDMARK_MAPPING = {
    1: [20, 21, 22, 23],  # Inner Brow Raiser
    2: [17, 18, 25, 26],  # Outer Brow Raiser
    4: list(range(17, 27)),  # Brow Lowerer (both brows)
    5: [36, 37, 38, 39, 42, 43, 44, 45],  # Upper Lid Raiser
    6: [40, 41, 46, 47],  # Cheek Raiser
    7: [36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47],  # Lid Tightener
    9: [27, 28, 29, 30, 31, 32, 33, 34, 35],  # Nose Wrinkler
    10: [49, 50, 51, 52, 53, 60, 61, 62, 63, 64],  # Upper Lip Raiser
    12: [48, 49, 59, 53, 54, 55],  # Lip Corner Puller
    14: [48, 54],  # Dimpler
    15: [48, 54],  # Lip Corner Depressor
    17: [7, 8, 9, 56, 57, 58],  # Chin Raiser
    20: list(range(48, 68)),  # Lip Stretcher
    23: list(range(48, 68)),  # Lip Tightener
    24: [49, 50, 51, 52, 53, 55, 56, 57, 58, 59],  # Lip Pressor
    25: [55, 56, 57, 58, 59, 60, 64, 65, 66, 67],  # Lips Part
    26: [5, 6, 7, 8, 9, 10, 11, 55, 56, 57, 58, 59, 60, 64, 65, 66, 67],  # Jaw Drop
}

# Facial regions for regional analysis.
# Eye/brow naming follows 3rd-person (observer) view convention,
# matching the OpenFace 68-point model. From the subject's own
# perspective (1st-person view), left and right are swapped.
FACIAL_REGIONS = {
    "left_eyebrow": list(range(17, 22)),
    "right_eyebrow": list(range(22, 27)),
    "left_eye": list(range(36, 42)),  # 3rd-view; 1st-view: right eye
    "right_eye": list(range(42, 48)),  # 3rd-view; 1st-view: left eye
    "nose": list(range(27, 36)),
    "upper_lip": list(range(49, 54)) + list(range(61, 64)),
    "lower_lip": list(range(54, 61)) + [48, 65, 66, 67],
    "lip_corner": [48, 54, 60, 64],
    "jaw": list(range(0, 17)),
}


# Mirror counterpart of each brow and eye landmark in the 68-point model. The
# two brows are numbered in opposite directions, as are the outer corners of
# the eyes, so index order does not pair a point with its mirror image.
MIRROR_LANDMARKS_68 = {
    **{17 + k: 26 - k for k in range(5)},
    36: 45,
    37: 44,
    38: 43,
    39: 42,
    40: 47,
    41: 46,
}


def _au_landmarks(au_id: int) -> List[int]:
    """
    Return the landmark indices of ``au_id`` from :data:`AU_LANDMARK_MAPPING`, as a new list.

    Parameters
    ----------
    au_id : int
        AU identifier.

    Returns
    -------
    list of int
        Indices of the AU's landmarks in the 68-point set.

    Raises
    ------
    ValueError
        If ``au_id`` has no landmark mapping.
    """
    if au_id not in AU_LANDMARK_MAPPING:
        raise ValueError(f"AU{au_id} has no landmark mapping. Mapped AUs are {sorted(AU_LANDMARK_MAPPING)}.")
    return list(AU_LANDMARK_MAPPING[au_id])


def _mirrored_distance(landmarks: np.ndarray, indices: List[int], midline_x: float) -> float:
    """Average the distance between landmarks and the mirror images of their counterparts.

    Parameters
    ----------
    landmarks : np.ndarray
        Landmark array (68, 2).
    indices : list of int
        Landmarks on one side, each a key of :data:`MIRROR_LANDMARKS_68`.
    midline_x : float
        x-coordinate of the vertical midline.

    Returns
    -------
    float
        Mean distance; 0 for a face symmetric about the midline.
    """
    counterparts = landmarks[[MIRROR_LANDMARKS_68[index] for index in indices]].copy()
    counterparts[:, 0] = 2 * midline_x - counterparts[:, 0]
    return float(np.mean(np.linalg.norm(landmarks[indices] - counterparts, axis=1)))


@dataclass
class DisplacementResult:
    """
    Result of landmark displacement analysis.

    Attributes
    ----------
    displacement_vectors : np.ndarray
        Displacement vectors (n_frames, n_landmarks, 2).
    magnitude : np.ndarray
        Displacement magnitude per landmark (n_frames, n_landmarks).
    direction : np.ndarray
        Displacement direction in radians (n_frames, n_landmarks).
    velocity : np.ndarray
        Per-frame rate of change of ``magnitude`` (n_frames, n_landmarks).
    acceleration : np.ndarray
        Per-frame rate of change of ``velocity`` (n_frames, n_landmarks).
    au_region_summary : Dict[int, Dict[str, float]]
        Summary statistics per AU region.
    """

    displacement_vectors: np.ndarray = field(default_factory=lambda: np.array([]))
    magnitude: np.ndarray = field(default_factory=lambda: np.array([]))
    direction: np.ndarray = field(default_factory=lambda: np.array([]))
    velocity: np.ndarray = field(default_factory=lambda: np.array([]))
    acceleration: np.ndarray = field(default_factory=lambda: np.array([]))
    au_region_summary: Dict[int, Dict[str, float]] = field(default_factory=dict)


@dataclass
class AsymmetryMetrics:
    """
    Facial asymmetry metrics.

    Attributes
    ----------
    left_right_asymmetry : float
        Overall left-right asymmetry score.
    region_asymmetries : Dict[str, float]
        Asymmetry per region.
    asymmetric_aus : List[int]
        Always empty; no analysis fills it.
    """

    left_right_asymmetry: float = 0.0
    region_asymmetries: Dict[str, float] = field(default_factory=dict)
    asymmetric_aus: List[int] = field(default_factory=list)


def _landmark_shape(results: List[AUResult]) -> tuple:
    """Return the shape of the first landmarks in ``results``.

    Parameters
    ----------
    results : list of AUResult
        Per-frame results.

    Returns
    -------
    tuple
        ``(n_landmarks, n_dims)`` of the first result that has landmarks.

    Raises
    ------
    ValueError
        If no result has landmarks.
    """
    for result in results:
        if result.landmarks is not None:
            return np.shape(result.landmarks)
    raise ValueError("No landmarks to extract: the results carry no landmarks.")


def _reference_landmarks(landmarks_seq: np.ndarray, reference_frame: int) -> np.ndarray:
    """Return the landmarks of ``reference_frame``, the origin of every displacement.

    Parameters
    ----------
    landmarks_seq : np.ndarray
        Landmarks of every frame, NaN where a frame has none.
    reference_frame : int
        Frame index.

    Returns
    -------
    np.ndarray
        The reference frame's landmarks.

    Raises
    ------
    ValueError
        If ``reference_frame`` lies outside the sequence, naming it, or if
        the reference frame has no landmarks.
    """
    _check_reference_frame(reference_frame, len(landmarks_seq))
    reference = landmarks_seq[reference_frame]
    if np.isnan(reference).all():
        raise ValueError(f"The reference frame {reference_frame} has no landmarks to measure displacement from.")
    return reference


def _reported_au_values(results: List[AUResult], au_id: int, use_intensity: bool) -> np.ndarray:
    """Read one AU's per-frame values, NaN in a frame that does not report it.

    Parameters
    ----------
    results : List[AUResult]
        Per-frame results.
    au_id : int
        AU identifier.
    use_intensity : bool
        Read intensity if True, presence if False.

    Returns
    -------
    np.ndarray
        One float per frame.

    Raises
    ------
    ValueError
        If no frame reports a value for the AU.
    """
    kind = "intensity" if use_intensity else "presence"
    values = np.array([getattr(r, f"au_{kind}").get(au_id, np.nan) for r in results], dtype=float)
    if np.isnan(values).all():
        raise ValueError(f"No frame reports {kind} for AU {au_id}, so it cannot be correlated with displacement.")
    return values


def _check_correlation_frames(au_values: np.ndarray, displacement: np.ndarray, au_id: int) -> None:
    """Raise unless two complete series admit a defined Pearson correlation.

    Parameters
    ----------
    au_values : np.ndarray
        AU values of the frames that report both series.
    displacement : np.ndarray
        Displacement of the same frames.
    au_id : int
        AU identifier, used in the error messages.

    Raises
    ------
    ValueError
        If fewer than three frames are given, or if either series has no
        variance.
    """
    n_frames = len(au_values)
    if n_frames < 3:
        raise ValueError(
            f"The correlation with AU{au_id} needs at least 3 frames that report both the AU and "
            f"landmarks, got {n_frames}."
        )
    if au_values.std() == 0 or displacement.std() == 0:
        raise ValueError(
            f"The correlation with AU{au_id} is undefined: "
            f"{'the AU sequence' if au_values.std() == 0 else 'the displacement series'} "
            f"has no variance across the {n_frames} frames."
        )


class LandmarkAnalyzer:
    """
    Analyzer for facial landmark displacements and their relationship to AUs.
    """

    def __init__(self, reference_frame: int = 0):
        """
        Initialize the landmark analyzer.

        Parameters
        ----------
        reference_frame : int
            Frame index to use as reference (0 = first frame).
        """
        self.reference_frame = reference_frame

    def extract_landmarks(self, results: List[AUResult], fill_missing: bool = False) -> np.ndarray:
        """
        Extract landmark sequences from results.

        Parameters
        ----------
        results : List[AUResult]
            Per-frame detection results.
        fill_missing : bool
            Carry the previous frame's landmarks forward when a frame has
            none. No interpolation is performed. Default is False, which
            leaves such a frame NaN. A frame with no earlier frame to copy is
            NaN either way.

        Returns
        -------
        np.ndarray
            Array of landmarks (n_frames, n_landmarks, n_dims), one row per
            result, shaped like the landmarks the results carry.

        Raises
        ------
        ValueError
            If no result has landmarks.
        """
        gap = np.full(_landmark_shape(results), np.nan)
        landmarks_list = []
        for result in results:
            if result.landmarks is not None:
                landmarks_list.append(np.asarray(result.landmarks, dtype=float))
            elif fill_missing and landmarks_list:
                landmarks_list.append(landmarks_list[-1])
            else:
                landmarks_list.append(gap)
        return np.stack(landmarks_list)

    def compute_displacement(self, landmarks_t0: np.ndarray, landmarks_t1: np.ndarray) -> np.ndarray:
        """
        Compute displacement between two landmark sets.

        Parameters
        ----------
        landmarks_t0 : np.ndarray
            Reference landmarks (n_landmarks, 2).
        landmarks_t1 : np.ndarray
            Current landmarks (n_landmarks, 2).

        Returns
        -------
        np.ndarray
            Displacement vectors (n_landmarks, 2).
        """
        return landmarks_t1 - landmarks_t0

    def displacement_magnitude(self, displacements: np.ndarray) -> np.ndarray:
        """
        Compute magnitude of displacement vectors.

        Parameters
        ----------
        displacements : np.ndarray
            Displacement vectors (..., n_landmarks, 2).

        Returns
        -------
        np.ndarray
            Magnitude array (..., n_landmarks).
        """
        return np.linalg.norm(displacements, axis=-1)

    def displacement_direction(self, displacements: np.ndarray) -> np.ndarray:
        """
        Compute direction of displacement vectors in radians.

        Parameters
        ----------
        displacements : np.ndarray
            Displacement vectors (..., n_landmarks, 2).

        Returns
        -------
        np.ndarray
            Direction array in radians (..., n_landmarks).
        """
        return np.arctan2(displacements[..., 1], displacements[..., 0])

    def compute_au_displacement(
        self, results: List[AUResult], au_id: int, reference_frame: Optional[int] = None
    ) -> DisplacementResult:
        """
        Compute displacement for landmarks associated with a specific AU.

        Parameters
        ----------
        results : List[AUResult]
            Per-frame detection results.
        au_id : int
            AU identifier.
        reference_frame : Optional[int]
            Reference frame index. None uses ``self.reference_frame``.

        Returns
        -------
        DisplacementResult
            Displacement of every landmark, with the summary of the AU's
            landmarks in ``au_region_summary``.

        Raises
        ------
        ValueError
            If ``au_id`` has no landmark mapping, if no result has landmarks,
            if ``results`` holds fewer than 2 frames, naming the count, if
            the reference frame lies outside the sequence, naming it, or if
            the reference frame has no landmarks.
        """
        au_landmarks = _au_landmarks(au_id)
        if reference_frame is None:
            reference_frame = self.reference_frame

        landmarks_seq = self.extract_landmarks(results)
        if len(landmarks_seq) < 2:
            raise ValueError(
                f"AU displacement needs at least 2 frames to compute velocity and acceleration, "
                f"got {len(landmarks_seq)} frame(s)."
            )
        ref_landmarks = _reference_landmarks(landmarks_seq, reference_frame)

        displacement_vectors = landmarks_seq - ref_landmarks[np.newaxis, :, :]
        magnitude = self.displacement_magnitude(displacement_vectors)
        direction = self.displacement_direction(displacement_vectors)
        velocity = np.gradient(magnitude, axis=0)
        acceleration = np.gradient(velocity, axis=0)

        # Frames without landmarks are NaN and left out of the summary.
        au_magnitudes = magnitude[:, au_landmarks]
        au_region_summary = {
            "mean_displacement": float(np.nanmean(au_magnitudes)),
            "max_displacement": float(np.nanmax(au_magnitudes)),
            "std_displacement": float(np.nanstd(au_magnitudes)),
            "mean_velocity": float(np.nanmean(velocity[:, au_landmarks])),
            "max_velocity": float(np.nanmax(np.abs(velocity[:, au_landmarks]))),
        }

        return DisplacementResult(
            displacement_vectors=displacement_vectors,
            magnitude=magnitude,
            direction=direction,
            velocity=velocity,
            acceleration=acceleration,
            au_region_summary={au_id: au_region_summary},
        )

    def landmark_velocity(self, landmarks_sequence: np.ndarray) -> np.ndarray:
        """
        Compute velocity of landmarks over time.

        Parameters
        ----------
        landmarks_sequence : np.ndarray
            Landmark sequence (n_frames, n_landmarks, 2).

        Returns
        -------
        np.ndarray
            Velocity array (n_frames, n_landmarks, 2).
        """
        return np.gradient(landmarks_sequence, axis=0)

    def landmark_acceleration(self, landmarks_sequence: np.ndarray) -> np.ndarray:
        """
        Compute acceleration of landmarks over time.

        Parameters
        ----------
        landmarks_sequence : np.ndarray
            Landmark sequence (n_frames, n_landmarks, 2).

        Returns
        -------
        np.ndarray
            Acceleration array (n_frames, n_landmarks, 2).
        """
        velocity = self.landmark_velocity(landmarks_sequence)
        return np.gradient(velocity, axis=0)

    def compute_regional_displacement(
        self, landmarks_sequence: np.ndarray, region: str, reference_frame: int = 0
    ) -> float:
        """
        Compute average displacement for a facial region.

        Parameters
        ----------
        landmarks_sequence : np.ndarray
            Landmark sequence (n_frames, n_landmarks, 2).
        region : str
            Region name (e.g., 'left_eyebrow', 'nose').
        reference_frame : int
            Reference frame index, from 0 to the last frame.

        Returns
        -------
        float
            Average displacement magnitude for the region.

        Raises
        ------
        ValueError
            If ``region`` is not a key of :data:`FACIAL_REGIONS`, or if
            ``reference_frame`` lies outside the sequence, naming it.
        """
        if region not in FACIAL_REGIONS:
            raise ValueError(f"Unknown region: {region}. Available: {list(FACIAL_REGIONS.keys())}")
        _check_reference_frame(reference_frame, len(landmarks_sequence))

        region_landmarks = FACIAL_REGIONS[region]
        ref_landmarks = landmarks_sequence[reference_frame]
        displacements = landmarks_sequence - ref_landmarks[np.newaxis, :, :]
        region_displacements = displacements[:, region_landmarks, :]
        magnitudes = self.displacement_magnitude(region_displacements)

        return float(np.mean(magnitudes))

    def asymmetry_analysis(
        self, landmarks: np.ndarray, midline_landmarks: Optional[List[int]] = None
    ) -> AsymmetryMetrics:
        """
        Measure left-right asymmetry of one frame's 68 landmarks.

        The midline is the mean x of ``midline_landmarks``. The overall score
        compares the distances of the two halves of the jaw line from the
        midline. ``region_asymmetries`` holds the eyebrow and eye regions.
        Each region's value is the mean distance between a left landmark and
        the mirror image of its right counterpart from
        :data:`MIRROR_LANDMARKS_68`.

        Parameters
        ----------
        landmarks : np.ndarray
            Landmark array (n_landmarks, 2) in the 68-point layout.
        midline_landmarks : List[int], optional
            Indices of midline landmarks. None uses the nose bridge, nose
            tip and mouth midline points (27-30, 33, 51, 57, 62, 66).

        Returns
        -------
        AsymmetryMetrics
            Facial asymmetry metrics.

        Raises
        ------
        ValueError
            If fewer than 68 landmarks are given.
        """
        if midline_landmarks is None:
            midline_landmarks = [27, 28, 29, 30, 33, 51, 62, 66, 57]

        if len(landmarks) < 68:
            raise ValueError(f"Asymmetry analysis needs 68 landmarks, got {len(landmarks)}.")

        # x-coordinate of the vertical midline
        midline_x = np.mean(landmarks[midline_landmarks, 0])

        # "Left" and "right" follow the 3rd-person (observer) view of the
        # OpenFace 68-point model. In the 1st-person (subject) view they are
        # reversed.

        # Compare each side's distances from the midline
        left_indices = list(range(0, 9))  # Left jaw (3rd-person view)
        right_indices = list(range(8, 17))  # Right jaw (3rd-person view)

        left_distances = np.abs(landmarks[left_indices, 0] - midline_x)
        right_distances = np.abs(landmarks[right_indices[::-1], 0] - midline_x)

        asymmetry = np.mean(np.abs(left_distances - right_distances))

        # Per-region asymmetry (region names use 3rd-person view)
        region_asymmetries = {
            region_name: _mirrored_distance(landmarks, FACIAL_REGIONS[region_name], midline_x)
            for region_name in ("left_eyebrow", "left_eye")
        }

        return AsymmetryMetrics(
            left_right_asymmetry=float(asymmetry),
            region_asymmetries=region_asymmetries,
            asymmetric_aus=[],
        )

    def correlate_displacement_with_au(
        self, results: List[AUResult], au_id: int, use_intensity: bool = False
    ) -> float:
        """
        Correlate landmark displacement with AU activation.

        Parameters
        ----------
        results : List[AUResult]
            Per-frame detection results.
        au_id : int
            AU identifier.
        use_intensity : bool
            Use intensity if True, presence if False.

        Returns
        -------
        float
            Pearson correlation over the frames that report both a value
            for the AU and landmarks; a frame missing either is left out.

        Raises
        ------
        ValueError
            If ``results`` is empty, if ``au_id`` has no landmark mapping, if
            no frame reports a value for the AU, if the reference frame has
            no landmarks, if fewer than three frames report both, or if
            either series has no variance over those frames, which leaves
            the correlation undefined.
        """
        if not results:
            raise ValueError("Cannot correlate displacement with an AU from no frames.")
        au_landmarks = _au_landmarks(au_id)
        au_seq = _reported_au_values(results, au_id, use_intensity)

        landmarks_seq = self.extract_landmarks(results)
        ref_landmarks = _reference_landmarks(landmarks_seq, self.reference_frame)
        magnitudes = self.displacement_magnitude(landmarks_seq - ref_landmarks[np.newaxis, :, :])

        # Mean over the AU's landmarks; NaN on a frame without landmarks
        au_displacement = np.mean(magnitudes[:, au_landmarks], axis=1)

        complete = ~np.isnan(au_seq) & ~np.isnan(au_displacement)
        _check_correlation_frames(au_seq[complete], au_displacement[complete], au_id)
        return float(np.corrcoef(au_seq[complete], au_displacement[complete])[0, 1])

    def get_au_landmark_indices(self, au_id: int) -> List[int]:
        """
        Get landmark indices for a specific AU.

        Parameters
        ----------
        au_id : int
            AU identifier.

        Returns
        -------
        List[int]
            A new list of landmark indices; changing it leaves
            :data:`AU_LANDMARK_MAPPING` unchanged.

        Raises
        ------
        ValueError
            If ``au_id`` has no landmark mapping.
        """
        return _au_landmarks(au_id)


class LandmarkRegionAnalyzer:
    """
    Analyzer for displacement in the facial regions of the OpenFace 68-point model.

    Groups landmarks into the regions of ``LANDMARK_REGIONS`` (eyebrows,
    eyes, nose, mouth, jaw and all) and computes displacement statistics per
    region.
    """

    def __init__(self):
        """Initialize region analyzer with OpenFace landmark groupings."""
        # Landmark regions from config (OpenFace 68-point model)
        self.regions = LANDMARK_REGIONS

    def compute_region_displacement(
        self, landmarks: np.ndarray, reference_landmarks: np.ndarray, region_name: str
    ) -> Dict[str, float]:
        """
        Compute displacement statistics for a specific facial region.

        Parameters
        ----------
        landmarks : np.ndarray
            Current frame landmarks (n_landmarks, 2 or 3).
        reference_landmarks : np.ndarray
            Reference frame landmarks (n_landmarks, 2 or 3).
        region_name : str
            Region name: 'eyebrows', 'eyes', 'nose', 'mouth', 'jaw' or 'all'.

        Returns
        -------
        Dict[str, float]
            Mean, max, min, median and std of the displacement.

        Raises
        ------
        ValueError
            If ``region_name`` is not one of the regions.
        """
        if region_name not in self.regions:
            raise ValueError(f"Unknown region: {region_name}. Available: {list(self.regions.keys())}")

        region_indices = self.regions[region_name]

        # Compute displacement for region landmarks
        region_landmarks = landmarks[region_indices]
        region_reference = reference_landmarks[region_indices]

        displacement = region_landmarks - region_reference
        magnitude = np.sqrt(np.sum(displacement**2, axis=-1))

        return {
            "mean": float(np.mean(magnitude)),
            "max": float(np.max(magnitude)),
            "min": float(np.min(magnitude)),
            "median": float(np.median(magnitude)),
            "std": float(np.std(magnitude)),
        }

    def compute_all_regions(
        self, landmarks: np.ndarray, reference_landmarks: np.ndarray
    ) -> Dict[str, Dict[str, float]]:
        """
        Compute displacement for all facial regions.

        Parameters
        ----------
        landmarks : np.ndarray
            Current frame landmarks.
        reference_landmarks : np.ndarray
            Reference frame landmarks.

        Returns
        -------
        Dict[str, Dict[str, float]]
            Dictionary mapping each region name except ``'all'`` to its
            displacement statistics.
        """
        results = {}
        for region_name in self.regions.keys():
            if region_name != "all":  # Every region except 'all'
                results[region_name] = self.compute_region_displacement(
                    landmarks, reference_landmarks, region_name
                )
        return results


def _require_68_landmark_rows(displacement_data: np.ndarray) -> None:
    """Check that displacement data holds the 68 landmarks on its first axis.

    Parameters
    ----------
    displacement_data : np.ndarray
        Landmark displacement magnitudes.

    Raises
    ------
    ValueError
        If the first axis of ``displacement_data`` does not have length 68.
    """
    if displacement_data.ndim == 0 or displacement_data.shape[0] != 68:
        raise ValueError(
            f"displacement_data has shape {displacement_data.shape}; the default 68-point "
            f"mapping needs the landmarks on the first axis, shape (68, n_frames) or (68,)."
        )


def _require_mapped_rows(displacement_data: np.ndarray, indices: List[int], au_id: int) -> None:
    """Check that every mapped landmark index is a row of the displacement data.

    Parameters
    ----------
    displacement_data : np.ndarray
        Landmark displacement magnitudes, landmarks on the first axis.
    indices : list of int
        Landmark indices mapped to the AU.
    au_id : int
        AU identifier, named in the error message.

    Raises
    ------
    ValueError
        If an index is not below the number of rows.
    """
    n_rows = displacement_data.shape[0] if displacement_data.ndim else 0
    outside = [idx for idx in indices if idx >= n_rows]
    if outside:
        raise ValueError(
            f"AU{au_id} maps to landmark indices {outside}, outside the rows 0 to {n_rows - 1} "
            f"of displacement_data with shape {displacement_data.shape}."
        )


def compute_active_inactive_ratio(
    displacement_data: np.ndarray, au_id: int, au_landmark_mapping: Optional[Dict[int, List[int]]] = None
) -> Dict[str, float]:
    """
    Compute ratio of displacement in AU-relevant vs. non-relevant landmarks.

    Implements the analysis from ``matlab/active_vs_inactive_landm_ratio.m``
    in the study's analysis code, https://github.com/VCCN-lab/AU_detection_MH_project.
    Compares the displacement of the landmarks expected to move with the AU
    against that of the landmarks expected to stay still.

    Parameters
    ----------
    displacement_data : np.ndarray
        Landmark displacement magnitudes, landmarks on the first axis:
        shape (n_landmarks, n_frames) or (n_landmarks,). The default
        mapping needs the 68-point layout, (68, n_frames) or (68,).
    au_id : int
        AU identifier.
    au_landmark_mapping : Optional[Dict[int, List[int]]]
        AU-to-landmark mapping. None uses :data:`AU_LANDMARK_MAPPING`.
        Each mapped index of a custom mapping must be a row of
        ``displacement_data``.

    Returns
    -------
    dict
        With keys:

        - ``mean_active``: mean displacement of the AU's mapped landmarks
        - ``mean_inactive``: mean displacement of the other landmarks
        - ``ratio``: ``mean_active / mean_inactive``
        - ``percent_ratio``: the ratio times 100
        - ``active_indices`` and ``inactive_indices``: the two landmark sets

    Raises
    ------
    ValueError
        If ``au_id`` has no landmark mapping, the default mapping is used
        and ``displacement_data`` does not have 68 rows, a mapped index of a
        custom mapping is not a row of ``displacement_data``, or the
        landmarks outside the mapping show no displacement.
    """
    if au_landmark_mapping is None:
        _require_68_landmark_rows(displacement_data)
        au_landmark_mapping = AU_LANDMARK_MAPPING

    active_indices = au_landmark_mapping.get(au_id, [])

    if not active_indices:
        raise ValueError(
            f"AU{au_id} has no landmark mapping, so no expected-to-be-active "
            f"set can be formed. Mapped AUs are {sorted(au_landmark_mapping)}."
        )
    _require_mapped_rows(displacement_data, active_indices, au_id)

    all_indices = list(range(displacement_data.shape[0]))
    inactive_indices = [idx for idx in all_indices if idx not in active_indices]

    active_displacement = displacement_data[active_indices]
    inactive_displacement = displacement_data[inactive_indices]
    mean_active = float(np.mean(active_displacement))
    mean_inactive = float(np.mean(inactive_displacement))

    if mean_inactive == 0:
        raise ValueError(
            f"The landmarks outside AU{au_id}'s expected-to-be-active set show "
            f"no displacement, so the ratio is undefined."
        )

    ratio = mean_active / mean_inactive
    percent_ratio = ratio * 100.0

    return {
        "mean_active": mean_active,
        "mean_inactive": mean_inactive,
        "ratio": ratio,
        "percent_ratio": percent_ratio,
        "active_indices": active_indices,
        "inactive_indices": inactive_indices,
    }


def _greatest_displacement_frame(displacement_sequence: np.ndarray) -> int:
    """Find the frame of greatest total displacement among the frames with values.

    Parameters
    ----------
    displacement_sequence : np.ndarray
        Displacement over time (n_frames, n_landmarks), NaN in a lost frame.

    Returns
    -------
    int
        Index of the frame whose landmarks sum to the greatest displacement.
        A frame with a NaN entry is left out of the search.

    Raises
    ------
    ValueError
        If every frame holds a NaN entry.
    """
    total_disp = np.sum(displacement_sequence, axis=1)
    if np.isnan(total_disp).all():
        raise ValueError(
            f"Every one of the {len(total_disp)} frames of the displacement sequence holds NaN, "
            f"so there is no peak frame to find."
        )
    return int(np.nanargmax(total_disp))


def _check_peak_frames(peak_frames: List[int], n_frames: int) -> None:
    """Check that every peak frame lies inside the sequence.

    Parameters
    ----------
    peak_frames : list of int
        Peak frame indices.
    n_frames : int
        Number of frames in the displacement sequence.

    Raises
    ------
    ValueError
        If a peak frame is negative or not below ``n_frames``, naming every
        such frame.
    """
    outside = [frame for frame in peak_frames if not 0 <= frame < n_frames]
    if outside:
        raise ValueError(
            f"Peak frames {outside} lie outside the {n_frames} frames of the displacement "
            f"sequence; peak frames must be from 0 to {n_frames - 1}."
        )


def compute_peak_frame_displacement(
    displacement_sequence: np.ndarray,
    peak_frames: Optional[List[int]] = None,
    default_peaks: Optional[List[int]] = None,
) -> Dict[str, np.ndarray]:
    """
    Extract displacement at peak frames for AU analysis.

    With neither ``peak_frames`` nor ``default_peaks`` given, the single frame
    of greatest total displacement among the frames without NaN is used.
    The study's analysis code,
    https://github.com/VCCN-lab/AU_detection_MH_project, samples 1/4, 1/2
    and 3/4 of the animation timeline, which is frames 15, 30 and 45 of a
    60-frame sequence; pass those as ``default_peaks`` to reproduce it.

    Parameters
    ----------
    displacement_sequence : np.ndarray
        Displacement over time (n_frames, n_landmarks).
    peak_frames : Optional[List[int]]
        Peak frame indices, each from 0 to the last frame. None uses
        ``default_peaks``, or the frame of greatest total displacement when
        ``default_peaks`` is None too.
    default_peaks : Optional[List[int]]
        Peak frame indices used when ``peak_frames`` is None, each from 0
        to the last frame.

    Returns
    -------
    Dict[str, np.ndarray]
        ``peak_displacement``, the rows of the peak frames; ``peak_frames``;
        and ``mean_peak_displacement``. With an empty list of peak frames,
        ``peak_displacement`` is empty and ``mean_peak_displacement`` is
        absent.

    Raises
    ------
    ValueError
        If a given peak frame lies outside the sequence, naming every such
        frame, or, for the default search, if every frame holds NaN.

    Warns
    -----
    UserWarning
        If the list of peak frames is empty.
    """
    n_frames = displacement_sequence.shape[0]

    if peak_frames is None:
        peak_frames = default_peaks
    if peak_frames is None:
        peak_frames = [_greatest_displacement_frame(displacement_sequence)]
    _check_peak_frames(peak_frames, n_frames)

    if not peak_frames:
        warnings.warn(f"No peak frame is given for the {n_frames} frames of the displacement sequence.")
        return {"peak_displacement": np.array([]), "peak_frames": []}

    peak_displacement = displacement_sequence[peak_frames]

    return {
        "peak_displacement": peak_displacement,
        "peak_frames": peak_frames,
        "mean_peak_displacement": float(np.mean(peak_displacement)),
    }
