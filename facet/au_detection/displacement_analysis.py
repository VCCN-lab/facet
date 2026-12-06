"""
Within-face landmark displacement from BIDS derivatives, compared across avatars.

Loads 3D landmarks and 6-DoF pose written by OpenFace 2.x, computes a
pose-corrected displacement matrix per clip, correlates those matrices
between avatars performing the same animation, and computes an
expected-motion ratio per AU, AU set or recording, under the FACS landmark map
or the region map of the publication.
"""

import warnings
from itertools import combinations
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

from .config import LANDMARK_REGIONS
from .landmarks import (
    AU_LANDMARK_MAPPING,
    WITHIN_FACE_INDICES,
    _check_reference_frame,
    compute_within_face_displacement,
)

# The landmark map of Nizamoğlu, Herholz & Dobs (2026), as columns of the
# within-face matrix: the 10 brow landmarks for AU1, AU2, AU4, AU6 and AU7, and
# the 20 mouth landmarks for AU10, AU12, AU14, AU15, AU17 and AU23. This is the
# map of AU_landm_mapping.mat in the study's analysis code.
_BROWS = [index - 17 for index in LANDMARK_REGIONS["eyebrows"]]
_MOUTH = [index - 17 for index in LANDMARK_REGIONS["mouth"]]
REGION_LANDMARK_MAPPING = {
    **{au_id: _BROWS for au_id in (1, 2, 4, 6, 7)},
    **{au_id: _MOUTH for au_id in (10, 12, 14, 15, 17, 23)},
}


def load_landmarks_3d_from_derivatives(
    bids_root: Path,
    detector_version: str = "openface2",
) -> Dict[Tuple[str, str, Optional[str]], Dict[str, np.ndarray]]:
    """
    Load 3D landmarks and 6-DoF pose from BIDS derivatives TSVs.

    Reads the ``desc-landmarks3d`` and ``desc-pose6dof`` TSVs of each
    recording under ``sub-*/beh`` and ``sub-*/ses-*/beh`` of the derivatives
    directory.

    Parameters
    ----------
    bids_root : Path
        Path to BIDS dataset root.
    detector_version : str
        Detector whose derivatives are read (default ``"openface2"``).

    Returns
    -------
    dict
        Dictionary mapping (subject, task, variant) to dict with keys:

        - "landmarks_3d": ndarray (n_frames, 68, 3)
        - "rotation": ndarray (n_frames, 3) of Rx, Ry, Rz
        - "translation": ndarray (n_frames, 3) of Tx, Ty, Tz

        ``subject`` is the subject label, followed by ``_ses-<label>`` for a
        clip recorded in a session, so each session is its own entry.
        ``variant`` is ``None`` for non-variant files.

    Raises
    ------
    FileNotFoundError
        If a ``desc-landmarks3d`` TSV has no ``desc-pose6dof`` TSV beside it.
    """
    bids_root = Path(bids_root)
    deriv_dir = bids_root / "derivatives" / f"facet-{detector_version}"

    data = {}

    pattern = "*_desc-landmarks3d_beh.tsv"
    lm3d_files = sorted(
        set(deriv_dir.glob(f"sub-*/beh/{pattern}")) | set(deriv_dir.glob(f"sub-*/ses-*/beh/{pattern}"))
    )

    for lm3d_path in lm3d_files:
        parts_dict = _parse_bids_filename(lm3d_path.stem)
        subject = _recording_label(parts_dict)
        task = parts_dict["task"]
        variant = parts_dict.get("variant", None)

        df_lm = pd.read_csv(lm3d_path, sep="\t")
        n_frames = len(df_lm)
        landmarks_3d = np.zeros((n_frames, 68, 3))
        for i in range(68):
            landmarks_3d[:, i, 0] = df_lm[f"X_{i}"].values
            landmarks_3d[:, i, 1] = df_lm[f"Y_{i}"].values
            landmarks_3d[:, i, 2] = df_lm[f"Z_{i}"].values

        pose_filename = lm3d_path.name.replace("landmarks3d", "pose6dof")
        pose_path = lm3d_path.parent / pose_filename

        df_pose = pd.read_csv(pose_path, sep="\t")
        rotation = df_pose[["Rx", "Ry", "Rz"]].values
        translation = df_pose[["Tx", "Ty", "Tz"]].values

        data[(subject, task, variant)] = {
            "landmarks_3d": landmarks_3d,
            "rotation": rotation,
            "translation": translation,
        }

    return data


def _recording_label(entities: Dict[str, str]) -> str:
    """Return the label that keys one recording: its subject, and its session if it has one.

    Parameters
    ----------
    entities : dict[str, str]
        BIDS entities as :func:`_parse_bids_filename` returns them.

    Returns
    -------
    str
        ``'<subject>'``, or ``'<subject>_ses-<session>'``.
    """
    if "ses" in entities:
        return f"{entities['sub']}_ses-{entities['ses']}"
    return entities["sub"]


def _parse_bids_filename(stem: str) -> Dict[str, str]:
    """Parse BIDS key-value pairs from a filename stem.

    Splits the stem on underscores and extracts ``key-value`` pairs
    separated by the first hyphen in each segment.

    Parameters
    ----------
    stem : str
        Filename stem without extension, e.g.
        ``'sub-Ada_task-AU01_recording-video_desc-landmarks3d_beh'``.

    Returns
    -------
    dict[str, str]
        Mapping of BIDS keys to their values (e.g.
        ``{'sub': 'Ada', 'task': 'AU01', ...}``). Segments without a
        hyphen are left out.
    """
    result = {}
    for part in stem.split("_"):
        if "-" in part:
            key, value = part.split("-", 1)
            result[key] = value
    return result


def compute_displacement_matrices(
    bids_root: Path,
    detector_version: str = "openface2",
    reference_frame: int = 0,
    mean_scale: bool = True,
) -> Dict[Tuple[str, str, Optional[str]], np.ndarray]:
    """
    Compute within-face displacement matrices for every recording in a BIDS dataset.

    Loads the 3D landmarks and pose of each recording and passes them to
    :func:`~facet.au_detection.landmarks.compute_within_face_displacement`,
    which applies the inverse affine pose transform, the mean scaling and the
    Euclidean distance from the reference frame.

    A clip whose landmarks or head pose hold no value in any frame, or whose
    reference frame holds NaN landmarks or head pose, is left out with a
    warning naming it. A clip with NaN in other frames stays, NaN in those
    frames of its matrix.

    Parameters
    ----------
    bids_root : Path
        Path to BIDS dataset root.
    detector_version : str
        Detector whose derivatives are read.
    reference_frame : int
        Index of the neutral reference frame.
    mean_scale : bool
        Whether to divide each clip's matrix by its own mean over the frames
        and landmarks that hold a value.

    Returns
    -------
    dict
        Dictionary mapping (subject, task, variant) to displacement matrix
        (n_frames, 51), for the clips that are not left out. ``variant`` is
        ``None`` for non-variant files. Empty when the derivatives hold no
        ``desc-landmarks3d`` TSV.

    Raises
    ------
    ValueError
        If ``reference_frame`` lies outside a clip, naming it and the frame
        count, or if every clip found is left out.

    Warns
    -----
    UserWarning
        For each clip left out, naming the clip and the cause.
    """
    raw_data = load_landmarks_3d_from_derivatives(bids_root, detector_version)

    matrices = {}
    for key, entry in raw_data.items():
        if _usable_clip(key, entry, reference_frame):
            matrices[key] = compute_within_face_displacement(
                entry["landmarks_3d"],
                entry["rotation"],
                entry["translation"],
                reference_frame=reference_frame,
                mean_scale=mean_scale,
            )

    if raw_data and not matrices:
        raise ValueError(
            f"Every one of the {len(raw_data)} clips under the {detector_version} derivatives of "
            f"{bids_root} is left out, as warned for each, so no displacement matrix can be computed."
        )
    return matrices


def _usable_clip(key, entry, reference_frame):
    """Return whether a clip has landmarks and head pose to measure displacement from, warning if not.

    Parameters
    ----------
    key : tuple of (str, str, str or None)
        The clip's (subject, task, variant), as
        :func:`load_landmarks_3d_from_derivatives` keys it.
    entry : dict of str to numpy.ndarray
        The clip's ``landmarks_3d``, ``rotation`` and ``translation``.
    reference_frame : int
        Index of the neutral reference frame.

    Returns
    -------
    bool
        False if the clip's landmarks or head pose hold no value in any
        frame, or its reference frame holds NaN; True otherwise.

    Raises
    ------
    ValueError
        If ``reference_frame`` lies outside the clip, naming it and the
        frame count.

    Warns
    -----
    UserWarning
        If the clip is left out, naming it and the cause.
    """
    _check_reference_frame(reference_frame, len(entry["landmarks_3d"]))
    cause = _unusable_cause(entry, reference_frame)
    if cause:
        warnings.warn(f"Clip {_clip_name(key)} is left out of the displacement analysis: {cause}.", UserWarning)
    return cause is None


def _unusable_cause(entry, reference_frame):
    """Describe why a clip has no displacement to measure, or return None.

    Parameters
    ----------
    entry : dict of str to numpy.ndarray
        The clip's ``landmarks_3d``, ``rotation`` and ``translation``.
    reference_frame : int
        Index of the neutral reference frame, inside the clip.

    Returns
    -------
    str or None
        The cause, or None for a clip with landmarks and head pose in its
        reference frame.
    """
    landmarks = entry["landmarks_3d"]
    pose = np.hstack([entry["rotation"], entry["translation"]])
    if np.isnan(landmarks).all():
        return "its landmarks hold no value in any frame"
    if np.isnan(pose).all():
        return "its head pose holds no value in any frame"
    reference = np.append(landmarks[reference_frame, WITHIN_FACE_INDICES].ravel(), pose[reference_frame])
    if np.isnan(reference).any():
        return f"its reference frame {reference_frame} holds NaN landmarks or head pose"
    return None


def _clip_name(key):
    """Return the BIDS-style name of a clip from its (subject, task, variant) key.

    Parameters
    ----------
    key : tuple of (str, str, str or None)
        The clip's subject label, followed by ``_ses-<label>`` for a clip
        recorded in a session, its task and its variant.

    Returns
    -------
    str
        ``sub-<subject>[_ses-<label>]_task-<task>[_variant-<variant>]``.
    """
    subject, task, variant = key
    return f"sub-{subject}_task-{animation_label(task, variant)}"


def animation_label(task: str, variant: Optional[str] = None) -> str:
    """Return the label identifying one animation.

    Parameters
    ----------
    task : str
        Task label, e.g. ``"AU10"``.
    variant : str or None, optional
        Variant label, or ``None`` for the non-variant animation.

    Returns
    -------
    str
        ``"AU10"`` when variant is ``None``, otherwise
        ``"AU10_variant-brows"``.
    """
    if variant:
        return f"{task}_variant-{variant}"
    return task


def animation_au_ids(task: str, variant: Optional[str] = None) -> Tuple[int, ...]:
    """Return the AUs an animation of the publication stimuli moves.

    A task ``AU<n>`` animates AU n. The ``brows`` variant adds the eyebrow
    set, AU1, AU2 and AU4, and ``AUall`` with the ``brows`` variant animates
    the eyebrow set alone.

    Parameters
    ----------
    task : str
        Task label, e.g. ``"AU12"`` or ``"AUall"``.
    variant : str or None, optional
        ``"brows"``, or ``None`` for a single-AU animation.

    Returns
    -------
    tuple of int
        The animated AUs in ascending order.

    Raises
    ------
    ValueError
        If the variant is neither ``None`` nor ``"brows"``, if ``AUall``
        comes without the ``brows`` variant, or if the task names no AU,
        naming the task and variant.
    """
    brows = (1, 2, 4)
    single = task[2:].isdigit() and task.startswith("AU")
    if variant not in (None, "brows") or not (single or (task == "AUall" and variant == "brows")):
        raise ValueError(
            f"Task {task!r} with variant {variant!r} names no animation of the publication stimuli; expected "
            f"'AU<n>', optionally with variant 'brows', or 'AUall' with variant 'brows'."
        )
    if task == "AUall":
        return brows
    au_ids = {int(task[2:])} | (set(brows) if variant == "brows" else set())
    return tuple(sorted(au_ids))


def compute_pairwise_displacement_correlations(
    displacement_matrices: Dict[Tuple[str, str, Optional[str]], np.ndarray],
) -> pd.DataFrame:
    """Correlate avatars' landmark displacement pairwise, for every animation.

    For each animation, every unordered pair of avatars contributes one
    Pearson correlation between their flattened displacement matrices, over
    the entries that hold a value in both matrices. An entry that is NaN in
    either matrix, such as a frame one avatar's detector lost, is left out
    of that pair's correlation. Each pair appears once per animation, and
    ``Avatar_0`` sorts before ``Avatar_1``.

    Grouping the result gives two summaries: ``groupby("Pairs")``
    aggregates across animations for each avatar pair, and
    ``groupby("Animation")`` across avatar pairs for each animation.

    Parameters
    ----------
    displacement_matrices : dict
        Dict mapping (subject, task, variant) to (n_frames, 51) arrays.

    Returns
    -------
    pandas.DataFrame
        One row per (animation, avatar pair), with columns ``Animation``,
        ``Avatar_0``, ``Avatar_1``, ``pearsonr`` and ``Pairs``.

    Warns
    -----
    UserWarning
        For each animation with fewer than two avatars, which is left out.

    Raises
    ------
    ValueError
        If no animation has at least two avatars, if two avatars' matrices of
        one animation differ in size, if two matrices share fewer than 2
        entries that hold a value, naming both avatars, or if a displacement
        matrix has zero variance over the shared entries, which leaves the
        correlation undefined.
    """
    animations = sorted(
        {(task, variant) for _, task, variant in displacement_matrices},
        key=lambda pair: (pair[0], pair[1] or ""),
    )

    rows = []
    for task, variant in animations:
        label = animation_label(task, variant)
        by_avatar = {
            subject: matrix
            for (subject, t, v), matrix in displacement_matrices.items()
            if t == task and v == variant
        }

        if len(by_avatar) < 2:
            warnings.warn(
                f"Animation {label!r} has fewer than two avatars to correlate and is left out.",
                UserWarning,
            )
            continue

        for avatar_0, avatar_1 in combinations(sorted(by_avatar), 2):
            _require_same_shape(label, avatar_0, by_avatar[avatar_0], avatar_1, by_avatar[avatar_1])
            rows.append(
                {
                    "Animation": label,
                    "Avatar_0": avatar_0,
                    "Avatar_1": avatar_1,
                    "pearsonr": _shared_entry_correlation(label, by_avatar, avatar_0, avatar_1),
                    "Pairs": f"{avatar_0}_{avatar_1}",
                }
            )

    if not rows:
        raise ValueError("No animation has at least two avatars, so no pairwise correlation can be computed.")

    return pd.DataFrame(rows, columns=["Animation", "Avatar_0", "Avatar_1", "pearsonr", "Pairs"])


def _shared_entry_correlation(label, by_avatar, avatar_0, avatar_1):
    """Correlate two avatars' displacement matrices over the entries both hold a value for.

    Parameters
    ----------
    label : str
        The animation, as :func:`animation_label` names it.
    by_avatar : dict of str to numpy.ndarray
        The animation's displacement matrix of each avatar, NaN in a lost
        frame.
    avatar_0, avatar_1 : str
        The two avatars to correlate.

    Returns
    -------
    float
        Pearson correlation of the flattened matrices over the shared
        entries.

    Raises
    ------
    ValueError
        If fewer than 2 entries hold a value in both matrices, naming both
        avatars, or if either matrix has zero variance over the shared
        entries, naming the avatar.
    """
    left = by_avatar[avatar_0].flatten()
    right = by_avatar[avatar_1].flatten()
    shared = ~np.isnan(left) & ~np.isnan(right)
    if shared.sum() < 2:
        raise ValueError(
            f"Displacement for avatars {avatar_0!r} and {avatar_1!r} in animation {label!r} holds "
            f"{int(shared.sum())} entries with a value in both matrices; the correlation needs at least 2."
        )

    for avatar, values in ((avatar_0, left[shared]), (avatar_1, right[shared])):
        if values.std() == 0:
            raise ValueError(
                f"Displacement for avatar {avatar!r} in animation {label!r} has zero variance over "
                f"the entries both avatars report; the correlation is undefined."
            )
    return float(stats.pearsonr(left[shared], right[shared])[0])


def _require_same_shape(label, avatar_0, matrix_0, avatar_1, matrix_1):
    """Raise unless two avatars' displacement matrices of one animation have the same shape.

    Parameters
    ----------
    label : str
        The animation, as :func:`animation_label` names it.
    avatar_0, avatar_1 : str
        The two avatars.
    matrix_0, matrix_1 : numpy.ndarray
        Their displacement matrices.

    Raises
    ------
    ValueError
        If the shapes differ.
    """
    if matrix_0.shape != matrix_1.shape:
        raise ValueError(
            f"Displacement for avatars {avatar_0!r} {matrix_0.shape} and {avatar_1!r} {matrix_1.shape} "
            f"in animation {label!r} differ in size, so their frames do not correspond."
        )


def compute_expected_motion_ratio(
    displacement_matrix: np.ndarray,
    au_id: Union[int, Sequence[int]],
    mapping: str = "facs",
) -> Dict[str, float]:
    """
    Compute the ratio of displacement in an AU's landmarks to all other landmarks.

    The ratio divides the mean displacement of the AU's expected-to-be-active
    landmarks by the mean displacement of the remaining landmarks. A ratio
    above 1 indicates greater activation in the AU's regions. For a set of
    AUs, such as an animation that combines several, the active landmarks
    are those of any AU in the set.

    The matrix holds the 51 within-face landmarks: the 68-point set without
    its 17 face-contour points, in index order. Two landmark maps are
    available:

    - ``"facs"``: :data:`~facet.au_detection.landmarks.AU_LANDMARK_MAPPING`,
      the landmarks each AU moves in FACS, shifted by -17. Contour points
      mapped to an AU lie outside the matrix, and the ratio covers the AU's
      remaining landmarks. Two AUs are affected: AU17 loses 3 of its 6
      landmarks, and AU26 loses 7 of its 17. Each emits a warning naming how
      many were left out.
    - ``"region"``: :data:`REGION_LANDMARK_MAPPING`, the map of Nizamoğlu,
      Herholz & Dobs (2026), which assigns the 10 brow landmarks to AU1, AU2,
      AU4, AU6 and AU7 and the 20 mouth landmarks to AU10, AU12, AU14, AU15,
      AU17 and AU23.

    Both means leave out the NaN entries of the matrix, such as the frames
    in which the detector lost the face. Scaling the matrix by a constant,
    as mean scaling does, leaves the ratio unchanged.

    Parameters
    ----------
    displacement_matrix : numpy.ndarray
        (n_frames, 51) displacement matrix (within-face), NaN in a lost
        frame.
    au_id : int or sequence of int
        AU identifier (e.g., 1 for AU01), or the AUs of one animation, as
        :func:`animation_au_ids` gives them.
    mapping : {"facs", "region"}
        Landmark map.

    Returns
    -------
    dict
        Keys ``mean_active``, ``mean_inactive`` and ``ratio``.

    Warns
    -----
    UserWarning
        Under ``"facs"``, if some of an AU's mapped landmarks are
        face-contour points, which the matrix does not hold. The ratio then
        covers the remaining landmarks.

    Raises
    ------
    ValueError
        If ``mapping`` is unknown, naming it; if an AU has no landmarks in
        the map, if every mapped landmark is a face-contour point, if the
        AU's landmarks or the other landmarks hold no value in any frame, or
        if the landmarks outside the mapping show no displacement.
    """
    au_ids = [au_id] if np.isscalar(au_id) else list(au_id)
    name = "AU" + "+".join(str(au) for au in au_ids)
    active_indices = sorted(set().union(*(_mapped_indices(au, mapping) for au in au_ids)))
    inactive_indices = [idx for idx in range(51) if idx not in active_indices]

    mean_active = _reported_mean(displacement_matrix[:, active_indices], f"{name}'s landmarks")
    mean_inactive = _reported_mean(displacement_matrix[:, inactive_indices], f"the landmarks outside {name}")

    if mean_inactive == 0:
        raise ValueError(
            f"The landmarks outside {name}'s expected-to-be-active set show "
            f"no displacement, so the ratio is undefined."
        )

    return {
        "mean_active": mean_active,
        "mean_inactive": mean_inactive,
        "ratio": mean_active / mean_inactive,
    }


def _mapped_indices(au_id, mapping):
    """Return an AU's expected-to-be-active columns of the within-face matrix under a landmark map.

    Parameters
    ----------
    au_id : int
        AU identifier.
    mapping : str
        ``"facs"`` or ``"region"``.

    Returns
    -------
    list of int
        Column indices of the within-face matrix.

    Raises
    ------
    ValueError
        If ``mapping`` is unknown, naming it, or if the AU has no landmarks
        in the region map, naming it and the mapped AUs.
    """
    if mapping == "facs":
        return _within_face_au_indices(au_id)
    if mapping != "region":
        raise ValueError(f"Unknown landmark mapping {mapping!r}; expected 'facs' or 'region'.")
    if au_id not in REGION_LANDMARK_MAPPING:
        raise ValueError(
            f"AU{au_id} has no landmarks in the region map, which maps AUs {sorted(REGION_LANDMARK_MAPPING)}."
        )
    return REGION_LANDMARK_MAPPING[au_id]


def compute_expected_motion_ratios(
    displacement_matrices: Dict[Tuple[str, str, Optional[str]], np.ndarray],
    mapping: str = "facs",
) -> pd.DataFrame:
    """
    Compute the expected-motion ratio of every recording over the AUs its animation moves.

    Each recording's AU set comes from :func:`animation_au_ids`: the task's
    AU, plus AU1, AU2 and AU4 for the brows variant.

    Parameters
    ----------
    displacement_matrices : dict
        Dict mapping (subject, task, variant) to (n_frames, 51) arrays, as
        :func:`compute_displacement_matrices` returns it.
    mapping : {"facs", "region"}
        Landmark map, as in :func:`compute_expected_motion_ratio`.

    Returns
    -------
    pandas.DataFrame
        One row per recording, sorted by subject, task and variant, with
        columns ``Avatar``, ``Animation`` (as :func:`animation_label` names
        it), ``mean_active``, ``mean_inactive`` and ``ratio``.

    Raises
    ------
    ValueError
        As :func:`animation_au_ids` and :func:`compute_expected_motion_ratio`.
    """
    rows = []
    for subject, task, variant in sorted(displacement_matrices, key=lambda key: (key[0], key[1], key[2] or "")):
        matrix = displacement_matrices[(subject, task, variant)]
        ratio = compute_expected_motion_ratio(matrix, animation_au_ids(task, variant), mapping=mapping)
        rows.append({"Avatar": subject, "Animation": animation_label(task, variant), **ratio})
    return pd.DataFrame(rows, columns=["Avatar", "Animation", "mean_active", "mean_inactive", "ratio"])


def _reported_mean(values, landmarks):
    """Average the entries of a displacement block that hold a value.

    Parameters
    ----------
    values : numpy.ndarray
        Displacement of a set of landmarks over the frames, NaN in a lost
        frame.
    landmarks : str
        Description of the landmark set, used in the error message.

    Returns
    -------
    float
        Mean over the non-NaN entries.

    Raises
    ------
    ValueError
        If no entry holds a value.
    """
    if values.size == 0 or np.isnan(values).all():
        raise ValueError(
            f"The displacement of {landmarks} holds no value in any frame, so the ratio is undefined."
        )
    return float(np.nanmean(values))


def _within_face_au_indices(au_id):
    """Return an AU's mapped landmarks as column indices of the within-face matrix.

    Parameters
    ----------
    au_id : int
        AU identifier.

    Returns
    -------
    list of int
        Mapped landmark indices shifted by -17, face-contour points left out.

    Warns
    -----
    UserWarning
        If some mapped landmarks are face-contour points, naming how many.

    Raises
    ------
    ValueError
        If ``au_id`` has no landmark mapping, or if every mapped landmark is
        a face-contour point.
    """
    original_indices = AU_LANDMARK_MAPPING.get(au_id, [])
    if not original_indices:
        raise ValueError(
            f"AU{au_id} has no landmark mapping, so no expected-to-be-active "
            f"set can be formed. Mapped AUs are "
            f"{sorted(AU_LANDMARK_MAPPING)}."
        )

    active_indices = [idx - 17 for idx in original_indices if idx >= 17]
    dropped = len(original_indices) - len(active_indices)
    if not active_indices:
        raise ValueError(
            f"Every landmark mapped to AU{au_id} is a face-contour point, "
            f"which the within-face matrix does not contain, so no "
            f"expected-to-be-active set remains."
        )
    if dropped:
        warnings.warn(
            f"{dropped} of the {len(original_indices)} landmarks mapped to "
            f"AU{au_id} are face-contour points, which lie outside the "
            f"within-face matrix; the ratio covers the remaining "
            f"{len(active_indices)}.",
            UserWarning,
        )
    return active_indices
