"""One-call functions that build a detector, run it, and analyze the result."""

import json
import math
import warnings
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from typing import List, Optional, Union, Dict

import numpy as np

from .detectors import (
    AFARMatlabDetector,
    AUDetector,
    AUResult,
    OpenFace2Detector,
    OpenFace3Detector,
    PyAFARDetector,
    PyFeatDetector,
)
from .temporal import TemporalAUAnalyzer
from .config import DetectorConfig
from ..utils.au_io import AUResultWriter, format_for_path, nan_to_none

# Length, in frames, of the sliding window for the synchrony metrics of
# analyze_temporal_dynamics. Results with fewer frames have no synchrony.
_SYNCHRONY_WINDOW = 10


def _create_detector(
    name: str,
    config: Optional[DetectorConfig] = None,
) -> AUDetector:
    """Instantiate a detector by its short name.

    Parameters
    ----------
    name : str
        Detector name (case-insensitive).
    config : DetectorConfig or None
        Optional detector configuration.

    Returns
    -------
    AUDetector
        Detector instance (not yet initialized).
    """
    name = name.lower()
    if name in ("openface", "openface2"):
        return OpenFace2Detector(config)
    elif name == "openface3":
        return OpenFace3Detector(config)
    elif name == "pyafar":
        return PyAFARDetector(config)
    elif name == "pyfeat":
        return PyFeatDetector(config)
    elif name == "afar_matlab":
        return AFARMatlabDetector(config)
    else:
        raise ValueError(
            f"Unknown detector {name!r}; must be one of 'openface', 'openface2', 'openface3', 'pyafar', "
            f"'pyfeat', 'afar_matlab'."
        )


def _apply_config_overrides(
    detector_obj: AUDetector,
    overrides: dict,
    extra_params_overrides: Optional[dict] = None,
) -> None:
    """Apply config field overrides to a detector's config in-place.

    Parameters
    ----------
    detector_obj : AUDetector
        Detector instance whose config will be modified.
    overrides : dict or None
        ``DetectorConfig`` field names mapped to new values. None or an empty
        dict changes no field.
    extra_params_overrides : dict, optional
        Entries merged into the ``extra_params`` of the detector's config.
    """
    if overrides:
        detector_obj.config = replace(detector_obj.config, **overrides)
    if extra_params_overrides:
        merged = {**detector_obj.config.extra_params, **extra_params_overrides}
        detector_obj.config = replace(detector_obj.config, extra_params=merged)


def _resolve_detector(detector: Union[str, AUDetector], config: Optional[DetectorConfig]) -> AUDetector:
    """Return the detector a call names, or the instance it passes.

    Parameters
    ----------
    detector : str or AUDetector
        Detector name, or a detector instance.
    config : DetectorConfig or None
        Configuration for a detector given by name.

    Returns
    -------
    AUDetector
        The named detector built with ``config``, or ``detector`` itself.

    Raises
    ------
    ValueError
        If ``config`` is given together with a detector instance, whose
        configuration is already set.
    """
    if isinstance(detector, str):
        return _create_detector(detector, config)
    if config is not None:
        raise ValueError(
            "config applies only to a detector given by name; the detector instance passed "
            "already holds its configuration. Set it on the instance, or pass config_overrides."
        )
    return detector


def _output_format(output_path: Optional[Path]) -> Optional[str]:
    """Return the writer format an output path's suffix names, or None for no path.

    Parameters
    ----------
    output_path : Path or None
        File the results are written to.

    Returns
    -------
    str or None
        Format as :func:`facet.utils.au_io.format_for_path` returns it.

    Raises
    ------
    ValueError
        If no writer handles the suffix.
    """
    return None if output_path is None else format_for_path(output_path)


def _write_results(results: List[AUResult], output_path: Path, output_format: str) -> None:
    """Write each frame's id, AU intensities and AU presence to a file.

    Parameters
    ----------
    results : list of AUResult
        Per-frame detection results.
    output_path : Path
        Destination file.
    output_format : str
        Writer format, as :func:`_output_format` returns it.
    """
    AUResultWriter(output_path, format=output_format).write(
        [{"frame_id": r.frame_id, "au_intensity": r.au_intensity, "au_presence": r.au_presence} for r in results]
    )


def detect_aus_from_video(
    video_path: Union[str, Path],
    detector: Union[str, AUDetector] = "openface",
    config: Optional[DetectorConfig] = None,
    config_overrides: Optional[dict] = None,
    extra_params_overrides: Optional[dict] = None,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    stride: int = 1,
    output_path: Optional[Path] = None,
) -> List[AUResult]:
    """
    Detect AUs from a video file.

    Parameters
    ----------
    video_path : str or Path
        Path to video file.
    detector : str or AUDetector
        Detector name ('openface' or 'openface2', 'openface3', 'pyafar', 'pyfeat', 'afar_matlab')
        or detector instance.
    config : DetectorConfig or None
        Configuration for a detector given by name. It replaces all of the
        detector's defaults.
    config_overrides : dict or None
        Config fields to override, such as ``batch_size`` or ``device``.
    extra_params_overrides : dict or None
        ``extra_params`` entries to override, such as ``output_size``.
    start_frame : int
        First frame to process.
    end_frame : int or None
        Frame to stop before; None processes every frame from ``start_frame`` on.
    stride : int
        Process every Nth frame.
    output_path : Path or None
        File the frame ids, AU intensities and AU presence are written to, in
        the format its suffix names: ``.csv``, ``.json``, ``.h5``/``.hdf5`` or
        ``.mat``. None writes nothing.

    Returns
    -------
    list of AUResult
        One result per processed frame.

    Raises
    ------
    ValueError
        If ``config`` is given with a detector instance, or no writer handles
        the suffix of ``output_path``. Both are checked before detection runs.
        The detector also raises it for a frame window that holds no frames
        or reaches past the end of the video.

    Examples
    --------
    >>> results = detect_aus_from_video('video.mp4', detector='openface')
    >>> print(f"Detected {len(results)} frames")
    """
    detector_obj = _resolve_detector(detector, config)
    output_format = _output_format(output_path)
    _apply_config_overrides(detector_obj, config_overrides, extra_params_overrides)

    if not detector_obj.is_initialized:
        detector_obj.initialize()

    results = detector_obj.detect_video(
        video_path,
        start_frame=start_frame,
        end_frame=end_frame,
        stride=stride,
    )

    if output_path is not None:
        _write_results(results, output_path, output_format)

    return results


def detect_aus_from_images(
    image_paths: List[Union[str, Path]],
    detector: Union[str, AUDetector] = "openface",
    config: Optional[DetectorConfig] = None,
    batch_size: Optional[int] = None,
    output_path: Optional[Path] = None,
) -> List[AUResult]:
    """
    Detect AUs from a list of images.

    Parameters
    ----------
    image_paths : list of str or Path
        Paths to image files.
    detector : str or AUDetector
        Detector name or detector instance.
    config : DetectorConfig or None
        Configuration for a detector given by name.
    batch_size : int or None
        Images per call to the detector. None passes every image in one
        call.
    output_path : Path or None
        File the frame ids, AU intensities and AU presence are written to, in
        the format its suffix names: ``.csv``, ``.json``, ``.h5``/``.hdf5`` or
        ``.mat``. None writes nothing.

    Returns
    -------
    list of AUResult
        One result per image, in input order. Each result's ``frame_id``
        is its image's position in ``image_paths``, starting at 0, across
        batches; the written file holds the same frame ids.

    Raises
    ------
    ValueError
        If ``config`` is given with a detector instance, or no writer handles
        the suffix of ``output_path``. Both are checked before detection runs.

    Examples
    --------
    >>> image_files = ['img1.jpg', 'img2.jpg', 'img3.jpg']
    >>> results = detect_aus_from_images(image_files, detector='pyfeat')
    """
    detector_obj = _resolve_detector(detector, config)
    output_format = _output_format(output_path)

    if not detector_obj.is_initialized:
        detector_obj.initialize()

    from skimage import io as skio

    images = [skio.imread(str(path)) for path in image_paths]
    results = _number_by_position(_detect_in_batches(detector_obj, images, batch_size))

    if output_path is not None:
        _write_results(results, output_path, output_format)

    return results


def _detect_in_batches(detector_obj: AUDetector, images: list, batch_size: Optional[int]) -> List[AUResult]:
    """Run a detector over images, ``batch_size`` images per call.

    Parameters
    ----------
    detector_obj : AUDetector
        Initialized detector.
    images : list of numpy.ndarray
        Images in input order.
    batch_size : int or None
        Images per call to ``detect_batch``. None passes every image in one
        call.

    Returns
    -------
    list of AUResult
        One result per image, in input order.
    """
    if batch_size is None:
        return detector_obj.detect_batch(images)
    results = []
    for start in range(0, len(images), batch_size):
        results.extend(detector_obj.detect_batch(images[start : start + batch_size]))
    return results


def _number_by_position(results: List[AUResult]) -> List[AUResult]:
    """Set each result's ``frame_id`` to its position in the list.

    Parameters
    ----------
    results : list of AUResult
        One result per image, in input order.

    Returns
    -------
    list of AUResult
        Copies of ``results`` whose ``frame_id`` counts from 0.
    """
    return [replace(result, frame_id=index) for index, result in enumerate(results)]


def _varies(sequence):
    """Return whether a sequence holds at least two distinct values, NaN frames left out.

    Parameters
    ----------
    sequence : numpy.ndarray
        Per-frame AU values with at least one non-NaN entry.

    Returns
    -------
    bool
        True when the largest and smallest non-NaN values differ.
    """
    return bool(np.nanmax(sequence) > np.nanmin(sequence))


def _synchrony(analyzer, results, all_aus):
    """Compute synchrony over the AUs that vary, or None when it is undefined.

    Only the AUs that vary are passed to ``temporal_synchrony``, which
    raises for an AU that does not vary over the frames it reports. An AU
    varies when its non-NaN frames hold at least two distinct values, so an
    AU with NaN frames takes part when its remaining frames vary. Each pair
    is correlated over the frames both AUs report. The returned ``n_pairs``
    gives the number of pairs that contributed.

    Parameters
    ----------
    analyzer : TemporalAUAnalyzer
        Configured analyzer.
    results : list of AUResult
        Per-frame detection results.
    all_aus : list of int
        Every AU identifier the detector reported.

    Returns
    -------
    dict or None
        Synchrony metrics, or None when fewer than two AUs vary or
        ``results`` holds fewer frames than the local window.

    Warns
    -----
    UserWarning
        When synchrony is None, saying which of the two reasons applies.

    Raises
    ------
    ValueError
        Propagated from
        :meth:`~facet.au_detection.temporal.TemporalAUAnalyzer.temporal_synchrony`
        when two varying AUs have no defined correlation over the frames both
        report, or when no window holds a pair with one.
    """
    varying = [au_id for au_id in all_aus if _varies(analyzer.extract_au_sequence(results, au_id))]

    if len(varying) < 2:
        warnings.warn(
            f"Synchrony needs at least two AUs that vary over the frames; {len(varying)} of the AUs "
            f"{all_aus} vary, so synchrony is None.",
            UserWarning,
        )
        return None
    if len(results) < _SYNCHRONY_WINDOW:
        warnings.warn(
            f"The results hold {len(results)} frames, fewer than the {_SYNCHRONY_WINDOW}-frame "
            f"synchrony window, so synchrony is None.",
            UserWarning,
        )
        return None
    return analyzer.temporal_synchrony(results, varying, window_size=_SYNCHRONY_WINDOW)


def reports_intensity(results: List[AUResult], au_id: int) -> bool:
    """Return whether any frame reports an intensity for an AU.

    Parameters
    ----------
    results : list of AUResult
        Per-frame detection results.
    au_id : int
        AU identifier.

    Returns
    -------
    bool
        True if at least one frame holds a non-NaN intensity for ``au_id``.
        False for an AU a detector reports as presence only, such as
        OpenFace 2.x's AU28 or seven of PyAFAR's AUs.
    """
    return any(not math.isnan(r.au_intensity.get(au_id, math.nan)) for r in results)


def _aus_with_values(results: List[AUResult]) -> List[int]:
    """Return the AUs some frame reports a presence value for, warning about the others.

    Parameters
    ----------
    results : list of AUResult
        Per-frame detection results.

    Returns
    -------
    list of int
        Sorted AU identifiers with at least one non-NaN presence value.

    Warns
    -----
    UserWarning
        Naming each AU that the frames carry with NaN presence in every
        frame; it is left out.
    """
    carried = sorted({au_id for r in results for au_id in r.au_presence})
    with_values = {au_id for r in results for au_id, value in r.au_presence.items() if not math.isnan(value)}
    for au_id in carried:
        if au_id not in with_values:
            warnings.warn(
                f"AU {au_id} has no presence value in any frame, so it is left out of the analysis.",
                UserWarning,
            )
    return [au_id for au_id in carried if au_id in with_values]


def _per_au_analysis(analyzer, results, all_aus, fps=30.0):
    """Run the per-AU analyses that need no AU pairing.

    Parameters
    ----------
    analyzer : TemporalAUAnalyzer
        Configured analyzer.
    results : list of AUResult
        Per-frame detection results.
    all_aus : list of int
        AU identifiers to analyze.
    fps : float, optional
        Frames per second, used to classify activation durations. Default
        is 30.

    Returns
    -------
    dict
        ``onset_offset`` holds the AUs with at least one onset. ``apexes``
        holds the AUs with at least one apex, searched only in AUs for which
        some frame reports an intensity. ``patterns`` holds every AU.
        ``correlations`` and ``synchrony`` hold empty values for the caller
        to fill.
    """
    analysis = {
        "onset_offset": {},
        "apexes": {},
        "correlations": [],
        "patterns": {},
        "synchrony": None,
    }

    for au_id in all_aus:
        onset_offset = analyzer.compute_onset_offset(results, au_id)
        if onset_offset.onset_frames:
            analysis["onset_offset"][au_id] = onset_offset

        apexes = analyzer.detect_apex(results, au_id) if reports_intensity(results, au_id) else []
        if apexes:
            analysis["apexes"][au_id] = apexes

        analysis["patterns"][au_id] = analyzer.classify_temporal_pattern(results, au_id, fps=fps)

    return analysis


def _correlation_results(analyzer, results, all_aus, au_pairs, analyze_all):
    """Cross-correlate the requested AU pairs.

    Parameters
    ----------
    analyzer : TemporalAUAnalyzer
        Configured analyzer.
    results : list of AUResult
        Per-frame detection results.
    all_aus : list of int
        AU identifiers available in ``results``.
    au_pairs : list of tuple or None
        Explicit ``(au1, au2)`` pairs. When given, ``analyze_all`` is ignored.
    analyze_all : bool
        If True and no explicit pairs are given, correlate every unordered
        pair of ``all_aus``.

    Returns
    -------
    list of CorrelationResult
        One entry per correlated pair, empty when neither argument asks for
        a correlation.

    Raises
    ------
    ValueError
        Propagated from
        :meth:`~facet.au_detection.temporal.TemporalAUAnalyzer.cross_correlate_aus`
        when a pair admits no defined statistic.
    """
    if au_pairs is not None:
        pairs = au_pairs
    elif analyze_all and len(all_aus) > 1:
        pairs = combinations(all_aus, 2)
    else:
        return []

    return [analyzer.cross_correlate_aus(results, au1, au2) for au1, au2 in pairs]


def _write_temporal_report(analysis, n_frames, all_aus, save_path):
    """Write a JSON summary of a temporal analysis, with NaN values as ``null``.

    Parameters
    ----------
    analysis : dict
        Analysis as returned by :func:`analyze_temporal_dynamics`.
    n_frames : int
        Number of frames analyzed.
    all_aus : list of int
        AU identifiers that were analyzed.
    save_path : Path
        Destination file; parent directories are created as needed.
    """
    report = {
        "n_frames": n_frames,
        "analyzed_aus": all_aus,
        "onset_offset": {
            au: {"n_activations": len(oo.onset_frames), "mean_duration": oo.mean_duration}
            for au, oo in analysis["onset_offset"].items()
        },
        "apexes": {au: len(apexes) for au, apexes in analysis["apexes"].items()},
        "patterns": {au: pattern.pattern_type for au, pattern in analysis["patterns"].items()},
        "synchrony": analysis["synchrony"],
    }

    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(nan_to_none(report), f, indent=2, allow_nan=False)


def analyze_temporal_dynamics(
    results: List[AUResult],
    au_pairs: Optional[List[tuple]] = None,
    analyze_all: bool = False,
    save_path: Optional[Path] = None,
    fps: float = 30.0,
    **kwargs,
) -> Dict:
    """
    Analyze onsets, offsets, apexes, patterns, correlations and synchrony.

    Parameters
    ----------
    results : list of AUResult
        Per-frame detection results.
    au_pairs : list of tuple, optional
        ``(au1, au2)`` pairs for cross-correlation. If None, every pair of
        AUs is correlated when ``analyze_all`` is True, and none otherwise.
    analyze_all : bool, optional
        Correlate every pair of AUs when ``au_pairs`` is None. Default is
        False.
    save_path : Path, optional
        JSON file for a summary: frame count, analyzed AUs, activation counts
        and mean durations, apex counts, pattern types and synchrony, with NaN
        values written as ``null``; the cross-correlations are not written.
        None skips writing.
    fps : float, optional
        Frames per second of the recording, used to classify activation
        durations into micro, macro and sustained. Default is 30.
    **kwargs
        Keyword arguments passed to :class:`~facet.au_detection.temporal.TemporalAUAnalyzer`.

    Returns
    -------
    dict
        Analysis results, keyed by ``onset_offset``, ``apexes``, ``patterns``,
        ``correlations`` and ``synchrony``. The analyses cover the AUs with a
        presence value in at least one frame. Activations and pattern
        classes are read from presence. The onset and offset velocities and
        each pattern's ``velocity_profile`` are read from the AU's intensity
        when at least one frame reports one, else from presence; each
        ``onset_offset`` and ``patterns`` entry names that signal in
        ``velocity_signal``. ``synchrony`` covers the analyzed AUs
        that vary over the frames they report, and correlates each pair over
        the frames both AUs report. It is None when fewer than two AUs vary,
        or when ``results`` holds fewer frames than the 10-frame local
        window.

    Warns
    -----
    UserWarning
        For each AU whose presence is NaN in every frame, naming it; it is
        left out of the analyses that pick their AUs, and of the saved
        report's ``analyzed_aus``. Also when ``synchrony`` is None, naming
        the reason.

    Raises
    ------
    ValueError
        Propagated from the analyzer when a correlated pair has no defined
        statistic, such as a pair in ``au_pairs`` with an AU that no frame
        reports a value for, or that does not vary.

    Examples
    --------
    >>> results = detect_aus_from_video('video.mp4')
    >>> analysis = analyze_temporal_dynamics(results, au_pairs=[(6, 12)])
    >>> print(f"Max correlation: {analysis['correlations'][0].max_correlation:.3f}")
    """
    analyzer = TemporalAUAnalyzer(**kwargs)
    all_aus = _aus_with_values(results)

    analysis = _per_au_analysis(analyzer, results, all_aus, fps=fps)
    analysis["correlations"] = _correlation_results(analyzer, results, all_aus, au_pairs, analyze_all)
    analysis["synchrony"] = _synchrony(analyzer, results, all_aus)

    if save_path is not None:
        _write_temporal_report(analysis, len(results), all_aus, save_path)

    return analysis
