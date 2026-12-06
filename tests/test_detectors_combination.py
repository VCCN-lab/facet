"""Tests for the presence derived from intensity and the combination of detectors.

Covers ``presence_from_intensity`` and ``EnsembleDetector`` in
``facet.au_detection.detectors``.

py-feat and OpenFace 3.0 report intensities between 0 and 1 and no presence of
their own; their presence is intensity strictly above the preset threshold,
and NaN where the intensity is NaN.

``EnsembleDetector`` accepts only the strategies it implements and combines
each AU over the members that report it, with each member's intensities
divided by the top of its intensity scale.
"""

import math
from dataclasses import replace

import pytest

from facet.au_detection.config import OPENFACE2_CONFIG, OPENFACE3_CONFIG, PYFEAT_CONFIG, DetectorConfig
from facet.au_detection.detectors import (
    AUDetector,
    AUResult,
    EnsembleDetector,
    OpenFace2Detector,
    PyFeatDetector,
    presence_from_intensity,
)

# The two detectors that predict no presence of their own; facet derives presence
# by thresholding an intensity that is a probability in [0, 1].
_DERIVED = [(PYFEAT_CONFIG, "pyfeat"), (OPENFACE3_CONFIG, "openface3")]


class _Fixed(AUDetector):
    """A detector that reports the same AU values, with a fixed confidence, for every image.

    It is named ``pyfeat``, whose intensity scale tops out at 1.0, so the
    ensemble combines its intensities as given.
    """

    def __init__(self, presence, intensity, confidence=1.0):
        """Build the result every call to :meth:`detect` returns from per-AU mappings."""
        super().__init__(DetectorConfig(model_name="pyfeat"))
        self._result = AUResult(au_presence=presence, au_intensity=intensity, confidence=confidence)

    def initialize(self):
        """Mark the detector initialized; there is nothing to load."""
        self.is_initialized = True

    def detect(self, image):
        """Return the fixed result for any image."""
        return self._result

    def get_available_aus(self):
        """Return the AUs this detector reports."""
        return sorted(self._result.au_presence)


def _members():
    """Return three detectors that disagree on AU12; the last does not report AU4."""
    return [
        _Fixed({4: 1.0, 12: 1.0}, {4: 4.0, 12: 3.0}),
        _Fixed({4: 0.0, 12: 1.0}, {4: 2.0, 12: 1.0}),
        _Fixed({12: 0.0}, {12: 2.0}),
    ]


# ---------------------------------------------------------------------------
# presence_from_intensity
# ---------------------------------------------------------------------------


def test_presence_is_intensity_strictly_above_the_threshold():
    """Verify one presence value per AU: 1 above the threshold, 0 at or below it, NaN for NaN.

    The comparison is strict, so the threshold itself is not active.
    """
    derived = presence_from_intensity({1: 0.8, 2: 0.5, 4: 0.2, 6: float("nan")}, threshold=0.5)

    assert set(derived) == {1, 2, 4, 6}
    assert derived[1] == 1.0, "above"
    assert derived[2] == 0.0, "at the threshold"
    assert derived[4] == 0.0, "below"
    assert math.isnan(derived[6]), "NaN intensity"


@pytest.mark.parametrize("preset,name", _DERIVED, ids=[name for _, name in _DERIVED])
def test_a_derived_threshold_separates_confident_from_weak_detections(preset, name):
    """Verify the preset marks a confident AU present and rejects a weak one.

    No probability exceeds a threshold of 1.0, and a threshold too low accepts
    noise.
    """
    derived = presence_from_intensity({12: 0.9, 4: 0.1}, threshold=preset.intensity_threshold)
    assert derived == {12: 1.0, 4: 0.0}


# ---------------------------------------------------------------------------
# EnsembleDetector
# ---------------------------------------------------------------------------


def test_an_unknown_strategy_is_refused():
    """Verify an unknown strategy raises ValueError at construction and when combining.

    A strategy changed after construction is caught when the members'
    predictions are combined.
    """
    for strategy in ("median", "learned", "Average", ""):
        with pytest.raises(ValueError, match="strategy"):
            EnsembleDetector(_members(), strategy=strategy)

    ensemble = EnsembleDetector(_members(), strategy="average")
    ensemble.strategy = "median"

    with pytest.raises(ValueError, match="median"):
        ensemble.detect(None)


@pytest.mark.parametrize(
    "strategy, weights, au12, au4",
    [
        ("average", None, (2 / 3, 2.0), (0.5, 3.0)),
        ("weighted", [3.0, 1.0, 4.0], (0.5, 2.25), (0.75, 3.5)),
        ("voting", None, (1.0, 2.0), (0.0, 3.0)),
    ],
)
def test_each_strategy_combines_each_au_over_the_members_reporting_it(strategy, weights, au12, au4):
    """Verify each implemented strategy's combined presence and intensity.

    AU12 is combined over all three members. AU4, missing from the last
    member, is combined from the two members reporting it, with the weights
    of those two renormalized.
    """
    result = EnsembleDetector(_members(), strategy=strategy, weights=weights).detect(None)

    assert (result.au_presence[12], result.au_intensity[12]) == pytest.approx(au12), "AU12"
    assert (result.au_presence[4], result.au_intensity[4]) == pytest.approx(au4), "AU4"


def test_the_combined_confidence_skips_a_member_without_one():
    """Verify a NaN member confidence is left out of the averaged confidence."""
    members = [_Fixed({12: 1.0}, {12: 1.0}, 0.8), _Fixed({12: 1.0}, {12: 1.0}, float("nan"))]

    result = EnsembleDetector(members, strategy="average").detect(None)

    assert result.confidence == pytest.approx(0.8)


def test_a_member_without_a_declared_intensity_scale_raises_naming_it():
    """Verify combining a member whose model name declares no intensity scale raises ValueError naming it."""
    unscaled = _Fixed({12: 1.0}, {12: 0.5})
    unscaled.config = DetectorConfig(model_name="custom_detector")

    with pytest.raises(ValueError, match="custom_detector"):
        EnsembleDetector([_Fixed({12: 1.0}, {12: 0.5}), unscaled], strategy="average").detect(None)


def test_combining_a_different_number_of_results_than_members_raises(message_numbers):
    """Verify two results for the three members raise ValueError naming both counts."""
    ensemble = EnsembleDetector(_members(), strategy="average")

    with pytest.raises(ValueError) as raised:
        ensemble.combine_predictions([AUResult({12: 1.0}, {12: 0.5}), AUResult({12: 0.0}, {12: 0.1})])

    assert {2, 3} <= message_numbers(raised.value)


def _reporting(monkeypatch, detector, result):
    """Make ``detector`` return ``result`` for every image, marked initialized; return the detector."""
    monkeypatch.setattr(detector, "detect", lambda image: result)
    detector.is_initialized = True
    return detector


def test_intensities_on_different_scales_are_combined_on_zero_to_one(tmp_path, monkeypatch):
    """Verify OpenFace 2.x intensities (0-5) are divided by 5 and py-feat's (0-1) kept before combining.

    AU12 is 4.0 of 5 and 0.6 of 1, so the average is 0.7; AU6, from
    OpenFace 2.x alone, is 2.5 of 5, so 0.5.
    """
    openface2 = OpenFace2Detector(replace(OPENFACE2_CONFIG, extra_params={"output_dir": str(tmp_path)}))
    pyfeat = PyFeatDetector(replace(PYFEAT_CONFIG, device="cpu"))
    members = [
        _reporting(monkeypatch, openface2, AUResult({6: 1.0, 12: 1.0}, {6: 2.5, 12: 4.0})),
        _reporting(monkeypatch, pyfeat, AUResult({12: 1.0}, {12: 0.6})),
    ]

    result = EnsembleDetector(members, strategy="average").detect(None)

    assert result.au_intensity == pytest.approx({6: 0.5, 12: 0.7})
