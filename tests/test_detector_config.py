"""
Tests that DetectorConfig validates its values, devices resolve against what is available,
and config overrides reach the detector that runs.

``DetectorConfig.device`` defaults to ``"cuda"``; on a machine without CUDA a
CUDA request resolves to the CPU with a warning, for py-feat and PyAFAR
alike. Overrides arrive after a detector is built: the BIDS and directory
pipelines and the API replace ``detector.config``, and each detector reads
its settings from the config in force. ``NIZAMOGLU2026`` holds the settings of
the publication's analyses.
"""

import re
import sys
import types
import warnings
from dataclasses import replace
from importlib.machinery import ModuleSpec

import pytest

from facet.au_detection.config import (
    AFAR_MATLAB_CONFIG,
    NIZAMOGLU2026,
    OPENFACE3_CONFIG,
    PYFEAT_CONFIG,
    DetectorConfig,
    intensity_scale_max,
)
from facet.au_detection.detectors import (
    AFARMatlabDetector,
    OpenFace2Detector,
    OpenFace3Detector,
    PyAFARDetector,
    PyFeatDetector,
    resolve_device,
)

PYAFAR_OVERRIDES = {"batch_size": 7, "device": "cpu"}
PYAFAR_EXTRA_OVERRIDES = {"max_frames": 50, "pid": True}
PYAFAR_EXPECTED_CALL = {"batch_size": 7, "GPU": False, "max_frames": 50, "PID": True}


def test_an_unknown_device_or_a_batch_size_below_one_is_refused():
    """Verify DetectorConfig raises ValueError for device "tpu" and for batch size 0."""
    with pytest.raises(ValueError, match="device"):
        DetectorConfig(model_name="probe", device="tpu")

    with pytest.raises(ValueError, match="Batch size"):
        DetectorConfig(model_name="probe", batch_size=0)


def test_the_afar_matlab_intensity_scale_tops_out_at_one():
    """Verify ``intensity_scale_max`` returns 1.0 for ``afar_matlab``, whose outputs lie in [0, 1]."""
    assert intensity_scale_max("afar_matlab") == 1.0


def _cuda_available(monkeypatch, available):
    """Report CUDA as available or unavailable for one test."""
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)


@pytest.fixture
def no_cuda(monkeypatch):
    """Report CUDA as unavailable, as on a CPU-only machine."""
    _cuda_available(monkeypatch, False)


def test_a_cuda_request_falls_back_to_cpu_when_unavailable(no_cuda):
    """Verify ``cuda`` and ``cuda:1`` resolve to the CPU with a warning on a CPU-only machine."""
    for requested in ("cuda", "cuda:1"):
        with pytest.warns(UserWarning, match="CUDA"):
            assert resolve_device(requested) == "cpu", requested


def test_a_cpu_request_is_returned_unchanged_without_a_warning(no_cuda):
    """Verify a non-CUDA device is returned as requested and raises no warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert resolve_device("cpu") == "cpu"


def test_cuda_is_kept_when_available(monkeypatch):
    """Verify a GPU request is honored where there is a GPU."""
    _cuda_available(monkeypatch, True)

    assert resolve_device("cuda") == "cuda"


def test_pyfeat_resolves_the_device_before_building_its_detector(no_cuda, monkeypatch):
    """Verify py-feat is handed a device that exists."""
    captured = {}

    class StubDetector:
        """Stands in for ``feat.Detector``, capturing its constructor arguments."""

        def __init__(self, **kwargs):
            """Store the keyword arguments in ``captured``."""
            captured.update(kwargs)

    module = types.ModuleType("feat")
    module.Detector = StubDetector
    monkeypatch.setitem(sys.modules, "feat", module)
    detector = PyFeatDetector(DetectorConfig(model_name="probe", device="cuda", intensity_threshold=0.5))

    with pytest.warns(UserWarning, match="CUDA"):
        detector.initialize()

    assert captured["device"] == "cpu"


def test_pyafar_does_not_claim_a_gpu_it_cannot_use(no_cuda):
    """Verify the GPU flag PyAFAR derives from its config reflects what is available."""
    with pytest.warns(UserWarning, match="CUDA"):
        detector = PyAFARDetector(DetectorConfig(model_name="probe", device="cuda"))

    assert detector._gpu is False


def _install_module(monkeypatch, name, **attributes):
    """Place a module carrying ``attributes`` into ``sys.modules`` for one test."""
    module = types.ModuleType(name)
    module.__spec__ = ModuleSpec(name, loader=None)
    for attribute, value in attributes.items():
        setattr(module, attribute, value)
    monkeypatch.setitem(sys.modules, name, module)
    return module


@pytest.fixture
def pyafar_calls(tmp_path, monkeypatch):
    """Stand in for PyAFAR, recording the arguments of every ``adult_afar`` call."""
    models = tmp_path / "models"
    (models / "adult" / "occ").mkdir(parents=True)
    (models / "adult" / "occ" / "au_1.h5").write_bytes(b"")

    calls = []

    def adult_afar(**kwargs):
        """Record the keyword arguments and return a one-frame table."""
        calls.append(kwargs)
        return {"Frame": [0], "Occ_au_1": [1.0]}

    afar = _install_module(
        monkeypatch, "PyAFAR_GUI.adult_afar", adult_afar=adult_afar, load_model=lambda *a, **k: None
    )
    _install_module(monkeypatch, "PyAFAR_GUI", models_dir=str(models), adult_afar=afar)
    return calls


def _settings_of(call):
    """Return the settings facet controls from one recorded ``adult_afar`` call."""
    return {key: call[key] for key in PYAFAR_EXPECTED_CALL}


def test_bids_pipeline_overrides_reach_pyafar(pyafar_calls, write_video):
    """Verify the BIDS and directory pipelines' overrides change what PyAFAR runs with."""
    from facet.au_detection.bids_processing import _create_detector

    detector = _create_detector("pyafar", None, PYAFAR_OVERRIDES, PYAFAR_EXTRA_OVERRIDES)
    detector.detect_video(write_video(1))

    assert _settings_of(pyafar_calls[0]) == PYAFAR_EXPECTED_CALL


def test_api_overrides_reach_pyafar(pyafar_calls, write_video):
    """Verify the API's overrides change what a detector built with the default config runs with."""
    from facet.au_detection.api import detect_aus_from_video

    detect_aus_from_video(
        write_video(1),
        detector="pyafar",
        config_overrides=PYAFAR_OVERRIDES,
        extra_params_overrides=PYAFAR_EXTRA_OVERRIDES,
    )

    assert _settings_of(pyafar_calls[0]) == PYAFAR_EXPECTED_CALL


@pytest.mark.parametrize(
    "detector_class, path_key",
    [(OpenFace2Detector, "binary_path"), (AFARMatlabDetector, "toolbox_path")],
)
def test_a_replaced_config_moves_the_tool_paths_and_needs_initializing_again(tmp_path, detector_class, path_key):
    """Verify tool and output paths follow a replaced config, and the detector reports itself uninitialized."""
    first = DetectorConfig(
        model_name="probe", intensity_threshold=0.5, extra_params={"output_dir": str(tmp_path / "first")}
    )
    detector = detector_class(first)
    detector.is_initialized = True

    detector.config = replace(
        detector.config,
        extra_params={path_key: str(tmp_path / "tool"), "output_dir": str(tmp_path / "second")},
    )

    assert getattr(detector, path_key) == str(tmp_path / "tool")
    assert detector.output_dir == tmp_path / "second"
    assert detector.output_dir.is_dir()
    assert detector.is_initialized is False


def test_the_afar_toolbox_path_reaches_the_matlab_detector(tmp_path):
    """Verify the pipeline factory builds AFARMatlabDetector with the toolbox path given as an extra parameter."""
    from facet.au_detection.bids_processing import _create_detector

    detector = _create_detector("afar_matlab", None, None, {"toolbox_path": str(tmp_path / "AFAR")})

    assert isinstance(detector, AFARMatlabDetector)
    assert detector.config.extra_params["toolbox_path"] == str(tmp_path / "AFAR")
    assert detector.config.intensity_threshold == AFAR_MATLAB_CONFIG.intensity_threshold


def test_an_unknown_detector_name_is_refused():
    """Verify the pipeline factory raises ValueError for an unknown detector name."""
    from facet.au_detection.bids_processing import _create_detector

    with pytest.raises(ValueError, match="Unknown detector"):
        _create_detector("openface4", None, None, None)


def _numbers(error, tmp_path):
    """Return the numbers, whole or decimal, in ``str(error)`` with every occurrence of ``tmp_path`` removed."""
    text = str(error).replace(str(tmp_path), "")
    return {float(number) for number in re.findall(r"\d+(?:\.\d+)?", text)}


@pytest.mark.parametrize("threshold", [1.0, 1.5])
@pytest.mark.parametrize(
    "detector_class, name",
    [(PyFeatDetector, "pyfeat"), (OpenFace3Detector, "openface3"), (AFARMatlabDetector, "afar_matlab")],
)
def test_a_threshold_at_or_above_the_intensity_scale_maximum_is_refused(tmp_path, detector_class, name, threshold):
    """Verify building a detector that derives presence from intensity raises ValueError for such a threshold.

    No intensity on a 0-1 scale lies above a threshold of 1.0 or more. The
    message names the threshold and the scale maximum.
    """
    config = DetectorConfig(
        model_name=name, device="cpu", intensity_threshold=threshold, extra_params={"output_dir": str(tmp_path)}
    )

    with pytest.raises(ValueError) as raised:
        detector_class(config)

    assert {threshold, intensity_scale_max(name)} <= _numbers(raised.value, tmp_path)


def _window_detectors(tmp_path):
    """Return the five video detectors by name, with their tool and output paths under ``tmp_path``."""
    output = {"output_dir": str(tmp_path / "out")}
    return {
        "pyafar": PyAFARDetector(DetectorConfig(model_name="pyafar", device="cpu")),
        "openface2": OpenFace2Detector(
            DetectorConfig(
                model_name="openface2", extra_params={"binary_path": str(tmp_path / "absent"), **output}
            )
        ),
        "pyfeat": PyFeatDetector(replace(PYFEAT_CONFIG, device="cpu")),
        "openface3": OpenFace3Detector(replace(OPENFACE3_CONFIG, device="cpu")),
        "afar_matlab": AFARMatlabDetector(
            replace(AFAR_MATLAB_CONFIG, extra_params={"toolbox_path": str(tmp_path / "absent"), **output})
        ),
    }


@pytest.fixture
def no_detector_packages(monkeypatch):
    """Make PyAFAR, py-feat and the MATLAB Engine unimportable, so no detector model runs."""
    for name in ("PyAFAR_GUI", "PyAFAR_GUI.adult_afar", "feat", "matlab", "matlab.engine"):
        monkeypatch.setitem(sys.modules, name, None)


def _names_value(error, name, value, tmp_path):
    """Report whether ``str(error)``, without ``tmp_path``, names ``name`` and the number ``value`` on its own."""
    text = str(error).replace(str(tmp_path), "")
    return name in text and re.search(rf"(?<![\w.-]){re.escape(str(value))}(?!\w|\.\d)", text) is not None


@pytest.mark.parametrize("name, value", [("start_frame", -1), ("stride", 0), ("stride", -1)])
@pytest.mark.parametrize("detector", ["pyafar", "openface2", "pyfeat", "openface3", "afar_matlab"])
def test_a_negative_start_frame_or_a_stride_below_one_raises_naming_it(
    tmp_path, write_video, no_detector_packages, detector, name, value
):
    """Verify each detector's detect_video raises ValueError naming a start_frame below 0 or a stride below 1."""
    video = write_video(4)
    instance = _window_detectors(tmp_path)[detector]
    instance.is_initialized = True

    with pytest.raises(ValueError) as raised:
        instance.detect_video(video, **{name: value})

    assert _names_value(raised.value, name, value, tmp_path), str(raised.value)


def test_the_publication_preset_holds_the_papers_settings():
    """Verify NIZAMOGLU2026 holds the 0.2 thresholds, the 11 AUs, the region map and the figure orders."""
    assert NIZAMOGLU2026["truth_threshold"] == 0.2
    assert NIZAMOGLU2026["prediction_threshold"] == 0.2
    assert NIZAMOGLU2026["aus"] == [1, 2, 4, 6, 7, 10, 12, 14, 15, 17, 23]
    assert NIZAMOGLU2026["landmark_mapping"] == "region"
    assert NIZAMOGLU2026["avatars"] == ["Ada", "Pia", "Cooper", "Garry"]
    assert NIZAMOGLU2026["animations"] == [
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
    ]
