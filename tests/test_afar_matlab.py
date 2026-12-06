"""
Tests that AFARMatlabDetector checks its toolbox, needs the MATLAB Engine, writes valid MATLAB
and reads its output.

The MATLAB engine, pipeline and MAT reader are replaced by stand-ins, so
these run without MATLAB or the AFAR toolbox. MATLAB spells its logicals
``true`` and ``false``, so every pipeline flag passed to ``runPipeline`` is
written in that spelling. Each run reads a written video with as many frames
as the stand-in MAT reader returns.
"""

import re
import sys
import tempfile
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from scipy.io import savemat

from facet.au_detection.config import STANDARD_AU_SETS, DetectorConfig
from facet.au_detection.detectors import AFARMatlabDetector

REQUIRED_MODULES = ["zface", "FETA", "AU_detector"]
INTENSITIES = {1: np.array([0.3, 0.6, 0.9]), 12: np.array([0.9, 0.3, 0.6])}
N_FRAMES = 3


def _toolbox(directory, modules=REQUIRED_MODULES):
    """Create an AFAR toolbox directory under ``directory`` holding the ``modules`` sub-directories."""
    toolbox = directory / "AFARtoolbox"
    toolbox.mkdir(parents=True)
    for module in modules:
        (toolbox / module).mkdir()
    return toolbox


def _detector(tmp_path, toolbox=None, **fields):
    """Return an AFARMatlabDetector pointed at ``toolbox`` and an output directory under ``tmp_path``.

    The intensity threshold is 0.5 unless ``fields`` sets one.
    """
    extra_params = {"toolbox_path": str(toolbox or _toolbox(tmp_path)), "output_dir": str(tmp_path / "out")}
    extra_params.update(fields.pop("extra_params", {}))
    fields.setdefault("intensity_threshold", 0.5)
    return AFARMatlabDetector(DetectorConfig(model_name="afar_matlab", extra_params=extra_params, **fields))


class _MatReader:
    """Stands in for AFARMatReader, returning ``INTENSITIES`` for any MAT file."""

    def __init__(self, mat_path):
        """Accept the path of the MAT file."""
        self.mat_path = mat_path

    def get_au_intensities(self):
        """Return three frames of intensities for AU01 and AU12."""
        return INTENSITIES


@pytest.fixture
def pipeline_output(tmp_path, monkeypatch, write_video):
    """Replace the MATLAB pipeline and the MAT reader so detect_video reads ``INTENSITIES``.

    Returns an ``N_FRAMES``-frame video at ``tmp_path / "clip.avi"``, the
    frames ``INTENSITIES`` holds.
    """
    mat_path = tmp_path / "clip_au_out.mat"
    monkeypatch.setattr(AFARMatlabDetector, "_run_afar_pipeline", lambda self, video_path: mat_path)
    monkeypatch.setattr("facet.au_detection.detectors.AFARMatReader", _MatReader)
    return write_video(N_FRAMES)


def test_a_missing_toolbox_module_raises_naming_it(tmp_path):
    """Verify initialize raises FileNotFoundError naming each absent zface, FETA or AU_detector directory."""
    for missing in REQUIRED_MODULES:
        present = [module for module in REQUIRED_MODULES if module != missing]
        detector = _detector(tmp_path / missing, _toolbox(tmp_path / missing, present))

        with pytest.raises(FileNotFoundError, match=missing):
            detector.initialize()

        assert (
            detector.is_initialized is False
        ), f"a toolbox without {missing} must leave the detector uninitialized"


def test_without_the_matlab_engine_running_raises_naming_it(tmp_path, monkeypatch, write_video):
    """Verify a run without the MATLAB Engine raises ImportError naming the engine and no MCR route."""
    monkeypatch.setitem(sys.modules, "matlab", None)
    monkeypatch.setitem(sys.modules, "matlab.engine", None)
    detector = _detector(tmp_path)

    with pytest.raises(ImportError, match="MATLAB Engine") as raised:
        detector.detect_video(write_video(N_FRAMES))

    assert "mcr" not in str(raised.value).lower()


def test_presence_is_intensity_above_the_configured_threshold(tmp_path, pipeline_output):
    """Verify presence follows ``intensity_threshold``: 0.6 is absent under a threshold of 0.7.

    Each result names the detector ``afar_matlab`` in its metadata and
    reports AUs from the ``afar_matlab`` standard AU set.
    """
    detector = _detector(tmp_path, intensity_threshold=0.7)

    results = detector.detect_video(pipeline_output)

    assert [result.au_presence for result in results] == [
        {1: 0.0, 12: 1.0},
        {1: 0.0, 12: 0.0},
        {1: 1.0, 12: 0.0},
    ]
    assert results[1].au_intensity == pytest.approx({1: 0.6, 12: 0.3})
    assert [result.metadata["detector"] for result in results] == ["afar_matlab"] * N_FRAMES
    assert set(results[0].au_intensity) <= set(STANDARD_AU_SETS["afar_matlab"])


def test_an_empty_frame_window_raises(tmp_path, pipeline_output):
    """Verify a window with ``end_frame`` at ``start_frame`` raises ValueError naming end_frame."""
    detector = _detector(tmp_path)

    with pytest.raises(ValueError, match="end_frame"):
        detector.detect_video(tmp_path / "clip.avi", start_frame=0, end_frame=0)


@pytest.mark.parametrize(
    "window, named",
    [
        ({"end_frame": N_FRAMES + 1}, {N_FRAMES + 1, N_FRAMES}),
        ({"start_frame": N_FRAMES}, {N_FRAMES}),
        ({"start_frame": N_FRAMES + 3}, {N_FRAMES + 3, N_FRAMES}),
    ],
    ids=["end_past_the_video", "start_at_the_end", "start_past_the_video"],
)
def test_a_window_past_the_video_raises_naming_the_frame_and_the_count(
    tmp_path, pipeline_output, message_numbers, window, named
):
    """Verify an end_frame past the video, or a start_frame at or past its end, raises ValueError.

    The message names the offending frame and the video's frame count.
    """
    with pytest.raises(ValueError) as raised:
        _detector(tmp_path).detect_video(pipeline_output, **window)

    assert named <= message_numbers(raised.value)


def test_a_window_ending_at_the_frame_count_reaches_the_last_frame(tmp_path, pipeline_output):
    """Verify end_frame equal to the frame count is accepted and the stride reaches the last frame."""
    results = _detector(tmp_path).detect_video(pipeline_output, end_frame=N_FRAMES, stride=2)

    assert [result.frame_id for result in results] == list(range(0, N_FRAMES, 2))


@pytest.mark.parametrize("video_frames", [N_FRAMES - 1, N_FRAMES + 2], ids=["fewer_frames", "more_frames"])
def test_a_mat_with_a_different_frame_count_than_the_video_raises_naming_both(
    tmp_path, pipeline_output, write_video, message_numbers, video_frames
):
    """Verify a MAT holding three frames for a video of two or five frames raises ValueError naming both counts."""
    video = write_video(video_frames)

    with pytest.raises(ValueError) as raised:
        _detector(tmp_path).detect_video(video)

    assert {N_FRAMES, video_frames} <= message_numbers(raised.value)


class _Engine:
    """Stands in for a MATLAB engine, recording each script it is given."""

    def __init__(self, scripts):
        """Record every script passed to :meth:`eval` in ``scripts``."""
        self._scripts = scripts

    def eval(self, script, nargout=0):
        """Record ``script`` without running it."""
        self._scripts.append(script)

    def quit(self):
        """Return without action; the fake engine holds no resources."""
        return None


@pytest.fixture
def matlab_scripts(monkeypatch):
    """Install a fake ``matlab.engine`` and return the list of scripts passed to it."""
    scripts = []
    engine = ModuleType("matlab.engine")
    engine.start_matlab = lambda: _Engine(scripts)
    package = ModuleType("matlab")
    package.__spec__ = ModuleSpec("matlab", loader=None)
    package.engine = engine
    monkeypatch.setitem(sys.modules, "matlab", package)
    monkeypatch.setitem(sys.modules, "matlab.engine", engine)
    return scripts


def test_the_pipeline_flags_are_matlab_logicals(matlab_scripts, tmp_path):
    """Verify every flag, defaulted or overridden, reaches MATLAB as ``true`` or ``false`` where it belongs.

    The ``run_feta=False`` override reaches ``runPipeline`` as ``false``
    between the defaulted ``run_zface`` and ``run_au``, each ``true``.
    """
    toolbox = tmp_path / "AFARtoolbox"
    toolbox.mkdir()
    output = tmp_path / "out"
    output.mkdir()
    (output / "clip_au_out.mat").write_bytes(b"")
    extra_params = {"run_feta": False, "de_identify": True, "verbose": False}
    detector = _detector(tmp_path, toolbox, extra_params=extra_params)

    detector._run_afar_pipeline(tmp_path / "clip.avi")

    (script,) = matlab_scripts
    assert not re.search(r"\b(True|False)\b", script), script
    assert _stage_flags(script) == ("true", "false", "true"), "run_zface, run_feta and run_au"
    assert re.search(r"'de_identify',\s*true\b", script)
    assert re.search(r"'verbose',\s*false\b", script)


def _stage_flags(script):
    """Return the run_zface, run_feta and run_au arguments ``script`` passes to ``runPipeline``, in order."""
    continuation = r",(?:\s*\.\.\.)?\s*"
    pattern = r"runPipeline\(\s*video_dir" + "".join(
        continuation + name for name in ("out_dir", "zface_dir", "FETA_dir", "AU_dir")
    )
    match = re.search(pattern + (continuation + r"(\w+)") * 3, script)
    assert match, f"no runPipeline call with three stage flags in {script}"
    return match.groups()


def _matlab_string(script, pattern):
    """Return the MATLAB character vector that ``pattern``'s ``STRING`` placeholder matches in ``script``.

    A MATLAB character vector is enclosed in single quotes, with each quote
    inside it written as two. The returned value has each doubled quote
    read back as one.
    """
    literal = r"'((?:[^']|'')*)'"
    match = re.search(re.escape(pattern).replace("STRING", literal), script)
    assert match, f"{pattern!r} holds no valid MATLAB character vector in {script}"
    return match.group(1).replace("''", "'")


def test_paths_with_single_quotes_reach_matlab_unchanged(matlab_scripts, tmp_path):
    """Verify a toolbox path, output directory and video path holding ``'`` reach MATLAB as written.

    Each path is a valid MATLAB character vector in the script, with each
    ``'`` doubled, and reads back as the path itself.
    """
    toolbox = _toolbox(tmp_path / "o'brien's")
    output = tmp_path / "it's out"
    output.mkdir()
    (output / "clip_au_out.mat").write_bytes(b"")
    videos = tmp_path / "subject's videos"
    videos.mkdir()
    detector = _detector(tmp_path, toolbox, extra_params={"output_dir": str(output)})

    detector._run_afar_pipeline(videos / "clip.avi")

    (script,) = matlab_scripts
    assert _matlab_string(script, "addpath(genpath(STRING));") == str(toolbox)
    assert _matlab_string(script, "video_dir = STRING;") == str(videos)
    assert _matlab_string(script, "out_dir = STRING;") == str(output)
    for name, module in zip(("zface_dir", "FETA_dir", "AU_dir"), REQUIRED_MODULES):
        assert _matlab_string(script, f"{name} = STRING;") == str(toolbox / module)


def test_the_mat_named_after_the_video_is_read_and_no_other(matlab_scripts, tmp_path, write_video):
    """Verify a run whose toolbox wrote no ``clip_au_out.mat`` raises RuntimeError naming it.

    The output directory holds ``clip2_au_out.mat``, another video's output
    whose name starts with ``clip``; it is not read for ``clip.avi``.
    """
    detector = _detector(tmp_path)
    au_data = np.column_stack([values for values in INTENSITIES.values()])
    other_output = {"AFARresults": {"AUs": au_data, "AUnames": np.array(["AU01", "AU12"])}}
    savemat(str(tmp_path / "out" / "clip2_au_out.mat"), other_output)

    with pytest.raises(RuntimeError, match="clip_au_out"):
        detector.detect_video(write_video(N_FRAMES))


class _ToolboxEngine:
    """Stands in for a MATLAB engine running ``runPipeline``.

    On each script it records the files in the script's ``video_dir`` and
    writes an empty ``<stem>_au_out.mat`` for each of them to ``out_dir``.
    """

    def __init__(self, listings):
        """Record the file names of each run's ``video_dir`` in ``listings``."""
        self._listings = listings

    def eval(self, script, nargout=0):
        """List the script's ``video_dir`` and write one output file per video to its ``out_dir``."""
        video_dir = Path(re.search(r"video_dir = '([^']*)'", script).group(1))
        out_dir = Path(re.search(r"out_dir = '([^']*)'", script).group(1))
        names = sorted(path.name for path in video_dir.iterdir())
        self._listings.append(names)
        for name in names:
            (out_dir / f"{Path(name).stem}_au_out.mat").write_bytes(b"")

    def quit(self):
        """Return without action; the fake engine holds no resources."""
        return None


@pytest.fixture
def toolbox_runs(monkeypatch, tmp_path):
    """Install a ``matlab.engine`` running ``_ToolboxEngine`` and a MAT reader returning one frame.

    Temporary files go to ``tmp_path / "scratch"``, which already holds
    ``other.mp4``. Returns the ``video_dir`` listing of each run and the
    path of each MAT file read.
    """
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "other.mp4").write_bytes(b"")
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    runs = {"listings": [], "read": []}

    class OneFrameReader:
        """Stands in for AFARMatReader, recording the path and returning one frame for AU01 and AU12."""

        def __init__(self, mat_path):
            """Record the path of the MAT file."""
            runs["read"].append(Path(mat_path))

        def get_au_intensities(self):
            """Return one frame of intensities for AU01 and AU12."""
            return {1: np.array([0.7]), 12: np.array([0.2])}

    engine = ModuleType("matlab.engine")
    engine.start_matlab = lambda: _ToolboxEngine(runs["listings"])
    package = ModuleType("matlab")
    package.__spec__ = ModuleSpec("matlab", loader=None)
    package.engine = engine
    monkeypatch.setitem(sys.modules, "matlab", package)
    monkeypatch.setitem(sys.modules, "matlab.engine", engine)
    monkeypatch.setattr("facet.au_detection.detectors.AFARMatReader", OneFrameReader)
    return runs


def test_an_image_runs_the_toolbox_on_a_directory_holding_only_its_video(toolbox_runs, tmp_path):
    """Verify detect hands the toolbox a directory holding the image's video alone and reads that video's MAT.

    The temporary directory also holds ``other.mp4``, which the toolbox
    must not see.
    """
    result = _detector(tmp_path).detect(np.zeros((32, 32, 3), dtype=np.uint8))

    (listing,) = toolbox_runs["listings"]
    assert len(listing) == 1, f"the toolbox's video_dir holds {listing}"
    assert toolbox_runs["read"] == [tmp_path / "out" / f"{Path(listing[0]).stem}_au_out.mat"]
    assert result.au_intensity == pytest.approx({1: 0.7, 12: 0.2})


def test_a_video_runs_the_toolbox_on_a_directory_holding_only_that_video(toolbox_runs, tmp_path, write_video):
    """Verify detect_video hands the toolbox a directory holding the video alone and reads its MAT.

    The video's own directory also holds ``other.mp4``, which the toolbox
    must not see. The video keeps its name there, so its output is
    ``clip_au_out.mat``.
    """
    videos = tmp_path / "videos"
    videos.mkdir()
    (videos / "other.mp4").write_bytes(b"")
    video = write_video(1, name="videos/clip.avi")

    (result,) = _detector(tmp_path).detect_video(video)

    assert toolbox_runs["listings"] == [["clip.avi"]]
    assert toolbox_runs["read"] == [tmp_path / "out" / "clip_au_out.mat"]
    assert sorted(path.name for path in videos.iterdir()) == ["clip.avi", "other.mp4"]
    assert result.au_intensity == pytest.approx({1: 0.7, 12: 0.2})
