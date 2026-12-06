"""Tests for the command-line interface.

Covers what ``analyze temporal``, ``analyze compare``, ``analyze metrics`` and
``analyze alignment`` parse to and write, the clips ``analyze displacement``
leaves out and its ratio table, ``dataset reference``, the frame ids
``detect images`` writes, the input ``facet detect`` refuses, and running the
module with ``python -m``. The analyses read derivatives and need no
detector installed. A BIDS dataset or a directory holding no video ends
``detect`` with an error. A flag that only py-feat reads is refused for the
other detectors, with an error naming the flag, before any detection runs.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from scipy import stats
from scipy.io import savemat

from facet import cli
from facet.au_detection import api, bids_processing, displacement_analysis
from facet.au_detection.bids_processing import discover_derivative_clips, read_au_results
from facet.au_detection.config import DetectorConfig
from facet.au_detection.detectors import AUResult
from facet.au_detection.displacement_analysis import compute_displacement_matrices, compute_expected_motion_ratios
from facet.au_detection.metrics import frame_classification_metrics
from facet.au_detection.temporal import TemporalAUAnalyzer, cross_correlation_with_truth
from facet.cli import build_parser
from facet.data import reference

_AUS = (1, 2, 6, 12)


def _pulse(n_frames, start, stop, height):
    """Return a sequence that is zero outside ``start``:``stop`` and ``height`` within."""
    sequence = np.zeros(n_frames)
    sequence[start:stop] = height
    return sequence


def _write_clip(beh, stem, animated, n_frames=40):
    """Write the three AU TSVs a detector produces for one clip."""
    beh.mkdir(parents=True, exist_ok=True)
    frames = {"frame_id": np.arange(n_frames)}
    for mode, height in (("presence", 1.0), ("intensity", 3.0), ("intensityRescaled", 0.6)):
        table = dict(frames)
        for au in _AUS:
            active = au in animated
            table[f"AU{au:02d}"] = _pulse(n_frames, 10, 30, height) if active else np.zeros(n_frames)
        pd.DataFrame(table).to_csv(beh / f"{stem}_desc-{mode}_beh.tsv", sep="\t", index=False)


def _stem(subject, task):
    """Return the derivative stem of one subject's clip of one task."""
    return f"sub-{subject}_task-{task}_recording-video"


def _write_values(beh, stem, values, n_frames):
    """Write a clip's three AU TSVs from per-AU frame values, with NaN as ``n/a``.

    ``values`` maps an AU id to its values per frame, written as presence,
    three times them as intensity and 0.6 times them as rescaled intensity.
    An AU missing from ``values`` has no column, so an empty mapping writes
    files holding ``frame_id`` alone.
    """
    beh.mkdir(parents=True, exist_ok=True)
    for mode, scale in (("presence", 1.0), ("intensity", 3.0), ("intensityRescaled", 0.6)):
        table = {"frame_id": np.arange(n_frames)}
        table.update({f"AU{au:02d}": scale * np.asarray(column, dtype=float) for au, column in values.items()})
        pd.DataFrame(table).to_csv(beh / f"{stem}_desc-{mode}_beh.tsv", sep="\t", index=False, na_rep="n/a")


def _warning_messages(record):
    """Return the text of each warning a ``pytest.warns`` block recorded."""
    return [str(warning.message) for warning in record]


@pytest.fixture
def dataset(tmp_path):
    """Create a dataset with derivatives from two detectors, two subjects and two tasks.

    ``task-AU12`` animates AU12 and ``task-AU06`` animates AU6, so the
    filename states the truth that ``--truth task-labels`` reads.
    """
    root = tmp_path / "ds"
    for detector in ("openface2", "pyfeat"):
        for subject in ("Ada", "Cooper"):
            beh = root / "derivatives" / f"facet-{detector}" / f"sub-{subject}" / "beh"
            for task, animated in (("AU12", {12}), ("AU06", {6})):
                _write_clip(beh, f"sub-{subject}_task-{task}_recording-video", animated)
    return root


@pytest.fixture
def session_dataset(tmp_path):
    """Create derivatives of one subject recorded in two sessions, from two detectors.

    Each session holds a ``task-AU12`` and a ``task-AU06`` clip, named with
    its ``ses`` entity and stored under ``sub-Ada/ses-<label>/beh``.
    """
    root = tmp_path / "ds"
    for detector in ("openface2", "pyfeat"):
        for session in ("01", "02"):
            beh = root / "derivatives" / f"facet-{detector}" / "sub-Ada" / f"ses-{session}" / "beh"
            for task, animated in (("AU12", {12}), ("AU06", {6})):
                _write_clip(beh, f"sub-Ada_ses-{session}_task-{task}_recording-video", animated)
    return root


def _parse(argv):
    """Parse an argument vector the way the console script does."""
    return build_parser().parse_args(argv)


def _invoke(argv):
    """Parse and dispatch, returning the exit code."""
    args = _parse(argv)
    return args.func(args)


# ---------------------------------------------------------------------------
# the derivative reader the three analyses share
# ---------------------------------------------------------------------------


def test_discover_finds_clips_with_and_without_sessions(session_dataset):
    """Verify clips under ``sub-*/beh`` and ``sub-*/ses-*/beh`` are found once each, filtered by subject.

    The two sessions' AU12 clips are two clips with stems of their own, each
    readable from its own files, and a subject filter selects that subject's
    clips in every session.
    """
    derivatives = session_dataset / "derivatives" / "facet-openface2"

    clips = discover_derivative_clips(derivatives)
    assert len(clips) == 4
    assert {beh.parent.name for _, _, beh in clips} == {"ses-01", "ses-02"}
    assert len({stem for _, stem, _ in clips}) == 4
    au12 = [(stem, beh) for _, stem, beh in clips if "task-AU12" in stem]
    assert len(au12) == 2
    assert all(len(read_au_results(beh, stem)) == 40 for stem, beh in au12)

    assert len(discover_derivative_clips(derivatives, subjects=["Ada"])) == 4
    assert discover_derivative_clips(derivatives, subjects=["Cooper"]) == []

    _write_clip(derivatives / "sub-Cooper" / "beh", "sub-Cooper_task-AU12_recording-video", {12})
    assert len(discover_derivative_clips(derivatives)) == 5
    assert {subject for subject, _, _ in discover_derivative_clips(derivatives, subjects=["Cooper"])} == {"Cooper"}


def test_read_au_results_rebuilds_the_frames(dataset):
    """Verify a clip's TSVs come back as the AUResult list the analyzers take.

    The clip is selected by its AU12 task name: the clips are sorted by path,
    so the first one animates AU6.
    """
    clips = discover_derivative_clips(dataset / "derivatives" / "facet-openface2")
    _, stem, beh = next(clip for clip in clips if "task-AU12" in clip[1])
    results = read_au_results(beh, stem)

    assert len(results) == 40
    assert sorted(results[0].au_intensity) == list(_AUS)
    assert results[0].frame_id == 0
    assert max(frame.au_intensity[12] for frame in results) > 0, "the animated AU must carry its values"
    assert max(frame.au_intensity[1] for frame in results) == 0, "an AU this clip does not animate stays zero"
    assert max(frame.au_presence[12] for frame in results) > 0, "presence is read as well as intensity"


def test_read_au_results_keeps_aus_that_have_presence_but_no_intensity(tmp_path):
    """Verify an AU reported for occurrence only is not dropped.

    PyAFAR reports occurrence for 12 AUs and intensity for 5 of them, so its
    presence file holds seven AUs its intensity file does not. The reader takes
    the AU columns from both files.
    """
    stem = "sub-Ada_task-AU01_recording-video"
    frames = np.arange(4)
    pd.DataFrame({"frame_id": frames, "AU01": [0.1, 0.8, 0.9, 0.2], "AU06": [0.0, 0.5, 0.6, 0.0]}).to_csv(
        tmp_path / f"{stem}_desc-presence_beh.tsv", sep="\t", index=False
    )
    pd.DataFrame({"frame_id": frames, "AU06": [0.0, 2.0, 3.0, 0.0]}).to_csv(
        tmp_path / f"{stem}_desc-intensity_beh.tsv", sep="\t", index=False
    )

    results = read_au_results(tmp_path, stem)

    assert [sorted(frame.au_presence) for frame in results] == [[1, 6]] * 4
    assert [frame.au_presence[1] for frame in results] == pytest.approx([0.1, 0.8, 0.9, 0.2])
    assert [sorted(frame.au_intensity) for frame in results] == [[6]] * 4
    assert [frame.au_intensity[6] for frame in results] == pytest.approx([0.0, 2.0, 3.0, 0.0])


def _write_table(path, frame_ids, values):
    """Write a derivative TSV with ``frame_id`` and one AU12 column."""
    pd.DataFrame({"frame_id": frame_ids, "AU12": values}).to_csv(path, sep="\t", index=False)


def test_read_au_results_pairs_presence_with_intensity_by_frame(tmp_path):
    """Verify each frame's presence is the one its frame_id carries, whatever the row order."""
    stem = "sub-Ada_task-AU12_recording-video"
    _write_table(tmp_path / f"{stem}_desc-intensity_beh.tsv", [0, 1, 2, 3], [0.0, 1.0, 2.0, 3.0])
    _write_table(tmp_path / f"{stem}_desc-presence_beh.tsv", [3, 2, 1, 0], [1.0, 1.0, 0.0, 0.0])

    results = read_au_results(tmp_path, stem)

    assert {frame.frame_id: frame.au_presence[12] for frame in results} == {0: 0.0, 1: 0.0, 2: 1.0, 3: 1.0}
    assert {frame.frame_id: frame.au_intensity[12] for frame in results} == {0: 0.0, 1: 1.0, 2: 2.0, 3: 3.0}


def test_read_au_results_refuses_files_covering_different_frames(tmp_path):
    """Verify presence and intensity files with different frame_ids raise ValueError.

    The presence file may be short, the intensity file may be short, or the
    two may cover the same number of different frames.
    """
    stem = "sub-Ada_task-AU12_recording-video"
    cases = {
        "presence-short": ([0, 1, 2, 3], [0, 1, 2]),
        "intensity-short": ([0, 1, 2], [0, 1, 2, 3]),
        "different-frames": ([0, 1, 2, 3], [0, 1, 2, 5]),
    }
    for intensity_frames, presence_frames in cases.values():
        _write_table(tmp_path / f"{stem}_desc-intensity_beh.tsv", intensity_frames, [1.0] * len(intensity_frames))
        _write_table(tmp_path / f"{stem}_desc-presence_beh.tsv", presence_frames, [1.0] * len(presence_frames))

        with pytest.raises(ValueError, match="frame"):
            read_au_results(tmp_path, stem)


# ---------------------------------------------------------------------------
# analyze temporal
# ---------------------------------------------------------------------------


def test_temporal_analyzes_every_session(session_dataset):
    """Verify the temporal analysis writes one activation table per clip across sessions, and a group summary."""
    assert _invoke(["analyze", "temporal", "--bids-dir", str(session_dataset), "--detector", "openface2"]) == 0

    output = session_dataset / "derivatives" / "facet-temporal-openface2"
    written = sorted(output.rglob("*_desc-temporal_beh.tsv"))

    assert len(written) == 4
    assert sum("ses-01" in path.name for path in written) == 2
    assert sum("ses-02" in path.name for path in written) == 2

    summary = json.loads((output / "group_summary.json").read_text())
    assert "clips" in summary
    assert "per_au" in summary
    assert str(12) in summary["per_au"] or 12 in summary["per_au"]


def test_temporal_reports_the_animated_activation(dataset):
    """Verify the activation found for the requested AU is the one the clip contains, for every clip.

    The fixture pulses from frame 10 to frame 30, so an onset and an offset
    inside that range is the detector responding to the animated signal.
    """
    argv = ["analyze", "temporal", "--bids-dir", str(dataset), "--detector", "openface2", "--aus", "12"]
    assert _invoke(argv) == 0

    output = dataset / "derivatives" / "facet-temporal-openface2"
    assert len(sorted(output.glob("sub-*/beh/*_desc-temporal_beh.tsv"))) == 4
    table = pd.read_csv(next(output.glob("sub-Ada/beh/*task-AU12*_desc-temporal_beh.tsv")), sep="\t")

    assert set(table["au_id"]) == {12}
    assert 5 <= int(table["onset_frame"].iloc[0]) <= 15
    assert 25 <= int(table["offset_frame"].iloc[0]) <= 35


def test_temporal_keeps_existing_output_unless_overwrite(dataset):
    """Verify a second run warns and leaves the files alone, and --overwrite replaces them."""
    argv = ["analyze", "temporal", "--bids-dir", str(dataset), "--detector", "openface2"]
    _invoke(argv)
    target = next((dataset / "derivatives" / "facet-temporal-openface2").glob("sub-*/beh/*.tsv"))
    target.write_text("sentinel\n")

    with pytest.warns(UserWarning, match="[Ss]kipping"):
        _invoke(argv)
    assert target.read_text() == "sentinel\n"

    _invoke([*argv, "--overwrite"])
    assert target.read_text() != "sentinel\n"


def test_temporal_rejects_a_frame_rate_of_zero(dataset):
    """Verify an impossible frame rate is refused, as the analyzer refuses it."""
    with pytest.raises(ValueError, match="fps"):
        _invoke(["analyze", "temporal", "--bids-dir", str(dataset), "--detector", "openface2", "--fps", "0"])


def test_temporal_returns_non_zero_without_derivatives(tmp_path):
    """Verify a dataset without derivatives exits non-zero."""
    (tmp_path / "ds").mkdir()

    assert _invoke(["analyze", "temporal", "--bids-dir", str(tmp_path / "ds"), "--detector", "openface2"]) == 1


def test_temporal_leaves_out_aus_and_clips_without_values(tmp_path):
    """Verify an AU without values in a clip, and a clip without any, are left out with warnings naming them.

    sub-A reports AU06 and AU12, sub-B has AU06 at ``n/a`` in every frame and
    sub-C was lost entirely. The run completes, sub-B's table holds AU12
    alone, and the group summary counts the two clips used and sub-A's AU06
    activation only. An AU named with --aus that a clip has no values for
    raises.
    """
    root = tmp_path / "ds"
    derivatives = root / "derivatives" / "facet-openface2"
    n_frames = 40
    lost = np.full(n_frames, np.nan)
    clips = {
        "A": {6: _pulse(n_frames, 10, 20, 1.0), 12: _pulse(n_frames, 15, 30, 1.0)},
        "B": {6: lost, 12: _pulse(n_frames, 15, 30, 1.0)},
        "C": {6: lost, 12: lost},
    }
    for subject, values in clips.items():
        _write_values(derivatives / f"sub-{subject}" / "beh", _stem(subject, "AU12"), values, n_frames)
    argv = ["analyze", "temporal", "--bids-dir", str(root), "--detector", "openface2"]

    with pytest.warns(UserWarning) as record:
        assert _invoke(argv) == 0

    messages = _warning_messages(record)
    assert any(_stem("B", "AU12") in text and re.search(r"AU ?0?6\b", text) for text in messages)
    assert any(_stem("C", "AU12") in text for text in messages)
    output = root / "derivatives" / "facet-temporal-openface2"
    table = pd.read_csv(output / "sub-B" / "beh" / f"{_stem('B', 'AU12')}_desc-temporal_beh.tsv", sep="\t")
    assert set(table["au_id"]) == {12}
    summary = json.loads((output / "group_summary.json").read_text())
    assert summary["clips"] == 2
    assert summary["per_au"]["6"]["n_activations"] == 1
    assert summary["per_au"]["12"]["n_activations"] == 2

    with pytest.raises(ValueError, match=r"AU ?0?6\b"):
        _invoke([*argv, "--aus", "6", "--overwrite"])


def test_temporal_refuses_an_offset_threshold_above_the_onset_threshold(monkeypatch, capsys, dataset):
    """Verify an offset threshold above the onset threshold is a usage error naming both, before any reading.

    The command exits with argparse's usage-error code 2, and no temporal
    output is written for the dataset's derivatives.
    """
    argv = ["analyze", "temporal", "--bids-dir", str(dataset), "--onset-threshold", "0.4"]

    code = _main(monkeypatch, [*argv, "--offset-threshold", "0.6"])

    error = capsys.readouterr().err
    assert code == 2
    assert "0.4" in error
    assert "0.6" in error
    assert not (dataset / "derivatives" / "facet-temporal-openface2").exists()


_EDGE_STEM = "sub-Ada_task-AU12_recording-video"


@pytest.fixture
def edge_dataset(tmp_path):
    """Create one 30-frame clip with activations at both clip edges and a presence-only AU.

    AU01 is present in frames 0-7 and has no intensity column, AU06 is
    active in frames 12-19, and AU12 in frames 24-29, the clip's last frame.
    AU06 and AU12 have intensity 3 where they are present.
    """
    root = tmp_path / "ds"
    beh = root / "derivatives" / "facet-openface2" / "sub-Ada" / "beh"
    beh.mkdir(parents=True)
    n_frames = 30
    pulses = {1: _pulse(n_frames, 0, 8, 1.0), 6: _pulse(n_frames, 12, 20, 1.0), 12: _pulse(n_frames, 24, 30, 1.0)}
    presence = {"frame_id": np.arange(n_frames), **{f"AU{au:02d}": pulse for au, pulse in pulses.items()}}
    intensity = {"frame_id": np.arange(n_frames), **{f"AU{au:02d}": 3.0 * pulses[au] for au in (6, 12)}}
    pd.DataFrame(presence).to_csv(beh / f"{_EDGE_STEM}_desc-presence_beh.tsv", sep="\t", index=False)
    pd.DataFrame(intensity).to_csv(beh / f"{_EDGE_STEM}_desc-intensity_beh.tsv", sep="\t", index=False)
    return root


def _temporal_tables(root, *extra):
    """Run ``analyze temporal`` without --aus on ``root`` and return the edge clip's activation and apex tables.

    ``extra`` holds further options, such as ``--use-intensity``.
    """
    assert _invoke(["analyze", "temporal", "--bids-dir", str(root), "--detector", "openface2", *extra]) == 0
    beh = root / "derivatives" / "facet-temporal-openface2" / "sub-Ada" / "beh"
    activations = pd.read_csv(beh / f"{_EDGE_STEM}_desc-temporal_beh.tsv", sep="\t")
    apexes = pd.read_csv(beh / f"{_EDGE_STEM}_desc-apex_beh.tsv", sep="\t")
    return activations, apexes


def test_temporal_flags_activations_cut_by_the_clip_edges(edge_dataset):
    """Verify truncated_start is True for the activation open at the first frame, truncated_end for the last.

    The activation inside the clip has both flags False.
    """
    activations, _ = _temporal_tables(edge_dataset)

    assert len(activations) == 3
    flags = {row.au_id: (row.truncated_start, row.truncated_end) for row in activations.itertuples()}
    assert flags == {1: (True, False), 6: (False, False), 12: (False, True)}


def test_temporal_without_aus_analyzes_the_presence_columns(edge_dataset):
    """Verify every AU column of the presence file is analyzed, including an AU with presence only.

    The presence-only AU contributes an activation row and no apex row,
    while an AU with intensity has its apex written.
    """
    activations, apexes = _temporal_tables(edge_dataset)

    assert sorted(set(activations["au_id"])) == [1, 6, 12]
    assert (activations["au_id"] == 1).sum() == 1
    assert 1 not in set(apexes["au_id"])
    assert 6 in set(apexes["au_id"])


def _edge_results(root):
    """Return the edge clip's frames as ``analyze temporal`` reads them from its derivatives."""
    return read_au_results(root / "derivatives" / "facet-openface2" / "sub-Ada" / "beh", _EDGE_STEM)


def _signal_velocity(results, au_id, use_intensity):
    """Return one AU's per-frame velocity in one signal, smoothed as the analyzer of ``analyze temporal`` does."""
    analyzer = TemporalAUAnalyzer()
    return analyzer.compute_velocity(analyzer.extract_au_sequence(results, au_id, use_intensity=use_intensity))


def _boundary_velocity(velocity, frame, truncated):
    """Return the velocity at a boundary frame, NaN for a boundary cut by the clip edge."""
    return np.nan if truncated else float(velocity[frame])


def _assert_activation_velocities(activations, results, intensity_aus):
    """Assert each activation row's velocities come from intensity for ``intensity_aus``, presence otherwise."""
    for row in activations.itertuples():
        velocity = _signal_velocity(results, row.au_id, use_intensity=row.au_id in intensity_aus)
        expected = (
            _boundary_velocity(velocity, row.onset_frame, row.truncated_start),
            _boundary_velocity(velocity, row.offset_frame, row.truncated_end),
        )
        assert (row.onset_velocity, row.offset_velocity) == pytest.approx(expected, nan_ok=True), row.au_id


def test_temporal_velocities_come_from_intensity_where_an_au_reports_one(edge_dataset):
    """Verify presence-detected activations carry intensity velocities for AUs with an intensity.

    AU06 and AU12 report an intensity three times their presence, so their
    onset and offset velocities are those of the intensity sequence at the
    frames the presence activations start and end, and ``velocity_signal``
    reads ``intensity``. AU01 reports presence only and keeps presence
    velocities, recorded as ``presence``.
    """
    activations, _ = _temporal_tables(edge_dataset)

    signals = {row.au_id: row.velocity_signal for row in activations.itertuples()}
    assert signals == {1: "presence", 6: "intensity", 12: "intensity"}
    _assert_activation_velocities(activations, _edge_results(edge_dataset), intensity_aus={6, 12})


def test_temporal_with_intensity_records_intensity_velocities(edge_dataset):
    """Verify --use-intensity takes activations and velocities from intensity, each row recording ``intensity``."""
    activations, _ = _temporal_tables(edge_dataset, "--use-intensity")

    assert sorted(set(activations["au_id"])) == [6, 12]
    assert set(activations["velocity_signal"]) == {"intensity"}
    _assert_activation_velocities(activations, _edge_results(edge_dataset), intensity_aus={6, 12})


@pytest.fixture
def saved_figures(monkeypatch):
    """Record each matplotlib figure saved during the test, keyed by file name, and save it as usual."""
    saved = {}
    original = Figure.savefig

    def record(self, fname, *args, **kwargs):
        """Keep the figure under the name of the file it is saved to, then save it."""
        saved[Path(str(fname)).name] = self
        return original(self, fname, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", record)
    return saved


def _velocity_line(figure, n_frames):
    """Return the per-frame values drawn in a figure's velocity panel."""
    axis = next(ax for ax in figure.axes if "velocity" in ax.get_ylabel().lower())
    lines = [np.asarray(line.get_ydata(), dtype=float) for line in axis.get_lines()]
    return next(values for values in lines if len(values) == n_frames)


def test_temporal_plot_draws_the_velocity_of_the_velocity_signal(edge_dataset, saved_figures):
    """Verify --plot draws AU06's intensity velocity and the presence velocity of the presence-only AU01."""
    _temporal_tables(edge_dataset, "--plot")
    results = _edge_results(edge_dataset)

    for au_id, use_intensity in ((6, True), (1, False)):
        figure = saved_figures[f"{_EDGE_STEM}_desc-temporal_au{au_id:02d}.png"]
        expected = _signal_velocity(results, au_id, use_intensity=use_intensity)
        np.testing.assert_allclose(
            _velocity_line(figure, len(results)), expected, equal_nan=True, err_msg=str(au_id)
        )


def _summary_with_nan(*args):
    """Return a summary holding NaN as a scalar, in a list and in dicts nested in dicts and lists."""
    nan = float("nan")
    return {
        "clips": 2,
        "score": nan,
        "per_au": {"12": {"mean": np.float64("nan"), "values": [1.0, nan]}},
        "pairs": [{"pearsonr": nan}],
    }


_SUMMARY_AS_WRITTEN = {
    "clips": 2,
    "score": None,
    "per_au": {"12": {"mean": None, "values": [1.0, None]}},
    "pairs": [{"pearsonr": None}],
}


def _one_displacement_matrix(**kwargs):
    """Return one random 5-frame displacement matrix for sub-Ada's AU12 clip, whatever the arguments."""
    return {("Ada", "AU12", None): np.abs(np.random.default_rng(3).normal(size=(5, 51)))}


def _refuse_constant(name):
    """Raise ValueError for ``NaN``, ``Infinity`` or ``-Infinity`` met while parsing JSON."""
    raise ValueError(f"The JSON text holds {name}, which the JSON standard does not define.")


def test_json_summaries_write_nan_as_null(monkeypatch, dataset):
    """Verify the temporal and the displacement group summaries write each NaN as null and parse as standard JSON.

    The summaries are replaced by one holding NaN at several depths; the
    values next to each NaN are kept.
    """
    monkeypatch.setattr(cli, "_temporal_summary", _summary_with_nan)
    monkeypatch.setattr(cli, "_compute_group_summary", _summary_with_nan)
    monkeypatch.setattr(displacement_analysis, "compute_displacement_matrices", _one_displacement_matrix)

    assert _invoke(["analyze", "temporal", "--bids-dir", str(dataset), "--detector", "openface2"]) == 0
    assert _invoke(["analyze", "displacement", "--bids-dir", str(dataset), "--detector", "openface2"]) == 0

    for analysis in ("temporal", "displacement"):
        text = (dataset / "derivatives" / f"facet-{analysis}-openface2" / "group_summary.json").read_text()
        assert json.loads(text, parse_constant=_refuse_constant) == _SUMMARY_AS_WRITTEN, analysis


# ---------------------------------------------------------------------------
# analyze displacement
# ---------------------------------------------------------------------------


def _write_landmark_clip(beh, stem, scale, n_frames=10, lost_landmarks=(), lost_pose=()):
    """Write a clip's landmarks3d and pose6dof TSVs, with ``n/a`` in the lost frames of each.

    Every landmark moves along Y by its own amount per frame, multiplied by
    ``scale``, and the head pose is zero in every frame.
    """
    beh.mkdir(parents=True, exist_ok=True)
    frames = np.arange(n_frames)
    landmarks = {"frame_id": frames}
    for index in range(68):
        landmarks[f"X_{index}"] = np.full(n_frames, index * 0.5)
        landmarks[f"Y_{index}"] = index * 0.3 + frames * 0.01 * scale * (1 + index % 5)
        landmarks[f"Z_{index}"] = np.full(n_frames, index * 0.1)
    pose = {"frame_id": frames, **{name: np.zeros(n_frames) for name in ("Tx", "Ty", "Tz", "Rx", "Ry", "Rz")}}
    for kind, table, lost in (("landmarks3d", landmarks, lost_landmarks), ("pose6dof", pose, lost_pose)):
        frame = pd.DataFrame(table)
        frame.loc[list(lost), frame.columns != "frame_id"] = np.nan
        frame.to_csv(beh / f"{stem}_desc-{kind}_beh.tsv", sep="\t", index=False, na_rep="n/a")


def test_displacement_leaves_out_clips_without_a_usable_reference(tmp_path):
    """Verify clips without landmarks, without head pose, or with a lost reference frame are left out.

    Ada's clip is complete and Bea's lost frame 5, so both are analyzed.
    Xan's landmarks and Zed's head pose hold no value in any frame, and
    Yul's reference frame 0 was lost. The run completes, a warning names
    each clip left out, only Ada and Bea get a displacement matrix, and the
    group summary records the two clips used as ``n_clips``.
    """
    root = tmp_path / "ds"
    derivatives = root / "derivatives" / "facet-openface2"
    clips = {
        "Ada": {"scale": 1},
        "Bea": {"scale": 2, "lost_landmarks": [5], "lost_pose": [5]},
        "Xan": {"scale": 3, "lost_landmarks": range(10)},
        "Yul": {"scale": 4, "lost_landmarks": [0], "lost_pose": [0]},
        "Zed": {"scale": 5, "lost_pose": range(10)},
    }
    for subject, options in clips.items():
        _write_landmark_clip(derivatives / f"sub-{subject}" / "beh", _stem(subject, "AU12"), **options)

    with pytest.warns(UserWarning) as record:
        assert _invoke(["analyze", "displacement", "--bids-dir", str(root), "--detector", "openface2"]) == 0

    messages = _warning_messages(record)
    for subject in ("Xan", "Yul", "Zed"):
        assert any(subject in text and "AU12" in text for text in messages), subject
    output = root / "derivatives" / "facet-displacement-openface2"
    written = sorted(path.name for path in output.rglob("*_desc-displacement_beh.tsv"))
    assert written == [f"sub-{subject}_task-AU12_desc-displacement_beh.tsv" for subject in ("Ada", "Bea")]
    summary = json.loads((output / "group_summary.json").read_text())
    assert summary["n_clips"] == 2
    assert summary["subjects"] == ["Ada", "Bea"]


# ---------------------------------------------------------------------------
# analyze compare
# ---------------------------------------------------------------------------


def test_compare_writes_correlations_and_a_summary(session_dataset):
    """Verify the per-AU agreement and a summary naming both detectors cover every clip of both sessions."""
    argv = ["analyze", "compare", "--bids-dir", str(session_dataset), "--detectors", "openface2", "pyfeat"]

    assert _invoke(argv) == 0

    output = session_dataset / "derivatives" / "facet-compare-openface2-pyfeat"
    table = pd.read_csv(output / "au_correlations.tsv", sep="\t")
    assert "au_id" in table.columns
    assert "correlation" in table.columns

    summary = json.loads((output / "summary.json").read_text())
    assert summary["detectors"] == ["openface2", "pyfeat"]
    assert summary["n_clips"] == 4
    assert "overlapping_aus" in summary


def test_compare_plot_labels_the_rdm_axes_by_clip(session_dataset, saved_figures):
    """Verify the comparison figure's RDM, built over the clips' peaks, labels both axes ``Clip``."""
    argv = ["analyze", "compare", "--bids-dir", str(session_dataset), "--detectors", "openface2", "pyfeat"]

    assert _invoke([*argv, "--plot"]) == 0

    figure = saved_figures["comparison-openface2-pyfeat.png"]
    rdm_axis = next(axis for axis in figure.axes if "RDM" in axis.get_title())
    for label in (rdm_axis.get_xlabel(), rdm_axis.get_ylabel()):
        assert "Clip" in label
        assert "Frame" not in label


def test_compare_refuses_a_clip_stem_found_in_two_directories(dataset):
    """Verify a stem matching derivative files of two subjects raises ValueError naming it.

    The stem carries no subject entity, so its files under ``sub-Ada`` and
    ``sub-Cooper`` cannot be told apart by name.
    """
    stem = "task-AU12_recording-video"
    for detector in ("openface2", "pyfeat"):
        for subject in ("Ada", "Cooper"):
            _write_clip(dataset / "derivatives" / f"facet-{detector}" / f"sub-{subject}" / "beh", stem, {12})

    with pytest.raises(ValueError, match=stem):
        _invoke(["analyze", "compare", "--bids-dir", str(dataset), "--detectors", "openface2", "pyfeat"])


# Peak per clip and AU of the two detectors in ``test_compare_pairs_each_au_over_the_clips_both_report``.
# None is an AU at ``n/a`` in every frame; an empty mapping is a clip without AU columns.
_FIRST_PEAKS = {
    "A": {1: 0.2, 12: 0.6},
    "B": {1: 0.9, 12: None},
    "C": {},
    "D": {1: 0.7, 12: 0.1},
    "E": {1: 0.4, 12: 0.95},
}
_SECOND_PEAKS = {
    "A": {1: 0.3, 12: 0.5},
    "B": {1: 0.8, 12: 0.3},
    "C": {1: 0.05, 12: 0.99},
    "D": {1: None, 12: 0.2},
    "E": {1: 0.1, 12: 0.7},
}


def _write_peaks(root, detector, peaks, n_frames=12):
    """Write one task-AU01 clip per subject whose AU values ramp from 0 to the given peak, or stay ``n/a``."""
    for subject, aus in peaks.items():
        values = {
            au: np.full(n_frames, np.nan) if peak is None else np.linspace(0.0, peak, n_frames)
            for au, peak in aus.items()
        }
        beh = root / "derivatives" / f"facet-{detector}" / f"sub-{subject}" / "beh"
        _write_values(beh, _stem(subject, "AU01"), values, n_frames)


def test_compare_pairs_each_au_over_the_clips_both_report(tmp_path):
    """Verify each AU is correlated over the clips both detectors report, paired by clip name.

    openface2 lost AU12 in sub-B and every AU in sub-C, and pyfeat lost AU01
    in sub-D, so AU01 is compared over sub-A, B and E and AU12 over sub-A, D
    and E, three clips each. A warning names each clip left out. The pooled
    correlation is taken over the six pairs both detectors report.
    """
    root = tmp_path / "ds"
    _write_peaks(root, "openface2", _FIRST_PEAKS)
    _write_peaks(root, "pyfeat", _SECOND_PEAKS)
    pooled = stats.spearmanr([0.2, 0.9, 0.4, 0.6, 0.1, 0.95], [0.3, 0.8, 0.1, 0.5, 0.2, 0.7])[0]

    with pytest.warns(UserWarning) as record:
        assert _invoke(["analyze", "compare", "--bids-dir", str(root), "--detectors", "openface2", "pyfeat"]) == 0

    messages = _warning_messages(record)
    for subject in ("B", "C", "D"):
        assert any(_stem(subject, "AU01") in text for text in messages), subject
    output = root / "derivatives" / "facet-compare-openface2-pyfeat"
    table = pd.read_csv(output / "au_correlations.tsv", sep="\t").set_index("au_id")
    assert table.loc[1, "n_clips"] == 3
    assert table.loc[12, "n_clips"] == 3
    assert table.loc[1, "correlation"] == pytest.approx(0.5)
    assert table.loc[12, "correlation"] == pytest.approx(1.0)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["correlation_pooled"] == pytest.approx(pooled)


def test_compare_exits_with_one_when_no_clip_pairs_an_au(tmp_path):
    """Verify the command exits with code 1 and writes no output when no AU has a clip both detectors report.

    Each detector reports AU01 in one clip and AU12 in the other, in the
    opposite clips, so neither AU has a pair of values from one clip.
    """
    root = tmp_path / "ds"
    _write_peaks(root, "openface2", {"A": {1: 0.5, 12: None}, "B": {1: None, 12: 0.5}})
    _write_peaks(root, "pyfeat", {"A": {1: None, 12: 0.5}, "B": {1: 0.5, 12: None}})

    with pytest.warns(UserWarning):
        code = _invoke(["analyze", "compare", "--bids-dir", str(root), "--detectors", "openface2", "pyfeat"])

    assert code == 1
    assert not (root / "derivatives" / "facet-compare-openface2-pyfeat").exists()


def test_compare_returns_non_zero_when_a_detector_is_missing(dataset):
    """Verify a detector with no derivatives makes the command exit with code 1."""
    code = _invoke(["analyze", "compare", "--bids-dir", str(dataset), "--detectors", "openface2", "pyafar"])

    assert code == 1


# ---------------------------------------------------------------------------
# analyze metrics
# ---------------------------------------------------------------------------


def _metrics_table(root, detector, *extra):
    """Run ``analyze metrics`` and return its per-AU table indexed by AU."""
    assert _invoke(["analyze", "metrics", "--bids-dir", str(root), "--detector", detector, *extra]) == 0
    table = pd.read_csv(root / "derivatives" / f"facet-metrics-{detector}" / "au_metrics.tsv", sep="\t")
    return table.set_index("au_id")


def test_metrics_scores_against_the_task_labels(session_dataset):
    """Verify the filename task label is the ground truth, each session's clip counting as its own.

    ``task-AU12`` animates AU12, so a detector that reports AU12 in exactly
    those clips scores perfectly, and the AUs it reports elsewhere do not.
    The whole-table scores are reported alongside the per-AU ones.
    """
    table = _metrics_table(session_dataset, "openface2", "--truth", "task-labels")
    summary = json.loads(
        (session_dataset / "derivatives" / "facet-metrics-openface2" / "summary.json").read_text()
    )

    assert table.loc[12, "f1"] == pytest.approx(1.0)
    assert table.loc[12, "positives"] == 2
    assert summary["n_clips"] == 4
    assert "subset_accuracy" in summary
    assert "hamming_loss" in summary
    assert summary["truth"] == "task-labels"


@pytest.fixture
def probability_dataset(tmp_path):
    """Create PyAFAR-shaped derivatives of occurrence probabilities, with one AU presence-only.

    AU12 has intensity and presence, with a low background probability of
    0.2 in every frame. AU01 has presence only, as seven of PyAFAR's AUs do,
    rising to 0.8 in the clips that animate it.
    """
    root = tmp_path / "ds"
    n_frames = 40
    for subject in ("Ada", "Cooper"):
        beh = root / "derivatives" / "facet-pyafar" / f"sub-{subject}" / "beh"
        beh.mkdir(parents=True)
        for task, animated in (("AU12", 12), ("AU01", 1)):
            stem = f"sub-{subject}_task-{task}_recording-video"
            presence = {
                "frame_id": np.arange(n_frames),
                "AU01": np.where(_pulse(n_frames, 10, 30, 1.0) > 0, 0.8, 0.1) if animated == 1 else 0.1,
                "AU12": np.where(_pulse(n_frames, 10, 30, 1.0) > 0, 0.9, 0.2) if animated == 12 else 0.2,
            }
            intensity = {
                "frame_id": np.arange(n_frames),
                "AU12": _pulse(n_frames, 10, 30, 3.0) if animated == 12 else np.zeros(n_frames),
            }
            pd.DataFrame(presence).to_csv(beh / f"{stem}_desc-presence_beh.tsv", sep="\t", index=False)
            pd.DataFrame(intensity).to_csv(beh / f"{stem}_desc-intensity_beh.tsv", sep="\t", index=False)
    return root


def test_metrics_scores_occurrence_probabilities(probability_dataset):
    """Verify a background probability below 0.5 is no detection, and a presence-only AU is scored.

    PyAFAR's presence is a probability; counting any value above 0 as a
    detection makes every AU a positive in every clip. The presence-only
    AU takes its ROC from the presence it reports.
    """
    table = _metrics_table(probability_dataset, "pyafar")

    assert table.loc[12, "precision"] == pytest.approx(1.0)
    assert table.loc[12, "f1"] == pytest.approx(1.0)
    assert 1 in table.index
    assert table.loc[1, "f1"] == pytest.approx(1.0)
    assert table.loc[1, "roc_auc"] == pytest.approx(1.0)


def test_metrics_leaves_out_clips_without_values_for_an_au(tmp_path):
    """Verify a clip without values for an AU is left out of that AU's scores, with a warning naming it.

    sub-E was lost entirely, its AU01 and AU12 at ``n/a`` in every frame,
    and sub-F's files hold no AU12 column. The detector reports the animated
    AU in every other clip, so the scores over the clips with values are
    perfect: AU01 over five clips and AU12 over four. Counting a clip
    without values as a negative prediction lowers AU12's F1.
    """
    root = tmp_path / "ds"
    n_frames = 12
    pulse = _pulse(n_frames, 3, 9, 1.0)
    rest = np.zeros(n_frames)
    lost = np.full(n_frames, np.nan)
    clips = {
        ("A", "AU12"): {1: rest, 12: pulse},
        ("B", "AU01"): {1: pulse, 12: rest},
        ("C", "AU12"): {1: rest, 12: pulse},
        ("D", "AU01"): {1: pulse, 12: rest},
        ("E", "AU12"): {1: lost, 12: lost},
        ("F", "AU01"): {1: pulse},
    }
    for (subject, task), values in clips.items():
        beh = root / "derivatives" / "facet-openface2" / f"sub-{subject}" / "beh"
        _write_values(beh, _stem(subject, task), values, n_frames)

    with pytest.warns(UserWarning) as record:
        table = _metrics_table(root, "openface2")

    messages = _warning_messages(record)
    assert any(_stem("E", "AU12") in text for text in messages)
    assert any(_stem("F", "AU01") in text for text in messages)
    assert table.loc[1, "n_clips"] == 5
    assert table.loc[12, "n_clips"] == 4
    for au in (1, 12):
        assert table.loc[au, "f1"] == pytest.approx(1.0), au
        assert table.loc[au, "roc_auc"] == pytest.approx(1.0), au


def test_metrics_whole_table_scores_use_the_clips_with_every_scored_au(tmp_path):
    """Verify subset accuracy and Hamming loss are computed over the clips with a value for every scored AU.

    sub-A and sub-B are detected correctly. sub-C animates AU12, which the
    detector misses, and its files hold no AU01 column, so it is scored for
    AU12 alone. Over sub-A and sub-B, subset accuracy is 1 and Hamming loss
    0; counting sub-C would give 2/3 and 1/6.
    """
    root = tmp_path / "ds"
    n_frames = 12
    pulse = _pulse(n_frames, 3, 9, 1.0)
    rest = np.zeros(n_frames)
    clips = {("A", "AU12"): {1: rest, 12: pulse}, ("B", "AU01"): {1: pulse, 12: rest}, ("C", "AU12"): {12: rest}}
    for (subject, task), values in clips.items():
        beh = root / "derivatives" / "facet-openface2" / f"sub-{subject}" / "beh"
        _write_values(beh, _stem(subject, task), values, n_frames)

    with pytest.warns(UserWarning):
        _metrics_table(root, "openface2")

    summary = json.loads((root / "derivatives" / "facet-metrics-openface2" / "summary.json").read_text())
    assert summary["n_clips"] == 3
    assert summary["n_clips_complete"] == 2
    assert summary["subset_accuracy"] == pytest.approx(1.0)
    assert summary["hamming_loss"] == pytest.approx(0.0)


def test_metrics_exits_with_one_for_a_clip_without_an_au_task_label(capsys, tmp_path):
    """Verify a task label that names no AU, as ``dataset convert`` writes for an expression, ends the run.

    sub-B's clip is ``task-happy``. The command exits with code 1, its
    message names the clip and says the task labels must read
    ``task-AU<n>``, and no metrics output is written.
    """
    root = tmp_path / "ds"
    n_frames = 12
    values = {1: np.zeros(n_frames), 12: _pulse(n_frames, 3, 9, 1.0)}
    for subject, task in (("A", "AU12"), ("B", "happy")):
        _write_values(
            root / "derivatives" / "facet-openface2" / f"sub-{subject}" / "beh",
            _stem(subject, task),
            values,
            n_frames,
        )

    code = _invoke(["analyze", "metrics", "--bids-dir", str(root), "--detector", "openface2"])

    captured = capsys.readouterr()
    message = captured.out + captured.err
    assert code == 1
    assert _stem("B", "happy") in message
    assert "task-AU" in message
    assert not (root / "derivatives" / "facet-metrics-openface2").exists()


@pytest.mark.parametrize("value", ["0", "-2"])
def test_metrics_refuses_a_minimum_below_one_frame(monkeypatch, capsys, tmp_path, value):
    """Verify --min-frames below 1 is a usage error naming the value, before any derivative is read."""
    argv = ["analyze", "metrics", "--bids-dir", str(tmp_path / "ds"), f"--min-frames={value}"]

    code = _main(monkeypatch, argv)

    error_lines = [line for line in capsys.readouterr().err.splitlines() if "error" in line]
    assert code == 2
    assert any(value in line for line in error_lines)


# ---------------------------------------------------------------------------
# the analysis parsers
# ---------------------------------------------------------------------------

_REQUIRED = {
    "temporal": ["--bids-dir", "ds"],
    "compare": ["--bids-dir", "ds", "--detectors", "openface2", "pyfeat"],
    "metrics": ["--bids-dir", "ds"],
    "alignment": ["--bids-dir", "ds"],
}

_DEFAULTS = {
    "temporal": {
        "bids_dir": Path("ds"),
        "detector": "openface2",
        "subjects": None,
        "aus": None,
        "fps": 30.0,
        "onset_threshold": 0.5,
        "offset_threshold": 0.5,
        "use_intensity": False,
        "output": None,
        "plot": False,
        "overwrite": False,
    },
    "compare": {
        "bids_dir": Path("ds"),
        "detectors": ["openface2", "pyfeat"],
        "subjects": None,
        "mode": "intensityRescaled",
        "output": None,
        "plot": False,
        "overwrite": False,
    },
    "metrics": {
        "bids_dir": Path("ds"),
        "detector": "openface2",
        "subjects": None,
        "truth": "task-labels",
        "unit": "clip",
        "truth_threshold": None,
        "prediction_threshold": None,
        "min_frames": 1,
        "output": None,
        "overwrite": False,
    },
    "alignment": {
        "bids_dir": Path("ds"),
        "detector": "openface2",
        "subjects": None,
        "max_lag": None,
        "output": None,
        "overwrite": False,
    },
}


def _settings(analysis, *extra):
    """Return the parsed options of ``facet analyze <analysis>`` without the dispatch keys."""
    args = vars(build_parser().parse_args(["analyze", analysis, *_REQUIRED[analysis], *extra]))
    return {key: value for key, value in args.items() if key not in ("func", "quiet", "command", "analysis_type")}


@pytest.mark.parametrize("analysis", sorted(_DEFAULTS))
def test_each_analysis_parses_to_its_defaults(analysis):
    """Verify the options and defaults of each analysis subcommand, and that --bids-dir is required."""
    assert _settings(analysis) == _DEFAULTS[analysis]

    with pytest.raises(SystemExit):
        build_parser().parse_args(["analyze", analysis, *_REQUIRED[analysis][2:]])


def test_analysis_options_convert_their_values():
    """Verify AU ids and --min-frames parse as ints, rates and thresholds as floats, and --output as a path."""
    settings = _settings(
        "temporal",
        "--aus",
        "1",
        "12",
        "--fps",
        "25",
        "--onset-threshold",
        "0.6",
        "--offset-threshold",
        "0.4",
        "--output",
        "out",
        "--overwrite",
    )

    assert (settings["aus"], settings["fps"], settings["onset_threshold"], settings["offset_threshold"]) == (
        [1, 12],
        25.0,
        0.6,
        0.4,
    )
    assert settings["output"] == Path("out")
    assert settings["overwrite"] is True
    assert _settings("metrics", "--min-frames", "3")["min_frames"] == 3


def test_every_detector_and_only_those_are_accepted():
    """Verify each of the five detectors parses for every analysis, and another is a usage error."""
    for analysis in ("temporal", "metrics", "alignment"):
        for detector in ("openface2", "openface3", "pyafar", "pyfeat", "afar_matlab"):
            assert _settings(analysis, "--detector", detector)["detector"] == detector
        with pytest.raises(SystemExit):
            _settings(analysis, "--detector", "openface9")


def test_unsupported_analysis_options_are_usage_errors():
    """Verify a comparison of one detector and an unsupported truth source make the parser exit."""
    with pytest.raises(SystemExit):
        _parse(["analyze", "compare", "--bids-dir", "ds", "--detectors", "openface2"])
    with pytest.raises(SystemExit):
        _settings("metrics", "--truth", "guess")
    with pytest.raises(SystemExit):
        _settings("metrics", "--unit", "video")


def test_metrics_and_alignment_options_convert_their_values():
    """Verify the frame-unit options of metrics and --max-lag of alignment parse to their types."""
    settings = _settings(
        "metrics", "--truth", "rig", "--unit", "frame", "--truth-threshold", "0.3", "--prediction-threshold", "0.5"
    )

    assert (settings["truth"], settings["unit"]) == ("rig", "frame")
    assert (settings["truth_threshold"], settings["prediction_threshold"]) == (0.3, 0.5)
    assert _settings("alignment", "--max-lag", "4")["max_lag"] == 4


def test_displacement_parses_the_landmark_map():
    """Verify --mapping defaults to the FACS map, accepts the region map, and refuses another."""
    parse = build_parser().parse_args

    assert parse(["analyze", "displacement", "--bids-dir", "ds"]).mapping == "facs"
    assert parse(["analyze", "displacement", "--bids-dir", "ds", "--mapping", "region"]).mapping == "region"
    with pytest.raises(SystemExit):
        parse(["analyze", "displacement", "--bids-dir", "ds", "--mapping", "jaw"])


# ---------------------------------------------------------------------------
# analyze metrics against the rig ground truth, and analyze alignment
# ---------------------------------------------------------------------------

_RIG_AUS = ("AU01", "AU02", "AU12")


def _rig_values(n_frames, shift):
    """Return rig activation of AU01, AU02 and AU12 over the frames, peaking mid-clip, with AU01 delayed."""
    ramp = np.concatenate([np.linspace(0, 1, n_frames // 2), np.linspace(1, 0, n_frames - n_frames // 2)])
    return {"AU01": np.roll(ramp, shift), "AU02": np.zeros(n_frames), "AU12": ramp}


def _write_rig(root, subject, stem, n_frames=20, shift=0):
    """Write one clip's rig ground truth under derivatives/groundtruth and return it as a table."""
    beh = root / "derivatives" / "groundtruth" / f"sub-{subject}" / "beh"
    beh.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame({"frame_id": np.arange(n_frames), **_rig_values(n_frames, shift)})
    table.to_csv(beh / f"{stem}_desc-rig_beh.tsv", sep="\t", index=False)
    return table


def _write_prediction(root, detector, subject, stem, values):
    """Write a clip's three AU tables from rescaled intensities per AU name, and return the rescaled table."""
    n_frames = len(next(iter(values.values())))
    beh = root / "derivatives" / f"facet-{detector}" / f"sub-{subject}" / "beh"
    beh.mkdir(parents=True, exist_ok=True)
    rescaled = pd.DataFrame({"frame_id": np.arange(n_frames), **values})
    for mode, frame in (("presence", rescaled.gt(0.5).astype(float)), ("intensity", rescaled * 5)):
        frame.assign(frame_id=np.arange(n_frames)).to_csv(
            beh / f"{stem}_desc-{mode}_beh.tsv", sep="\t", index=False
        )
    rescaled.to_csv(beh / f"{stem}_desc-intensityRescaled_beh.tsv", sep="\t", index=False)
    return rescaled


@pytest.fixture
def rig_dataset(tmp_path):
    """Create two clips with rig ground truth and openface2 predictions that follow it with noise."""
    root = tmp_path / "ds"
    rng = np.random.default_rng(7)
    clips = {}
    for subject, stem, shift in (
        ("Ada", _stem("Ada", "AU12"), 0),
        ("Pia", f"{_stem('Pia', 'AU12')}_variant-brows", 2),
    ):
        truth = _write_rig(root, subject, stem, shift=shift)
        noisy = {au: np.clip(truth[au] + rng.normal(0, 0.15, len(truth)), 0, 1) for au in _RIG_AUS}
        clips[stem] = (truth, _write_prediction(root, "openface2", subject, stem, noisy))
    return root, clips


def _run_frame_metrics(root, *extra):
    """Run frame-unit metrics against the rig and return the per-video table and the summary."""
    argv = ["analyze", "metrics", "--bids-dir", str(root), "--truth", "rig", "--unit", "frame", *extra]
    assert _invoke(argv) == 0
    output = root / "derivatives" / "facet-metrics-openface2"
    table = pd.read_csv(output / "frame_metrics.tsv", sep="\t").set_index("clip")
    return table, json.loads((output / "summary.json").read_text())


def test_frame_metrics_score_each_video_against_its_rig_ground_truth(rig_dataset):
    """Verify one row per video, scored over its frames and AUs as frame_classification_metrics scores it."""
    root, clips = rig_dataset

    table, summary = _run_frame_metrics(root)

    assert sorted(table.index) == sorted(clips)
    for stem, (truth, rescaled) in clips.items():
        expected = frame_classification_metrics(truth[list(_RIG_AUS)], rescaled[list(_RIG_AUS)])
        for key in ("TP", "FP", "TN", "FN", "TPR", "FPR", "F1", "AUC"):
            assert table.loc[stem, key] == pytest.approx(expected[key]), (stem, key)
    assert table.loc[sorted(clips)[1], "variant"] == "brows"
    assert summary["truth"] == "rig"
    assert summary["unit"] == "frame"
    assert (summary["truth_threshold"], summary["prediction_threshold"]) == (0.2, 0.2)
    assert summary["n_clips"] == 2
    assert summary["aus"] == list(_RIG_AUS)
    assert summary["mean_AUC"] == pytest.approx(table["AUC"].mean())


def test_frame_metrics_take_the_given_thresholds(rig_dataset):
    """Verify --truth-threshold and --prediction-threshold set where each side counts as active."""
    root, clips = rig_dataset

    table, summary = _run_frame_metrics(root, "--truth-threshold", "0.4", "--prediction-threshold", "0.6")

    stem = sorted(clips)[0]
    truth, rescaled = clips[stem]
    expected = frame_classification_metrics(
        truth[list(_RIG_AUS)], rescaled[list(_RIG_AUS)], truth_threshold=0.4, prediction_threshold=0.6
    )
    assert (table.loc[stem, "TP"], table.loc[stem, "FP"]) == (expected["TP"], expected["FP"])
    assert (summary["truth_threshold"], summary["prediction_threshold"]) == (0.4, 0.6)


def test_frame_metrics_score_the_aus_both_sides_report(rig_dataset):
    """Verify a rig AU the detector does not report is left out with a warning naming it."""
    root, clips = rig_dataset
    for stem, (truth, rescaled) in clips.items():
        subject = stem.split("_")[0][4:]
        _write_prediction(root, "openface2", subject, stem, {au: rescaled[au] for au in ("AU01", "AU12")})

    with pytest.warns(UserWarning, match="AU02"):
        _, summary = _run_frame_metrics(root, "--overwrite")

    assert summary["aus"] == ["AU01", "AU12"]


def test_frame_metrics_leave_out_a_video_without_ground_truth(rig_dataset):
    """Verify a detector clip without a rig table is left out with a warning naming it."""
    root, clips = rig_dataset
    stem = _stem("Cooper", "AU12")
    _write_prediction(root, "openface2", "Cooper", stem, {au: np.zeros(20) for au in _RIG_AUS})

    with pytest.warns(UserWarning, match=stem):
        table, _ = _run_frame_metrics(root)

    assert stem not in table.index


def test_frame_metrics_without_ground_truth_name_the_command_that_writes_it(capsys, rig_dataset):
    """Verify a dataset without derivatives/groundtruth exits with 1, naming facet dataset reference."""
    root, _ = rig_dataset
    for path in sorted((root / "derivatives" / "groundtruth").rglob("*.tsv")):
        path.unlink()

    code = _invoke(["analyze", "metrics", "--bids-dir", str(root), "--truth", "rig", "--unit", "frame"])

    assert code == 1
    assert "facet dataset reference" in capsys.readouterr().out


@pytest.mark.parametrize(
    "extra, named",
    [
        (["--truth", "rig"], "--unit frame"),
        (["--unit", "frame"], "--truth rig"),
        (["--truth-threshold", "0.3"], "--truth-threshold"),
        (["--prediction-threshold", "0.3"], "--prediction-threshold"),
    ],
    ids=["rig-without-frame", "frame-without-rig", "truth-threshold-for-clips", "prediction-threshold-for-clips"],
)
def test_frame_unit_options_belong_together(monkeypatch, capsys, rig_dataset, extra, named):
    """Verify the rig truth and the frame unit need each other, and the thresholds need the frame unit."""
    root, _ = rig_dataset

    code = _main(monkeypatch, ["analyze", "metrics", "--bids-dir", str(root), *extra])

    assert code == 2
    assert named in capsys.readouterr().err


def test_alignment_correlates_each_video_with_its_rig_ground_truth(rig_dataset):
    """Verify alignment writes each video's zero-lag r and its lag profile over a quarter of the trace."""
    root, clips = rig_dataset

    assert _invoke(["analyze", "alignment", "--bids-dir", str(root)]) == 0

    output = root / "derivatives" / "facet-alignment-openface2"
    table = pd.read_csv(output / "alignment.tsv", sep="\t").set_index("clip")
    profiles = pd.read_csv(output / "lag_profiles.tsv", sep="\t")
    summary = json.loads((output / "summary.json").read_text())
    for stem, (truth, rescaled) in clips.items():
        lags, correlation = cross_correlation_with_truth(truth[list(_RIG_AUS)], rescaled[list(_RIG_AUS)])
        assert table.loc[stem, "r"] == pytest.approx(correlation[lags == 0][0])
        profile = profiles[profiles["clip"] == stem]
        assert profile.lag.tolist() == lags.tolist()
        np.testing.assert_allclose(profile.correlation, correlation)
    assert lags.max() == 60 // 4
    assert summary["n_clips"] == 2
    assert summary["mean_r"] == pytest.approx(table["r"].mean())


def test_alignment_takes_a_lag_limit(rig_dataset):
    """Verify --max-lag sets the lag range of every profile."""
    root, _ = rig_dataset

    assert _invoke(["analyze", "alignment", "--bids-dir", str(root), "--max-lag", "2"]) == 0

    profiles = pd.read_csv(root / "derivatives" / "facet-alignment-openface2" / "lag_profiles.tsv", sep="\t")
    assert sorted(set(profiles.lag)) == [-2, -1, 0, 1, 2]


def test_alignment_leaves_out_a_video_whose_prediction_has_no_variance(rig_dataset):
    """Verify a clip whose detector output is constant is left out with a warning naming it."""
    root, clips = rig_dataset
    stem = sorted(clips)[0]
    _write_prediction(root, "openface2", stem.split("_")[0][4:], stem, {au: np.zeros(20) for au in _RIG_AUS})

    with pytest.warns(UserWarning, match=stem):
        assert _invoke(["analyze", "alignment", "--bids-dir", str(root)]) == 0

    table = pd.read_csv(root / "derivatives" / "facet-alignment-openface2" / "alignment.tsv", sep="\t")
    assert stem not in set(table["clip"])


# ---------------------------------------------------------------------------
# analyze displacement: the expected-motion ratio of each recording
# ---------------------------------------------------------------------------


def test_displacement_tabulates_each_recordings_ratio_under_the_chosen_map(tmp_path):
    """Verify expected_motion_ratios.tsv holds one row per recording, as compute_expected_motion_ratios gives."""
    root = tmp_path / "ds"
    derivatives = root / "derivatives" / "facet-openface2"
    for subject, scale in (("Ada", 1), ("Bea", 2)):
        _write_landmark_clip(derivatives / f"sub-{subject}" / "beh", _stem(subject, "AU12"), scale)

    assert _invoke(["analyze", "displacement", "--bids-dir", str(root), "--mapping", "region"]) == 0

    table = pd.read_csv(
        root / "derivatives" / "facet-displacement-openface2" / "expected_motion_ratios.tsv", sep="\t"
    )
    expected = compute_expected_motion_ratios(compute_displacement_matrices(root), mapping="region")
    assert table[["Avatar", "Animation"]].values.tolist() == [["Ada", "AU12"], ["Bea", "AU12"]]
    np.testing.assert_allclose(table.ratio, expected.ratio)


def test_displacement_ratio_table_leaves_out_a_task_without_an_au(tmp_path):
    """Verify recordings whose task names no AU get no ratio row, with a warning naming the task."""
    root = tmp_path / "ds"
    derivatives = root / "derivatives" / "facet-openface2"
    for subject, scale in (("Ada", 1), ("Bea", 2)):
        for task in ("AU12", "smile"):
            _write_landmark_clip(derivatives / f"sub-{subject}" / "beh", _stem(subject, task), scale)

    with pytest.warns(UserWarning, match="smile"):
        assert _invoke(["analyze", "displacement", "--bids-dir", str(root)]) == 0

    table = pd.read_csv(
        root / "derivatives" / "facet-displacement-openface2" / "expected_motion_ratios.tsv", sep="\t"
    )
    assert table[["Avatar", "Animation"]].values.tolist() == [["Ada", "AU12"], ["Bea", "AU12"]]


# ---------------------------------------------------------------------------
# facet dataset reference
# ---------------------------------------------------------------------------


def _fake_fetch(calls):
    """Return a fetch_reference_analysis replacement that writes one rig matrix and records its target."""

    def fetch(save_dir, commit=reference.REFERENCE_COMMIT):
        """Write the rig matrix of Ada's AU12 clip under save_dir and return the dataset directory."""
        calls.append(Path(save_dir))
        dataset = Path(save_dir) / reference.REFERENCE_DATASET
        (dataset / "sourcedata").mkdir(parents=True)
        values = np.linspace(0, 1, 60 * 11).reshape(60, 11)
        savemat(str(dataset / "sourcedata" / "Ada_actualValues_anim_AU12.mat"), {"actual_mat": values})
        return dataset

    return fetch


def test_dataset_reference_fetches_into_the_output_directory(monkeypatch, capsys, tmp_path):
    """Verify the reference dataset lands under --output and the command prints where."""
    calls = []
    monkeypatch.setattr(reference, "fetch_reference_analysis", _fake_fetch(calls))

    assert _invoke(["dataset", "reference", "--output", str(tmp_path / "reference")]) == 0

    assert calls == [tmp_path / "reference"]
    assert str(tmp_path / "reference" / "ds-au_detection_mh") in capsys.readouterr().out


def test_dataset_reference_writes_the_rig_ground_truth_into_a_bids_dataset(monkeypatch, tmp_path):
    """Verify --bids-dir converts the fetched rig ground truth into that dataset's derivatives."""
    monkeypatch.setattr(reference, "fetch_reference_analysis", _fake_fetch([]))
    bids = tmp_path / "ds"
    bids.mkdir()
    (bids / "dataset_description.json").write_text(json.dumps({"Name": "ds", "BIDSVersion": "1.8.0"}))

    argv = ["dataset", "reference", "--output", str(tmp_path / "reference"), "--bids-dir", str(bids)]
    assert _invoke(argv) == 0

    written = (
        bids
        / "derivatives"
        / "groundtruth"
        / "sub-Ada"
        / "beh"
        / "sub-Ada_task-AU12_recording-video_desc-rig_beh.tsv"
    )
    assert written.is_file()


def test_dataset_reference_defaults_to_the_data_directory():
    """Verify --output defaults to ./data/AU_detection_MH_project and --bids-dir to none."""
    args = build_parser().parse_args(["dataset", "reference"])

    assert args.output == Path("data/AU_detection_MH_project")
    assert args.bids_dir is None


# ---------------------------------------------------------------------------
# AFAR through MATLAB
# ---------------------------------------------------------------------------


def test_the_afar_toolbox_reaches_the_detector(monkeypatch, detection_calls):
    """Verify --afar-toolbox becomes the toolbox_path extra parameter of an afar_matlab run."""
    code = _main(
        monkeypatch, ["detect", "video", "clip.mp4", "--detector", "afar_matlab", "--afar-toolbox", "AFAR"]
    )

    assert code == 0
    assert detection_calls[0][1]["detector"] == "afar_matlab"
    assert detection_calls[0][1]["extra_params_overrides"]["toolbox_path"] == "AFAR"


def test_the_afar_toolbox_is_refused_for_another_detector(monkeypatch, capsys, detection_calls):
    """Verify --afar-toolbox with another detector is a usage error naming the flag, and nothing runs."""
    code = _main(
        monkeypatch, ["detect", "bids", "--bids-dir", "ds", "--detector", "pyfeat", "--afar-toolbox", "AFAR"]
    )

    assert code == 2
    assert "--afar-toolbox" in capsys.readouterr().err
    assert detection_calls == []


# ---------------------------------------------------------------------------
# facet detect: flags only py-feat reads, and inputs without videos
# ---------------------------------------------------------------------------


def _leave_logging_alone(quiet=False):
    """Leave the ``facet`` logger as the test session configured it."""


def _main(monkeypatch, argv):
    """Run the console entry point on ``argv``, keeping its logging setup out, and return its exit code."""
    monkeypatch.setattr(cli, "_configure_logging", _leave_logging_alone)
    monkeypatch.setattr(sys, "argv", ["facet", *argv])
    with pytest.raises(SystemExit) as exited:
        cli.main()
    return exited.value.code


@pytest.fixture
def detection_calls(monkeypatch):
    """Replace the three detection entry points with fakes that record each call."""
    calls = []

    def fake_video(**kwargs):
        """Record a single-video run and report no frames."""
        calls.append(("video", kwargs))
        return []

    def fake_bids(**kwargs):
        """Record a BIDS run and report that nothing was processed."""
        calls.append(("bids", kwargs))
        return {"videos_processed": 0, "subjects": [], "output_files": []}

    def fake_directory(**kwargs):
        """Record a directory run and report that nothing was processed."""
        calls.append(("directory", kwargs))
        return {"videos_processed": 0, "output_files": [], "project_dir": None}

    monkeypatch.setattr(api, "detect_aus_from_video", fake_video)
    monkeypatch.setattr(bids_processing, "process_bids_openface", fake_bids)
    monkeypatch.setattr(bids_processing, "process_video_directory", fake_directory)
    return calls


class _IdleDetector:
    """Detector stand-in that holds a configuration and detects nothing."""

    def __init__(self, config=None):
        """Keep the given configuration, or a default one."""
        self.config = config or DetectorConfig(model_name="idle")
        self.is_initialized = True

    def detect_video(self, video_path, **kwargs):
        """Report no frames for any video."""
        return []


@pytest.mark.parametrize(
    "subcommand, detector, flag, value",
    [
        (["detect", "bids", "--bids-dir", "ds"], "openface2", "--num-workers", "2"),
        (["detect", "directory", "--input-dir", "recordings"], "openface3", "--output-size", "400"),
        (["detect", "video", "clip.mp4"], "pyafar", "--face-model", "faceboxes"),
    ],
    ids=["bids-num-workers", "directory-output-size", "video-face-model"],
)
def test_a_pyfeat_flag_is_refused_for_another_detector(
    monkeypatch, capsys, detection_calls, subcommand, detector, flag, value
):
    """Verify the command exits non-zero naming the flag, and detects nothing."""
    code = _main(monkeypatch, [*subcommand, "--detector", detector, flag, value])

    assert code not in (0, None)
    assert flag in capsys.readouterr().err
    assert detection_calls == []


def test_detect_bids_without_videos_fails(monkeypatch, tmp_path):
    """Verify a BIDS dataset holding no video ends ``detect bids`` with an error naming it."""
    root = tmp_path / "ds"
    (root / "sub-Ada" / "beh").mkdir(parents=True)
    (root / "dataset_description.json").write_text(json.dumps({"Name": "ds", "BIDSVersion": "1.8.0"}))
    monkeypatch.setattr(bids_processing, "OpenFace2Detector", _IdleDetector)

    with pytest.raises(ValueError, match="[Nn]o video") as raised:
        _main(monkeypatch, ["detect", "bids", "--bids-dir", str(root), "--detector", "openface2"])

    assert str(root) in str(raised.value)


def test_detect_directory_without_videos_fails(monkeypatch, tmp_path):
    """Verify a directory holding no video ends ``detect directory`` with an error naming it."""
    source = tmp_path / "recordings"
    source.mkdir()
    (source / "notes.txt").write_text("no video here")
    monkeypatch.setattr(bids_processing, "OpenFace2Detector", _IdleDetector)
    argv = ["detect", "directory", "--input-dir", str(source), "--output", str(tmp_path / "out")]

    with pytest.raises(ValueError, match="[Nn]o video") as raised:
        _main(monkeypatch, argv)

    assert str(source) in str(raised.value)


# ---------------------------------------------------------------------------
# facet detect images
# ---------------------------------------------------------------------------


class _UnnumberedImageDetector:
    """Detector stand-in that reports AU12 for each image with no frame id, as single-image detection does."""

    def __init__(self):
        """Start initialized, with a configuration of its own."""
        self.config = DetectorConfig(model_name="images")
        self.is_initialized = True

    def detect_batch(self, images):
        """Return one AU12 result per image, its frame_id None."""
        return [AUResult(au_presence={12: 1.0}, au_intensity={12: 2.0}) for _ in images]


def _unnumbered_image_detector(name, config=None):
    """Return a :class:`_UnnumberedImageDetector` for any detector name."""
    return _UnnumberedImageDetector()


def _write_images(directory, n_images):
    """Write ``n_images`` small gray PNG images into ``directory`` and return their paths."""
    paths = []
    for index in range(n_images):
        path = directory / f"face{index}.png"
        cv2.imwrite(str(path), np.full((16, 16, 3), 40 * index, dtype=np.uint8))
        paths.append(path)
    return paths


@pytest.mark.parametrize("batch", [[], ["--batch-size", "2"]], ids=["one-batch", "batches-of-two"])
def test_detect_images_numbers_each_row_by_its_image_position(monkeypatch, tmp_path, batch):
    """Verify each written row's frame_id is its image's position in the input list, from 0, across batches."""
    monkeypatch.setattr(api, "_create_detector", _unnumbered_image_detector)
    images = [str(path) for path in _write_images(tmp_path, 3)]
    target = tmp_path / "aus.csv"

    assert _invoke(["detect", "images", *images, "--detector", "pyfeat", "--output", str(target), *batch]) == 0

    assert pd.read_csv(target)["frame_id"].tolist() == [0, 1, 2]


# ---------------------------------------------------------------------------
# running the module
# ---------------------------------------------------------------------------


def test_the_module_runs_with_python_m():
    """Verify ``python -m facet.cli --help`` exits with 0 and prints the usage of the facet command."""
    repository = Path(cli.__file__).resolve().parents[1]

    completed = subprocess.run(
        [sys.executable, "-m", "facet.cli", "--help"],
        cwd=repository,
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.startswith("usage: facet")
    assert "analyze" in completed.stdout
