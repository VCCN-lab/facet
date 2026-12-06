"""Tests of ``AUVisualizer`` in ``facet.au_detection.visualization``.

All figures are rendered on the non-interactive Agg backend.
"""

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from facet.au_detection.config import AU_NAMES  # noqa: E402
from facet.au_detection.detectors import AUResult  # noqa: E402
from facet.au_detection.temporal import TemporalAUAnalyzer  # noqa: E402
from facet.au_detection.visualization import AUVisualizer  # noqa: E402


@pytest.fixture
def visualizer():
    """Return an AUVisualizer on the default style."""
    return AUVisualizer()


@pytest.fixture(autouse=True)
def close_figures():
    """Close every figure after each test."""
    yield
    plt.close("all")


@pytest.fixture
def au_activations():
    """Return per-AU activation arrays for three AUs over 30 frames."""
    rng = np.random.default_rng(21)
    return {au: rng.random(30) for au in (1, 6, 12)}


@pytest.fixture
def frame_results():
    """Return twenty frames of AUResult carrying intensities for two AUs."""
    rng = np.random.default_rng(22)
    return [
        AUResult(
            au_presence={1: float(rng.integers(0, 2)), 12: float(rng.integers(0, 2))},
            au_intensity={1: float(rng.random() * 5), 12: float(rng.random() * 5)},
            frame_id=i,
        )
        for i in range(20)
    ]


def _peak_marker(axis):
    """Return the line carrying the cross-correlation peak marker.

    Parameters
    ----------
    axis : matplotlib.axes.Axes
        Axis produced by ``plot_cross_correlation``.

    Returns
    -------
    matplotlib.lines.Line2D
        The marker line, selected by its label.
    """
    markers = [line for line in axis.get_lines() if line.get_label() == "Max correlation"]
    assert len(markers) == 1, "expected exactly one labeled peak marker"
    return markers[0]


def test_visualizer_rejects_an_unknown_style():
    """Verify an unknown style name raises OSError."""
    with pytest.raises(OSError):
        AUVisualizer(style="not-a-real-style")


# ---------------------------------------------------------------------------
# plot_au_heatmap
# ---------------------------------------------------------------------------


def test_plot_au_heatmap_without_a_time_axis(visualizer, au_activations):
    """Verify a Figure of the requested size, one sorted row per AU, the title and frame labels."""
    figure = visualizer.plot_au_heatmap(au_activations, figsize=(8, 4))
    axis = figure.axes[0]

    assert isinstance(figure, Figure)
    assert tuple(figure.get_size_inches()) == (8.0, 4.0)
    assert [text.get_text() for text in axis.get_yticklabels()] == [
        AU_NAMES.get(au, f"AU{au}") for au in sorted(au_activations)
    ]
    assert axis.get_title() == "AU Activation Heatmap"
    assert axis.get_ylabel() == "Action Unit"
    assert axis.get_xlabel() == "Frame"


def test_plot_au_heatmap_labels_the_x_axis_with_the_time_axis(visualizer, au_activations):
    """Verify each x tick is labeled with the time_axis value of its column, and the x label is in seconds.

    seaborn centers a column's tick at the column index plus 0.5 and may
    place a tick on a subset of the columns.
    """
    time_axis = np.linspace(0.0, 3.0, 30)
    figure = visualizer.plot_au_heatmap(au_activations, time_axis=time_axis)
    axis = figure.axes[0]
    ticks = [(tick, label.get_text()) for tick, label in zip(axis.get_xticks(), axis.get_xticklabels())]
    labeled = [(tick, text) for tick, text in ticks if text]

    assert labeled, "no tick labels are drawn, so time_axis has no effect"
    for tick, text in labeled:
        assert float(text) == pytest.approx(time_axis[int(tick - 0.5)], abs=0.005), tick
    assert axis.get_xlabel() == "Time (s)"


# ---------------------------------------------------------------------------
# plot_au_intensities
# ---------------------------------------------------------------------------


def test_plot_au_intensities_plots_every_au_found(visualizer, frame_results):
    """Verify a Figure with one panel per AU in the results and the frame label on the bottom panel."""
    figure = visualizer.plot_au_intensities(frame_results)

    assert isinstance(figure, Figure)
    assert len(figure.axes) == 2
    assert figure.axes[-1].get_xlabel() == "Frame"


def _intensity_results(scale):
    """Return twenty frames of AU12 intensity rising to ``scale``."""
    return [AUResult(au_intensity={12: scale * i / 19}, frame_id=i) for i in range(20)]


def test_plot_au_intensities_plots_the_requested_au_on_the_detectors_scale(visualizer):
    """Verify one titled panel holding the AU's values, its y axis spanning a 0-1 or a 0-5 scale."""
    for scale in (1.0, 5.0):
        results = _intensity_results(scale)

        axis = visualizer.plot_au_intensities(results, au_list=[12]).axes
        bottom, top = axis[0].get_ylim()

        assert len(axis) == 1, scale
        assert axis[0].get_title(loc="left") == AU_NAMES.get(12, "AU12")
        assert axis[0].get_lines()[0].get_ydata() == pytest.approx([r.au_intensity[12] for r in results])
        assert bottom <= 0.0, scale
        assert scale <= top <= 1.25 * scale, scale


def test_plot_au_intensities_draws_a_frame_without_a_value_as_a_gap(visualizer):
    """Verify a frame missing the AU and a frame with a NaN intensity are drawn as NaN, the others as reported."""
    values = [0.5 * frame for frame in range(8)]
    results = [
        AUResult(au_intensity={} if frame == 3 else {12: np.nan if frame == 5 else values[frame]}, frame_id=frame)
        for frame in range(8)
    ]
    expected = np.array(values)
    expected[[3, 5]] = np.nan

    axis = visualizer.plot_au_intensities(results).axes[0]

    assert np.asarray(axis.get_lines()[0].get_ydata(), dtype=float) == pytest.approx(expected, nan_ok=True)


# ---------------------------------------------------------------------------
# plot_temporal_dynamics
# ---------------------------------------------------------------------------


def test_plot_temporal_dynamics_defaults_to_activation_and_velocity(visualizer):
    """Verify two panels by default: the sequence under the AU's name, and its gradient."""
    sequence = np.linspace(0, 1, 30) ** 2

    figure = visualizer.plot_temporal_dynamics(sequence, au_id=12)

    assert len(figure.axes) == 2
    assert AU_NAMES.get(12, "AU12") in figure.axes[0].get_title()
    assert figure.axes[0].get_lines()[0].get_ydata() == pytest.approx(sequence)
    assert figure.axes[1].get_lines()[0].get_ydata() == pytest.approx(np.gradient(sequence))


def test_plot_temporal_dynamics_panels_follow_the_switches(visualizer):
    """Verify activation alone gives one panel and activation, velocity and acceleration three."""
    sequence = np.linspace(0, 1, 30)

    alone = visualizer.plot_temporal_dynamics(sequence, au_id=12, show_velocity=False, show_acceleration=False)
    every = visualizer.plot_temporal_dynamics(sequence, au_id=12, show_velocity=True, show_acceleration=True)

    assert len(alone.axes) == 1
    assert len(every.axes) == 3


def test_plot_temporal_dynamics_velocity_bridges_a_missing_frame(visualizer):
    """Verify the velocity panel is the analyzer's gap-aware velocity, NaN at the gap and finite beside it."""
    sequence = np.linspace(0, 1, 30) ** 2
    sequence[10] = np.nan

    figure = visualizer.plot_temporal_dynamics(sequence, au_id=12)
    velocity = np.asarray(figure.axes[1].get_lines()[0].get_ydata(), dtype=float)

    assert velocity == pytest.approx(TemporalAUAnalyzer().compute_velocity(sequence), nan_ok=True)
    assert np.isnan(velocity[10])
    assert np.isfinite(velocity[[9, 11]]).all()


# ---------------------------------------------------------------------------
# plot_cross_correlation and plot_displacement_heatmap
# ---------------------------------------------------------------------------


def test_plot_cross_correlation_marks_the_largest_magnitude(visualizer):
    """Verify a Figure titled with both AUs, labeled axes and the marker on the largest absolute value."""
    lags = np.arange(-3, 4)
    correlation = np.array([0.1, 0.2, 0.3, 0.1, -0.9, 0.2, 0.1])

    figure = visualizer.plot_cross_correlation(correlation, lags, 6, 12)
    axis = figure.axes[0]
    marker = _peak_marker(axis)

    assert isinstance(figure, Figure)
    assert AU_NAMES.get(6, "AU6") in axis.get_title()
    assert AU_NAMES.get(12, "AU12") in axis.get_title()
    assert axis.get_xlabel() == "Lag (frames)"
    assert axis.get_ylabel() == "Correlation"
    assert marker.get_xdata() == pytest.approx([1])
    assert marker.get_ydata() == pytest.approx([-0.9])


def test_plot_displacement_heatmap(visualizer):
    """Verify the title, axis labels, landmarks numbered from 1 at the top and a labeled colorbar."""
    matrix = np.random.default_rng(23).random((40, 51))

    figure = visualizer.plot_displacement_heatmap(matrix, title="sub-Ada task-AU01")
    axis = figure.axes[0]
    bottom, top = axis.get_ylim()

    assert isinstance(figure, Figure)
    assert axis.get_title() == "sub-Ada task-AU01"
    assert axis.get_xlabel() == "Frames"
    assert axis.get_ylabel() == "Landmarks"
    assert axis.get_yticklabels()[0].get_text() == "1"
    assert bottom > top
    assert len(figure.axes) == 2
    assert figure.axes[1].get_ylabel() == "Euclidean distance"


# ---------------------------------------------------------------------------
# overlay_au_on_face
# ---------------------------------------------------------------------------


def test_overlay_default_style_draws_on_a_copy(visualizer):
    """Verify the default text style marks the returned image and leaves the input unchanged."""
    image = np.zeros((60, 200, 3), dtype=np.uint8)
    result = AUResult(au_presence={6: 1.0}, au_intensity={6: 3.0})

    overlay = visualizer.overlay_au_on_face(image, result)

    assert overlay.shape == image.shape
    assert overlay.any(), "the default overlay style left the image untouched"
    assert np.all(image == 0)


class _TextRecorder:
    """Stands in for OpenCV in the text overlay, recording each text written."""

    FONT_HERSHEY_SIMPLEX = 0

    def __init__(self):
        """Start with no text recorded."""
        self.texts = []

    def putText(self, image, text, *args):  # noqa: N802
        """Record the text that would be drawn."""
        self.texts.append(text)

    def module(self):
        """Return this recorder as the OpenCV module the visualizer draws with."""
        return self


def test_overlay_labels_a_presence_only_au_with_its_presence(visualizer, monkeypatch):
    """Verify an AU with an intensity is labeled with it, and an AU with presence alone with its presence.

    AU 28 reports a presence of 0.8 and no intensity, as a presence-only AU
    of OpenFace 2.x or PyAFAR does, so its label carries 0.8 and no 0.0.
    """
    recorder = _TextRecorder()
    monkeypatch.setattr(visualizer, "_get_cv2", recorder.module)
    result = AUResult(au_presence={12: 1.0, 28: 0.8}, au_intensity={12: 2.5})

    visualizer.overlay_au_on_face(np.zeros((80, 200, 3), dtype=np.uint8), result)

    labels = {text.split()[0].rstrip(":"): text for text in recorder.texts}
    assert set(labels) == {"AU12", "AU28"}
    assert "2.5" in labels["AU12"]
    assert "0.8" in labels["AU28"]
    assert "0.0" not in labels["AU28"]


def test_overlay_landmarks_style_draws_points(visualizer):
    """Verify the landmark style marks the returned image."""
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    landmarks = np.array([[10, 10], [20, 20], [30, 30]], dtype=float)
    result = AUResult(au_presence={12: 1.0}, au_intensity={12: 3.0}, landmarks=landmarks)

    overlay = visualizer.overlay_au_on_face(image, result, style="landmarks")

    assert np.any(overlay != 0)


def _marked_pixels(image):
    """Return the (row, column) of every pixel of an image that is not black."""
    return {(int(row), int(column)) for row, column in np.argwhere(image.any(axis=2))}


def _near(pixels, centers, radius=4):
    """Return whether every pixel lies within ``radius`` pixels of one of ``centers``, given as (row, column)."""
    return all(any(np.hypot(row - r, column - c) <= radius for r, c in centers) for row, column in pixels)


def test_overlay_draws_normalized_pyafar_landmarks_at_their_pixel_positions(visualizer):
    """Verify PyAFAR landmarks, fractions of the image size, are drawn at x * width and y * height.

    The image is 200 pixels wide and 100 high. PyAFAR's (0.75, 0.2) and
    (0.25, 0.5) land at column 150, row 20 and column 50, row 50. OpenFace
    3.0's pixel landmarks (150, 20) and (50, 50) land at the same places,
    and nothing is drawn anywhere else.
    """
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    centers = [(20, 150), (50, 50)]
    normalized = AUResult(
        au_presence={12: 0.9}, landmarks=np.array([[0.75, 0.2], [0.25, 0.5]]), metadata={"detector": "pyafar"}
    )
    pixels = AUResult(
        au_presence={12: 1.0},
        landmarks=np.array([[150.0, 20.0], [50.0, 50.0]]),
        metadata={"detector": "openface3"},
    )

    for result in (normalized, pixels):
        overlay = visualizer.overlay_au_on_face(image, result, style="landmarks")
        marked = _marked_pixels(overlay)

        assert all(center in marked for center in centers), result.metadata["detector"]
        assert _near(marked, centers), f"{result.metadata['detector']}: a point is drawn away from the landmarks"


def test_overlay_landmarks_style_without_landmarks_raises(visualizer):
    """Verify the landmark style on a result carrying no landmarks raises ValueError."""
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    result = AUResult(au_presence={12: 1.0}, au_intensity={12: 3.0})

    with pytest.raises(ValueError, match="landmarks"):
        visualizer.overlay_au_on_face(image, result, style="landmarks")


def test_overlay_rejects_a_style_it_does_not_implement(visualizer):
    """Verify an unimplemented overlay style raises ValueError naming it."""
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    result = AUResult(au_presence={6: 1.0}, au_intensity={6: 3.0})

    with pytest.raises(ValueError, match="boxes"):
        visualizer.overlay_au_on_face(image, result, style="boxes")
