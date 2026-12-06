"""Tests of ``facet.data.au_plots``.

Covers ``plot_au_distribution`` on a flat directory of rendered stimuli and on
a BIDS dataset, and ``plot_au_frequency_scatter``.
"""

import matplotlib
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from facet.data.au_plots import plot_au_distribution, plot_au_frequency_scatter  # noqa: E402


@pytest.fixture(autouse=True)
def close_figures():
    """Close every figure after each test."""
    yield
    plt.close("all")


def _make_files(directory, names):
    """Create small placeholder files with the given names.

    Parameters
    ----------
    directory : Path
        Directory to create the files in, created if absent.
    names : iterable of str
        File names, extension included.

    Returns
    -------
    Path
        The directory the files were created in.
    """
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / name).write_bytes(b"\x00" * 16)
    return directory


@pytest.fixture
def stimuli_dir(tmp_path):
    """Create render-named stimuli of two subjects with overlapping and distinct AUs and one brows variant."""
    names = ["Ada_AU01", "Ada_AU12", "Ada_browsAU10", "Cooper_AU01", "Cooper_AU17"]
    return _make_files(tmp_path / "raw", [f"{name}.avi" for name in names])


@pytest.fixture
def bids_stimuli(tmp_path):
    """Create a BIDS tree of three avatars showing AU01 and AU12; Garry also has two brows-variant clips.

    The variants are task-AU10, which carries an AU number, and task-AUall,
    which carries none.
    """
    root = tmp_path / "ds-probe"
    for avatar in ("Ada", "Cooper", "Garry"):
        _make_files(
            root / f"sub-{avatar}" / "beh",
            [f"sub-{avatar}_task-{au}_recording-video_beh.avi" for au in ("AU01", "AU12")],
        )
    _make_files(
        root / "sub-Garry" / "beh",
        [f"sub-Garry_task-{task}_recording-video_variant-brows_beh.avi" for task in ("AU10", "AUall")],
    )
    return root


def _point_colors(figure):
    """Collect the unique RGBA face colors of the plotted points."""
    return {
        tuple(color)
        for axis in figure.axes
        for collection in axis.collections
        for color in collection.get_facecolors()
    }


# ---------------------------------------------------------------------------
# plot_au_distribution
# ---------------------------------------------------------------------------


def test_plot_au_distribution_raises_without_au_stimuli(tmp_path):
    """Verify .avi files without an AU label, and a non-.avi stimulus, leave nothing to plot.

    The ValueError names the directory.
    """
    directory = _make_files(tmp_path / "raw", ["notes.avi", "Ada_smile.avi", "12345.avi", "Ada_AU01.mp4"])

    with pytest.raises(ValueError, match="No AU files") as raised:
        plot_au_distribution(directory)

    assert str(directory) in str(raised.value)


def test_plot_au_distribution_of_a_render_directory(stimuli_dir, tmp_path):
    """Verify sorted subject rows, sorted AU<NN> columns, the presence matrix, labels and row counts.

    Ada has AU01, AU10 (from ``browsAU10``) and AU12; Cooper has AU01 and
    AU17. Without an output path no file is written.
    """
    figure = plot_au_distribution(stimuli_dir)
    axis = figure.axes[0]

    assert isinstance(figure, Figure)
    assert [t.get_text() for t in axis.get_yticklabels()] == ["Ada", "Cooper"]
    assert [t.get_text() for t in axis.get_xticklabels()] == ["AU01", "AU10", "AU12", "AU17"]
    assert axis.get_images()[0].get_array().tolist() == [[1.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0]]
    assert axis.get_xlabel() == "Action Units"
    assert axis.get_ylabel() == "Subjects"
    assert axis.get_title() == "Distribution of Action Units Across Subjects"
    assert sorted(t.get_text().strip() for t in axis.texts) == ["2 AUs", "3 AUs"]
    assert not list(tmp_path.rglob("*.png"))


def test_plot_au_distribution_saves_the_figure_to_the_output_path(stimuli_dir, tmp_path):
    """Verify the figure is written when output_path is given."""
    target = tmp_path / "distribution.png"

    plot_au_distribution(stimuli_dir, output_path=target)

    assert target.is_file()
    assert target.stat().st_size > 0


def test_plot_au_distribution_reads_a_bids_dataset(bids_stimuli):
    """Verify BIDS filenames give one row per subject.

    A variant contributes its AU, and task-AUall contributes none.
    """
    axis = plot_au_distribution(bids_stimuli).axes[0]

    assert [t.get_text() for t in axis.get_yticklabels()] == ["Ada", "Cooper", "Garry"]
    assert [t.get_text() for t in axis.get_xticklabels()] == ["AU01", "AU10", "AU12"]
    assert axis.get_images()[0].get_array().tolist() == [[1.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]]


# ---------------------------------------------------------------------------
# plot_au_frequency_scatter
# ---------------------------------------------------------------------------


def test_plot_au_frequency_scatter_colors_by_palette_and_writes_nothing(bids_stimuli):
    """Verify the returned Figure has several point colors, set by the palette, and nothing is written."""
    default = plot_au_frequency_scatter(bids_stimuli)
    bright = plot_au_frequency_scatter(bids_stimuli, palette="bright")

    assert isinstance(default, Figure)
    assert len(_point_colors(default)) > 1, "every point has the same color"
    assert _point_colors(default) != _point_colors(bright)
    assert not list(bids_stimuli.rglob("*.png"))
    assert not (bids_stimuli / "sourcedata").exists()


def test_plot_au_frequency_scatter_saves_when_given_a_directory(bids_stimuli, tmp_path):
    """Verify an explicit destination is written, and created if absent."""
    target = tmp_path / "figures" / "nested"

    plot_au_frequency_scatter(bids_stimuli, output_dir=target)

    written = list(target.glob("*.png"))
    assert len(written) == 1
    assert written[0].stat().st_size > 0


def test_plot_au_frequency_scatter_raises_and_creates_nothing_without_data(tmp_path):
    """Verify a dataset without AU stimuli raises ValueError and creates no output directory."""
    empty = tmp_path / "ds-empty"
    empty.mkdir()
    target = tmp_path / "figures"

    with pytest.raises(ValueError, match="No AU"):
        plot_au_frequency_scatter(empty, output_dir=target)

    assert not target.exists()
