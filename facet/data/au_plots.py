"""Plot AU coverage across the stimulus set.

AU labels are read from stimulus filenames. :func:`plot_au_frequency_scatter`
reads the BIDS form the conversion writes. :func:`plot_au_distribution` reads
the BIDS form and the ``Subject_AU##.avi`` form of the rendered publication
clips. The figures show AU frequency per avatar and the AU distribution across
subjects.
"""

import logging
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Matches BIDS filenames like sub-Avatar01_task-AU12_beh.avi, capturing
# the subject label (group 1) and AU task label (group 2).
_AU_BIDS_PATTERN = re.compile(r"sub-([A-Za-z0-9]+)_.*task-(AU\d{2})_.*beh\.avi$")

# The same two entities, but capturing the AU as a number and matched against a
# filename stem, for the subject-by-AU presence matrix.
_BIDS_SUBJECT_AU_PATTERN = re.compile(r"sub-([A-Za-z0-9]+)_.*task-AU(\d+)")

# How the stimuli are named as rendered, before BIDS conversion.
_RENDER_SUBJECT_AU_PATTERN = re.compile(r"([A-Za-z]+)_(?:brows)?AU(\d+)")


def _parse_au_records(bids_root):
    """Parse avatar and AU metadata from BIDS AVI filenames.

    Recursively searches ``bids_root`` for files matching the pattern
    ``sub-<avatar>_*task-AU<number>_*beh.avi`` and extracts avatar and
    AU identifiers from each matching filename.

    Parameters
    ----------
    bids_root : Path
        Root directory of the BIDS dataset.

    Returns
    -------
    list of dict
        Records with ``'avatar'`` and ``'AU'`` keys extracted from
        filenames.
    """
    records = []
    for fpath in bids_root.rglob("sub-*_task-AU*_beh.avi"):
        match = _AU_BIDS_PATTERN.match(fpath.name)
        if match:
            records.append(
                {
                    "avatar": match.group(1),
                    "AU": match.group(2),
                }
            )
    return records


def _create_au_scatter_figure(count_df, palette="colorblind"):
    """Create a scatter-plot figure of AU frequency by avatar.

    Builds a ``seaborn`` scatter plot where the x-axis represents
    Action Units, the y-axis represents avatars, point size encodes the
    frequency count, and color distinguishes avatars.

    Parameters
    ----------
    count_df : pandas.DataFrame
        DataFrame with columns ``'avatar'``, ``'AU'``, and ``'count'``.
    palette : str, optional
        Seaborn palette used for the avatar colors. Default is
        ``"colorblind"``.

    Returns
    -------
    matplotlib.figure.Figure
        The scatter-plot figure.
    """
    import seaborn as sns
    import matplotlib.pyplot as plt

    avatars = sorted(count_df["avatar"].unique())
    aus = sorted(count_df["AU"].unique())
    count_df["avatar"] = pd.Categorical(
        count_df["avatar"],
        categories=avatars,
        ordered=True,
    )
    count_df["AU"] = pd.Categorical(
        count_df["AU"],
        categories=aus,
        ordered=True,
    )

    plt.figure(figsize=(1.5 * len(aus), 1 + len(avatars)))
    ax = sns.scatterplot(
        data=count_df,
        x="AU",
        y="avatar",
        size="count",
        hue="avatar",
        palette=palette,
        legend="brief",
        sizes=(50, 400),
        edgecolor="gray",
        linewidth=0.5,
    )
    ax.set_title("AU Frequency by Avatar")
    plt.xticks(rotation=45)

    # seaborn emits one legend group per encoding, each headed by an entry
    # carrying the column name. Keep only the count group: drop the avatar
    # values, which repeat the y axis, and both headings.
    handles, labels = ax.get_legend_handles_labels()
    not_counts = set(count_df["avatar"].astype(str)) | {"avatar", "count"}
    size_entries = [(handle, label) for handle, label in zip(handles, labels) if label not in not_counts]
    if size_entries:
        ax.legend(
            handles=[handle for handle, _ in size_entries],
            labels=[label for _, label in size_entries],
            title="AU Count",
            bbox_to_anchor=(1.05, 1),
            loc="upper left",
            borderaxespad=0.0,
        )
    elif ax.get_legend() is not None:
        ax.get_legend().remove()
    plt.tight_layout(rect=[0, 0, 0.8, 1])
    return plt.gcf()


def plot_au_frequency_scatter(
    bids_root: Path,
    output_dir: Path = None,
    palette: str = "colorblind",
):
    """Plot AU frequency for each avatar as a scatterplot.

    Parameters
    ----------
    bids_root : Path or str
        Path to the BIDS dataset root.
    output_dir : Path or None, optional
        Directory the plot is saved in as
        ``au_frequency_scatter_by_avatar.png``, created if absent. ``None``
        returns the figure without writing it.
    palette : str, optional
        Seaborn color palette name. Default is ``"colorblind"``.

    Returns
    -------
    matplotlib.figure.Figure
        The scatter figure.

    Raises
    ------
    ValueError
        If the dataset holds no AU stimuli; ``output_dir`` is then not created.
    """
    bids_root = Path(bids_root)

    records = _parse_au_records(bids_root)
    if not records:
        raise ValueError(
            f"No AU .avi files matching the BIDS stimulus pattern were found under {bids_root}, "
            f"so there is nothing to plot."
        )

    count_df = (
        pd.DataFrame(records)
        .groupby(["avatar", "AU"])
        .size()
        .reset_index(name="count")
        .sort_values(["avatar", "AU"])
    )

    fig = _create_au_scatter_figure(count_df, palette=palette)

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        plot_path = output_dir / "au_frequency_scatter_by_avatar.png"
        fig.savefig(plot_path, bbox_inches="tight")
        logger.info(f"AU frequency scatter plot saved to: {plot_path}")

    return fig


def _parse_subject_aus(data_dir):
    """Map each subject to the set of AUs present in its stimulus filenames.

    Two naming schemes are recognized, searched recursively: the BIDS
    ``sub-<label>_task-AU<number>_*.avi`` of a converted dataset, and the
    ``Subject_AU##.avi`` or ``Subject_browsAU##.avi`` of a render directory as
    the stimuli were named before conversion.

    A name carrying no AU number, such as ``task-AUall``, contributes nothing
    and is skipped.

    Parameters
    ----------
    data_dir : Path
        BIDS dataset root, or a directory holding ``.avi`` stimuli.

    Returns
    -------
    dict of {str: set of int}
        Subject label to AU numbers; empty when nothing matches.
    """
    au_data = defaultdict(set)
    for video_file in sorted(data_dir.rglob("*.avi")):
        match = _BIDS_SUBJECT_AU_PATTERN.match(video_file.stem) or _RENDER_SUBJECT_AU_PATTERN.match(
            video_file.stem
        )
        if match:
            au_data[match.group(1)].add(int(match.group(2)))
    return au_data


def _render_au_distribution(subjects, all_aus, matrix):
    """Render a subject-by-AU presence matrix as an annotated heatmap.

    Parameters
    ----------
    subjects : list of str
        Row labels, in display order.
    all_aus : list of int
        Column AU numbers, in display order.
    matrix : numpy.ndarray
        Presence matrix of shape ``(len(subjects), len(all_aus))``.

    Returns
    -------
    matplotlib.figure.Figure
        The rendered figure.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.imshow(matrix, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(np.arange(len(all_aus)))
    ax.set_yticks(np.arange(len(subjects)))
    ax.set_xticklabels([f"AU{au:02d}" for au in all_aus])
    ax.set_yticklabels(subjects)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    ax.set_xlabel("Action Units")
    ax.set_ylabel("Subjects")
    ax.set_title("Distribution of Action Units Across Subjects")

    # Minor ticks at the cell boundaries carry the separating grid
    ax.set_xticks(np.arange(len(all_aus)) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(subjects)) - 0.5, minor=True)
    ax.grid(which="minor", color="gray", linestyle="-", linewidth=0.5)

    for i in range(len(subjects)):
        ax.text(len(all_aus), i, f"  {int(matrix[i].sum())} AUs", va="center", ha="left", fontsize=9)

    plt.tight_layout()
    return fig


def plot_au_distribution(data_dir: Path, output_path: Path = None):
    """Plot the distribution of Action Units across subjects.

    Parses the stimulus filenames found under ``data_dir`` at any depth,
    in BIDS naming or the pre-conversion naming (``Ada_AU12.avi``), to build
    a subject-by-AU presence matrix and renders it as a color-coded heatmap.

    Parameters
    ----------
    data_dir : Path
        Dataset root or directory of stimulus videos.
    output_path : Path or None, optional
        Image file to save the plot to. ``None`` saves nothing.

    Returns
    -------
    matplotlib.figure.Figure
        The heatmap figure.

    Raises
    ------
    ValueError
        If no AU stimulus file is found under ``data_dir``.
    """
    import matplotlib.pyplot as plt

    data_dir = Path(data_dir)
    au_data = _parse_subject_aus(data_dir)

    if not au_data:
        raise ValueError(f"No AU files were found under {data_dir}, so there is nothing to plot.")

    subjects = sorted(au_data)
    all_aus = sorted(set().union(*au_data.values()))
    matrix = np.array([[float(au in au_data[s]) for au in all_aus] for s in subjects])

    fig = _render_au_distribution(subjects, all_aus, matrix)

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info(f"Plot saved to: {output_path}")

    return fig
