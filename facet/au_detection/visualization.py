"""Plot AU timeseries, heatmaps, cross-correlations and landmark displacement."""

import math
from typing import List, Dict, Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import seaborn as sns

from .detectors import AUResult
from .config import AU_NAMES
from .bids_processing import LANDMARK_UNITS
from .temporal import TemporalAUAnalyzer

# Largest number of time labels the AU heatmap writes on its x-axis
_MAX_TIME_LABELS = 15


class AUVisualizer:
    """
    Matplotlib figures of AU detection and analysis results.

    The plotting methods return a Figure and write nothing;
    :meth:`overlay_au_on_face` returns an annotated image array.
    """

    def __init__(self, style: str = "seaborn-v0_8-darkgrid"):
        """
        Apply a Matplotlib style for the figures that follow.

        Parameters
        ----------
        style : str, optional
            Matplotlib style name, applied globally with ``plt.style.use``
            (default ``"seaborn-v0_8-darkgrid"``).
        """
        plt.style.use(style)

    def plot_au_heatmap(
        self,
        au_activations: Dict[int, np.ndarray],
        time_axis: Optional[np.ndarray] = None,
        figsize: Tuple[int, int] = (12, 6),
        cmap: str = "YlOrRd",
    ) -> Figure:
        """
        Plot AU activations as a heatmap, one row per AU.

        Parameters
        ----------
        au_activations : dict of int to np.ndarray
            AU ID mapped to its activation per frame; every array must have
            the same length.
        time_axis : np.ndarray or None, optional
            Time in seconds of each frame, one value per column. The x-axis
            labels every k-th column with its time, k the smallest step that
            keeps the labels at 15 or fewer. None titles the axis "Frame"
            and shows no tick labels.
        figsize : tuple of (int, int), optional
            Figure size in inches (default ``(12, 6)``).
        cmap : str, optional
            Colormap name (default ``"YlOrRd"``).

        Returns
        -------
        matplotlib.figure.Figure
            The heatmap, rows sorted by AU ID.

        Raises
        ------
        ValueError
            If ``time_axis`` holds a number of values other than the number
            of frames, naming both.
        """
        au_ids = sorted(au_activations.keys())
        n_aus = len(au_ids)
        n_frames = len(au_activations[au_ids[0]])

        matrix = np.zeros((n_aus, n_frames))
        for i, au_id in enumerate(au_ids):
            matrix[i, :] = au_activations[au_id]

        fig, ax = plt.subplots(figsize=figsize)

        sns.heatmap(
            matrix,
            ax=ax,
            cmap=cmap,
            cbar_kws={"label": "Activation"},
            yticklabels=[AU_NAMES.get(au, f"AU{au}") for au in au_ids],
            xticklabels=False,
        )

        if time_axis is not None:
            _label_columns_with_time(ax, time_axis, n_frames)
        else:
            ax.set_xlabel("Frame")

        ax.set_ylabel("Action Unit")
        ax.set_title("AU Activation Heatmap")

        plt.tight_layout()
        return fig

    def plot_au_intensities(
        self, results: List[AUResult], au_list: Optional[List[int]] = None, figsize: Tuple[int, int] = (12, 8)
    ) -> Figure:
        """
        Plot each AU's intensity over the frames, one panel per AU.

        Parameters
        ----------
        results : list of AUResult
            Per-frame results, plotted in list order.
        au_list : list of int or None, optional
            AU IDs to plot. None plots every AU with an intensity in any
            frame. A frame without an intensity for the AU, or with a NaN
            one, is plotted as NaN, a gap in the line.
        figsize : tuple of (int, int), optional
            Figure size in inches (default ``(12, 8)``).

        Returns
        -------
        matplotlib.figure.Figure
            One panel per AU. Each y-axis runs from slightly below 0 to 10% above
            that AU's largest intensity.
        """
        if au_list is None:
            all_aus = set()
            for r in results:
                all_aus.update(r.au_intensity.keys())
            au_list = sorted(list(all_aus))

        fig, axes = plt.subplots(len(au_list), 1, figsize=figsize, sharex=True)
        if len(au_list) == 1:
            axes = [axes]

        frames = range(len(results))

        for ax, au_id in zip(axes, au_list):
            intensities = np.array([r.au_intensity.get(au_id, np.nan) for r in results], dtype=float)

            ax.plot(frames, intensities, linewidth=2)
            ax.fill_between(frames, 0, intensities, alpha=0.3)
            ax.set_ylabel("Intensity")
            ax.set_ylim(*_intensity_limits(intensities))
            ax.grid(True, alpha=0.3)

            au_name = AU_NAMES.get(au_id, f"AU{au_id}")
            ax.set_title(f"{au_name}", fontsize=10, loc="left")

        axes[-1].set_xlabel("Frame")
        fig.suptitle("AU Intensities Over Time", fontsize=14, y=0.995)
        plt.tight_layout()

        return fig

    def overlay_au_on_face(
        self, image: np.ndarray, au_result: AUResult, style: str = "text", threshold: float = 0.5
    ) -> np.ndarray:
        """
        Draw AU labels or landmarks onto a copy of an image.

        Parameters
        ----------
        image : np.ndarray
            Image of shape (H, W, 3).
        au_result : AUResult
            Result for the frame shown in ``image``.
        style : {"text", "landmarks"}, optional
            ``"text"`` writes ``AU<id>: <intensity>`` for each AU whose
            presence meets ``threshold``, or ``AU<id>: presence <presence>``
            for such an AU without an intensity in the result;
            ``"landmarks"`` draws each landmark as a dot (default ``"text"``).
            Landmarks are drawn at their pixel position. A result whose
            ``metadata["detector"]`` reports landmarks in normalized image
            coordinates, PyAFAR's, has each landmark ``(x, y)`` drawn at
            ``(x * width, y * height)`` of ``image``.
        threshold : float, optional
            Presence value an AU must reach to be labeled (default 0.5).

        Returns
        -------
        np.ndarray
            The annotated copy; ``image`` itself is unchanged.

        Raises
        ------
        ValueError
            If ``style`` is neither ``"text"`` nor ``"landmarks"``, or if
            ``style`` is ``"landmarks"`` and ``au_result`` carries no landmarks.
        """
        if style not in {"text", "landmarks"}:
            raise ValueError(f"Overlay style {style!r} is not implemented. Use 'text' or 'landmarks'.")

        overlay = image.copy()
        if style == "landmarks":
            self._draw_landmarks(overlay, au_result)
        else:
            self._draw_au_labels(overlay, au_result, threshold)
        return overlay

    def _draw_landmarks(self, overlay: np.ndarray, au_result: AUResult) -> None:
        """
        Draw each landmark of a result as a dot onto an image, in place.

        Parameters
        ----------
        overlay : np.ndarray
            Image of shape (H, W, 3) to draw on.
        au_result : AUResult
            Result whose ``landmarks`` are drawn, at the pixel positions
            :func:`_landmark_pixels` gives them.

        Raises
        ------
        ValueError
            If ``au_result`` carries no landmarks.
        """
        if au_result.landmarks is None:
            raise ValueError("The AUResult carries no landmarks, so the 'landmarks' overlay has nothing to draw.")
        cv2 = self._get_cv2()
        for x, y in _landmark_pixels(au_result, overlay.shape):
            cv2.circle(overlay, (x, y), 2, (0, 255, 0), -1)

    def _draw_au_labels(self, overlay: np.ndarray, au_result: AUResult, threshold: float) -> None:
        """
        Write a label for each active AU onto an image, in place.

        The label is ``AU<id>: <intensity>``, or ``AU<id>: presence
        <presence>`` for an AU the result reports no intensity for, such as
        a presence-only AU of OpenFace 2.x or PyAFAR.

        Parameters
        ----------
        overlay : np.ndarray
            Image of shape (H, W, 3) to draw on.
        au_result : AUResult
            Result whose active AUs are labeled.
        threshold : float
            Presence value an AU must reach to be labeled.
        """
        cv2 = self._get_cv2()
        y_pos = 30
        for au_id in sorted(au_result.get_active_aus(threshold)):
            text = _au_label(au_result, au_id)
            cv2.putText(overlay, text, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            y_pos += 25

    def plot_temporal_dynamics(
        self,
        au_sequence: np.ndarray,
        au_id: int,
        show_velocity: bool = True,
        show_acceleration: bool = False,
        figsize: Tuple[int, int] = (12, 6),
    ) -> Figure:
        """
        Plot one AU's activation, and optionally its first and second differences.

        Parameters
        ----------
        au_sequence : np.ndarray
            Activation per frame, NaN in a frame without a value.
        au_id : int
            AU ID, used for the title.
        show_velocity : bool, optional
            Add a panel with the velocity of the sequence, as
            :meth:`~facet.au_detection.temporal.TemporalAUAnalyzer.compute_velocity`
            computes it: NaN at a NaN frame, and one-sided differences next to
            one (default True).
        show_acceleration : bool, optional
            Add a panel with the acceleration, as
            :meth:`~facet.au_detection.temporal.TemporalAUAnalyzer.compute_acceleration`
            computes it (default False).
        figsize : tuple of (int, int), optional
            Figure size in inches (default ``(12, 6)``).

        Returns
        -------
        matplotlib.figure.Figure
            One to three panels sharing the frame axis.
        """
        n_plots = 1 + show_velocity + show_acceleration
        fig, axes = plt.subplots(n_plots, 1, figsize=figsize, sharex=True)

        if n_plots == 1:
            axes = [axes]

        frames = np.arange(len(au_sequence))
        au_name = AU_NAMES.get(au_id, f"AU{au_id}")

        axes[0].plot(frames, au_sequence, linewidth=2, label="Activation")
        axes[0].set_ylabel("Activation")
        axes[0].set_title(f"{au_name} Temporal Dynamics")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        plot_idx = 1

        analyzer = TemporalAUAnalyzer()

        if show_velocity:
            velocity = analyzer.compute_velocity(au_sequence)
            axes[plot_idx].plot(frames, velocity, linewidth=2, color="orange", label="Velocity")
            axes[plot_idx].axhline(y=0, color="k", linestyle="--", alpha=0.3)
            axes[plot_idx].set_ylabel("Velocity")
            axes[plot_idx].grid(True, alpha=0.3)
            axes[plot_idx].legend()
            plot_idx += 1

        if show_acceleration:
            acceleration = analyzer.compute_acceleration(au_sequence)
            axes[plot_idx].plot(frames, acceleration, linewidth=2, color="red", label="Acceleration")
            axes[plot_idx].axhline(y=0, color="k", linestyle="--", alpha=0.3)
            axes[plot_idx].set_ylabel("Acceleration")
            axes[plot_idx].grid(True, alpha=0.3)
            axes[plot_idx].legend()

        axes[-1].set_xlabel("Frame")
        plt.tight_layout()

        return fig

    def plot_cross_correlation(
        self,
        correlation: np.ndarray,
        lags: np.ndarray,
        au1_id: int,
        au2_id: int,
        figsize: Tuple[int, int] = (10, 5),
    ) -> Figure:
        """
        Plot a cross-correlation against lag, marking its largest absolute value.

        Parameters
        ----------
        correlation : np.ndarray
            Correlation at each lag.
        lags : np.ndarray
            Lag in frames for each value of ``correlation``.
        au1_id : int
            First AU's ID, used for the title.
        au2_id : int
            Second AU's ID, used for the title.
        figsize : tuple of (int, int), optional
            Figure size in inches (default ``(10, 5)``).

        Returns
        -------
        matplotlib.figure.Figure
            The correlation curve with the peak marked.
        """
        fig, ax = plt.subplots(figsize=figsize)

        ax.plot(lags, correlation, linewidth=2)
        ax.axhline(y=0, color="k", linestyle="--", alpha=0.3)
        ax.axvline(x=0, color="k", linestyle="--", alpha=0.3)

        # Mark the lag of the largest absolute correlation.
        max_idx = np.argmax(np.abs(correlation))
        ax.plot(lags[max_idx], correlation[max_idx], "ro", markersize=10, label="Max correlation")

        au1_name = AU_NAMES.get(au1_id, f"AU{au1_id}")
        au2_name = AU_NAMES.get(au2_id, f"AU{au2_id}")

        ax.set_xlabel("Lag (frames)")
        ax.set_ylabel("Correlation")
        ax.set_title(f"Cross-correlation: {au1_name} vs {au2_name}")
        ax.grid(True, alpha=0.3)
        ax.legend()

        plt.tight_layout()
        return fig

    def plot_displacement_heatmap(
        self,
        displacement_matrix: np.ndarray,
        title: str = "Landmark Displacement",
        figsize: Tuple[int, int] = (10, 6),
        cmap: str = "mako",
    ) -> Figure:
        """
        Plot a displacement matrix with frames across and landmarks down.

        Parameters
        ----------
        displacement_matrix : np.ndarray
            Displacement of shape (n_frames, n_landmarks), such as the
            (n_frames, 51) within-face matrix.
        title : str, optional
            Figure title (default ``"Landmark Displacement"``).
        figsize : tuple of (int, int), optional
            Figure size in inches (default ``(10, 6)``).
        cmap : str, optional
            Colormap name (default ``"mako"``).

        Returns
        -------
        matplotlib.figure.Figure
            The heatmap, landmarks numbered from 1.
        """
        fig, ax = plt.subplots(figsize=figsize)

        im = ax.pcolormesh(
            displacement_matrix.T,
            cmap=cmap,
            shading="auto",
        )

        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("Euclidean distance", fontsize=13)
        cbar.ax.tick_params(labelsize=11)

        ax.set_xlabel("Frames", fontsize=13)
        ax.set_ylabel("Landmarks", fontsize=13)
        ax.tick_params(labelsize=11)

        # Number the landmark ticks from 1.
        n_landmarks = displacement_matrix.shape[1]
        tick_step = max(1, n_landmarks // 10)
        yticks = list(range(0, n_landmarks, tick_step))
        ax.set_yticks([t + 0.5 for t in yticks])
        ax.set_yticklabels([str(i + 1) for i in yticks])

        ax.set_title(title, fontsize=14)
        ax.invert_yaxis()
        plt.tight_layout()
        return fig

    def _get_cv2(self):
        """
        Import and return OpenCV.

        Returns
        -------
        module
            The ``cv2`` module.
        """
        import cv2

        return cv2


def _label_columns_with_time(ax, time_axis, n_frames):
    """Label heatmap columns with their time, every k-th column, and title the x-axis in seconds.

    seaborn centers column ``i`` at ``i + 0.5``. The ticks are set at the
    centers of columns 0, k, 2k, ..., each labeled with its own time.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axis holding the heatmap.
    time_axis : numpy.ndarray
        Time in seconds of each column.
    n_frames : int
        Number of columns of the heatmap.

    Raises
    ------
    ValueError
        If ``time_axis`` holds a number of values other than ``n_frames``,
        naming both.
    """
    if len(time_axis) != n_frames:
        raise ValueError(
            f"time_axis holds {len(time_axis)} values for {n_frames} frames; it needs one value per frame."
        )
    step = max(1, math.ceil(n_frames / _MAX_TIME_LABELS))
    columns = np.arange(0, n_frames, step)
    ax.set_xticks(columns + 0.5)
    ax.set_xticklabels([f"{time_axis[column]:.2f}" for column in columns], rotation=90)
    ax.set_xlabel("Time (s)")


def _landmark_pixels(au_result, image_shape):
    """Return a result's landmarks as integer pixel positions in an image.

    Parameters
    ----------
    au_result : AUResult
        Result carrying ``landmarks`` of shape (n_points, 2), as (x, y).
    image_shape : tuple of int
        Shape of the image, (H, W, 3).

    Returns
    -------
    list of tuple of (int, int)
        Each landmark's (x, y) pixel position, rounded to the nearest
        pixel. Landmarks of a detector that
        :data:`~facet.au_detection.bids_processing.LANDMARK_UNITS` lists in
        normalized image coordinates are multiplied by the image width and
        height first.
    """
    points = np.asarray(au_result.landmarks, dtype=float)[:, :2]
    units = LANDMARK_UNITS.get(au_result.metadata.get("detector"), "pixels")
    if units.startswith("normalized"):
        height, width = image_shape[:2]
        points = points * np.array([width, height])
    return [(int(round(x)), int(round(y))) for x, y in points]


def _au_label(au_result, au_id):
    """Return the overlay label of one AU.

    Parameters
    ----------
    au_result : AUResult
        Result for the frame.
    au_id : int
        AU identifier.

    Returns
    -------
    str
        ``AU<id>: <intensity>`` with one decimal, or ``AU<id>: presence
        <presence>`` with two decimals when the result holds no intensity,
        or a NaN one, for the AU.
    """
    intensity = au_result.au_intensity.get(au_id, np.nan)
    if np.isnan(intensity):
        return f"AU{au_id}: presence {au_result.au_presence[au_id]:.2f}"
    return f"AU{au_id}: {intensity:.1f}"


def _intensity_limits(intensities):
    """Return y-axis limits that span an intensity trace.

    Parameters
    ----------
    intensities : numpy.ndarray
        Intensity per frame, NaN in a frame without one.

    Returns
    -------
    tuple of (float, float)
        ``(bottom, top)``. ``top`` is 10% above the largest value, or 1
        when no value is positive; ``bottom`` lies 5% of ``top`` below
        zero. NaN frames are left out.
    """
    reported = intensities[~np.isnan(intensities)]
    largest = reported.max() if reported.size else 0.0
    top = 1.1 * largest if largest > 0 else 1.0
    return -0.05 * top, top
