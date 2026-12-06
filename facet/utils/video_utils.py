"""Read frames from videos, write annotated videos, and run a function over many videos."""

import multiprocessing
from pathlib import Path
from typing import Optional, List, Tuple, Union, Generator
import numpy as np
import warnings

import cv2
from tqdm import tqdm


def _check_start_and_stride(start_frame: int, stride: int) -> None:
    """
    Raise if a frame window starts below frame 0 or steps by less than one frame.

    Parameters
    ----------
    start_frame : int
        First frame of the window.
    stride : int
        Step between the frames of the window.

    Raises
    ------
    ValueError
        If ``start_frame`` is below 0 or ``stride`` is below 1, naming the
        parameter and its value.
    """
    if start_frame < 0:
        raise ValueError(f"start_frame={start_frame} is negative; pass a start_frame of 0 or more.")
    if stride < 1:
        raise ValueError(f"stride={stride} selects no frames; pass a stride of 1 or more.")


class VideoFrameExtractor:
    """
    Read RGB frames from a video file through OpenCV.

    Frames are read from ``start_frame`` (inclusive) to ``end_frame`` (exclusive),
    every ``stride``-th frame, optionally with a progress bar.
    """

    def __init__(
        self,
        video_path: Union[str, Path],
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        stride: int = 1,
        show_progress: bool = True,
        yield_unreadable: bool = False,
    ):
        """
        Open the video and read its metadata.

        Parameters
        ----------
        video_path : str or Path
            Path to the video file.
        start_frame : int, optional
            First frame to read, 0-indexed (default 0).
        end_frame : int or None, optional
            Frame to stop before, at most the video's frame count. None means
            the end of the video.
        stride : int, optional
            Read every ``stride``-th frame (default 1).
        show_progress : bool, optional
            Show a progress bar while reading (default True).
        yield_unreadable : bool, optional
            Yield a frame OpenCV fails to read as ``(frame number, None)``;
            False skips it (default False). Both warn naming the frame.

        Raises
        ------
        FileNotFoundError
            If ``video_path`` does not exist.
        ValueError
            If ``start_frame`` is below 0 or ``stride`` below 1, naming the
            value; if OpenCV cannot open the video, ``end_frame`` is past the
            video's last frame, or ``start_frame`` is not below ``end_frame``.
        """
        _check_start_and_stride(start_frame, stride)
        self.video_path = Path(video_path)
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        self.start_frame = start_frame
        self.end_frame = end_frame
        self.stride = stride
        self.show_progress = show_progress
        self.yield_unreadable = yield_unreadable

        self.cap = cv2.VideoCapture(str(self.video_path))
        if not self.cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")

        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if self.end_frame is None:
            self.end_frame = self.total_frames
        elif self.end_frame > self.total_frames:
            raise ValueError(
                f"end_frame ({self.end_frame}) is past the end of {self.video_path}, "
                f"which has {self.total_frames} frames."
            )

        if self.start_frame >= self.end_frame:
            raise ValueError(f"start_frame ({self.start_frame}) must be below end_frame ({self.end_frame}).")

    def __enter__(self):
        """Return this object for use in a ``with`` block.

        Returns
        -------
        VideoFrameExtractor
            This extractor.
        """
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Release the video handle when the ``with`` block ends.

        Parameters
        ----------
        exc_type, exc_val, exc_tb
            The exception the block raised, or None for each when it raised
            none. An exception is propagated.
        """
        self.close()

    def close(self):
        """Release the video handle."""
        if hasattr(self, "cap") and self.cap is not None:
            self.cap.release()

    def __del__(self):
        """Release the video handle when the object is garbage-collected."""
        self.close()

    def extract_frames(self) -> Generator[Tuple[int, Optional[np.ndarray]], None, None]:
        """
        Yield the selected frames one at a time.

        Yields
        ------
        tuple of (int, np.ndarray or None)
            Frame number and the frame as an RGB array. A frame OpenCV fails
            to read is skipped, or yielded with None when the extractor was
            built with ``yield_unreadable=True``.

        Warns
        -----
        UserWarning
            For each frame OpenCV fails to read, naming the frame.
        """
        frames_to_process = list(range(self.start_frame, self.end_frame, self.stride))

        iterator = tqdm(frames_to_process, desc="Extracting frames") if self.show_progress else frames_to_process

        for frame_idx in iterator:
            frame_rgb = self._read_frame(frame_idx)
            if frame_rgb is not None or self.yield_unreadable:
                yield frame_idx, frame_rgb

    def _read_frame(self, frame_idx: int) -> Optional[np.ndarray]:
        """
        Seek to one frame and read it, warning if OpenCV fails to.

        Parameters
        ----------
        frame_idx : int
            Index of the frame, 0-indexed.

        Returns
        -------
        np.ndarray or None
            The frame as an RGB array, or None if OpenCV failed to read it.

        Warns
        -----
        UserWarning
            If OpenCV fails to read the frame, naming it.
        """
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self.cap.read()
        if ret:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        outcome = "it is yielded as None" if self.yield_unreadable else "skipping it"
        warnings.warn(f"OpenCV failed to read frame {frame_idx} of {self.video_path}; {outcome}.")
        return None

    def extract_all_frames(self) -> List[Tuple[int, np.ndarray]]:
        """
        Read all selected frames into a list.

        Returns
        -------
        list of tuple of (int, np.ndarray)
            Frame number and RGB frame for each frame read.
        """
        return list(self.extract_frames())

    def get_frame_at(self, frame_idx: int) -> Optional[np.ndarray]:
        """
        Read one frame.

        Parameters
        ----------
        frame_idx : int
            Index of the frame, 0-indexed.

        Returns
        -------
        np.ndarray
            The frame as an RGB array.

        Raises
        ------
        ValueError
            If ``frame_idx`` is outside the video, or OpenCV fails to read
            that frame.
        """
        if frame_idx < 0 or frame_idx >= self.total_frames:
            raise ValueError(f"Frame index {frame_idx} out of range [0, {self.total_frames}).")

        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self.cap.read()

        if not ret:
            raise ValueError(f"OpenCV failed to read frame {frame_idx} of {self.video_path}.")

        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def get_metadata(self) -> dict:
        """
        Return the video's path, frame count, frame rate, size and duration.

        Returns
        -------
        dict
            Keyed by ``path``, ``total_frames``, ``fps``, ``width``, ``height``
            and ``duration_sec`` (NaN when the frame rate is unknown).
        """
        return {
            "path": str(self.video_path),
            "total_frames": self.total_frames,
            "fps": self.fps,
            "width": self.width,
            "height": self.height,
            "duration_sec": self.total_frames / self.fps if self.fps > 0 else float("nan"),
        }


class VideoWriter:
    """
    Write RGB frames to a video file through OpenCV.
    """

    def __init__(
        self,
        output_path: Union[str, Path],
        fps: float = 30.0,
        frame_size: Optional[Tuple[int, int]] = None,
        codec: str = "mp4v",
    ):
        """
        Set up the writer; the file is opened on the first frame.

        Parameters
        ----------
        output_path : str or Path
            Video file to write. Its parent directory is created.
        fps : float, optional
            Frame rate of the output (default 30.0).
        frame_size : tuple of (int, int) or None, optional
            ``(width, height)`` of the output. None takes the size of the
            first frame written.
        codec : str, optional
            FourCC code of the codec (default ``"mp4v"``).
        """

        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        self.fps = fps
        self.frame_size = frame_size
        self.codec = cv2.VideoWriter_fourcc(*codec)
        self.writer = None
        self.is_open = False

    def __enter__(self):
        """Return this object for use in a ``with`` block.

        Returns
        -------
        VideoWriter
            This writer.
        """
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Release the video handle when the ``with`` block ends.

        Parameters
        ----------
        exc_type, exc_val, exc_tb
            The exception the block raised, or None for each when it raised
            none. An exception is propagated.
        """
        self.close()

    def write_frame(self, frame: np.ndarray):
        """
        Append one frame, resizing it to ``frame_size`` if it differs.

        Parameters
        ----------
        frame : np.ndarray
            RGB frame.
        """
        # Open the writer on the first frame.
        if not self.is_open:
            if self.frame_size is None:
                self.frame_size = (frame.shape[1], frame.shape[0])

            self.writer = cv2.VideoWriter(str(self.output_path), self.codec, self.fps, self.frame_size)
            self.is_open = True

        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        if (frame.shape[1], frame.shape[0]) != self.frame_size:
            frame_bgr = cv2.resize(frame_bgr, self.frame_size)

        self.writer.write(frame_bgr)

    def close(self):
        """Release the video writer."""
        if self.is_open and self.writer is not None:
            self.writer.release()
            self.is_open = False

    def __del__(self):
        """Release the video handle when the object is garbage-collected."""
        self.close()


class BatchVideoProcessor:
    """
    Run a function over every video in a directory, optionally in parallel.
    """

    def __init__(
        self,
        video_dir: Union[str, Path],
        output_dir: Union[str, Path],
        pattern: str = "*.mp4",
        num_workers: int = 1,
    ):
        """
        Collect the videos to process and create the output directory.

        Parameters
        ----------
        video_dir : str or Path
            Directory holding the videos; only its top level is searched.
        output_dir : str or Path
            Directory passed to the processing function; created if absent.
        pattern : str, optional
            Glob pattern for the videos (default ``"*.mp4"``).
        num_workers : int, optional
            Number of worker processes; above 1 a ``multiprocessing.Pool`` is
            used (default 1).

        Raises
        ------
        ValueError
            If no file matches ``pattern``; the output directory is then not
            created.
        """
        self.video_dir = Path(video_dir)
        self.video_files = sorted(self.video_dir.glob(pattern))
        if not self.video_files:
            raise ValueError(f"No video file in {self.video_dir} matches the pattern '{pattern}'.")

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.num_workers = num_workers

    def process_videos(self, process_fn, show_progress: bool = True):
        """
        Call ``process_fn(video_path, output_dir)`` for each video.

        Parameters
        ----------
        process_fn : callable
            Called with the video's Path and the output directory's Path.
            With more than one worker it must be picklable.
        show_progress : bool, optional
            Show a progress bar when running with one worker (default True).

        Returns
        -------
        list
            The value ``process_fn`` returned for each video, in sorted
            filename order.
        """
        if self.num_workers == 1:
            results = []
            iterator = tqdm(self.video_files, desc="Processing videos") if show_progress else self.video_files

            for video_path in iterator:
                result = process_fn(video_path, self.output_dir)
                results.append(result)

            return results
        else:
            with multiprocessing.Pool(self.num_workers) as pool:
                args = [(vp, self.output_dir) for vp in self.video_files]
                results = pool.starmap(process_fn, args)

            return results

    def get_video_list(self) -> List[Path]:
        """Return the videos found, sorted by path.

        Returns
        -------
        list of pathlib.Path
            The video files of the input directory.
        """
        return self.video_files


def extract_frames_to_temp(
    video_path: Union[str, Path],
    output_dir: Union[str, Path],
    prefix: str = "frame",
    format: str = "png",
    **kwargs,
) -> Path:
    """
    Write a video's frames as image files.

    Each frame is saved as ``<prefix>_<frame number, 6 digits>.<format>``.

    Parameters
    ----------
    video_path : str or Path
        Video to read.
    output_dir : str or Path
        Directory the images are written to; created if absent.
    prefix : str, optional
        Filename prefix (default ``"frame"``).
    format : str, optional
        Image format and extension, such as ``"png"`` or ``"jpg"``
        (default ``"png"``).
    **kwargs
        Passed to :class:`VideoFrameExtractor`, such as ``start_frame``,
        ``end_frame`` and ``stride``.

    Returns
    -------
    Path
        ``output_dir``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with VideoFrameExtractor(video_path, **kwargs) as extractor:
        for frame_idx, frame in extractor.extract_frames():
            output_path = output_dir / f"{prefix}_{frame_idx:06d}.{format}"

            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(output_path), frame_bgr)

    return output_dir
