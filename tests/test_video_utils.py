"""
Tests that the video utilities read frames, metadata and file lists.

Each frame of the synthetic video is one uniform color that encodes its
index, with red and blue moving in opposite directions, so a frame read
back identifies both its position and whether BGR was converted to RGB.
"""

import re

import cv2
import numpy as np
import pytest

from facet.utils.video_utils import BatchVideoProcessor, VideoFrameExtractor

N_FRAMES = 8
FPS = 15.0
WIDTH, HEIGHT = 32, 24


def _rgb(frame):
    """Return the color frame ``frame`` is filled with, as (R, G, B)."""
    return np.array([30 + 20 * frame, 100, 200 - 20 * frame])


@pytest.fixture
def video(tmp_path):
    """Write an MJPG video of N_FRAMES uniform frames at FPS and return its path."""
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (WIDTH, HEIGHT))
    for frame in range(N_FRAMES):
        writer.write(np.full((HEIGHT, WIDTH, 3), _rgb(frame)[::-1], dtype=np.uint8))
    writer.release()
    return path


def _assert_is_frame(image, frame):
    """Check ``image`` is an RGB copy of the video's frame ``frame``."""
    assert image.shape == (HEIGHT, WIDTH, 3)
    np.testing.assert_allclose(image.reshape(-1, 3).mean(axis=0), _rgb(frame), atol=4)


def _extractor(video, **kwargs):
    """Return a VideoFrameExtractor on ``video`` without a progress bar."""
    return VideoFrameExtractor(video, show_progress=False, **kwargs)


def test_all_frames_are_read_in_order_as_rgb(video):
    """Verify extract_all_frames returns every frame with its index, and a window and stride select 1, 4 of 1-5."""
    with _extractor(video) as extractor:
        frames = extractor.extract_all_frames()

    assert [index for index, _ in frames] == list(range(N_FRAMES))
    for index, image in frames:
        _assert_is_frame(image, index)

    with _extractor(video, start_frame=1, end_frame=6, stride=3) as extractor:
        frames = extractor.extract_all_frames()

    assert [index for index, _ in frames] == [1, 4]
    _assert_is_frame(frames[1][1], 4)


def test_one_frame_is_read_by_index(video):
    """Verify get_frame_at returns that frame as RGB, in any order and outside the extraction window.

    A later read does not depend on the position an earlier one left, and
    the first and last frames are readable.
    """
    with _extractor(video, start_frame=4, end_frame=6) as extractor:
        for frame in (N_FRAMES - 1, 0, 3, 1):
            _assert_is_frame(extractor.get_frame_at(frame), frame)


def test_a_frame_outside_the_video_raises(video):
    """Verify an index below 0 or past the last frame is rejected."""
    with _extractor(video) as extractor:
        for frame in (-1, N_FRAMES):
            with pytest.raises(ValueError, match="out of range"):
                extractor.get_frame_at(frame)


def test_metadata_describes_the_whole_video_whatever_the_window(video):
    """Verify path, frame count, rate, size and duration, with a frame window that does not shrink the count."""
    with _extractor(video, start_frame=2, end_frame=5) as extractor:
        metadata = extractor.get_metadata()

    assert metadata == {
        "path": str(video),
        "total_frames": N_FRAMES,
        "fps": pytest.approx(FPS),
        "width": WIDTH,
        "height": HEIGHT,
        "duration_sec": pytest.approx(N_FRAMES / FPS),
    }


def test_an_unknown_frame_rate_gives_an_unknown_duration(video):
    """Verify a frame rate of 0 reports the duration as NaN."""
    with _extractor(video) as extractor:
        extractor.fps = 0.0
        assert np.isnan(extractor.get_metadata()["duration_sec"])


def test_an_end_frame_past_the_video_raises(video):
    """Verify an end frame beyond the last frame raises ValueError naming it."""
    with pytest.raises(ValueError, match="end_frame") as raised:
        _extractor(video, end_frame=N_FRAMES + 5)

    assert str(N_FRAMES + 5) in str(raised.value)


@pytest.mark.parametrize("name, value", [("start_frame", -1), ("stride", 0), ("stride", -1)])
def test_a_negative_start_frame_or_a_stride_below_one_raises_naming_it(video, tmp_path, name, value):
    """Verify a start_frame below 0 or a stride below 1 raises ValueError naming the parameter and its value."""
    with pytest.raises(ValueError) as raised:
        _extractor(video, **{name: value})

    text = str(raised.value).replace(str(tmp_path), "")
    assert name in text, text
    assert re.search(rf"(?<![\w.-]){re.escape(str(value))}(?!\w|\.\d)", text), text


class _FailingCapture:
    """OpenCV capture stand-in whose every read fails."""

    def set(self, prop, value):
        """Accept a seek."""
        return True

    def read(self):
        """Report a failed read."""
        return False, None

    def release(self):
        """Release nothing."""


def test_a_frame_that_cannot_be_read_raises(video):
    """Verify a frame inside the video that OpenCV fails to read raises ValueError naming it."""
    with _extractor(video) as extractor:
        extractor.cap.release()
        extractor.cap = _FailingCapture()
        with pytest.raises(ValueError, match=r"\b3\b"):
            extractor.get_frame_at(3)


@pytest.fixture
def video_dir(tmp_path):
    """Create a directory of empty files, three matching, one not and one nested, and return it."""
    root = tmp_path / "videos"
    (root / "nested").mkdir(parents=True)
    for name in ("b.mp4", "a.mp4", "c.mp4", "notes.txt", "nested/d.mp4"):
        (root / name).touch()
    return root


def test_the_video_list_is_what_process_videos_runs_over(video_dir, tmp_path):
    """Verify the video list holds the top-level pattern matches in path order, and process_videos visits them.

    A different glob pattern selects different files.
    """
    processor = BatchVideoProcessor(video_dir, tmp_path / "out")

    assert processor.get_video_list() == [video_dir / name for name in ("a.mp4", "b.mp4", "c.mp4")]
    assert processor.process_videos(lambda path, out: path, show_progress=False) == processor.get_video_list()

    text = BatchVideoProcessor(video_dir, tmp_path / "out", pattern="*.txt")
    assert text.get_video_list() == [video_dir / "notes.txt"]


def test_an_empty_video_list_raises(video_dir, tmp_path):
    """Verify no file matching the pattern raises ValueError naming the pattern."""
    with pytest.raises(ValueError, match=r"\*\.avi"):
        BatchVideoProcessor(video_dir, tmp_path / "out", pattern="*.avi").get_video_list()
