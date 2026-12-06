"""
Pytest configuration and shared fixtures for the facet tests.
"""

import re
import tempfile

import cv2
import pytest
import numpy as np
import torch

VIDEO_SIZE = (32, 32)
VIDEO_FPS = 10.0


@pytest.fixture
def temp_dir(tmp_path):
    """Create a temporary directory for test files."""
    test_dir = tmp_path / "facet_test"
    test_dir.mkdir(exist_ok=True)
    return test_dir


@pytest.fixture(autouse=True)
def tempdir_in_tmp_path(monkeypatch, tmp_path):
    """Point ``tempfile.tempdir`` at the test's ``tmp_path`` for the duration of each test.

    Every file or directory the code under test creates through
    ``tempfile`` lands under ``tmp_path``. A test that sets
    ``tempfile.tempdir`` through ``monkeypatch`` replaces this value for its
    own run, and ``monkeypatch`` restores the original value afterwards.
    """
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


@pytest.fixture(autouse=True)
def reset_random_seeds():
    """Seed the NumPy and torch random generators with 42 before each test."""
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)


@pytest.fixture
def write_video(tmp_path):
    """Return a function that writes an MJPG AVI of ``n_frames`` frames to ``tmp_path / name``.

    The frames are 32x32 gray images at 10 frames per second, and the
    function returns the video's path. A second call with the same name
    replaces the video.
    """

    def write(n_frames, name="clip.avi"):
        """Write ``n_frames`` frames to ``tmp_path / name`` and return its path."""
        path = tmp_path / name
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), VIDEO_FPS, VIDEO_SIZE)
        if not writer.isOpened():
            raise RuntimeError(f"OpenCV cannot write an MJPG video to {path}")
        for index in range(n_frames):
            writer.write(np.full((*VIDEO_SIZE, 3), index * 10 % 256, dtype=np.uint8))
        writer.release()
        return path

    return write


@pytest.fixture
def message_numbers(tmp_path):
    """Return a function giving the whole numbers in an exception's message outside paths under ``tmp_path``."""

    def numbers(error):
        """Return the whole numbers in ``str(error)`` with every occurrence of ``tmp_path`` removed."""
        return {int(number) for number in re.findall(r"\d+", str(error).replace(str(tmp_path), ""))}

    return numbers
