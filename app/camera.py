"""Webcam capture helper optimized for low-latency Windows video streams."""

from __future__ import annotations

import platform
import cv2
import numpy as np


def open_camera(
    camera_index: int = 0,
    width: int = 640,
    height: int = 480,
) -> cv2.VideoCapture:
    """Open a webcam device, preferring DirectShow on Windows for fast startup."""
    cap: cv2.VideoCapture | None = None
    if platform.system() == "Windows":
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = None

    if cap is None:
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open camera index {camera_index}.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)
    return cap


def read_frame(cap: cv2.VideoCapture, mirror: bool = True) -> np.ndarray | None:
    """Read a BGR frame from `cap`, optionally flipping horizontally for selfie view."""
    ok, frame = cap.read()
    if not ok or frame is None or frame.size == 0:
        return None
    if mirror:
        return cv2.flip(frame, 1)
    return frame
