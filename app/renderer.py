"""OpenCV frame overlay renderers for registration and live recognition views."""

from __future__ import annotations

import cv2
import numpy as np

from core.pipeline import FrameAnalysis, RecognizedFace, RegistrationSample

COLOR_GREEN = (60, 210, 110)
COLOR_RED = (70, 70, 235)
COLOR_AMBER = (45, 180, 245)
COLOR_DARK_BG = (25, 25, 30)
COLOR_WHITE = (245, 245, 245)


def _draw_label_pill(
    canvas: np.ndarray,
    text: str,
    origin: tuple[int, int],
    bg_color: tuple[int, int, int],
    text_color: tuple[int, int, int] = COLOR_WHITE,
    font_scale: float = 0.55,
    thickness: int = 1,
) -> None:
    """Draw a filled label pill cleanly clamped inside frame bounds."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    h, w = canvas.shape[:2]
    pad_x, pad_y = 6, 5

    x1 = max(0, min(origin[0], max(0, w - tw - 2 * pad_x)))
    y2 = max(th + 2 * pad_y, min(origin[1], h))
    y1 = max(0, y2 - th - 2 * pad_y)
    x2 = min(w, x1 + tw + 2 * pad_x)

    cv2.rectangle(canvas, (x1, y1), (x2, y2), bg_color, -1)
    cv2.putText(
        canvas,
        text,
        (x1 + pad_x, y2 - pad_y - baseline // 2),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def draw_registration_overlay(
    frame_bgr: np.ndarray,
    sample: RegistrationSample | None,
) -> np.ndarray:
    """Draw face box, 5 landmarks, and quality status on a registration frame."""
    canvas = frame_bgr.copy()
    if sample is None:
        _draw_label_pill(canvas, "No face detected", (12, 34), COLOR_DARK_BG, COLOR_AMBER, 0.65, 2)
        return canvas

    color = COLOR_GREEN if sample.ready else COLOR_AMBER
    if sample.liveness is not None and not sample.liveness.is_real:
        color = COLOR_RED

    x1, y1, x2, y2 = [int(round(v)) for v in sample.detection.bbox]
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

    for px, py in sample.detection.landmarks:
        cv2.circle(canvas, (int(round(px)), int(round(py))), 3, color, -1)

    _draw_label_pill(canvas, sample.status_message, (x1, max(28, y1 - 4)), color, COLOR_DARK_BG, 0.55, 2)
    return canvas


def _face_box_color(face: RecognizedFace) -> tuple[int, int, int]:
    if face.liveness is not None and not face.liveness.is_real:
        return COLOR_RED
    if face.search_result.matched:
        return COLOR_GREEN
    return COLOR_AMBER


def draw_recognition_overlay(
    frame_bgr: np.ndarray,
    analysis: FrameAnalysis,
) -> np.ndarray:
    """Draw bounding boxes, names, similarity %, liveness tags, and track IDs."""
    canvas = frame_bgr.copy()
    for face in analysis.faces:
        color = _face_box_color(face)
        x1, y1, x2, y2 = [int(round(v)) for v in face.bbox]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        if face.liveness is not None and not face.liveness.is_real:
            top_text = f"SPOOF ({face.liveness.live_score * 100:.0f}%)"
        elif face.search_result.matched:
            top_text = f"{face.search_result.name} ({face.search_result.confidence_pct:.1f}%)"
        else:
            top_text = f"Unknown ({face.search_result.confidence_pct:.1f}%)"

        _draw_label_pill(canvas, top_text, (x1, max(28, y1 - 4)), color, COLOR_DARK_BG, 0.58, 2)

        live_tag = face.liveness.label if face.liveness is not None else "NO-LIVE"
        bottom_text = f"Track #{face.track_id} | {live_tag}"
        _draw_label_pill(
            canvas,
            bottom_text,
            (x1, min(canvas.shape[0], y2 + 22)),
            COLOR_DARK_BG,
            color,
            0.48,
            1,
        )

    return canvas
