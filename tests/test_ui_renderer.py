"""Unit tests for UI overlay renderers and module imports."""

from __future__ import annotations

import numpy as np

from app.renderer import draw_recognition_overlay, draw_registration_overlay
from core.antispoof import LivenessResult
from core.detector import FaceDetection, FaceQuality
from core.pipeline import FrameAnalysis, RecognizedFace, RegistrationSample
from core.vector_store import SearchResult


def test_draw_registration_overlay_variants() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Empty sample
    out_none = draw_registration_overlay(frame, None)
    assert out_none.shape == frame.shape
    assert np.any(out_none > 0)

    # Ready sample
    det = FaceDetection(
        bbox=np.array([150, 100, 310, 280], dtype=np.float32),
        score=0.95,
        landmarks=np.array(
            [[190, 160], [270, 160], [230, 200], [200, 240], [260, 240]],
            dtype=np.float32,
        ),
    )
    sample = RegistrationSample(
        detection=det,
        quality=FaceQuality(True, 100.0, 160, "Good"),
        aligned_face=None,
        liveness=LivenessResult(True, 0.98, 1, "REAL"),
        embedding=None,
        ready=True,
        status_message="Ready to capture",
    )
    out_ready = draw_registration_overlay(frame, sample)
    assert out_ready.shape == frame.shape
    assert np.any(out_ready > 0)


def test_draw_recognition_overlay_known_unknown_and_spoof() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    faces = [
        RecognizedFace(
            track_id=1,
            bbox=np.array([40, 50, 180, 210], dtype=np.float32),
            det_score=0.95,
            landmarks=None,
            search_result=SearchResult(True, "u1", "Lino", 0.85, 85.0, None),
            liveness=LivenessResult(True, 0.97, 1, "REAL"),
        ),
        RecognizedFace(
            track_id=2,
            bbox=np.array([220, 50, 360, 210], dtype=np.float32),
            det_score=0.90,
            landmarks=None,
            search_result=SearchResult(False, None, "Unknown", 0.21, 21.0, None),
            liveness=LivenessResult(True, 0.91, 1, "REAL"),
        ),
        RecognizedFace(
            track_id=3,
            bbox=np.array([400, 50, 540, 210], dtype=np.float32),
            det_score=0.88,
            landmarks=None,
            search_result=SearchResult(True, "u1", "Lino", 0.82, 82.0, None),
            liveness=LivenessResult(False, 0.12, 2, "SPOOF"),
        ),
    ]
    analysis = FrameAnalysis(
        faces=faces,
        det_ms=18.5,
        track_ms=0.8,
        liveness_ms=2.7,
        embed_ms=9.2,
        total_ms=31.2,
    )
    out = draw_recognition_overlay(frame, analysis)
    assert out.shape == frame.shape
    assert np.any(out > 0)


def test_app_modules_import_cleanly() -> None:
    import app.camera
    import app.main
    import app.ui_recognize
    import app.ui_register

    assert callable(app.main.main)
    assert callable(app.camera.open_camera)
