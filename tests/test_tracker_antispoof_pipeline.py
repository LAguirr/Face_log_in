"""Unit tests for ByteTracker, MiniFASNetAntiSpoof, and FaceRecognitionPipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from core.antispoof import MiniFASNetAntiSpoof
from core.config import AppConfig
from core.detector import FaceDetection
from core.embedder import l2_normalize
from core.pipeline import FaceRecognitionPipeline
from core.tracker import ByteTracker
from core.vector_store import VectorStore


def _make_det(x1: float, y1: float, x2: float, y2: float, score: float = 0.9) -> FaceDetection:
    w, h = x2 - x1, y2 - y1
    landmarks = np.array(
        [
            [x1 + 0.3 * w, y1 + 0.35 * h],
            [x1 + 0.7 * w, y1 + 0.35 * h],
            [x1 + 0.5 * w, y1 + 0.55 * h],
            [x1 + 0.35 * w, y1 + 0.78 * h],
            [x1 + 0.65 * w, y1 + 0.78 * h],
        ],
        dtype=np.float32,
    )
    return FaceDetection(
        bbox=np.array([x1, y1, x2, y2], dtype=np.float32),
        score=score,
        landmarks=landmarks,
    )


def test_bytetrack_association_low_conf_and_expiry() -> None:
    tracker = ByteTracker(high_thresh=0.50, low_thresh=0.25, max_lost_frames=2)

    # Frame 1: high-confidence detection creates track 1
    out1 = tracker.update([_make_det(100, 100, 200, 220, score=0.92)])
    assert len(out1) == 1
    assert out1[0].track_id == 1
    assert out1[0].is_new is True

    # Frame 2: shifted detection stays track 1
    out2 = tracker.update([_make_det(106, 104, 206, 224, score=0.88)])
    assert len(out2) == 1
    assert out2[0].track_id == 1
    assert out2[0].is_new is False

    # Frame 3: low-confidence detection (0.35) still recovered via ByteTrack stage 2
    out3 = tracker.update([_make_det(110, 106, 210, 226, score=0.35)])
    assert len(out3) == 1
    assert out3[0].track_id == 1

    # Frames 4..6: no detections -> expires after max_lost_frames=2
    assert tracker.update([]) == []
    assert tracker.update([]) == []
    assert tracker.update([]) == []
    assert 1 in tracker.removed_ids


def test_minifasnet_antispoof_inference_and_border_box() -> None:
    cfg = AppConfig()
    antispoof = MiniFASNetAntiSpoof(cfg)

    rng = np.random.default_rng(123)
    img = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)

    res_center = antispoof.predict(img, np.array([220, 140, 360, 300], dtype=np.float32))
    assert 0.0 <= res_center.live_score <= 1.0
    assert res_center.predicted_class in (0, 1, 2)
    assert res_center.label in ("REAL", "SPOOF")

    # Border box near (0, 0) should not crash
    res_corner = antispoof.predict(img, np.array([0, 0, 50, 60], dtype=np.float32))
    assert 0.0 <= res_corner.live_score <= 1.0


def test_pipeline_one_shot_liveness_and_track_caching(tmp_path: Path, monkeypatch) -> None:
    cfg = AppConfig(data_dir=tmp_path, refresh_interval_frames=20, similarity_threshold=0.5)
    store = VectorStore(cfg)
    known_vec = l2_normalize(np.ones(512, dtype=np.float32))
    store.register_user("Lino", known_vec)

    pipeline = FaceRecognitionPipeline(cfg, store=store)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Blank frame check
    blank_res = pipeline.process_frame(frame)
    assert blank_res.faces == []
    assert pipeline.evaluate_registration_frame(frame) is None

    # Spy on detector, antispoof, and embedder across 5 frames of the same tracked face
    det = _make_det(200, 120, 340, 280, score=0.95)
    calls = {"antispoof": 0, "embed": 0}

    monkeypatch.setattr(pipeline.detector, "detect", lambda img, **kwargs: [det])

    orig_predict = pipeline.antispoof.predict

    def spy_antispoof(img, bbox, threshold=None):
        calls["antispoof"] += 1
        return orig_predict(img, bbox, threshold=threshold)

    def spy_embed(aligned):
        calls["embed"] += 1
        return known_vec

    monkeypatch.setattr(pipeline.antispoof, "predict", spy_antispoof)
    monkeypatch.setattr(pipeline.embedder, "embed", spy_embed)

    for _ in range(5):
        analysis = pipeline.process_frame(frame, run_liveness=True)
        assert len(analysis.faces) == 1
        face = analysis.faces[0]
        assert face.track_id == 1
        assert face.search_result.matched is True
        assert face.search_result.name == "Lino"
        assert face.liveness is not None

    assert calls["antispoof"] == 1
    assert calls["embed"] == 1
