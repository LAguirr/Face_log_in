"""Unit tests for SCRFD-500M detector, alignment, quality checks, and MobileFaceNet embedder."""

from __future__ import annotations

import numpy as np
import cv2

from core.config import AppConfig
from core.detector import (
    ARCFACE_DST_112,
    FaceDetection,
    SCRFDDetector,
    align_face,
    assess_face_quality,
    largest_detection,
)
from core.embedder import FaceEmbedder, l2_normalize


def test_l2_normalize_1d_and_2d() -> None:
    vec = np.array([3.0, 4.0], dtype=np.float32)
    normed = l2_normalize(vec)
    assert normed.dtype == np.float32
    assert np.isclose(np.linalg.norm(normed), 1.0, atol=1e-6)

    mat = np.array([[3.0, 4.0], [0.0, 5.0]], dtype=np.float32)
    normed_mat = l2_normalize(mat)
    assert np.allclose(np.linalg.norm(normed_mat, axis=1), [1.0, 1.0], atol=1e-6)


def test_align_face_shape_and_geometry() -> None:
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    # Shift and scale canonical landmarks into the 300x300 frame
    landmarks = ARCFACE_DST_112 * 1.5 + np.array([60.0, 50.0], dtype=np.float32)
    for pt in landmarks:
        cv2.circle(img, (int(round(pt[0])), int(round(pt[1]))), 4, (255, 255, 255), -1)

    aligned = align_face(img, landmarks, image_size=112)
    assert aligned.shape == (112, 112, 3)
    # Verify canonical left-eye region became bright after alignment
    lx, ly = int(round(ARCFACE_DST_112[0, 0])), int(round(ARCFACE_DST_112[0, 1]))
    assert aligned[ly, lx].mean() > 150


def test_assess_face_quality_cases() -> None:
    img = np.zeros((240, 240, 3), dtype=np.uint8)
    # Add high-frequency texture inside face region
    rng = np.random.default_rng(42)
    img[40:180, 50:190] = rng.integers(0, 255, size=(140, 140, 3), dtype=np.uint8)

    good_det = FaceDetection(
        bbox=np.array([50, 40, 190, 180], dtype=np.float32),
        score=0.95,
        landmarks=np.array(
            [
                [90, 90],
                [150, 90],
                [120, 120],
                [95, 150],
                [145, 150],
            ],
            dtype=np.float32,
        ),
    )
    assert assess_face_quality(img, good_det).is_good

    small_det = FaceDetection(
        bbox=np.array([50, 40, 80, 70], dtype=np.float32),
        score=0.95,
        landmarks=good_det.landmarks,
    )
    assert not assess_face_quality(img, small_det, min_size_px=60).is_good

    turned_det = FaceDetection(
        bbox=good_det.bbox,
        score=0.95,
        landmarks=np.array(
            [
                [90, 90],
                [150, 90],
                [155, 120],
                [95, 150],
                [145, 150],
            ],
            dtype=np.float32,
        ),
    )
    assert not assess_face_quality(img, turned_det).is_good


def test_largest_detection() -> None:
    d_small = FaceDetection(np.array([0, 0, 20, 20], np.float32), 0.9, np.zeros((5, 2), np.float32))
    d_big = FaceDetection(np.array([0, 0, 100, 120], np.float32), 0.8, np.zeros((5, 2), np.float32))
    assert largest_detection([]) is None
    assert largest_detection([d_small, d_big]) is d_big


def test_detector_and_embedder_inference() -> None:
    cfg = AppConfig()
    detector = SCRFDDetector(cfg)
    embedder = FaceEmbedder(cfg)

    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    assert detector.detect(blank) == []

    rng = np.random.default_rng(7)
    face_a = rng.integers(0, 255, size=(112, 112, 3), dtype=np.uint8)
    face_b = rng.integers(0, 255, size=(112, 112, 3), dtype=np.uint8)

    emb_a1 = embedder.embed(face_a)
    emb_a2 = embedder.embed(face_a)
    emb_b = embedder.embed(face_b)

    assert emb_a1.shape == (512,)
    assert emb_a1.dtype == np.float32
    assert np.isclose(np.linalg.norm(emb_a1), 1.0, atol=1e-5)
    assert np.allclose(emb_a1, emb_a2, atol=1e-5)
    assert float(np.dot(emb_a1, emb_b)) < 0.99

    batch = embedder.embed_batch([face_a, face_b, face_a])
    assert batch.shape == (3, 512)
    assert np.allclose(batch[0], emb_a1, atol=1e-5)
    assert np.allclose(batch[1], emb_b, atol=1e-5)
