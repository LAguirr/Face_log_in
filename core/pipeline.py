"""End-to-end face recognition pipeline combining detection, tracking, liveness, embedding & FAISS."""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from core.antispoof import LivenessResult, MiniFASNetAntiSpoof
from core.config import AppConfig
from core.detector import (
    FaceDetection,
    FaceQuality,
    SCRFDDetector,
    align_face,
    assess_face_quality,
    largest_detection,
)
from core.embedder import FaceEmbedder
from core.tracker import ByteTracker, TrackedFace
from core.vector_store import SearchResult, VectorStore


@dataclass(slots=True)
class RecognizedFace:
    """Tracked face enriched with identity match and anti-spoofing status."""

    track_id: int
    bbox: np.ndarray
    det_score: float
    landmarks: np.ndarray | None
    search_result: SearchResult
    liveness: LivenessResult | None


@dataclass(slots=True)
class FrameAnalysis:
    """Full per-frame inference output and timing telemetry."""

    faces: list[RecognizedFace]
    det_ms: float
    track_ms: float
    liveness_ms: float
    embed_ms: float
    total_ms: float


@dataclass(slots=True)
class RegistrationSample:
    """Single validated face sample captured for user registration."""

    detection: FaceDetection
    quality: FaceQuality
    aligned_face: np.ndarray | None
    liveness: LivenessResult | None
    embedding: np.ndarray | None
    ready: bool
    status_message: str


@dataclass(slots=True)
class _TrackCache:
    """Per-track cached state so liveness & embedding don't run unnecessarily every frame."""

    liveness: LivenessResult | None = None
    liveness_area: float = 0.0
    liveness_aspect: float = 1.0
    search_result: SearchResult | None = None
    frames_since_embed: int = 0


def _box_geometry(bbox: np.ndarray) -> tuple[float, float]:
    w = max(1.0, float(bbox[2] - bbox[0]))
    h = max(1.0, float(bbox[3] - bbox[1]))
    return w * h, w / h


def _significant_pose_or_scale_change(
    prev_area: float,
    prev_aspect: float,
    bbox: np.ndarray,
) -> bool:
    """Detect large bounding-box scale/aspect shifts that warrant re-checking liveness."""
    if prev_area <= 0.0:
        return True
    area, aspect = _box_geometry(bbox)
    area_ratio = abs(area - prev_area) / prev_area
    aspect_ratio = abs(aspect - prev_aspect) / max(prev_aspect, 1e-4)
    return area_ratio > 0.35 or aspect_ratio > 0.25


class FaceRecognitionPipeline:
    """Coordinates SCRFD-500M, ByteTrack, MiniFASNetV2, MobileFaceNet, and FAISS."""

    def __init__(
        self,
        config: AppConfig | None = None,
        store: VectorStore | None = None,
    ) -> None:
        self.config = config or AppConfig()
        self.detector = SCRFDDetector(self.config)
        self.embedder = FaceEmbedder(self.config)
        self.antispoof = MiniFASNetAntiSpoof(self.config)
        self.store = store or VectorStore(self.config)
        self.tracker = ByteTracker(
            high_thresh=self.config.det_conf_threshold,
            low_thresh=0.25,
        )
        self._track_cache: dict[int, _TrackCache] = {}

    def reset_tracking(self) -> None:
        """Clear active tracks and cached identities (e.g., when reopening camera)."""
        self.tracker.reset()
        self._track_cache.clear()

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        run_liveness: bool = True,
    ) -> FrameAnalysis:
        """Run detection, ByteTrack, cached one-shot liveness, embedding & FAISS search."""
        t_start = time.perf_counter()

        # Detect down to ByteTrack low_thresh so stage-2 association can recover occluded faces
        detections = self.detector.detect(
            frame_bgr,
            conf_threshold=min(self.config.det_conf_threshold, self.tracker.low_thresh),
        )
        t_det = time.perf_counter()

        tracked_faces: list[TrackedFace] = self.tracker.update(detections)
        for dead_id in self.tracker.removed_ids:
            self._track_cache.pop(dead_id, None)
        t_track = time.perf_counter()

        liveness_elapsed = 0.0
        embed_elapsed = 0.0
        results: list[RecognizedFace] = []

        for trk in tracked_faces:
            cache = self._track_cache.get(trk.track_id)
            if cache is None:
                cache = _TrackCache()
                self._track_cache[trk.track_id] = cache

            # Liveness: run once per track_id (or on major pose/scale change)
            if run_liveness and (
                cache.liveness is None
                or _significant_pose_or_scale_change(
                    cache.liveness_area, cache.liveness_aspect, trk.bbox
                )
            ):
                tl0 = time.perf_counter()
                cache.liveness = self.antispoof.predict(frame_bgr, trk.bbox)
                liveness_elapsed += time.perf_counter() - tl0
                cache.liveness_area, cache.liveness_aspect = _box_geometry(trk.bbox)

            # Embedding + FAISS search: run on entry, periodically, or faster retry if Unknown
            retry_unknown = (
                cache.search_result is not None
                and not cache.search_result.matched
                and cache.frames_since_embed >= 8
            )
            need_embed = (
                cache.search_result is None
                or cache.frames_since_embed >= self.config.refresh_interval_frames
                or retry_unknown
            )

            if need_embed and trk.landmarks is not None:
                te0 = time.perf_counter()
                aligned = align_face(frame_bgr, trk.landmarks, image_size=112)
                emb = self.embedder.embed(aligned)
                cache.search_result = self.store.search(emb)
                cache.frames_since_embed = 0
                embed_elapsed += time.perf_counter() - te0
            else:
                cache.frames_since_embed += 1

            search_res = cache.search_result or SearchResult(
                matched=False,
                user_id=None,
                name="Unknown",
                similarity=0.0,
                confidence_pct=0.0,
                user=None,
            )

            results.append(
                RecognizedFace(
                    track_id=trk.track_id,
                    bbox=trk.bbox,
                    det_score=trk.score,
                    landmarks=trk.landmarks,
                    search_result=search_res,
                    liveness=cache.liveness if run_liveness else None,
                )
            )

        t_end = time.perf_counter()
        return FrameAnalysis(
            faces=results,
            det_ms=(t_det - t_start) * 1000.0,
            track_ms=(t_track - t_det) * 1000.0,
            liveness_ms=liveness_elapsed * 1000.0,
            embed_ms=embed_elapsed * 1000.0,
            total_ms=(t_end - t_start) * 1000.0,
        )

    def evaluate_registration_frame(
        self,
        frame_bgr: np.ndarray,
        extract_embedding: bool = False,
        require_liveness: bool = True,
    ) -> RegistrationSample | None:
        """Detect the main face in frame, check quality/liveness, and optionally extract embedding."""
        detections = self.detector.detect(frame_bgr)
        det = largest_detection(detections)
        if det is None:
            return None

        quality = assess_face_quality(
            frame_bgr,
            det,
            min_size_px=self.config.min_face_size_px,
            min_sharpness=self.config.min_sharpness_var,
        )
        if not quality.is_good:
            return RegistrationSample(
                detection=det,
                quality=quality,
                aligned_face=None,
                liveness=None,
                embedding=None,
                ready=False,
                status_message=quality.reason,
            )

        liveness: LivenessResult | None = None
        if require_liveness:
            liveness = self.antispoof.predict(frame_bgr, det.bbox)
            if not liveness.is_real:
                return RegistrationSample(
                    detection=det,
                    quality=quality,
                    aligned_face=None,
                    liveness=liveness,
                    embedding=None,
                    ready=False,
                    status_message="Spoof detected — use live camera face",
                )

        if not extract_embedding:
            return RegistrationSample(
                detection=det,
                quality=quality,
                aligned_face=None,
                liveness=liveness,
                embedding=None,
                ready=True,
                status_message="Ready to capture",
            )

        aligned = align_face(frame_bgr, det.landmarks, image_size=112)
        embedding = self.embedder.embed(aligned)
        return RegistrationSample(
            detection=det,
            quality=quality,
            aligned_face=aligned,
            liveness=liveness,
            embedding=embedding,
            ready=True,
            status_message="Sample captured",
        )
