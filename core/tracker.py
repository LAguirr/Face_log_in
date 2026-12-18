"""Lightweight ByteTrack multi-face tracker (Kalman + two-stage IoU association)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from core.detector import FaceDetection


@dataclass(slots=True)
class TrackedFace:
    """Active tracked face with persistent track_id across frames."""

    track_id: int
    bbox: np.ndarray  # [x1, y1, x2, y2] float32
    score: float
    landmarks: np.ndarray | None  # (5, 2) float32
    is_new: bool = False


def _bbox_to_z(bbox: np.ndarray) -> np.ndarray:
    """Convert [x1, y1, x2, y2] to [cx, cy, aspect_ratio, height]."""
    w = max(1.0, float(bbox[2] - bbox[0]))
    h = max(1.0, float(bbox[3] - bbox[1]))
    cx = float(bbox[0]) + 0.5 * w
    cy = float(bbox[1]) + 0.5 * h
    return np.array([cx, cy, w / h, h], dtype=np.float32)


def _x_to_bbox(state: np.ndarray) -> np.ndarray:
    """Convert [cx, cy, aspect_ratio, height, ...] back to [x1, y1, x2, y2]."""
    h = max(1.0, float(state[3]))
    w = max(1.0, float(state[2]) * h)
    cx = float(state[0])
    cy = float(state[1])
    return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float32)


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between (N, 4) and (M, 4) [x1, y1, x2, y2] boxes."""
    if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float32)

    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]

    inter_w = np.maximum(0.0, np.minimum(ax2, bx2) - np.maximum(ax1, bx1))
    inter_h = np.maximum(0.0, np.minimum(ay2, by2) - np.maximum(ay1, by1))
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter + 1e-6
    return (inter / union).astype(np.float32)


class _KalmanBoxTrack:
    """Single-target constant-velocity Kalman filter for bounding-box tracking."""

    _F = np.eye(8, dtype=np.float32)
    for _i in range(4):
        _F[_i, _i + 4] = 1.0

    _H = np.eye(4, 8, dtype=np.float32)

    def __init__(self, track_id: int, det: FaceDetection) -> None:
        self.track_id = track_id
        self.score = det.score
        self.landmarks = det.landmarks.copy()
        self.time_since_update = 0
        self.hits = 1
        self.is_lost = False

        z = _bbox_to_z(det.bbox)
        self.x = np.zeros(8, dtype=np.float32)
        self.x[:4] = z

        self.P = np.diag([10.0, 10.0, 1.0, 10.0, 100.0, 100.0, 10.0, 100.0]).astype(np.float32)
        self.Q = np.diag([1.0, 1.0, 0.01, 1.0, 0.5, 0.5, 0.005, 0.5]).astype(np.float32)
        self.R = np.diag([4.0, 4.0, 0.05, 4.0]).astype(np.float32)

    def predict(self) -> np.ndarray:
        """Advance Kalman state by one frame and return predicted bbox."""
        # Prevent negative aspect ratio or height during prediction
        if self.x[3] + self.x[7] <= 1.0:
            self.x[7] = 0.0
        if self.x[2] + self.x[6] <= 0.1:
            self.x[6] = 0.0

        self.x = self._F @ self.x
        self.P = self._F @ self.P @ self._F.T + self.Q
        self.time_since_update += 1
        return _x_to_bbox(self.x)

    def update(self, det: FaceDetection) -> None:
        """Update Kalman state with a matched detection."""
        z = _bbox_to_z(det.bbox)
        y = z - (self._H @ self.x)
        S = self._H @ self.P @ self._H.T + self.R
        K = self.P @ self._H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ y)
        I = np.eye(8, dtype=np.float32)
        self.P = (I - K @ self._H) @ self.P

        self.score = det.score
        self.landmarks = det.landmarks.copy()
        self.time_since_update = 0
        self.hits += 1
        self.is_lost = False

    @property
    def bbox(self) -> np.ndarray:
        return _x_to_bbox(self.x)


def _match_iou(
    tracks: list[_KalmanBoxTrack],
    detections: list[FaceDetection],
    iou_threshold: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Optimal bipartite IoU matching using the Hungarian algorithm."""
    if not tracks or not detections:
        return [], list(range(len(tracks))), list(range(len(detections)))

    track_boxes = np.vstack([t.bbox for t in tracks])
    det_boxes = np.vstack([d.bbox for d in detections])
    iou_mat = compute_iou_matrix(track_boxes, det_boxes)

    row_ind, col_ind = linear_sum_assignment(1.0 - iou_mat)

    matches: list[tuple[int, int]] = []
    unmatched_tracks = set(range(len(tracks)))
    unmatched_dets = set(range(len(detections)))

    for r, c in zip(row_ind, col_ind):
        if iou_mat[r, c] >= iou_threshold:
            matches.append((int(r), int(c)))
            unmatched_tracks.discard(int(r))
            unmatched_dets.discard(int(c))

    return matches, sorted(unmatched_tracks), sorted(unmatched_dets)


@dataclass
class ByteTracker:
    """Two-stage IoU/Kalman tracker inspired by ByteTrack (no visual ReID)."""

    high_thresh: float = 0.50
    low_thresh: float = 0.25
    iou_thresh_high: float = 0.25
    iou_thresh_low: float = 0.40
    max_lost_frames: int = 30

    _tracks: list[_KalmanBoxTrack] = field(default_factory=list, init=False)
    _next_id: int = field(default=1, init=False)
    removed_ids: list[int] = field(default_factory=list, init=False)

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
        self.removed_ids.clear()

    def update(self, detections: Sequence[FaceDetection]) -> list[TrackedFace]:
        """Update tracker with current-frame detections and return active TrackedFaces."""
        self.removed_ids.clear()

        for track in self._tracks:
            track.predict()

        high_dets = [d for d in detections if d.score >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.score < self.high_thresh]

        active_pool = [t for t in self._tracks if not t.is_lost]
        lost_pool = [t for t in self._tracks if t.is_lost]

        # Stage 1: match active + recently lost tracks to high-confidence detections
        stage1_pool = active_pool + lost_pool
        matches1, unm_t1, unm_d1 = _match_iou(stage1_pool, high_dets, self.iou_thresh_high)

        matched_now: list[_KalmanBoxTrack] = []
        for t_idx, d_idx in matches1:
            trk = stage1_pool[t_idx]
            trk.update(high_dets[d_idx])
            matched_now.append(trk)

        # Stage 2: match remaining active (not previously lost) tracks to low-confidence detections
        rem_active = [stage1_pool[idx] for idx in unm_t1 if not stage1_pool[idx].is_lost]
        rem_lost = [stage1_pool[idx] for idx in unm_t1 if stage1_pool[idx].is_lost]

        matches2, unm_t2, _ = _match_iou(rem_active, low_dets, self.iou_thresh_low)
        for t_idx, d_idx in matches2:
            trk = rem_active[t_idx]
            trk.update(low_dets[d_idx])
            matched_now.append(trk)

        still_unmatched: list[_KalmanBoxTrack] = []
        for idx in unm_t2:
            trk = rem_active[idx]
            trk.is_lost = True
            still_unmatched.append(trk)
        still_unmatched.extend(rem_lost)

        # Prune expired lost tracks
        kept_lost: list[_KalmanBoxTrack] = []
        for trk in still_unmatched:
            if trk.time_since_update <= self.max_lost_frames:
                kept_lost.append(trk)
            else:
                self.removed_ids.append(trk.track_id)

        # Spawn new tracks from unmatched high-confidence detections
        output: list[TrackedFace] = []
        for trk in matched_now:
            output.append(
                TrackedFace(
                    track_id=trk.track_id,
                    bbox=trk.bbox,
                    score=trk.score,
                    landmarks=trk.landmarks,
                    is_new=False,
                )
            )

        new_tracks: list[_KalmanBoxTrack] = []
        for d_idx in unm_d1:
            det = high_dets[d_idx]
            trk = _KalmanBoxTrack(self._next_id, det)
            self._next_id += 1
            new_tracks.append(trk)
            output.append(
                TrackedFace(
                    track_id=trk.track_id,
                    bbox=det.bbox.copy(),
                    score=det.score,
                    landmarks=det.landmarks.copy(),
                    is_new=True,
                )
            )

        self._tracks = matched_now + new_tracks + kept_lost
        return output
