"""SCRFD-500M face detector, 5-point affine alignment, and face quality checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from core.config import AppConfig, create_ort_session

# Standard InsightFace / ArcFace 112x112 5-point reference coordinates:
# [left_eye, right_eye, nose, left_mouth, right_mouth]
ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


@dataclass(slots=True)
class FaceDetection:
    """Single detected face in original image pixel coordinates."""

    bbox: np.ndarray  # shape (4,) float32: [x1, y1, x2, y2]
    score: float
    landmarks: np.ndarray  # shape (5, 2) float32

    @property
    def width(self) -> float:
        return float(max(0.0, self.bbox[2] - self.bbox[0]))

    @property
    def height(self) -> float:
        return float(max(0.0, self.bbox[3] - self.bbox[1]))


@dataclass(slots=True)
class FaceQuality:
    """Quality diagnostics for registration capture gating."""

    is_good: bool
    sharpness: float
    face_size: int
    reason: str


def _distance2bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def _distance2kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    preds = []
    for idx in range(0, distance.shape[1], 2):
        px = points[:, 0] + distance[:, idx]
        py = points[:, 1] + distance[:, idx + 1]
        preds.append(px)
        preds.append(py)
    return np.stack(preds, axis=-1)


def _nms(dets: np.ndarray, threshold: float) -> list[int]:
    """Pure-NumPy greedy Non-Maximum Suppression over [x1, y1, x2, y2, score]."""
    if dets.shape[0] == 0:
        return []
    x1 = dets[:, 0]
    y1 = dets[:, 1]
    x2 = dets[:, 2]
    y2 = dets[:, 3]
    scores = dets[:, 4]

    areas = np.maximum(0.0, x2 - x1 + 1.0) * np.maximum(0.0, y2 - y1 + 1.0)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1 + 1.0)
        h = np.maximum(0.0, yy2 - yy1 + 1.0)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(ovr <= threshold)[0]
        order = order[inds + 1]
    return keep


class SCRFDDetector:
    """ONNX Runtime CPU wrapper for InsightFace SCRFD-500M face detector."""

    _FEAT_STRIDES = (8, 16, 32)
    _NUM_ANCHORS = 2

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()
        self.session = create_ort_session(self.config.detector_model_path, self.config)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self._center_cache: dict[tuple[int, int, int], np.ndarray] = {}

    def _get_anchor_centers(self, height: int, width: int, stride: int) -> np.ndarray:
        key = (height, width, stride)
        cached = self._center_cache.get(key)
        if cached is not None:
            return cached

        centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
        centers = (centers * stride).reshape((-1, 2))
        centers = np.stack([centers] * self._NUM_ANCHORS, axis=1).reshape((-1, 2))
        if len(self._center_cache) < 64:
            self._center_cache[key] = centers
        return centers

    def detect(
        self,
        image_bgr: np.ndarray,
        conf_threshold: float | None = None,
        nms_threshold: float | None = None,
        input_size: tuple[int, int] | None = None,
        max_faces: int = 0,
    ) -> list[FaceDetection]:
        """Detect faces and 5 landmarks in a BGR image."""
        if image_bgr is None or image_bgr.size == 0:
            return []

        conf_th = self.config.det_conf_threshold if conf_threshold is None else conf_threshold
        nms_th = self.config.det_nms_threshold if nms_threshold is None else nms_threshold
        input_w, input_h = input_size or self.config.det_input_size

        img_h, img_w = image_bgr.shape[:2]
        im_ratio = float(img_h) / float(img_w)
        model_ratio = float(input_h) / float(input_w)
        if im_ratio > model_ratio:
            new_h = input_h
            new_w = max(1, int(new_h / im_ratio))
        else:
            new_w = input_w
            new_h = max(1, int(new_w * im_ratio))

        det_scale = float(new_h) / float(img_h)
        resized = cv2.resize(image_bgr, (new_w, new_h))
        det_img = np.zeros((input_h, input_w, 3), dtype=np.uint8)
        det_img[:new_h, :new_w, :] = resized

        blob = cv2.dnn.blobFromImage(
            det_img,
            scalefactor=1.0 / 128.0,
            size=(input_w, input_h),
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
        )

        net_outs = self.session.run(self.output_names, {self.input_name: blob})
        fmc = len(self._FEAT_STRIDES)

        scores_list: list[np.ndarray] = []
        bboxes_list: list[np.ndarray] = []
        kps_list: list[np.ndarray] = []

        for idx, stride in enumerate(self._FEAT_STRIDES):
            scores = net_outs[idx]
            bbox_preds = net_outs[idx + fmc] * stride
            kps_preds = net_outs[idx + fmc * 2] * stride

            fm_h = input_h // stride
            fm_w = input_w // stride
            anchor_centers = self._get_anchor_centers(fm_h, fm_w, stride)

            pos_inds = np.where(scores[:, 0] >= conf_th)[0]
            if pos_inds.size == 0:
                continue

            bboxes = _distance2bbox(anchor_centers, bbox_preds)[pos_inds]
            kps = _distance2kps(anchor_centers, kps_preds)[pos_inds]

            scores_list.append(scores[pos_inds])
            bboxes_list.append(bboxes)
            kps_list.append(kps)

        if not scores_list:
            return []

        all_scores = np.vstack(scores_list).ravel()
        all_bboxes = np.vstack(bboxes_list) / det_scale
        all_kps = np.vstack(kps_list).reshape((-1, 5, 2)) / det_scale

        # Clip coordinates to image boundaries
        all_bboxes[:, [0, 2]] = np.clip(all_bboxes[:, [0, 2]], 0.0, float(img_w))
        all_bboxes[:, [1, 3]] = np.clip(all_bboxes[:, [1, 3]], 0.0, float(img_h))

        order = all_scores.argsort()[::-1]
        pre_det = np.hstack((all_bboxes, all_scores[:, None])).astype(np.float32, copy=False)
        pre_det = pre_det[order]
        all_kps = all_kps[order]

        keep = _nms(pre_det, nms_th)
        if max_faces > 0:
            keep = keep[:max_faces]

        detections: list[FaceDetection] = []
        for idx in keep:
            detections.append(
                FaceDetection(
                    bbox=pre_det[idx, :4].copy(),
                    score=float(pre_det[idx, 4]),
                    landmarks=all_kps[idx].astype(np.float32, copy=True),
                )
            )
        return detections


def align_face(
    image_bgr: np.ndarray,
    landmarks: np.ndarray,
    image_size: int = 112,
) -> np.ndarray:
    """Warp a face to canonical ArcFace coordinates using 5-point similarity transform."""
    if landmarks.shape != (5, 2):
        raise ValueError(f"Expected landmarks shape (5, 2), got {landmarks.shape}")

    scale = float(image_size) / 112.0
    dst = ARCFACE_DST_112 * scale
    src = landmarks.astype(np.float32, copy=False)

    matrix, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if matrix is None:
        # Rare degenerate fallback: affine transform from eyes + nose center
        matrix = cv2.getAffineTransform(src[:3], dst[:3])

    return cv2.warpAffine(
        image_bgr,
        matrix,
        (image_size, image_size),
        flags=cv2.INTER_LINEAR,
        borderValue=0.0,
    )


def assess_face_quality(
    image_bgr: np.ndarray,
    detection: FaceDetection,
    min_size_px: int = 60,
    min_sharpness: float = 40.0,
) -> FaceQuality:
    """Evaluate face size, sharpness, and basic frontal pose for registration."""
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = detection.bbox.astype(int)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    face_size = min(x2 - x1, y2 - y1)
    if face_size < min_size_px:
        return FaceQuality(False, 0.0, face_size, f"Move closer (face {face_size}px < {min_size_px}px)")

    crop = image_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if sharpness < min_sharpness:
        return FaceQuality(False, sharpness, face_size, "Hold still / improve lighting (blurry)")

    # Check frontal alignment: nose x should lie cleanly between left and right eye
    left_eye, right_eye, nose = detection.landmarks[0], detection.landmarks[1], detection.landmarks[2]
    eye_dx = float(right_eye[0] - left_eye[0])
    if eye_dx <= 1.0:
        return FaceQuality(False, sharpness, face_size, "Face not frontal")

    nose_ratio = (float(nose[0]) - float(left_eye[0])) / eye_dx
    if not (0.20 <= nose_ratio <= 0.80):
        return FaceQuality(False, sharpness, face_size, "Look straight at the camera")

    return FaceQuality(True, sharpness, face_size, "Good")


def largest_detection(detections: Sequence[FaceDetection]) -> FaceDetection | None:
    """Return the largest detected face by bounding-box area, or None."""
    if not detections:
        return None
    return max(detections, key=lambda d: d.width * d.height)
