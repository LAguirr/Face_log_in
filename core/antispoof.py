"""MiniFASNetV2 ONNX Runtime passive anti-spoofing (liveness detection)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from core.config import AppConfig, create_ort_session


@dataclass(slots=True)
class LivenessResult:
    """Anti-spoofing prediction for a detected face."""

    is_real: bool
    live_score: float
    predicted_class: int  # 0: spoof (print), 1: real/live, 2: spoof (replay)
    label: str  # "REAL" or "SPOOF"


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


class MiniFASNetAntiSpoof:
    """ONNX Runtime CPU wrapper for 2.7_80x80_MiniFASNetV2 anti-spoofing."""

    SCALE = 2.7
    INPUT_SIZE = (80, 80)
    REAL_CLASS_INDEX = 1

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()
        self.session = create_ort_session(self.config.antispoof_model_path, self.config)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def _crop_expanded_face(self, image_bgr: np.ndarray, bbox: np.ndarray) -> np.ndarray:
        src_h, src_w = image_bgr.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in bbox]
        box_w = max(1.0, x2 - x1)
        box_h = max(1.0, y2 - y1)

        scale = min((src_h - 1) / box_h, (src_w - 1) / box_w, self.SCALE)
        new_w = box_w * scale
        new_h = box_h * scale
        center_x = x1 + 0.5 * box_w
        center_y = y1 + 0.5 * box_h

        left = max(0, int(center_x - 0.5 * new_w))
        top = max(0, int(center_y - 0.5 * new_h))
        right = min(src_w - 1, int(center_x + 0.5 * new_w))
        bottom = min(src_h - 1, int(center_y + 0.5 * new_h))

        crop = image_bgr[top : bottom + 1, left : right + 1]
        if crop.size == 0:
            crop = image_bgr
        return cv2.resize(crop, self.INPUT_SIZE)

    def predict(
        self,
        image_bgr: np.ndarray,
        bbox: np.ndarray,
        threshold: float | None = None,
    ) -> LivenessResult:
        """Predict whether the face inside `bbox` is live (`REAL`) or spoofed (`SPOOF`)."""
        live_th = self.config.liveness_threshold if threshold is None else threshold
        patch = self._crop_expanded_face(image_bgr, bbox)
        tensor = np.transpose(patch.astype(np.float32), (2, 0, 1))[None, ...]

        logits = self.session.run([self.output_name], {self.input_name: tensor})[0][0]
        probs = _softmax(logits)
        live_score = float(probs[self.REAL_CLASS_INDEX])
        pred_cls = int(np.argmax(probs))
        is_real = pred_cls == self.REAL_CLASS_INDEX and live_score >= live_th

        return LivenessResult(
            is_real=is_real,
            live_score=live_score,
            predicted_class=pred_cls,
            label="REAL" if is_real else "SPOOF",
        )
