"""MobileFaceNet (w600k_mbf) ONNX Runtime CPU embedding extractor."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from core.config import AppConfig, create_ort_session


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize a 1D vector or 2D batch of row vectors as float32."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / max(norm, eps)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, eps)


class FaceEmbedder:
    """Extracts 512-d L2-normalized facial embeddings from 112x112 aligned BGR crops."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()
        self.session = create_ort_session(self.config.embedder_model_path, self.config)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.input_size = (112, 112)

    def _preprocess(self, aligned_face_bgr: np.ndarray) -> np.ndarray:
        if aligned_face_bgr.shape[:2] != self.input_size:
            aligned_face_bgr = cv2.resize(aligned_face_bgr, self.input_size)
        return cv2.dnn.blobFromImage(
            aligned_face_bgr,
            scalefactor=1.0 / 127.5,
            size=self.input_size,
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
        )

    def embed(self, aligned_face_bgr: np.ndarray) -> np.ndarray:
        """Compute a single normalized 512-d float32 embedding."""
        blob = self._preprocess(aligned_face_bgr)
        raw = self.session.run([self.output_name], {self.input_name: blob})[0]
        return l2_normalize(raw[0])

    def embed_batch(self, aligned_faces_bgr: Sequence[np.ndarray]) -> np.ndarray:
        """Compute normalized (N, 512) float32 embeddings for a sequence of aligned faces."""
        if not aligned_faces_bgr:
            return np.empty((0, self.config.embedding_dim), dtype=np.float32)

        blobs = [self._preprocess(face) for face in aligned_faces_bgr]
        batch_blob = np.concatenate(blobs, axis=0)
        try:
            raw = self.session.run([self.output_name], {self.input_name: batch_blob})[0]
            if raw.shape[0] == len(aligned_faces_bgr):
                return l2_normalize(raw)
        except Exception:
            # Fallback if ONNX export restricts batch size to 1
            pass

        rows = [self.session.run([self.output_name], {self.input_name: b})[0][0] for b in blobs]
        return l2_normalize(np.vstack(rows))
