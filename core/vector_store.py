"""FAISS in-memory vector store with persistent index, JSON metadata, and thumbnails."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
from typing import Sequence
import uuid

import cv2
import faiss
import numpy as np

from core.config import AppConfig
from core.embedder import l2_normalize


@dataclass(slots=True)
class UserProfile:
    """Registered user metadata stored alongside FAISS embeddings."""

    user_id: str
    name: str
    role: str
    created_at: str
    sample_count: int
    thumbnail_path: str | None = None


@dataclass(slots=True)
class SearchResult:
    """Result of querying the FAISS vector index."""

    matched: bool
    user_id: str | None
    name: str
    similarity: float
    confidence_pct: float
    user: UserProfile | None = None


class VectorStore:
    """Thread-safe FAISS IndexFlatIP store backed by local disk persistence."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()
        self.dim = self.config.embedding_dim
        self._lock = threading.RLock()
        self._index: faiss.IndexFlatIP = faiss.IndexFlatIP(self.dim)
        self._vector_user_ids: list[str] = []
        self._users: dict[str, UserProfile] = {}
        self.load()

    @property
    def user_count(self) -> int:
        with self._lock:
            return len(self._users)

    @property
    def vector_count(self) -> int:
        with self._lock:
            return int(self._index.ntotal)

    def list_users(self) -> list[UserProfile]:
        with self._lock:
            return list(self._users.values())

    def get_user(self, user_id: str) -> UserProfile | None:
        with self._lock:
            return self._users.get(user_id)

    def load(self) -> None:
        """Load FAISS index and JSON metadata from disk if present."""
        with self._lock:
            index_path = self.config.faiss_index_path
            meta_path = self.config.metadata_path

            if not meta_path.is_file() or not index_path.is_file():
                self._index = faiss.IndexFlatIP(self.dim)
                self._vector_user_ids = []
                self._users = {}
                return

            raw = json.loads(meta_path.read_text(encoding="utf-8"))
            loaded_index = faiss.read_index(str(index_path))
            if loaded_index.d != self.dim:
                raise ValueError(
                    f"FAISS index dimension mismatch: expected {self.dim}, got {loaded_index.d}"
                )

            vector_user_ids = list(raw.get("vector_user_ids", []))
            if len(vector_user_ids) != loaded_index.ntotal:
                raise ValueError(
                    "Corrupted store: vector_user_ids length does not match FAISS ntotal"
                )

            users = {
                uid: UserProfile(**udata)
                for uid, udata in raw.get("users", {}).items()
            }
            self._index = loaded_index
            self._vector_user_ids = vector_user_ids
            self._users = users

    def save(self) -> None:
        """Persist FAISS index and metadata atomically to disk."""
        with self._lock:
            self.config.data_dir.mkdir(parents=True, exist_ok=True)
            index_path = self.config.faiss_index_path
            meta_path = self.config.metadata_path

            tmp_index = index_path.with_suffix(".index.tmp")
            faiss.write_index(self._index, str(tmp_index))
            tmp_index.replace(index_path)

            payload = {
                "embedding_dim": self.dim,
                "vector_user_ids": self._vector_user_ids,
                "users": {uid: asdict(profile) for uid, profile in self._users.items()},
            }
            tmp_meta = meta_path.with_suffix(".json.tmp")
            tmp_meta.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp_meta.replace(meta_path)

    def _save_thumbnail(self, user_id: str, image_bgr: np.ndarray) -> str:
        self.config.thumbnails_dir.mkdir(parents=True, exist_ok=True)
        thumb_path = self.config.thumbnails_dir / f"{user_id}.jpg"
        ok, encoded = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            raise RuntimeError("Failed to encode face thumbnail as JPEG")
        thumb_path.write_bytes(encoded.tobytes())
        return str(thumb_path)

    @staticmethod
    def _prepare_vectors(embeddings: np.ndarray | Sequence[np.ndarray], dim: int) -> np.ndarray:
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != dim or arr.shape[0] == 0:
            raise ValueError(f"Expected embeddings of shape (N, {dim}) with N >= 1, got {arr.shape}")
        return np.ascontiguousarray(l2_normalize(arr), dtype=np.float32)

    def register_user(
        self,
        name: str,
        embeddings: np.ndarray | Sequence[np.ndarray],
        role: str = "",
        thumbnail_bgr: np.ndarray | None = None,
        user_id: str | None = None,
    ) -> UserProfile:
        """Register a new user with one or more 512-d embeddings and save to disk."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("User name must not be empty")

        vectors = self._prepare_vectors(embeddings, self.dim)
        uid = user_id or uuid.uuid4().hex[:12]

        with self._lock:
            if uid in self._users:
                raise ValueError(f"User ID '{uid}' already exists")

            thumb_path: str | None = None
            if thumbnail_bgr is not None and thumbnail_bgr.size > 0:
                thumb_path = self._save_thumbnail(uid, thumbnail_bgr)

            profile = UserProfile(
                user_id=uid,
                name=clean_name,
                role=role.strip(),
                created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                sample_count=int(vectors.shape[0]),
                thumbnail_path=thumb_path,
            )
            self._index.add(vectors)
            self._vector_user_ids.extend([uid] * vectors.shape[0])
            self._users[uid] = profile
            self.save()
            return profile

    def add_samples(self, user_id: str, embeddings: np.ndarray | Sequence[np.ndarray]) -> UserProfile:
        """Append additional face embeddings to an existing user."""
        vectors = self._prepare_vectors(embeddings, self.dim)
        with self._lock:
            profile = self._users.get(user_id)
            if profile is None:
                raise KeyError(f"Unknown user_id: {user_id}")
            self._index.add(vectors)
            self._vector_user_ids.extend([user_id] * vectors.shape[0])
            profile.sample_count += int(vectors.shape[0])
            self.save()
            return profile

    def delete_user(self, user_id: str) -> bool:
        """Remove a user, their embeddings from FAISS, and their thumbnail."""
        with self._lock:
            profile = self._users.pop(user_id, None)
            if profile is None:
                return False

            keep_indices = [
                idx for idx, uid in enumerate(self._vector_user_ids) if uid != user_id
            ]
            new_index = faiss.IndexFlatIP(self.dim)
            if keep_indices and self._index.ntotal > 0:
                all_vectors = self._index.reconstruct_n(0, self._index.ntotal)
                kept_vectors = np.ascontiguousarray(all_vectors[keep_indices], dtype=np.float32)
                new_index.add(kept_vectors)

            self._index = new_index
            self._vector_user_ids = [self._vector_user_ids[idx] for idx in keep_indices]

            if profile.thumbnail_path:
                thumb = Path(profile.thumbnail_path)
                if thumb.is_file():
                    thumb.unlink(missing_ok=True)

            self.save()
            return True

    def search(
        self,
        embedding: np.ndarray,
        threshold: float | None = None,
        top_k: int = 5,
    ) -> SearchResult:
        """Find the closest registered user by cosine similarity (inner product)."""
        sim_threshold = self.config.similarity_threshold if threshold is None else threshold
        query = self._prepare_vectors(embedding, self.dim)

        with self._lock:
            if self._index.ntotal == 0:
                return SearchResult(
                    matched=False,
                    user_id=None,
                    name="Unknown",
                    similarity=0.0,
                    confidence_pct=0.0,
                    user=None,
                )

            k = min(max(1, top_k), int(self._index.ntotal))
            scores, indices = self._index.search(query, k)

            best_score = -1.0
            best_uid: str | None = None
            for score, vec_idx in zip(scores[0], indices[0]):
                if vec_idx < 0 or vec_idx >= len(self._vector_user_ids):
                    continue
                if float(score) > best_score:
                    best_score = float(score)
                    best_uid = self._vector_user_ids[int(vec_idx)]

            if best_uid is None:
                return SearchResult(False, None, "Unknown", 0.0, 0.0, None)

            clamped_pct = max(0.0, min(100.0, best_score * 100.0))
            if best_score >= sim_threshold:
                profile = self._users.get(best_uid)
                return SearchResult(
                    matched=True,
                    user_id=best_uid,
                    name=profile.name if profile else best_uid,
                    similarity=best_score,
                    confidence_pct=clamped_pct,
                    user=profile,
                )

            return SearchResult(
                matched=False,
                user_id=None,
                name="Unknown",
                similarity=best_score,
                confidence_pct=clamped_pct,
                user=None,
            )
