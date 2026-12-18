"""Unit tests for FAISS VectorStore registration, search, persistence, and deletion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core.config import AppConfig
from core.embedder import l2_normalize
from core.vector_store import VectorStore


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return l2_normalize(rng.standard_normal(dim, dtype=np.float32))


def test_empty_store_search(tmp_path: Path) -> None:
    cfg = AppConfig(data_dir=tmp_path)
    store = VectorStore(cfg)
    assert store.user_count == 0
    assert store.vector_count == 0

    res = store.search(_unit_vec(1))
    assert not res.matched
    assert res.name == "Unknown"
    assert res.user_id is None


def test_register_search_and_persistence(tmp_path: Path) -> None:
    cfg = AppConfig(data_dir=tmp_path, similarity_threshold=0.5)
    store = VectorStore(cfg)

    v_alice_1 = _unit_vec(10)
    v_alice_2 = l2_normalize(v_alice_1 + 0.05 * _unit_vec(11))
    v_bob = _unit_vec(20)
    thumb = np.full((112, 112, 3), 128, dtype=np.uint8)

    alice = store.register_user(
        "Alice",
        np.vstack([v_alice_1, v_alice_2]),
        role="Student",
        thumbnail_bgr=thumb,
    )
    bob = store.register_user("Bob", v_bob)

    assert store.user_count == 2
    assert store.vector_count == 3
    assert alice.sample_count == 2
    assert alice.thumbnail_path is not None and Path(alice.thumbnail_path).is_file()

    # Query close to Alice
    query_alice = l2_normalize(v_alice_1 + 0.02 * _unit_vec(99))
    res = store.search(query_alice)
    assert res.matched
    assert res.user_id == alice.user_id
    assert res.name == "Alice"
    assert res.similarity > 0.95
    assert res.user is not None and res.user.role == "Student"

    # Query unrelated vector -> Unknown
    res_unknown = store.search(_unit_vec(999))
    assert not res_unknown.matched
    assert res_unknown.name == "Unknown"

    # Reload from disk into a new VectorStore instance
    reloaded = VectorStore(cfg)
    assert reloaded.user_count == 2
    assert reloaded.vector_count == 3
    res_reloaded = reloaded.search(v_bob)
    assert res_reloaded.matched
    assert res_reloaded.user_id == bob.user_id
    assert res_reloaded.name == "Bob"


def test_add_samples_and_delete_user(tmp_path: Path) -> None:
    cfg = AppConfig(data_dir=tmp_path, similarity_threshold=0.5)
    store = VectorStore(cfg)

    v1 = _unit_vec(101)
    v2 = _unit_vec(202)
    thumb = np.zeros((112, 112, 3), dtype=np.uint8)

    u1 = store.register_user("UserOne", v1, thumbnail_bgr=thumb)
    u2 = store.register_user("UserTwo", v2)

    updated = store.add_samples(u2.user_id, np.vstack([v2, _unit_vec(203)]))
    assert updated.sample_count == 3
    assert store.vector_count == 4

    assert store.delete_user(u1.user_id) is True
    assert store.delete_user("nonexistent") is False
    assert store.user_count == 1
    assert store.vector_count == 3
    assert u1.thumbnail_path is not None and not Path(u1.thumbnail_path).exists()

    # Deleted user is no longer matched; remaining user still matches
    assert not store.search(v1).matched
    res2 = store.search(v2)
    assert res2.matched and res2.user_id == u2.user_id

    # Verify persisted state after deletion
    reloaded = VectorStore(cfg)
    assert reloaded.user_count == 1
    assert reloaded.vector_count == 3
    assert reloaded.get_user(u2.user_id) is not None


def test_validation_errors(tmp_path: Path) -> None:
    store = VectorStore(AppConfig(data_dir=tmp_path))
    with pytest.raises(ValueError):
        store.register_user("   ", _unit_vec(1))
    with pytest.raises(ValueError):
        store.register_user("BadDim", np.ones(128, dtype=np.float32))
