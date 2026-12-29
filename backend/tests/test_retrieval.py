"""Unit tests for FAISS CaseRetrievalStore leave-one-out & patient exclusion."""

from __future__ import annotations

import numpy as np
import pytest

from veriscribe.retrieval import CaseRetrievalStore


def _make_store() -> CaseRetrievalStore:
    # Deterministic orthogonal-ish unit vectors
    img_embs = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.95, 0.31, 0.0, 0.0],  # same patient p1 as case c0
            [0.85, 0.52, 0.0, 0.0],  # patient p2
            [0.0, 1.0, 0.0, 0.0],    # patient p3
            [0.0, 0.0, 1.0, 0.0],    # patient p4
        ],
        dtype=np.float32,
    )
    rep_embs = np.array(
        [
            [10.0, 0.0],
            [20.0, 0.0],
            [0.0, 1.0],
            [0.0, 2.0],
            [0.0, 3.0],
        ],
        dtype=np.float32,
    )
    case_ids = ["c0", "c1", "c2", "c3", "c4"]
    patient_ids = ["p1", "p1", "p2", "p3", "p4"]
    snippets = [f"report {cid}" for cid in case_ids]
    return CaseRetrievalStore(img_embs, rep_embs, case_ids, patient_ids, snippets)


def test_leave_one_out_excludes_self():
    store = _make_store()
    query = store.image_embeddings[0:1]  # exact match to c0
    mem, meta = store.retrieve(query, k=2, tau=0.1, exclude_case_ids=["c0"])
    returned_ids = [item["id"] for item in meta[0]]
    assert "c0" not in returned_ids
    assert returned_ids[0] == "c1"
    weights_sum = sum(item["weight"] for item in meta[0])
    assert weights_sum == pytest.approx(1.0, abs=1e-3)
    assert mem.shape == (1, 2)


def test_patient_exclusion_excludes_all_same_patient_studies():
    store = _make_store()
    query = store.image_embeddings[0:1]  # belongs to patient p1 (c0 and c1)
    _, meta = store.retrieve(query, k=2, tau=0.1, exclude_patient_ids=["p1"])
    returned_pats = [item["patient_id"] for item in meta[0]]
    returned_ids = [item["id"] for item in meta[0]]
    assert "p1" not in returned_pats
    assert "c0" not in returned_ids and "c1" not in returned_ids
    assert returned_ids[0] == "c2"


def test_save_and_load_roundtrip(tmp_path):
    store = _make_store()
    save_dir = tmp_path / "ret_store"
    store.save(save_dir)
    reloaded = CaseRetrievalStore.load(save_dir)
    assert len(reloaded) == len(store)
    assert reloaded.storage_size_mb() == store.storage_size_mb()
    m1, meta1 = store.retrieve(store.image_embeddings[2:3], k=2, tau=0.5, exclude_patient_ids=["p2"])
    m2, meta2 = reloaded.retrieve(store.image_embeddings[2:3], k=2, tau=0.5, exclude_patient_ids=["p2"])
    assert np.allclose(m1, m2)
    assert [x["id"] for x in meta1[0]] == [x["id"] for x in meta2[0]]
