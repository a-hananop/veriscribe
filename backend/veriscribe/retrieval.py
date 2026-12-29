"""FAISS case-retrieval memory store with leave-one-out & patient-level exclusion.

Implements:
  w_i = softmax_i( cos(h(x), h(x_i)) / tau ),  i in top-k
  M(x) = sum_i w_i * e_i
where h(x) is the L2-normalized frozen RAD-DINO pooled embedding and e_i is the
embedding of training case i's prior-free report.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .utils import load_json, save_json

logger = logging.getLogger("veriscribe")


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return arr / norms


def _softmax(scores: np.ndarray, tau: float) -> np.ndarray:
    if tau <= 0:
        raise ValueError(f"Temperature tau must be > 0, got {tau}.")
    scaled = scores.astype(np.float64) / float(tau)
    scaled -= np.max(scaled, axis=-1, keepdims=True)
    exps = np.exp(scaled)
    return (exps / np.maximum(np.sum(exps, axis=-1, keepdims=True), 1e-12)).astype(np.float32)


class CaseRetrievalStore:
    """In-memory / disk-persisted FAISS cosine retrieval store over training cases."""

    def __init__(
        self,
        image_embeddings: np.ndarray,
        report_embeddings: np.ndarray,
        case_ids: Sequence[str],
        patient_ids: Sequence[str],
        report_snippets: Sequence[str],
    ) -> None:
        if len(image_embeddings) == 0:
            raise ValueError("Cannot build retrieval store with zero entries.")
        n = len(image_embeddings)
        if not (len(report_embeddings) == len(case_ids) == len(patient_ids) == len(report_snippets) == n):
            raise ValueError("All retrieval store arrays must share the same length N.")

        self.image_embeddings = _l2_normalize(image_embeddings)
        self.report_embeddings = np.asarray(report_embeddings, dtype=np.float32)
        self.case_ids = [str(c) for c in case_ids]
        self.patient_ids = [str(p) for p in patient_ids]
        self.report_snippets = [str(s) for s in report_snippets]

        import faiss

        self.image_dim = int(self.image_embeddings.shape[1])
        self.report_dim = int(self.report_embeddings.shape[1])
        self.index = faiss.IndexFlatIP(self.image_dim)
        self.index.add(self.image_embeddings)

    def __len__(self) -> int:
        return len(self.case_ids)

    def storage_size_mb(self) -> float:
        """Approximate memory footprint of stored embeddings and metadata in MB."""
        emb_bytes = self.image_embeddings.nbytes + self.report_embeddings.nbytes
        text_bytes = sum(len(s.encode("utf-8")) for s in self.report_snippets)
        meta_bytes = sum(len(c) + len(p) for c, p in zip(self.case_ids, self.patient_ids))
        return round((emb_bytes + text_bytes + meta_bytes) / (1024 * 1024), 4)

    def retrieve(
        self,
        query_image_embeddings: np.ndarray,
        k: int = 8,
        tau: float = 0.1,
        exclude_case_ids: Optional[Sequence[Optional[str]]] = None,
        exclude_patient_ids: Optional[Sequence[Optional[str]]] = None,
        oversample_factor: int = 4,
    ) -> Tuple[np.ndarray, List[List[Dict[str, Any]]]]:
        """Retrieve top-k similar training cases and compute memory vectors M(x).

        Args:
          query_image_embeddings: [B, D_img] query embeddings h(x).
          k: number of neighbors to retain per query.
          tau: softmax temperature.
          exclude_case_ids: optional list length B; exact case_id excluded (leave-one-out).
          exclude_patient_ids: optional list length B; all cases sharing patient_id excluded.
        Returns:
          memory_vectors: [B, D_rep] float32 array M(x) = sum_i w_i * e_i.
          retrieved_meta: list length B of top-k dicts {id, patient_id, similarity, weight, snippet}.
        """
        queries = _l2_normalize(query_image_embeddings)
        batch_size = queries.shape[0]
        if exclude_case_ids is not None and len(exclude_case_ids) != batch_size:
            raise ValueError("exclude_case_ids length must match query batch size.")
        if exclude_patient_ids is not None and len(exclude_patient_ids) != batch_size:
            raise ValueError("exclude_patient_ids length must match query batch size.")

        k_eff = max(1, min(int(k), len(self)))
        search_k = min(len(self), max(k_eff * oversample_factor, k_eff + 32))
        sims_all, idxs_all = self.index.search(queries, search_k)

        memory_vectors = np.zeros((batch_size, self.report_dim), dtype=np.float32)
        retrieved_meta: List[List[Dict[str, Any]]] = []

        for b in range(batch_size):
            ex_case = exclude_case_ids[b] if exclude_case_ids is not None else None
            ex_pat = exclude_patient_ids[b] if exclude_patient_ids is not None else None

            chosen_idxs: List[int] = []
            chosen_sims: List[float] = []

            for sim, idx in zip(sims_all[b], idxs_all[b]):
                if idx < 0:
                    continue
                if ex_case is not None and self.case_ids[idx] == str(ex_case):
                    continue
                if ex_pat is not None and self.patient_ids[idx] == str(ex_pat):
                    continue
                chosen_idxs.append(int(idx))
                chosen_sims.append(float(sim))
                if len(chosen_idxs) >= k_eff:
                    break

            # If oversampling was insufficient (e.g., patient with many images), scan all entries safely
            if len(chosen_idxs) < k_eff and search_k < len(self):
                full_sims, full_idxs = self.index.search(queries[b : b + 1], len(self))
                chosen_idxs = []
                chosen_sims = []
                for sim, idx in zip(full_sims[0], full_idxs[0]):
                    if idx < 0:
                        continue
                    if ex_case is not None and self.case_ids[idx] == str(ex_case):
                        continue
                    if ex_pat is not None and self.patient_ids[idx] == str(ex_pat):
                        continue
                    chosen_idxs.append(int(idx))
                    chosen_sims.append(float(sim))
                    if len(chosen_idxs) >= k_eff:
                        break

            if not chosen_idxs:
                retrieved_meta.append([])
                continue

            sim_arr = np.asarray(chosen_sims, dtype=np.float32)
            weights = _softmax(sim_arr, tau=tau)
            emb_slice = self.report_embeddings[chosen_idxs]  # [k', D_rep]
            memory_vectors[b] = np.sum(weights[:, None] * emb_slice, axis=0)

            meta_b: List[Dict[str, Any]] = []
            for rank_idx, (store_idx, sim_val, w_val) in enumerate(zip(chosen_idxs, chosen_sims, weights)):
                snippet = self.report_snippets[store_idx]
                if len(snippet) > 220:
                    snippet = snippet[:217].rstrip() + "..."
                meta_b.append(
                    {
                        "rank": rank_idx + 1,
                        "id": self.case_ids[store_idx],
                        "patient_id": self.patient_ids[store_idx],
                        "similarity": round(float(sim_val), 4),
                        "weight": round(float(w_val), 4),
                        "snippet": snippet,
                    }
                )
            retrieved_meta.append(meta_b)

        return memory_vectors, retrieved_meta

    def save(self, directory: str | Path) -> Path:
        """Persist FAISS index, embeddings, and metadata to disk."""
        import faiss

        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(target / "image.faiss"))
        np.save(target / "image_embeddings.npy", self.image_embeddings)
        np.save(target / "report_embeddings.npy", self.report_embeddings)
        save_json(
            {
                "case_ids": self.case_ids,
                "patient_ids": self.patient_ids,
                "report_snippets": self.report_snippets,
                "image_dim": self.image_dim,
                "report_dim": self.report_dim,
                "storage_size_mb": self.storage_size_mb(),
            },
            target / "metadata.json",
        )
        return target

    @classmethod
    def load(cls, directory: str | Path) -> "CaseRetrievalStore":
        """Load persisted retrieval store from disk."""
        target = Path(directory)
        img_emb = np.load(target / "image_embeddings.npy")
        rep_emb = np.load(target / "report_embeddings.npy")
        meta = load_json(target / "metadata.json")
        store = cls(
            image_embeddings=img_emb,
            report_embeddings=rep_emb,
            case_ids=meta["case_ids"],
            patient_ids=meta["patient_ids"],
            report_snippets=meta["report_snippets"],
        )
        return store


def encode_prior_free_reports(
    reports: Sequence[str],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 64,
    fallback_tokenizer: Any = None,
    fallback_embedding_layer: Any = None,
) -> np.ndarray:
    """Compute frozen embeddings e_i of prior-free reports for the retrieval store."""
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

        encoder = SentenceTransformer(model_name)
        vecs = encoder.encode(
            list(reports),
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return np.asarray(vecs, dtype=np.float32)
    except Exception as exc:
        if fallback_tokenizer is None or fallback_embedding_layer is None:
            raise RuntimeError(
                f"Failed to load report encoder '{model_name}' and no fallback provided: {exc}"
            ) from exc
        logger.warning(
            "SentenceTransformer unavailable (%s); computing deterministic frozen token-mean embeddings.",
            exc,
        )
        import torch

        out: List[np.ndarray] = []
        dev = next(fallback_embedding_layer.parameters()).device
        with torch.no_grad():
            for start in range(0, len(reports), batch_size):
                chunk = [r if r and r.strip() else "normal" for r in reports[start : start + batch_size]]
                tok = fallback_tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="pt",
                )
                input_ids = tok["input_ids"].to(dev)
                mask = tok["attention_mask"].to(dev).unsqueeze(-1).float()
                emb = fallback_embedding_layer(input_ids).float()
                pooled = (emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
                out.append(pooled.cpu().numpy())
        return _l2_normalize(np.concatenate(out, axis=0))
