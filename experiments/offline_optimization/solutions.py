from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class SampledSolutions:
    """Container for sampled solutions, populated in two stages.

    Stage 1 — after :func:`sample_solutions`:
        ``smiles``, ``predicted_scores``, ``log_prob``, ``round_idx``, ``reward``.

    Stage 2 — after the oracle call:
        ``true_scores`` is filled in.

    All arrays and lists are index-aligned: position ``i`` refers to the same molecule.

    Attributes
    ----------
    smiles : list[str]
    predicted_scores : ndarray, shape (n, 3)
        Physical-scale model predictions, column order ``[ds, sa, qed]``.
        Pass directly as ``targets`` when augmenting the offline dataset.
    log_prob : ndarray, shape (n,)
        SBS leaf log-probability log p(x).
    round_idx : ndarray, shape (n,)
        SBS round index of the selected leaf (0-based).
    reward : ndarray, shape (n,)
        Z-space scalar reward used for ranking.
    true_scores : ndarray, shape (n, 3) or None
        Physical-scale oracle scores, column order ``[ds, sa, qed]``.
        ``None`` until filled in after the oracle call.
    """

    smiles: list[str]
    predicted_scores: np.ndarray             # (n, 3) physical [ds, sa, qed]
    log_prob: np.ndarray                     # (n,) Gumbeldore leaf log-prob
    round_idx: np.ndarray                    # (n,)
    reward: np.ndarray                       # (n,)
    true_scores: np.ndarray | None = None    # (n, 3) physical, filled post-oracle
    log_prob_ref: np.ndarray | None = None   # (n,) autoregressive log-prob from sampling model

    def __len__(self) -> int:
        return len(self.smiles)

    @classmethod
    def empty(cls) -> SampledSolutions:
        """Return an empty container ready for :meth:`extend`."""
        return cls(
            smiles=[],
            predicted_scores=np.zeros((0, 3), dtype=np.float64),
            log_prob=np.zeros(0, dtype=np.float64),
            round_idx=np.zeros(0, dtype=np.int64),
            reward=np.zeros(0, dtype=np.float64),
            log_prob_ref=np.zeros(0, dtype=np.float64),
        )

    def extend(self, other: SampledSolutions) -> None:
        """Append unique solutions from ``other`` in-place (deduplicates by SMILES)."""
        existing = set(self.smiles)
        new_indices = [i for i, smi in enumerate(other.smiles) if smi not in existing]
        if not new_indices:
            return
        self.smiles.extend(other.smiles[i] for i in new_indices)
        self.predicted_scores = np.concatenate([self.predicted_scores, other.predicted_scores[new_indices]])
        self.log_prob = np.concatenate([self.log_prob, other.log_prob[new_indices]])
        self.round_idx = np.concatenate([self.round_idx, other.round_idx[new_indices]])
        self.reward = np.concatenate([self.reward, other.reward[new_indices]])
        if self.log_prob_ref is not None and other.log_prob_ref is not None:
            self.log_prob_ref = np.concatenate([self.log_prob_ref, other.log_prob_ref[new_indices]])

    def select(self, indices) -> SampledSolutions:
        """Return a new instance containing only the given indices."""
        idx = list(indices)
        return SampledSolutions(
            smiles=[self.smiles[i] for i in idx],
            predicted_scores=self.predicted_scores[idx],
            log_prob=self.log_prob[idx],
            round_idx=self.round_idx[idx],
            reward=self.reward[idx],
            true_scores=self.true_scores[idx] if self.true_scores is not None else None,
            log_prob_ref=self.log_prob_ref[idx] if self.log_prob_ref is not None else None,
        )

    @staticmethod
    def _to_list(arr) -> list:
        """Convert any array-like (numpy, torch, nested list) to a plain Python list."""
        if hasattr(arr, "detach"):          # torch.Tensor
            arr = arr.detach().cpu().numpy()
        return np.asarray(arr).tolist()

    def to_dict(self) -> list[dict]:
        """Row-oriented, JSON-serializable representation — one dict per molecule."""
        records = []
        for i in range(len(self.smiles)):
            record = {
                "smiles":        self.smiles[i],
                "predicted_ds":  float(self.predicted_scores[i, 0]),
                "predicted_sa":  float(self.predicted_scores[i, 1]),
                "predicted_qed": float(self.predicted_scores[i, 2]),
                "log_prob":      float(self.log_prob[i]),
                "round_idx":     int(self.round_idx[i]),
                "reward":        float(self.reward[i]),
            }
            if self.true_scores is not None:
                record["true_ds"]  = float(self.true_scores[i, 0])
                record["true_sa"]  = float(self.true_scores[i, 1])
                record["true_qed"] = float(self.true_scores[i, 2])
            if self.log_prob_ref is not None:
                record["log_prob_ref"] = float(self.log_prob_ref[i])
            records.append(record)
        return records

    @classmethod
    def from_dict(cls, records: list[dict]) -> SampledSolutions:
        """Reconstruct from a list of per-molecule dicts produced by :meth:`to_dict`."""
        smiles = [r["smiles"] for r in records]
        predicted_scores = np.array(
            [[r["predicted_ds"], r["predicted_sa"], r["predicted_qed"]] for r in records],
            dtype=np.float64,
        )
        true_scores = None
        if records and "true_ds" in records[0]:
            true_scores = np.array(
                [[r["true_ds"], r["true_sa"], r["true_qed"]] for r in records],
                dtype=np.float64,
            )
        log_prob_ref = None
        if records and "log_prob_ref" in records[0]:
            log_prob_ref = np.array([r["log_prob_ref"] for r in records], dtype=np.float64)
        return cls(
            smiles=smiles,
            predicted_scores=predicted_scores,
            true_scores=true_scores,
            log_prob=np.array([r["log_prob"] for r in records],  dtype=np.float64),
            round_idx=np.array([r["round_idx"] for r in records], dtype=np.int64),
            reward=np.array([r["reward"] for r in records],       dtype=np.float64),
            log_prob_ref=log_prob_ref,
        )

    def save(self, path: Path | str) -> None:
        """Save to a JSON file."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f)

    @classmethod
    def load(cls, path: Path | str) -> SampledSolutions:
        """Load from a JSON file written by :meth:`save`."""
        with open(path) as f:
            return cls.from_dict(json.load(f))
