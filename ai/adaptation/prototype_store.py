"""
Fast-path prototype store: thread-safe, O(1) per-exemplar update.

No gradient computation.  The prototype for each class is maintained as a
running normalised mean of all confirmed exemplar embeddings.  Matching is
performed via cosine similarity against every registered prototype.

Thread safety
-------------
A single ``threading.Lock`` guards the prototype dict.  All public methods
acquire the lock before reading or writing.  This is safe for FastAPI's
async context because prototype operations are CPU-bound and fast enough to
run in the event-loop thread without blocking.  If the exemplar volume grows
(> 1000/s), consider moving to a ``concurrent.futures.ThreadPoolExecutor``.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

import numpy as np

from backend.app.core.persistence import atomic_write_json

logger = logging.getLogger(__name__)

EMBED_DIM = 512


class PrototypeStore:
    """Thread-safe in-memory prototype bank.

    Maps class name → running normalised mean embedding (512-dim).

    Parameters
    ----------
    embed_dim:
        Embedding dimensionality (must match the detector's output).
    """

    def __init__(self, embed_dim: int = EMBED_DIM) -> None:
        self._embed_dim = embed_dim
        self._lock = threading.Lock()
        # Stores the **unnormalised running sum** and exemplar count for each class.
        # The prototype is derived by normalising the sum on demand.
        self._sums: dict[str, np.ndarray] = {}
        self._counts: dict[str, int] = {}

    # ------------------------------------------------------------------
    # Write path
    # ------------------------------------------------------------------

    def add_exemplar(self, class_name: str, embedding: np.ndarray) -> None:
        """Register one confirmed exemplar for ``class_name``.

        Updates the running normalised mean: the prototype direction shifts
        towards the new exemplar without storing individual embeddings.  No
        gradient step is taken — this is the fast path.

        Parameters
        ----------
        class_name:
            Canonical species / class label (e.g. ``"blackgrass"``).
        embedding:
            512-dim float32 numpy array.  Need not be pre-normalised; this
            method normalises it before accumulating.

        Raises
        ------
        ValueError
            If embedding has the wrong shape.
        """
        if embedding.shape != (self._embed_dim,):
            raise ValueError(f"Expected embedding shape ({self._embed_dim},), got {embedding.shape}")

        # L2-normalise the incoming exemplar
        norm = np.linalg.norm(embedding)
        unit_emb = embedding / (norm + 1e-8)

        with self._lock:
            if class_name not in self._sums:
                self._sums[class_name] = np.zeros(self._embed_dim, dtype=np.float64)
                self._counts[class_name] = 0
            self._sums[class_name] += unit_emb.astype(np.float64)
            self._counts[class_name] += 1

        logger.info(
            '{"component": "prototype_store", "severity": "INFO", '
            '"message": "exemplar registered", '
            '"class_name": "%s", "total_exemplars": %d}',
            class_name,
            self._counts[class_name],
        )

    # ------------------------------------------------------------------
    # Read path
    # ------------------------------------------------------------------

    def get_prototype(self, class_name: str) -> np.ndarray | None:
        """Return the L2-normalised prototype for ``class_name``, or None."""
        with self._lock:
            if class_name not in self._sums:
                return None
            proto = self._sums[class_name].copy()
            count = self._counts[class_name]
        mean = proto / count
        norm = np.linalg.norm(mean)
        return (mean / (norm + 1e-8)).astype(np.float32)

    def match(self, embedding: np.ndarray) -> tuple[str, float]:
        """Find the closest prototype by cosine similarity.

        Parameters
        ----------
        embedding:
            512-dim float32 numpy array.  Need not be pre-normalised.

        Returns
        -------
        tuple[str, float]
            ``(best_class_name, max_cosine_similarity)`` where similarity is
            in ``[-1, 1]``.  Returns ``("", -1.0)`` if the store is empty.
        """
        norm = np.linalg.norm(embedding)
        unit_emb = (embedding / (norm + 1e-8)).astype(np.float64)

        with self._lock:
            if not self._sums:
                return ("", -1.0)
            # Snapshot prototypes under the lock (avoid holding it during
            # the similarity computation)
            snapshot = {name: s.copy() for name, s in self._sums.items()}
            counts_snapshot = dict(self._counts)

        best_class = ""
        best_sim = -2.0

        for name, running_sum in snapshot.items():
            count = counts_snapshot[name]
            mean = running_sum / count
            mean_norm = np.linalg.norm(mean)
            proto = mean / (mean_norm + 1e-8)
            sim = float(np.dot(unit_emb, proto))
            if sim > best_sim:
                best_sim = sim
                best_class = name

        return (best_class, float(best_sim))

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def class_names(self) -> list[str]:
        """Return a sorted list of all registered class names."""
        with self._lock:
            return sorted(self._sums.keys())

    def exemplar_count(self, class_name: str) -> int:
        """Return number of exemplars registered for ``class_name``."""
        with self._lock:
            return self._counts.get(class_name, 0)

    def is_empty(self) -> bool:
        """True if no classes have been registered yet."""
        with self._lock:
            return len(self._sums) == 0

    def save_atomic(self, path: str | Path) -> Path:
        """Atomically persist prototype sums and counts to disk."""
        with self._lock:
            payload = {
                "embed_dim": self._embed_dim,
                "counts": dict(self._counts),
                "sums": {k: v.tolist() for k, v in self._sums.items()},
            }
        return atomic_write_json(path, payload)

    def load_safe(self, path: str | Path) -> bool:
        """Safely restore prototype bank from JSON checkpoint; returns False if missing/corrupt."""
        src = Path(path)
        if not src.exists():
            return False
        try:
            data = json.loads(src.read_text(encoding="utf-8"))
            if data.get("embed_dim") != self._embed_dim:
                return False
            loaded_sums = {
                cls: np.asarray(vec, dtype=np.float64)
                for cls, vec in data.get("sums", {}).items()
                if len(vec) == self._embed_dim
            }
            loaded_counts = {
                cls: int(cnt) for cls, cnt in data.get("counts", {}).items() if cls in loaded_sums
            }
            with self._lock:
                self._sums = loaded_sums
                self._counts = loaded_counts
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load prototype checkpoint %s safely: %s", src, exc)
            return False


# Module-level singleton imported by detection_service and adaptation_service
prototype_store = PrototypeStore()
