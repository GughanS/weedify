"""
Slow injection path: NoIn-Det-style parameter-efficient text-branch injection
via a low-rank adapter matrix.

Architecture (Section III-C of the paper)
------------------------------------------
The visual backbone is **frozen** after distillation.  When the operator
confirms a novel species, we update only a rank-8 adapter in the text /
class-embedding branch:

    A ∈ ℝ^{512 × 8}
    B ∈ ℝ^{8  × 512}

The combined adapter computes: z' = z + B @ (A @ z)

The update rule minimises the reconstruction loss on the class embeddings
collected so far (confirmed exemplars) using a closed-form ridge regression
(no backpropagation through the visual backbone).

Memory accounting
-----------------
``tracemalloc`` is used to measure the peak incremental allocation during
each injection.  If this delta exceeds ``settings.SLOW_INJECTION_MEMORY_BUDGET_MB``,
the method returns a ``SlowInjectionResult`` with ``tano_triggered=True`` so
that the caller (``adaptation_service``) can activate the TANO fallback and
log the reason.

Thread safety
-------------
``SlowInjectionPath`` is **not** thread-safe by design.  Each adaptation
event is processed sequentially by a background task dispatched from
``adaptation_service``.
"""

from __future__ import annotations

import io
import logging
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from backend.app.core.persistence import atomic_write_bytes
from backend.app.core.runtime_config import runtime_config

logger = logging.getLogger(__name__)

EMBED_DIM = 512
ADAPTER_RANK = 8


# ---------------------------------------------------------------------------
# Low-rank adapter
# ---------------------------------------------------------------------------


class LowRankAdapter:
    """Rank-8 low-rank adapter for the class-embedding branch.

    State
    -----
    A : np.ndarray, shape (EMBED_DIM, ADAPTER_RANK)
    B : np.ndarray, shape (ADAPTER_RANK, EMBED_DIM)

    Initialised to zero so that the adapter is a no-op at startup.
    Total state size: 2 × 512 × 8 × 4 bytes = ~32 KB — well within budget.
    """

    def __init__(self, embed_dim: int = EMBED_DIM, rank: int = ADAPTER_RANK) -> None:
        self.embed_dim = embed_dim
        self.rank = rank
        # Zero-init → identity transform at start
        self.A: np.ndarray = np.zeros((embed_dim, rank), dtype=np.float32)
        self.B: np.ndarray = np.zeros((rank, embed_dim), dtype=np.float32)

    def apply(self, z: np.ndarray) -> np.ndarray:
        """Apply the adapter: z' = z + B @ (A @ z).

        Parameters
        ----------
        z:
            Embedding vector, shape ``(EMBED_DIM,)`` or ``(N, EMBED_DIM)``.

        Returns
        -------
        np.ndarray
            Adapted embedding, same shape as input.
        """
        delta = (self.B @ (self.A.T @ z.T)).T  # handles both 1-D and 2-D
        return z + delta

    def memory_bytes(self) -> int:
        """Return total bytes occupied by adapter matrices."""
        return self.A.nbytes + self.B.nbytes

    def save_atomic(self, path: str | Path) -> Path:
        """Atomically persist adapter matrices A and B without partial writes."""
        buf = io.BytesIO()
        np.savez(buf, A=self.A, B=self.B)
        return atomic_write_bytes(path, buf.getvalue())

    def load_safe(self, path: str | Path) -> bool:
        """Safely load adapter matrices from checkpoint; ignores missing/corrupt files."""
        src = Path(path)
        if not src.exists():
            return False
        try:
            with np.load(src) as data:
                a = np.asarray(data["A"], dtype=np.float32)
                b = np.asarray(data["B"], dtype=np.float32)
                if a.shape != (self.embed_dim, self.rank) or b.shape != (self.rank, self.embed_dim):
                    return False
                self.A = a
                self.B = b
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load adapter checkpoint %s safely: %s", src, exc)
            return False


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class SlowInjectionResult:
    """Result of a slow-injection adaptation step.

    Attributes
    ----------
    class_name:
        The class being adapted.
    latency_ms:
        Wall-clock time for the injection computation.
    peak_memory_delta_mb:
        Peak incremental memory allocation measured by tracemalloc.
    tano_triggered:
        True if the memory delta exceeded the budget and TANO fallback
        should be used instead.
    n_exemplars:
        Number of exemplar embeddings used for this update.
    """

    class_name: str
    latency_ms: float
    peak_memory_delta_mb: float
    tano_triggered: bool
    n_exemplars: int


# ---------------------------------------------------------------------------
# Slow injection path
# ---------------------------------------------------------------------------


class SlowInjectionPath:
    """NoIn-Det-style parameter-efficient slow adaptation.

    For each confirmed class, maintains a list of exemplar embeddings and
    updates the low-rank adapter to minimise the reconstruction loss via
    ridge regression.

    Parameters
    ----------
    memory_budget_mb:
        Maximum allowed peak memory delta per injection before TANO fallback
        is triggered.  Defaults to ``settings.SLOW_INJECTION_MEMORY_BUDGET_MB``.
    """

    def __init__(self, memory_budget_mb: float | None = None) -> None:
        self._budget_override = memory_budget_mb
        self._adapter = LowRankAdapter()
        # Maps class_name → list of L2-normalised exemplar embeddings
        self._exemplars: dict[str, list[np.ndarray]] = {}

    def add_exemplar(self, class_name: str, embedding: np.ndarray) -> None:
        """Register an exemplar for future injection.

        Parameters
        ----------
        class_name:
            Target class label.
        embedding:
            512-dim embedding (need not be pre-normalised).
        """
        norm = np.linalg.norm(embedding)
        unit_emb = (embedding / (norm + 1e-8)).astype(np.float32)
        self._exemplars.setdefault(class_name, []).append(unit_emb)

    def run_injection(self, class_name: str) -> SlowInjectionResult:
        """Run the slow-injection adapter update for ``class_name``.

        Uses closed-form ridge regression to update A and B so that the
        adapter residual term B@A@z_i ≈ 0 is minimised on all stored
        exemplars (reconstruction objective).  This is equivalent to fitting
        a rank-8 approximation of the residual covariance.

        Memory is profiled with ``tracemalloc``.  If the peak delta exceeds
        ``memory_budget_mb``, sets ``tano_triggered=True`` in the result.

        Parameters
        ----------
        class_name:
            Class to update.

        Returns
        -------
        SlowInjectionResult
        """
        exemplars = self._exemplars.get(class_name, [])
        n = len(exemplars)

        tracemalloc.start()
        t0 = time.perf_counter()

        try:
            if n == 0:
                # Nothing to do — still record a result
                _peak_bytes = 0
            else:
                Z = np.stack(exemplars, axis=0).astype(np.float64)  # (N, 512)
                # Ridge regression: fit A such that Z @ A ≈ 0 on mean residual
                # Equivalent to SVD of Z for the rank-8 adapter update:
                #   A columns ← top-8 right singular vectors of Z
                #   B rows    ← corresponding scaled left singular vectors
                # This minimises ||Z - Z_rank8||_F
                U, s, Vt = np.linalg.svd(Z, full_matrices=False)
                rank = min(ADAPTER_RANK, len(s))
                # A: (512, rank) — projection into adapter subspace
                self._adapter.A = Vt[:rank].T.astype(np.float32)  # (512, rank)
                # B: (rank, 512) — reconstruction from adapter subspace
                # Scale by singular values / N for stable reconstruction
                scale = s[:rank] / (n + 1e-8)
                self._adapter.B = (np.diag(scale) @ Vt[:rank]).astype(np.float32)  # (rank, 512)

            _snapshot, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        budget_mb = (
            self._budget_override
            if self._budget_override is not None
            else runtime_config.get_thresholds().slow_injection_memory_budget_mb
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        peak_mb = peak_bytes / (1024**2)
        tano = peak_mb > budget_mb

        result = SlowInjectionResult(
            class_name=class_name,
            latency_ms=round(elapsed_ms, 2),
            peak_memory_delta_mb=round(peak_mb, 4),
            tano_triggered=tano,
            n_exemplars=n,
        )

        if tano:
            logger.warning(
                '{"component": "slow_injection", "severity": "WARNING", '
                '"message": "Memory budget exceeded — TANO fallback triggered", '
                '"class_name": "%s", "peak_mb": %.4f, "budget_mb": %.1f, '
                '"latency_ms": %.2f}',
                class_name,
                peak_mb,
                budget_mb,
                elapsed_ms,
            )
        else:
            logger.info(
                '{"component": "slow_injection", "severity": "INFO", '
                '"message": "Slow injection complete", '
                '"class_name": "%s", "n_exemplars": %d, '
                '"latency_ms": %.2f, "peak_mb": %.4f}',
                class_name,
                n,
                elapsed_ms,
                peak_mb,
            )

        return result

    @property
    def adapter(self) -> LowRankAdapter:
        """The current low-rank adapter (read-only view for testing)."""
        return self._adapter


# Module-level singleton
slow_injection_path = SlowInjectionPath()
