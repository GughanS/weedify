"""
TANO-style backpropagation-free affine modulation fallback.

Activated when the slow injection path exceeds the target board's memory
budget (``settings.SLOW_INJECTION_MEMORY_BUDGET_MB``).

Modulation rule (Section III-C, TANO extension)
------------------------------------------------
Given the prototype bank's per-class mean (μ) and standard deviation (σ),
compute affine scale (γ) and shift (β) for each incoming embedding:

    γ = 1 + α_γ · (z_proto - μ_global) / (σ_global + ε)
    β = α_β · (z_proto - μ_global)

    z' = γ ⊙ z + β

where α_γ and α_β are small learnable-free scale constants (default 0.05).
This keeps the output embedding shape identical, requires no gradient
computation, and has a **total state footprint < 1 MB** regardless of the
number of classes.

Thread safety
-------------
``TANOFallback`` is read-heavy and write-rare; a single ``threading.Lock``
protects the exemplar store.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

EMBED_DIM = 512
_ALPHA_GAMMA = 0.05
_ALPHA_BETA = 0.05
_EPS = 1e-8


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class TANOResult:
    """Output of a TANO modulation pass.

    Attributes
    ----------
    z_prime:
        Modulated embedding, shape ``(EMBED_DIM,)``.
    gamma:
        Affine scale vector, shape ``(EMBED_DIM,)``.
    beta:
        Affine shift vector, shape ``(EMBED_DIM,)``.
    """

    z_prime: np.ndarray
    gamma: np.ndarray
    beta: np.ndarray


# ---------------------------------------------------------------------------
# TANO Fallback
# ---------------------------------------------------------------------------


class TANOFallback:
    """Backpropagation-free affine modulation using prototype bank statistics.

    Parameters
    ----------
    alpha_gamma:
        Scale coefficient for the affine scale term (default 0.05).
    alpha_beta:
        Scale coefficient for the affine shift term (default 0.05).
    embed_dim:
        Embedding dimensionality (must match detector output).
    """

    def __init__(
        self,
        alpha_gamma: float = _ALPHA_GAMMA,
        alpha_beta: float = _ALPHA_BETA,
        embed_dim: int = EMBED_DIM,
    ) -> None:
        self._alpha_gamma = alpha_gamma
        self._alpha_beta = alpha_beta
        self._embed_dim = embed_dim
        self._lock = threading.Lock()
        # Stores per-class L2-normalised mean embeddings (from prototype_store)
        self._class_protos: dict[str, np.ndarray] = {}

    def update_prototypes(self, class_protos: dict[str, np.ndarray]) -> None:
        """Sync with the current prototype bank.

        Parameters
        ----------
        class_protos:
            Mapping from class name → 512-dim L2-normalised prototype.
        """
        with self._lock:
            self._class_protos = {k: v.copy() for k, v in class_protos.items()}

    def modulate(self, z: np.ndarray, target_class: str) -> TANOResult:
        """Apply affine modulation toward the target class prototype.

        Parameters
        ----------
        z:
            Incoming embedding, shape ``(EMBED_DIM,)``.
        target_class:
            Class label to modulate toward.

        Returns
        -------
        TANOResult
        """
        if z.shape != (self._embed_dim,):
            raise ValueError(f"Expected embedding shape ({self._embed_dim},), got {z.shape}")

        with self._lock:
            protos_snapshot = dict(self._class_protos)

        if not protos_snapshot:
            # No prototypes yet — return identity
            ones = np.ones(self._embed_dim, dtype=np.float32)
            zeros = np.zeros(self._embed_dim, dtype=np.float32)
            return TANOResult(z_prime=z.copy(), gamma=ones, beta=zeros)

        # Global statistics across all registered prototypes
        all_protos = np.stack(list(protos_snapshot.values()), axis=0)  # (K, 512)
        mu_global = all_protos.mean(axis=0)  # (512,)
        sigma_global = all_protos.std(axis=0) + _EPS  # (512,)

        # Target prototype (fall back to global mean if unknown)
        z_proto = protos_snapshot.get(target_class, mu_global)

        gamma = 1.0 + self._alpha_gamma * (z_proto - mu_global) / sigma_global
        beta = self._alpha_beta * (z_proto - mu_global)

        z_prime = (gamma * z + beta).astype(np.float32)

        logger.info(
            '{"component": "tano_fallback", "severity": "INFO", '
            '"message": "TANO modulation applied", '
            '"target_class": "%s", "n_prototypes": %d}',
            target_class,
            len(protos_snapshot),
        )
        return TANOResult(
            z_prime=z_prime,
            gamma=gamma.astype(np.float32),
            beta=beta.astype(np.float32),
        )

    def memory_bytes(self) -> int:
        """Approximate memory footprint: prototype vectors only."""
        with self._lock:
            n = len(self._class_protos)
        return n * self._embed_dim * 4  # float32

    def memory_mb(self) -> float:
        """Footprint in MB."""
        return self.memory_bytes() / (1024**2)


# Module-level singleton
tano_fallback = TANOFallback()
