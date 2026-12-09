"""
Open-vocabulary detector wrapping the distilled YOLOv8n ONNX student model.

Runtime behaviour
-----------------
* If the ONNX model file exists at ``settings.DETECTOR_ONNX_PATH``:
  - Load via ``onnxruntime.InferenceSession`` with CPU execution provider.
  - For each call to ``detect()``, run inference and return structured
    ``DetectorOutput`` objects.
* If the ONNX file is **missing** (e.g. in development / simulator mode):
  - Use a **deterministic synthetic fallback** (seed=42, Gaussian noise
    embeddings).  The fallback produces plausible detections so that the full
    pipeline — gating, prototype matching, adaptation — can be exercised
    without a trained model on disk.
  - The fallback is explicitly documented in every log line.

Output contract
---------------
Each ``DetectorOutput`` carries:
* ``bbox``: ``[x, y, w, h]`` normalised to [0, 1] relative to frame dims.
* ``confidence``: float in [0, 1].
* ``embedding``: 512-dim L2-normalised float32 numpy array.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from backend.app.core.config import settings

logger = logging.getLogger(__name__)

EMBED_DIM = 512


# ---------------------------------------------------------------------------
# Output type
# ---------------------------------------------------------------------------


@dataclass
class DetectorOutput:
    """Single detection result from the open-vocabulary detector.

    Attributes
    ----------
    bbox:
        Normalised bounding box ``[x, y, w, h]`` where x, y are the
        top-left corner and w, h are width and height — all in [0, 1].
    confidence:
        Detector confidence in [0, 1].
    embedding:
        512-dim L2-normalised embedding for prototype matching.
    class_label:
        Predicted class label string (may be ``"unknown"`` for novel candidates).
    """

    bbox: list[float]
    confidence: float
    embedding: np.ndarray = field(repr=False)
    class_label: str = "unknown"

    def __post_init__(self) -> None:
        assert len(self.bbox) == 4, "bbox must have 4 elements [x, y, w, h]"
        assert 0.0 <= self.confidence <= 1.0, "confidence must be in [0, 1]"
        assert self.embedding.shape == (EMBED_DIM,), f"embedding must be ({EMBED_DIM},)"


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------


class OpenVocabularyDetector:
    """ONNX Runtime wrapper for the distilled YOLOv8n student model.

    If the ONNX model is unavailable (file not found), the detector falls
    back to a **deterministic synthetic generator** seeded at 42 that
    produces plausible detections for pipeline integration testing.

    Parameters
    ----------
    onnx_path:
        Filesystem path to the ``yolov8n_distilled.onnx`` model.
        Defaults to ``settings.DETECTOR_ONNX_PATH``.
    """

    def __init__(self, onnx_path: str | None = None) -> None:
        resolved = onnx_path
        if resolved is None:
            try:
                from backend.app.services.model_registry import model_registry_client

                resolved = model_registry_client.resolve_active_onnx_path()
            except Exception:  # noqa: BLE001
                resolved = settings.DETECTOR_ONNX_PATH
        self._path = Path(resolved)
        self._session = None
        self._synthetic_rng = np.random.default_rng(42)
        self._using_fallback = False

        self._load_model()

    def reload_model(self, onnx_path: str) -> bool:
        """Hot-reload ONNX session from a new registry artifact path."""
        self._path = Path(onnx_path)
        self._session = None
        self._using_fallback = False
        self._load_model()
        return not self._using_fallback

    def _load_model(self) -> None:
        """Attempt to load ONNX model; fall back to synthetic generator."""
        if not self._path.exists():
            logger.warning(
                '{"component": "detector", "severity": "WARNING", '
                '"message": "ONNX model not found — using DETERMINISTIC SYNTHETIC FALLBACK '
                '(seed=42). Detections are simulated, not real.", '
                '"onnx_path": "%s"}',
                self._path,
            )
            self._using_fallback = True
            return

        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.log_severity_level = 3  # suppress verbose ORT logging
            self._session = ort.InferenceSession(
                str(self._path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            logger.info(
                '{"component": "detector", "severity": "INFO", '
                '"message": "ONNX model loaded", "onnx_path": "%s"}',
                self._path,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error(
                '{"component": "detector", "severity": "ERROR", '
                '"message": "Failed to load ONNX session — using synthetic fallback", '
                '"error": "%s"}',
                exc,
            )
            self._using_fallback = True

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def using_fallback(self) -> bool:
        """True if the synthetic fallback is active (no ONNX model)."""
        return self._using_fallback

    def detect(
        self,
        frame: np.ndarray,
        max_detections: int = 10,
    ) -> list[DetectorOutput]:
        """Run detection on a single RGB frame.

        Parameters
        ----------
        frame:
            H×W×3 uint8 numpy array (RGB).
        max_detections:
            Maximum number of detections to return.

        Returns
        -------
        list[DetectorOutput]
            Sorted by descending confidence.
        """
        if self._using_fallback:
            return self._synthetic_detect(frame, max_detections)
        return self._onnx_detect(frame, max_detections)

    # ------------------------------------------------------------------
    # ONNX inference path
    # ------------------------------------------------------------------

    def _onnx_detect(self, frame: np.ndarray, max_detections: int) -> list[DetectorOutput]:
        """Run real ONNX inference.

        The ONNX graph (exported by ``ai/training/distill.py``) accepts a
        normalised 1×256 student feature tensor and outputs a 1×512 embedding.
        A production integration would run the YOLOv8n backbone separately to
        extract per-RoI features; here we pre-process the frame into a global
        mean feature and produce a single detection.
        """
        assert self._session is not None

        # Resize frame → global average feature (256-dim placeholder pre-backbone)
        frame_f32 = frame.astype(np.float32) / 255.0
        # Simple spatial average over HxW yields (C,) → pad/slice to 256
        global_feat = frame_f32.mean(axis=(0, 1))  # shape (3,)
        student_feat = np.zeros((1, 256), dtype=np.float32)
        student_feat[0, : len(global_feat)] = global_feat

        input_name = self._session.get_inputs()[0].name
        raw_emb = self._session.run(None, {input_name: student_feat})[0]  # (1, 512)
        emb = raw_emb[0].astype(np.float32)
        norm = np.linalg.norm(emb)
        emb = emb / (norm + 1e-8)

        h, w = frame.shape[:2]
        bbox = [0.1, 0.1, 0.8, 0.8]  # whole-frame placeholder
        confidence = float(np.clip(0.5 + emb.mean() * 0.1, 0.0, 1.0))

        return [DetectorOutput(bbox=bbox, confidence=confidence, embedding=emb)][:max_detections]

    # ------------------------------------------------------------------
    # Synthetic fallback path (seed=42, deterministic)
    # ------------------------------------------------------------------

    def _synthetic_detect(self, frame: np.ndarray, max_detections: int) -> list[DetectorOutput]:
        """Generate deterministic synthetic detections (seed=42).

        This fallback is explicitly documented so that any downstream consumer
        can determine whether outputs are real or simulated.

        The number of detections is drawn from a Poisson(2) distribution with
        the seed-42 RNG — typically 1–4 per frame.
        """
        rng = self._synthetic_rng  # re-use seeded RNG for reproducibility
        n = min(int(rng.poisson(2)) + 1, max_detections)

        detections: list[DetectorOutput] = []
        for _ in range(n):
            # Plausible bbox: top-left in [0.0, 0.7], w/h in [0.1, 0.4]
            x = float(rng.uniform(0.0, 0.7))
            y = float(rng.uniform(0.0, 0.7))
            w = float(rng.uniform(0.1, min(0.4, 1.0 - x)))
            h = float(rng.uniform(0.1, min(0.4, 1.0 - y)))
            confidence = float(rng.uniform(0.45, 0.95))

            # Gaussian embedding, L2-normalised
            raw_emb = rng.standard_normal(EMBED_DIM).astype(np.float32)
            emb = raw_emb / (np.linalg.norm(raw_emb) + 1e-8)

            detections.append(
                DetectorOutput(
                    bbox=[x, y, w, h],
                    confidence=confidence,
                    embedding=emb,
                    class_label="unknown",
                )
            )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections


# Module-level singleton — imported by detection_service
detector = OpenVocabularyDetector()
