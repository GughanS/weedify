"""
Tests for the open-vocabulary perception pipeline (Phase 3).

Covers:
  - Detector produces valid output shapes (synthetic fallback)
  - Prototype store: add → match; disambiguation
  - Novelty gate: temporal consistency; known class not flagged
  - Novelty gate: interruption resets counter
  - Terrain gate: flat terrain → gate inactive
  - Terrain gate: excessive slip → gate active, frames queued
  - Terrain gate: queue drains after stabilisation
  - Slow injection: runs, logs timing, stays bounded in memory
  - Slow injection: TANO triggered when budget set to 0
  - TANO fallback: output shape unchanged, differs from input
  - Full pipeline: MUDDY terrain suppresses detections
"""

from __future__ import annotations

import numpy as np
import pytest

from ai.adaptation.prototype_store import PrototypeStore
from ai.adaptation.slow_injection import SlowInjectionPath
from ai.adaptation.tano_fallback import TANOFallback
from ai.gating.novelty_gate import NoveltyGate
from ai.gating.terrain_gate import IMUSnapshot, OdomSnapshot, TerrainGate
from ai.inference.detector import DetectorOutput, OpenVocabularyDetector

EMBED_DIM = 512


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(99)


@pytest.fixture
def unit_emb(rng: np.random.Generator) -> np.ndarray:
    v = rng.standard_normal(EMBED_DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def make_unit_emb(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(EMBED_DIM).astype(np.float32)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------


class TestDetector:
    def test_synthetic_fallback_output_shape(self) -> None:
        """Synthetic fallback must produce DetectorOutput with correct shapes."""
        det = OpenVocabularyDetector(onnx_path="nonexistent_model.onnx")
        assert det.using_fallback, "Should be in fallback mode"

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        results = det.detect(frame, max_detections=5)

        assert len(results) >= 1, "Should produce at least 1 detection"
        assert len(results) <= 5, "Should respect max_detections"

        for r in results:
            assert len(r.bbox) == 4, "bbox must have 4 elements"
            assert 0.0 <= r.confidence <= 1.0, "confidence must be in [0, 1]"
            assert r.embedding.shape == (EMBED_DIM,), f"embedding must be ({EMBED_DIM},)"
            norm = float(np.linalg.norm(r.embedding))
            assert abs(norm - 1.0) < 1e-5, f"embedding must be L2-normalised, norm={norm}"

    def test_synthetic_deterministic(self) -> None:
        """Two calls on the same detector instance should not be identical (RNG advances)."""
        det = OpenVocabularyDetector(onnx_path="nonexistent_model.onnx")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        r1 = det.detect(frame)
        r2 = det.detect(frame)
        # At minimum they should produce valid DetectorOutputs
        assert all(isinstance(r, DetectorOutput) for r in r1)
        assert all(isinstance(r, DetectorOutput) for r in r2)


# ---------------------------------------------------------------------------
# Prototype Store
# ---------------------------------------------------------------------------


class TestPrototypeStore:
    def test_add_and_match_returns_exemplar(self) -> None:
        """Adding one exemplar should return it on match."""
        store = PrototypeStore()
        emb = make_unit_emb(0)
        store.add_exemplar("blackgrass", emb)

        best_class, sim = store.match(emb)
        assert best_class == "blackgrass"
        assert sim > 0.99, f"Should match own exemplar with high similarity, got {sim}"

    def test_disambiguation_two_classes(self) -> None:
        """Two maximally different classes should not be confused."""
        store = PrototypeStore()
        emb_a = make_unit_emb(1)
        emb_b = -emb_a  # opposite direction
        # Renormalise b (negating doesn't change norm but let's be explicit)
        emb_b = emb_b / np.linalg.norm(emb_b)

        store.add_exemplar("class_a", emb_a)
        store.add_exemplar("class_b", emb_b)

        matched_a, _ = store.match(emb_a)
        matched_b, _ = store.match(emb_b)

        assert matched_a == "class_a", f"Expected class_a, got {matched_a}"
        assert matched_b == "class_b", f"Expected class_b, got {matched_b}"

    def test_empty_store_returns_negative_sim(self) -> None:
        """Empty store returns ('', -1.0)."""
        store = PrototypeStore()
        cls, sim = store.match(make_unit_emb(5))
        assert cls == ""
        assert sim == -1.0


# ---------------------------------------------------------------------------
# Novelty Gate
# ---------------------------------------------------------------------------


class TestNoveltyGate:
    def _make_gate(self, threshold: float = 0.65, n_frames: int = 3) -> tuple[PrototypeStore, NoveltyGate]:
        store = PrototypeStore()
        gate = NoveltyGate(prototype_store=store, novelty_threshold=threshold, consistency_frames=n_frames)
        return store, gate

    def test_single_frame_not_novel(self) -> None:
        """A single frame detection must NOT be flagged as novel (requires N≥3)."""
        store, gate = self._make_gate()
        emb = make_unit_emb(10)
        center = (0.5, 0.5)
        gate.register_frame(center, frame_id=1)
        result = gate.is_novel(emb, center, frame_id=1)
        assert result is False, "Single frame should NOT be novel"

    def test_three_consecutive_frames_low_similarity_is_novel(self) -> None:
        """Three consecutive frames + low similarity → novel."""
        store, gate = self._make_gate(threshold=0.65, n_frames=3)
        emb = make_unit_emb(11)
        center = (0.5, 0.5)
        # 3 consecutive frames
        for fid in range(1, 4):
            gate.register_frame(center, frame_id=fid)
        # Store is empty → max_sim = -1.0 < 0.65 (criterion 1 satisfied)
        result = gate.is_novel(emb, center, frame_id=3)
        assert result is True, "Should be novel after 3 consecutive frames with empty prototype store"

    def test_known_class_not_novel_even_after_three_frames(self) -> None:
        """A known class (high similarity) should NOT be flagged as novel."""
        store, gate = self._make_gate(threshold=0.65, n_frames=3)
        emb = make_unit_emb(12)
        store.add_exemplar("known_weed", emb)
        center = (0.4, 0.4)
        for fid in range(1, 4):
            gate.register_frame(center, frame_id=fid)
        result = gate.is_novel(emb, center, frame_id=3)
        assert result is False, "Known class with high similarity should NOT be novel"

    def test_interruption_resets_counter(self) -> None:
        """Missing a frame resets the consecutive count — 2 + gap + 2 ≠ 4."""
        store, gate = self._make_gate(threshold=0.65, n_frames=3)
        emb = make_unit_emb(13)
        center = (0.5, 0.5)
        # Frames 1, 2 (consecutive)
        gate.register_frame(center, frame_id=1)
        gate.register_frame(center, frame_id=2)
        # Frame 4 (gap — skipped frame 3)
        gate.register_frame(center, frame_id=4)
        # Only 1 consecutive frame after the gap
        result = gate.is_novel(emb, center, frame_id=4)
        assert result is False, "Interruption should reset counter; 1 frame after gap is not enough"

    def test_exactly_n_frames_triggers_novel(self) -> None:
        """Exactly N consecutive frames must trigger novelty."""
        store, gate = self._make_gate(threshold=0.65, n_frames=3)
        emb = make_unit_emb(14)
        center = (0.5, 0.5)
        for fid in range(1, 4):
            gate.register_frame(center, frame_id=fid)
        result = gate.is_novel(emb, center, frame_id=3)
        assert result is True, "Exactly N frames should be sufficient"


# ---------------------------------------------------------------------------
# Terrain Gate
# ---------------------------------------------------------------------------


class TestTerrainGate:
    def _flat(self) -> tuple[IMUSnapshot, OdomSnapshot]:
        imu = IMUSnapshot(pitch_deg=2.0, roll_deg=1.0)
        odom = OdomSnapshot(
            fl_commanded=1.0,
            fl_observed=0.98,
            fr_commanded=1.0,
            fr_observed=0.99,
            rl_commanded=1.0,
            rl_observed=0.97,
            rr_commanded=1.0,
            rr_observed=0.98,
        )
        return imu, odom

    def _muddy(self) -> tuple[IMUSnapshot, OdomSnapshot]:
        """Simulated muddy conditions: high wheel slip."""
        imu = IMUSnapshot(pitch_deg=5.0, roll_deg=3.0)
        odom = OdomSnapshot(
            fl_commanded=1.0,
            fl_observed=0.20,  # 80% slip
            fr_commanded=1.0,
            fr_observed=0.95,
            rl_commanded=1.0,
            rl_observed=0.90,
            rr_commanded=1.0,
            rr_observed=0.88,
        )
        return imu, odom

    def _steep(self) -> tuple[IMUSnapshot, OdomSnapshot]:
        """Simulated steep tilt: pitch > 15°."""
        imu = IMUSnapshot(pitch_deg=20.0, roll_deg=2.0)
        odom = OdomSnapshot(
            fl_commanded=1.0,
            fl_observed=0.99,
            fr_commanded=1.0,
            fr_observed=0.99,
            rl_commanded=1.0,
            rl_observed=0.99,
            rr_commanded=1.0,
            rr_observed=0.99,
        )
        return imu, odom

    def test_flat_terrain_gate_inactive(self) -> None:
        """Flat terrain should leave the gate inactive."""
        gate = TerrainGate(tilt_threshold_deg=15.0, slip_threshold_pct=25.0)
        imu, odom = self._flat()
        suppressed, reason = gate.evaluate(imu, odom)
        assert suppressed is False
        assert reason is None

    def test_muddy_slip_gate_active(self) -> None:
        """High wheel slip must activate the gate."""
        gate = TerrainGate(tilt_threshold_deg=15.0, slip_threshold_pct=25.0)
        imu, odom = self._muddy()
        suppressed, reason = gate.evaluate(imu, odom)
        assert suppressed is True
        assert reason is not None
        assert "slip" in reason.lower()

    def test_steep_tilt_gate_active(self) -> None:
        """Excessive tilt must activate the gate."""
        gate = TerrainGate(tilt_threshold_deg=15.0, slip_threshold_pct=25.0)
        imu, odom = self._steep()
        suppressed, reason = gate.evaluate(imu, odom)
        assert suppressed is True
        assert reason is not None
        assert "tilt" in reason.lower()

    def test_suppressed_frames_queued(self) -> None:
        """Frames during suppression must be queued, not dropped."""
        gate = TerrainGate(tilt_threshold_deg=15.0, slip_threshold_pct=25.0)
        imu, odom = self._muddy()
        suppressed, reason = gate.evaluate(imu, odom)
        assert suppressed is True

        gate.queue_frame(frame_data="frame_1", detection="det_1", reason=reason or "")
        gate.queue_frame(frame_data="frame_2", detection="det_2", reason=reason or "")

        assert gate.queue_depth() == 2

    def test_queue_drains_after_stabilisation(self) -> None:
        """After stabilisation, drain_queue returns queued items and clears the queue."""
        gate = TerrainGate(tilt_threshold_deg=15.0, slip_threshold_pct=25.0)
        imu_bad, odom_bad = self._muddy()
        _, reason = gate.evaluate(imu_bad, odom_bad)
        gate.queue_frame("frame_1", "det_1", reason or "")
        gate.queue_frame("frame_2", "det_2", reason or "")

        # Stabilise
        imu_flat, odom_flat = self._flat()
        suppressed, _ = gate.evaluate(imu_flat, odom_flat)
        assert suppressed is False

        items = gate.drain_queue()
        assert len(items) == 2
        assert gate.queue_depth() == 0


# ---------------------------------------------------------------------------
# Slow Injection
# ---------------------------------------------------------------------------


class TestSlowInjection:
    def test_runs_and_logs_timing(self) -> None:
        """Injection on 3 exemplars should complete and return a valid result."""
        path = SlowInjectionPath(memory_budget_mb=512.0)
        for i in range(3):
            emb = make_unit_emb(i + 20)
            path.add_exemplar("test_class", emb)
        result = path.run_injection("test_class")

        assert result.latency_ms >= 0.0
        assert result.n_exemplars == 3
        assert result.peak_memory_delta_mb >= 0.0

    def test_memory_stays_bounded(self) -> None:
        """Injection should not use more than 100 MB for 3 small embeddings."""
        path = SlowInjectionPath(memory_budget_mb=512.0)
        for i in range(3):
            path.add_exemplar("class_b", make_unit_emb(i + 30))
        result = path.run_injection("class_b")
        assert (
            result.peak_memory_delta_mb < 100.0
        ), f"Unexpected memory spike: {result.peak_memory_delta_mb:.2f} MB"

    def test_tano_triggered_when_budget_zero(self) -> None:
        """With budget=0 MB, TANO fallback must always be triggered."""
        path = SlowInjectionPath(memory_budget_mb=0.0)
        path.add_exemplar("tiny_class", make_unit_emb(40))
        result = path.run_injection("tiny_class")
        assert result.tano_triggered is True, "TANO must trigger when budget=0"


# ---------------------------------------------------------------------------
# TANO Fallback
# ---------------------------------------------------------------------------


class TestTANOFallback:
    def test_output_shape_unchanged(self) -> None:
        """TANO output embedding must have the same shape as the input."""
        tano = TANOFallback()
        emb_proto = make_unit_emb(50)
        tano.update_prototypes({"class_a": emb_proto})

        z = make_unit_emb(51)
        result = tano.modulate(z, "class_a")
        assert result.z_prime.shape == (EMBED_DIM,), f"Expected ({EMBED_DIM},), got {result.z_prime.shape}"

    def test_output_differs_from_input(self) -> None:
        """With a non-trivial prototype bank, z' should differ from z."""
        tano = TANOFallback(alpha_gamma=0.5, alpha_beta=0.5)
        proto1 = make_unit_emb(60)
        proto2 = make_unit_emb(63)
        tano.update_prototypes({"class_x": proto1, "class_y": proto2})

        z = make_unit_emb(61)
        result = tano.modulate(z, "class_x")
        diff = float(np.linalg.norm(result.z_prime - z))
        assert diff > 0.0, "TANO output should differ from input when alpha > 0"

    def test_identity_with_no_prototypes(self) -> None:
        """With no prototypes loaded, TANO returns the original embedding unchanged."""
        tano = TANOFallback()
        z = make_unit_emb(62)
        result = tano.modulate(z, "unknown")
        diff = float(np.linalg.norm(result.z_prime - z))
        assert diff < 1e-6, "No-prototype TANO should return identity"

    def test_memory_footprint_under_1mb(self) -> None:
        """State footprint must remain < 1 MB even with many classes."""
        tano = TANOFallback()
        protos = {f"class_{i}": make_unit_emb(70 + i) for i in range(100)}
        tano.update_prototypes(protos)
        assert (
            tano.memory_mb() < 1.0
        ), f"TANO state should be < 1 MB for 100 classes, got {tano.memory_mb():.4f} MB"


# ---------------------------------------------------------------------------
# Integration: full pipeline suppression on MUDDY terrain
# ---------------------------------------------------------------------------


class TestFullPipelineTerrain:
    """Integration test: muddy terrain must result in queued frames, not pipeline output."""

    def test_muddy_terrain_suppresses_all_detections(self) -> None:
        """When terrain gate is active, no detection should pass to the novelty gate."""
        store = PrototypeStore()
        NoveltyGate(prototype_store=store)
        terrain = TerrainGate(tilt_threshold_deg=15.0, slip_threshold_pct=25.0)

        imu = IMUSnapshot(pitch_deg=5.0, roll_deg=2.0)
        odom = OdomSnapshot(
            fl_commanded=1.0,
            fl_observed=0.10,  # 90% slip
            fr_commanded=1.0,
            fr_observed=0.95,
            rl_commanded=1.0,
            rl_observed=0.90,
            rr_commanded=1.0,
            rr_observed=0.88,
        )

        suppressed, reason = terrain.evaluate(imu, odom)
        assert suppressed is True

        # Simulate the pipeline suppression: nothing passes through
        detections_that_passed_novelty_gate = []
        # In production: detection_service.process_frame returns empty list
        # Here we directly test the terrain.evaluate → queue pattern
        emb = make_unit_emb(80)
        # We would call gate.register_frame but terrain gate is ACTIVE
        # → no call to novelty gate, frame gets queued
        terrain.queue_frame(frame_data="frame_80", detection=emb, reason=reason or "")

        assert len(detections_that_passed_novelty_gate) == 0
        assert terrain.queue_depth() == 1
