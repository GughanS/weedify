"""
Tests for ai/training/distill.py

Covers:
  - DistillationLoss is non-negative for arbitrary inputs
  - DistillationLoss is zero when student == teacher
  - Loss is strictly positive when inputs differ

Note: These tests require PyTorch, which is an *offline training* dependency
not installed in the edge runtime venv.  When torch is unavailable the tests
are automatically skipped so that the edge-runtime test suite can still run.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="PyTorch not installed in this venv (training-only dep)")

from ai.training.distill import DistillationLoss, StudentProjectionHead  # noqa: E402


class TestDistillationLoss:
    """Unit tests for the combined L1 + cosine distillation loss."""

    def setup_method(self) -> None:
        self.criterion = DistillationLoss()

    def test_loss_non_negative_random(self) -> None:
        """Loss must be >= 0 for arbitrary L2-normalised inputs."""
        torch.manual_seed(0)
        z_s = torch.randn(8, 512)
        z_t = torch.randn(8, 512)
        z_s = z_s / z_s.norm(dim=-1, keepdim=True)
        z_t = z_t / z_t.norm(dim=-1, keepdim=True)
        loss = self.criterion(z_s, z_t)
        assert loss.item() >= 0.0, f"Loss should be non-negative, got {loss.item()}"

    def test_loss_zero_identical_inputs(self) -> None:
        """Loss must be (approximately) zero when student == teacher."""
        torch.manual_seed(1)
        z = torch.randn(4, 512)
        z = z / z.norm(dim=-1, keepdim=True)
        loss = self.criterion(z, z)
        assert loss.item() < 1e-5, f"Loss should be ~0 for identical inputs, got {loss.item()}"

    def test_loss_positive_different_inputs(self) -> None:
        """Loss must be strictly positive when student != teacher."""
        torch.manual_seed(2)
        z_s = torch.randn(4, 512)
        z_t = -z_s.clone()  # maximally different direction
        z_s = z_s / z_s.norm(dim=-1, keepdim=True)
        z_t = z_t / z_t.norm(dim=-1, keepdim=True)
        loss = self.criterion(z_s, z_t)
        assert loss.item() > 0.5, f"Loss should be clearly positive for opposite inputs, got {loss.item()}"


class TestStudentProjectionHead:
    """Structural tests for the YOLOv8n projection head."""

    def test_output_shape_and_norm(self) -> None:
        """Output must be (B, 512) and L2-normalised."""
        head = StudentProjectionHead()
        x = torch.randn(4, 256)
        z = head(x)
        assert z.shape == (4, 512), f"Expected (4, 512), got {z.shape}"
        norms = z.norm(dim=-1)
        assert torch.allclose(norms, torch.ones(4), atol=1e-5), "Outputs should be L2-normalised"
