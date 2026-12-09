"""
Distillation training script: CLIP ViT-B/16 + Grounding DINO teacher →
YOLOv8n student backbone with 512-dim projection head.

This script is designed for offline execution (Colab / Kaggle / A100 node).
It is NOT imported by any runtime service. Run it once to produce the
``models/yolov8n_distilled.onnx`` artefact that the edge inference engine
consumes.

Teacher pipeline
----------------
1. CLIP ViT-B/16 (openai/clip-vit-base-patch16) encodes every crop into a
   normalised 512-dim embedding.
2. Grounding DINO (ShilongLiu/grounding-dino-tiny-progan) produces open-
   vocabulary bounding-box proposals with text prompts.  Those crops are then
   embedded by the CLIP encoder.

Student backbone
----------------
YOLOv8n visual backbone (frozen after Stage 1) followed by a linear
projection head ``nn.Linear(256, 512)`` that maps feature vectors to the
same 512-dim space as the CLIP encoder.

Loss function (Eq. 1 in the paper, Section III-B)
--------------------------------------------------

    L = ||z_s - z_t||_1  +  (1 - cos(z_s, z_t))

where z_s and z_t are L2-normalised student and teacher embeddings
respectively.  The L1 term provides robust magnitude matching; the cosine
term aligns the direction.

Usage
-----
$ python -m ai.training.distill \\
      --data_dir /data/weed_crops \\
      --epochs 50 \\
      --batch_size 64 \\
      --lr 1e-4 \\
      --output_dir models/

The final model is exported to ONNX (opset 17) so that ONNX Runtime can
load it on the Jetson Orin Nano for INT8 post-training quantisation.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EMBED_DIM = 512  # CLIP ViT-B/16 embedding dimensionality
STUDENT_FEAT_DIM = 256  # YOLOv8n C2f bottleneck output channels
ADAPTER_RANK = 8  # Low-rank adapter rank (kept consistent with SlowInjectionPath)


# ---------------------------------------------------------------------------
# Loss function
# ---------------------------------------------------------------------------


class DistillationLoss(nn.Module):
    """Combined L1 + cosine distillation loss.

    Both student embedding ``z_s`` and teacher embedding ``z_t`` are expected
    to be **already L2-normalised** (unit vectors).

    L = ||z_s - z_t||_1  +  (1 - cos(z_s, z_t))

    Properties
    ----------
    * Minimum value is 0, achieved when z_s == z_t.
    * L1 term: element-wise robust magnitude alignment.
    * Cosine term: directional alignment (complementary signal).
    * With unit vectors, the two terms are correlated but not redundant:
      L1 also penalises sign flips that cosine loss partially ignores.
    """

    def forward(self, z_s: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        """Compute distillation loss.

        Parameters
        ----------
        z_s:
            Student embeddings, shape ``(B, EMBED_DIM)``, L2-normalised.
        z_t:
            Teacher embeddings, shape ``(B, EMBED_DIM)``, L2-normalised.

        Returns
        -------
        torch.Tensor
            Scalar loss value.
        """
        l1_term = F.l1_loss(z_s, z_t, reduction="mean")
        cosine_term = 1.0 - F.cosine_similarity(z_s, z_t, dim=-1).mean()
        return l1_term + cosine_term


# ---------------------------------------------------------------------------
# Student projection head
# ---------------------------------------------------------------------------


class StudentProjectionHead(nn.Module):
    """Linear projection from YOLOv8n backbone features → 512-dim CLIP space.

    The visual backbone (not included here — provided as a frozen ONNX export
    or loaded via ``ultralytics``) outputs 256-dim feature vectors from its
    C2f bottleneck.  This head projects them to match CLIP's 512-dim space.
    L2 normalisation is applied before returning.
    """

    def __init__(self, in_dim: int = STUDENT_FEAT_DIM, out_dim: int = EMBED_DIM) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project and L2-normalise student features.

        Parameters
        ----------
        x:
            Student backbone features, shape ``(B, in_dim)``.

        Returns
        -------
        torch.Tensor
            L2-normalised embeddings, shape ``(B, EMBED_DIM)``.
        """
        z = self.proj(x)
        return F.normalize(z, dim=-1)


# ---------------------------------------------------------------------------
# Minimal dataset wrapper (expects pre-extracted feature/embedding pairs)
# ---------------------------------------------------------------------------


class DistillationDataset(Dataset):
    """Loads pre-extracted (student_feature, teacher_embedding) tensor pairs.

    The offline data-preparation pipeline:
    1. Run Grounding DINO on field images with text prompts
       (e.g., "weed", known species names) to obtain crop proposals.
    2. For each crop: encode with CLIP ViT-B/16 → save teacher embedding.
    3. Run YOLOv8n backbone (export backbone only) on the same crop →
       save student feature vector (256-dim, global-averaged).

    Each ``.pt`` file must be a dict::

        {"student_feat": Tensor[256], "teacher_emb": Tensor[512]}

    Parameters
    ----------
    data_dir:
        Directory containing ``.pt`` files.
    """

    def __init__(self, data_dir: str | Path) -> None:
        self.files = sorted(Path(data_dir).glob("*.pt"))
        if not self.files:
            raise FileNotFoundError(f"No .pt files found in {data_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        item = torch.load(self.files[idx], map_location="cpu", weights_only=True)
        return item["student_feat"], item["teacher_emb"]


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def _log_to_mlflow(
    output_path: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    best_loss: float,
    mlflow_uri: str | None = None,
) -> None:
    """Optionally log training run and register the ONNX model in MLflow."""
    try:
        import mlflow
    except ImportError:
        logger.info("mlflow package not installed; skipping MLflow run logging.")
        return

    uri = mlflow_uri or os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    try:
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment("edge-weed-distillation")
        with mlflow.start_run(run_name="yolov8n_distill"):
            mlflow.log_params(
                {
                    "teacher": "clip-vit-b16+grounding-dino",
                    "student": "yolov8n",
                    "embed_dim": EMBED_DIM,
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "lr": lr,
                }
            )
            mlflow.log_metric("best_distill_loss", best_loss)
            mlflow.log_artifact(str(output_path), artifact_path="onnx_model")
            client = mlflow.tracking.MlflowClient()
            model_name = "yolov8n_distilled"
            try:
                client.create_registered_model(model_name)
            except Exception:  # noqa: BLE001
                pass
            run_id = mlflow.active_run().info.run_id
            client.create_model_version(
                name=model_name,
                source=str(output_path),
                run_id=run_id,
            )
        logger.info("Logged distillation run and registered %s in MLflow (%s)", model_name, uri)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to log to MLflow (%s): %s", uri, exc)


def train(
    data_dir: str,
    output_dir: str,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 1e-4,
    device: str | None = None,
    num_workers: int = 4,
    mlflow_uri: str | None = None,
) -> Path:
    """Run distillation training and export to ONNX.

    Parameters
    ----------
    data_dir:
        Path to pre-extracted ``.pt`` dataset files.
    output_dir:
        Directory where ``yolov8n_distilled.onnx`` is written.
    epochs:
        Training epochs.
    batch_size:
        Mini-batch size.
    lr:
        Initial learning rate (cosine decay to 0).
    device:
        ``"cuda"``, ``"cpu"``, or ``None`` (auto-detect).
    num_workers:
        DataLoader workers.

    Returns
    -------
    Path
        Path to the exported ONNX model.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logging.basicConfig(
        format='{"timestamp": "%(asctime)s", "component": "distill", "severity": "%(levelname)s",'
        ' "message": "%(message)s"}',
        level=logging.INFO,
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )
    logger.info("Starting distillation training on device=%s epochs=%d", device, epochs)

    dataset = DistillationDataset(data_dir)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)

    model = StudentProjectionHead().to(device)
    criterion = DistillationLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    # Cosine LR decay
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_loss = math.inf
    best_state: dict = {}

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.perf_counter()

        for student_feats, teacher_embs in loader:
            student_feats = student_feats.to(device)
            teacher_embs = teacher_embs.to(device).float()
            # Ensure teacher embeddings are L2-normalised
            teacher_embs = F.normalize(teacher_embs, dim=-1)

            z_s = model(student_feats)
            loss = criterion(z_s, teacher_embs)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item() * student_feats.size(0)

        scheduler.step()
        avg_loss = epoch_loss / len(dataset)
        elapsed = time.perf_counter() - t0

        logger.info(
            "epoch=%d avg_loss=%.6f lr=%.2e elapsed_s=%.1f",
            epoch,
            avg_loss,
            scheduler.get_last_lr()[0],
            elapsed,
        )

        if avg_loss < best_loss:
            best_loss = avg_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    # Export best checkpoint to ONNX
    model.load_state_dict(best_state)
    model.eval()

    output_path = Path(output_dir) / "yolov8n_distilled.onnx"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dummy_input = torch.zeros(1, STUDENT_FEAT_DIM, device=device)
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        opset_version=17,
        input_names=["student_feat"],
        output_names=["embedding"],
        dynamic_axes={"student_feat": {0: "batch_size"}, "embedding": {0: "batch_size"}},
        export_params=True,
    )
    logger.info("ONNX export complete: path=%s best_loss=%.6f", output_path, best_loss)
    _log_to_mlflow(
        output_path=output_path,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        best_loss=best_loss,
        mlflow_uri=mlflow_uri,
    )
    return output_path


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Edge Weed distillation training")
    p.add_argument("--data_dir", required=True, help="Directory of pre-extracted .pt pairs")
    p.add_argument("--output_dir", default="models", help="Output directory for ONNX model")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--device", default=None, help="cuda | cpu | None (auto)")
    p.add_argument("--num_workers", type=int, default=4)
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    train(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        num_workers=args.num_workers,
    )
