# Edge Weed — AI & Adaptation Subsystem

Open-vocabulary weed detection and field adaptation pipeline running on edge hardware.

## Architecture

1. **Inference (`ai/inference/`)**:
   - Quantized INT8 YOLOv8n student running on ONNX Runtime.
   - Distilled from CLIP ViT-B/16 + Grounding DINO teacher.
   - Outputs bounding boxes and normalized region embeddings (open-vocabulary representation).

2. **Adaptation (`ai/adaptation/`)**:
   - **Fast Path (`prototype_store.py`)**: Zero-gradient prototype embedding cache updated immediately upon operator confirmation.
   - **Slow Path (`slow_injection.py`)**: Low-rank adapter matrix injection on the text projection branch, keeping the visual backbone frozen.
   - **TANO Fallback (`tano_fallback.py`)**: Backpropagation-free Task-Aware Normalization fallback triggered when memory budget is exceeded.

3. **Offline Training (`ai/training/`)**:
   - Distillation pipeline designed for cloud/workstation execution using distillation loss:
     $$\mathcal{L}_{\text{distill}} = \|z_{\text{student}} - z_{\text{teacher}}\|_1 + (1 - \cos(z_{\text{student}}, z_{\text{teacher}}))$$

## Testing and Verification
Unit and integration tests for AI components are executed in Phase 3.

