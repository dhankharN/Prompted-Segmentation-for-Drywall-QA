# Prompted Segmentation for Drywall QA

This repository contains the codebase for a **text-conditioned vision pipeline** designed to automate quality assurance for structural surfaces. The model segments specific visual anomalies based on natural language prompts (e.g., `"segment crack"`, `"segment taping area"`).

To efficiently adapt the model to the structural domain without catastrophic forgetting, a **CLIPSeg** foundation model was fine-tuned utilizing **Low-Rank Adaptation (LoRA)**.

---

## Repository Structure

| File | Description |
|---|---|
| `datasets.py` | A unified PyTorch Dataset handling both COCO-formatted datasets (Cracks and Drywall Joints). Applies spatial augmentations uniformly across images and masks, resizes targets to CLIPSeg's native resolution (`352 × 352`), and uses a `WeightedRandomSampler` to balance the 5:1 class disparity. |
| `train_clipseg.py` | The main execution script. Wraps the CLIP backbone in PEFT LoRA adapters, optimizes using a combined BCE + Dice loss, utilizes Automatic Mixed Precision (AMP), and automatically validates and saves `{0, 255}` binary masks after each epoch. |

---

## Architecture & Approach

- **Base Model:** `CIDAS/clipseg-rd64-refined`
- **Parameter-Efficient Fine-Tuning (PEFT):** LoRA (`r = 16, α = 32`) applied exclusively to the attention layers (`q_proj`, `v_proj`) of the frozen CLIP backbone, while the segmentation decoder remains fully trainable.
- **Loss Function:** Combined BCE-with-logits + Dice Loss (`α = 0.5` each).
- **Prompt Augmentation:** Dynamic, uniform sampling from a list of synonyms during training to prevent the text encoder from overfitting to rigid phrasing.

---

## Environment Setup

This pipeline was executed on an HPC node utilizing an **NVIDIA V100 GPU (32GB)**.

```bash
# 1. Load a modern Python module (3.10+)
module load python/3.10

# 2. Create and activate a virtual environment
python3.10 -m venv venv
source venv/bin/activate

# 3. Install core dependencies (matching CUDA 11.8 for the V100)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install transformers peft pycocotools pillow opencv-python tqdm numpy
```

---

## Reproducibility & Random Seeds

To guarantee strict reproducibility of dataset splits, augmentation applications, and batch sampling, the random seed is globally locked.

- **Seed:** `42` — enforced across `random`, `numpy`, `torch`, and `torch.cuda`.

---

## Usage Instructions

### Training & Validation

The training script natively handles dual-dataset loading and automatically runs the validation loop (generating final masks) at the end of each epoch.

```bash
python train_clipseg.py \
  --drywall_root ./data/Drywall-Join-Detect.v2i.coco \
  --cracks_root   ./data/cracks.v1i.coco \
  --out_dir       ./results \
  --train_splits  train \
  --val_splits    valid \
  --epochs        30 \
  --batch_size    8 \
  --lr            1e-5 \
  --num_workers   4 \
  --use_amp \
  --device        cuda
```

### Outputs Generated

| Path | Contents |
|---|---|
| `results/checkpoints/` | Best epoch state dictionary (`best.pt`) |
| `results/masks/` | Prediction masks for the validation set, following the double-underscore naming convention — e.g., `[image_id]__segment_crack.png` |
| `results/figures/` | Visual overlays comparing the original image, ground truth, and prediction |

---

## Results & Ablation

An ablation study was conducted comparing standard full-decoder fine-tuning against the LoRA implementation. LoRA acted as a strong regularizer, converging significantly faster (reaching **>0.50 mIoU within 5 epochs**) and securing a higher final ceiling on the validation holdout set.

| Metric | Basic Full Fine-Tuning | LoRA CLIPSeg (Final) |
|---|---|---|
| Best Val mIoU | 0.4980 | **0.5155** |
| Best Val Dice Score | 0.6450 | **0.6607** |
| Final Train / Val Loss | 0.2821 / 0.2473 | **0.2422 / 0.2349** |
| Avg. Inference Latency | ~65 ms/img | ~65 ms/img |
