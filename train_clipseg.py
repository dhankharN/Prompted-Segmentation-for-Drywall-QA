
"""
Model
-----
  CLIPSeg (CIDAS/clipseg-rd64-refined) — text-conditioned segmentation model
  built on a CLIP backbone.  Given an image + text prompt it predicts a
  352×352 logit map that we resize back to the original resolution.

Outputs
-------
  <out_dir>/
    checkpoints/
      best.pt          ← best val mIoU (full state dict + metadata)
      last.pt          ← end of training
      epoch_{N:03d}.pt ← (optional, --save_every N)
    logs/
      train_log.csv    ← epoch-level loss + metrics
    masks/             ← prediction PNGs for val split
    figures/           ← sample visualisations from val
    clipseg_metrics.json

Seeds: Python=42, NumPy=42, Torch=42 (set via --seed, default 42).

Usage
-----
  python train_clipseg.py \\
      --drywall_root  data/Drywall-Join-Detect.v2i.coco \\
      --cracks_root   data/cracks-3ii36 \\
      --out_dir       results/clipseg \\
      --epochs        30 \\
      --batch_size    8 \\
      --lr            1e-5 \\
      --device        cuda
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor
from peft import LoraConfig, get_peft_model

from datasets import (
    DrywallQADataset,
    CANONICAL,
    PROMPTS,
    CLIPSEG_SIZE,
)

MODEL_ID        = "CIDAS/clipseg-rd64-refined"
BINARISE_THRESH = 0.5   # logit → probability threshold for binary mask
VIS_ALPHA       = 0.45
N_VIS_SAMPLES   = 4     # visuals saved per prompt per validation run


def combined_loss(
    logits: torch.Tensor,   # (B, 352, 352) raw logits
    target: torch.Tensor,   # (B, 352, 352) float32 in [0,1]
    alpha:  float = 0.5,
) -> torch.Tensor:
    """α·BCE + (1-α)·Dice."""
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="mean")

    prob = torch.sigmoid(logits)
    p    = prob.flatten(1)
    t    = target.flatten(1)
    dice = 1.0 - (2.0 * (p * t).sum(1) + 1.0) / (p.sum(1) + t.sum(1) + 1.0)
    dice = dice.mean()

    return alpha * bce + (1.0 - alpha) * dice


def compute_iou_dice(
    pred: np.ndarray,   # H×W, values {0,255} or bool
    gt:   np.ndarray,
) -> Tuple[float, float]:
    pred_b = pred > 0
    gt_b   = gt   > 0
    inter  = (pred_b & gt_b).sum()
    union  = (pred_b | gt_b).sum()
    sum_   = pred_b.sum() + gt_b.sum()
    iou    = float(inter) / float(union + 1e-6)
    dice   = float(2 * inter) / float(sum_ + 1e-6)
    return iou, dice


class RunningMetrics:
    """Accumulates IoU and Dice per class over an eval epoch."""

    def __init__(self):
        self._data: Dict[str, Dict[str, float]] = {}

    def update(self, class_key: str, iou: float, dice: float):
        if class_key not in self._data:
            self._data[class_key] = {"iou": 0.0, "dice": 0.0, "n": 0}
        d = self._data[class_key]
        d["iou"]  += iou
        d["dice"] += dice
        d["n"]    += 1

    def per_class(self) -> Dict[str, Dict[str, float]]:
        return {
            k: {
                "miou":     v["iou"]  / max(v["n"], 1),
                "dice":     v["dice"] / max(v["n"], 1),
                "n":        v["n"],
            }
            for k, v in self._data.items()
        }

    def overall_miou(self) -> float:
        all_iou = [v["iou"] / max(v["n"], 1) for v in self._data.values()]
        return float(np.mean(all_iou)) if all_iou else 0.0


@torch.no_grad()
def predict_mask(
    model:     CLIPSegForImageSegmentation,
    processor: CLIPSegProcessor,
    image_path: str,
    prompt:    str,
    orig_h:    int,
    orig_w:    int,
    device:    str,
    threshold: float = BINARISE_THRESH,
) -> np.ndarray:
    """
    Run CLIPSeg on one image+prompt pair.
    Returns H×W uint8 mask with values {0,255} at original image resolution.
    """
    image    = Image.open(image_path).convert("RGB")
    encoding = processor(
        text=[prompt], images=[image],
        return_tensors="pt", padding="max_length", truncation=True,
    ).to(device)

    outputs = model(**encoding)
    logits  = outputs.logits    # (1, 352, 352) or (352, 352)
    if logits.dim() == 2:
        logits = logits.unsqueeze(0)
    logits = logits.unsqueeze(1)  # (1,1,352,352) for interpolate

    # Upsample to original resolution
    logits_up = F.interpolate(
        logits.float(), size=(orig_h, orig_w), mode="bilinear", align_corners=False
    ).squeeze()  # (H,W)

    binary = (torch.sigmoid(logits_up) > threshold).cpu().numpy()
    return (binary.astype(np.uint8) * 255)

def save_visual(
    image_path: str,
    gt_mask:    np.ndarray,
    pred_mask:  np.ndarray,
    iou:        float,
    dice:       float,
    out_path:   Path,
) -> None:
    import cv2
    img = np.array(Image.open(image_path).convert("RGB"))
    H, W = img.shape[:2]

    # Resize masks to match image if needed
    if gt_mask.shape != (H, W):
        gt_mask   = np.array(Image.fromarray(gt_mask).resize((W, H), Image.NEAREST))
    if pred_mask.shape != (H, W):
        pred_mask = np.array(Image.fromarray(pred_mask).resize((W, H), Image.NEAREST))

    def overlay(base, mask, colour):
        out = base.copy().astype(float)
        m = mask > 0
        for c, v in enumerate(colour):
            out[m, c] = out[m, c] * (1 - VIS_ALPHA) + v * VIS_ALPHA
        return out.clip(0, 255).astype(np.uint8)

    gt_vis   = overlay(img, gt_mask,   (0, 200, 80))
    pred_vis = overlay(img, pred_mask, (255, 100, 30))

    border = np.ones((H, 4, 3), dtype=np.uint8) * 200
    canvas = np.concatenate([img, border, gt_vis, border, pred_vis], axis=1)
    canvas = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)

    for col, label in [
        (W // 2,          "original"),
        (W + 4 + W // 2,  "GT"),
        (2*W + 8 + W//2,  f"pred  IoU={iou:.3f}  Dice={dice:.3f}"),
    ]:
        cv2.putText(canvas, label, (col - 60, H - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2, cv2.LINE_AA)
        cv2.putText(canvas, label, (col - 60, H - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40,40,40),    1, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def train_one_epoch(
    model:      CLIPSegForImageSegmentation,
    loader:     DataLoader,
    optimiser:  torch.optim.Optimizer,
    scheduler:  Optional[torch.optim.lr_scheduler._LRScheduler],
    device:     str,
    alpha:      float,
    grad_clip:  float,
    scaler:     Optional[torch.cuda.amp.GradScaler],
) -> float:
    """Run one full training epoch; returns mean loss."""
    model.train()
    total_loss = 0.0

    for batch in tqdm(loader, desc="  train", leave=False, unit="batch"):
        pixel_values   = batch["pixel_values"].to(device)     # (B,3,352,352)
        input_ids      = batch["input_ids"].to(device)        # (B,seq)
        attention_mask = batch["attention_mask"].to(device)   # (B,seq)
        gt_mask        = batch["gt_mask"].to(device)          # (B,352,352)

        optimiser.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.split(":")[0],
                            enabled=(scaler is not None)):
            outputs = model(
                pixel_values   = pixel_values,
                input_ids      = input_ids,
                attention_mask = attention_mask,
            )
            # outputs.logits: (B,352,352) or (B,1,352,352)
            logits = outputs.logits
            if logits.dim() == 4:
                logits = logits.squeeze(1)

            loss = combined_loss(logits, gt_mask, alpha=alpha)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimiser)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimiser.step()

        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def validate(
    model:      CLIPSegForImageSegmentation,
    processor:  CLIPSegProcessor,
    val_dataset: DrywallQADataset,
    device:     str,
    out_dir:    Path,
    epoch:      int,
    alpha:      float,
    threshold:  float = BINARISE_THRESH,
) -> Tuple[float, Dict]:
    """
    Evaluate on the full validation set using canonical prompts.
    Saves masks + figures; returns (mean_val_loss, per_class_metrics).
    """
    model.eval()

    metrics     = RunningMetrics()
    total_loss  = 0.0
    n_total     = 0

    # Track samples for visualisation (first N per class)
    vis_queue: Dict[str, list] = {"crack": [], "taping": []}

    # We iterate the dataset directly (eval_mode=True → canonical prompts)
    # Use a simple sequential loader with no augmentation
    val_loader = DataLoader(
        val_dataset,
        batch_size  = 1,
        shuffle     = False,
        num_workers = 0,
        pin_memory  = False,
    )

    for batch in tqdm(val_loader, desc="  val  ", leave=False, unit="img"):
        pixel_values   = batch["pixel_values"].to(device)
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        gt_mask_t      = batch["gt_mask"].to(device)        # (1,352,352)

        outputs = model(
            pixel_values   = pixel_values,
            input_ids      = input_ids,
            attention_mask = attention_mask,
        )
        logits = outputs.logits
        if logits.dim() == 4:
            logits = logits.squeeze(1)

        loss = combined_loss(logits, gt_mask_t, alpha=alpha)
        total_loss += loss.item()
        n_total    += 1

        # Binary mask at 352×352
        pred_np = (torch.sigmoid(logits).squeeze().cpu().numpy() > threshold).astype(np.uint8) * 255
        gt_np   = (gt_mask_t.squeeze().cpu().numpy() > 0).astype(np.uint8) * 255

        iou, dice   = compute_iou_dice(pred_np, gt_np)
        class_key   = batch["class_key"][0]
        image_id    = int(batch["image_id"][0])
        image_path  = batch["image_path"][0]
        prompt      = batch["prompt"][0]
        # orig_h, orig_w = int(batch["orig_size"][0][0]), int(batch["orig_size"][0][1])
        orig_h, orig_w = int(batch["orig_size"][0][0]), int(batch["orig_size"][1][0])

        metrics.update(class_key, iou, dice)

        # Save mask PNG at original resolution
        pred_orig = np.array(
            Image.fromarray(pred_np).resize((orig_w, orig_h), Image.NEAREST)
        )
        slug      = prompt.replace(" ", "_")
        mask_path = out_dir / "masks" / f"{image_id}__{slug}.png"
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pred_orig).save(mask_path)

        if len(vis_queue[class_key]) < N_VIS_SAMPLES:
            vis_queue[class_key].append(
                (image_path, gt_np, pred_np, iou, dice, image_id)
            )

    for class_key, items in vis_queue.items():
        for i, (img_path, gt_np, pred_np, iou, dice, img_id) in enumerate(items):
            fig_path = out_dir / "figures" / class_key / f"epoch{epoch:03d}_sample{i:02d}.jpg"
            save_visual(img_path, gt_np, pred_np, iou, dice, fig_path)

    per_class = metrics.per_class()
    mean_loss = total_loss / max(n_total, 1)
    return mean_loss, per_class


def save_checkpoint(
    model:     CLIPSegForImageSegmentation,
    optimiser: torch.optim.Optimizer,
    epoch:     int,
    metrics:   dict,
    path:      Path,
    args:      argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch":       epoch,
        "model_state": model.state_dict(),
        "optim_state": optimiser.state_dict(),
        "metrics":     metrics,
        "args":        vars(args),
    }, path)


def load_checkpoint(
    path:      Path,
    model:     CLIPSegForImageSegmentation,
    optimiser: Optional[torch.optim.Optimizer] = None,
) -> dict:
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    if optimiser is not None and "optim_state" in ckpt:
        optimiser.load_state_dict(ckpt["optim_state"])
    print(f"  Loaded checkpoint from epoch {ckpt['epoch']}  path={path}")
    return ckpt


def print_epoch_summary(
    epoch:      int,
    epochs:     int,
    train_loss: float,
    val_loss:   float,
    per_class:  Dict,
    elapsed_s:  float,
) -> None:
    print(f"\nEpoch {epoch}/{epochs}  "
          f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
          f"({elapsed_s:.0f}s)")
    print(f"  {'class':<10}  {'n':>5}  {'mIoU':>6}  {'Dice':>6}")
    print(f"  {'─'*36}")
    for k, v in per_class.items():
        print(f"  {k:<10}  {v['n']:>5}  {v['miou']:>6.4f}  {v['dice']:>6.4f}")
    overall = np.mean([v["miou"] for v in per_class.values()])
    print(f"  {'overall':<10}  {'':>5}  {overall:>6.4f}")


def save_final_report(
    log_rows:  List[dict],
    best_metrics: dict,
    out_dir:   Path,
) -> None:
    # CSV log
    log_path = out_dir / "logs" / "train_log.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_rows:
        with open(log_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=log_rows[0].keys())
            writer.writeheader()
            writer.writerows(log_rows)

    # JSON metrics
    json_path = out_dir / "clipseg_metrics.json"
    with open(json_path, "w") as f:
        json.dump(best_metrics, f, indent=2)

    print(f"\nTraining log → {log_path}")
    print(f"Best metrics → {json_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune CLIPSeg for Drywall QA")

    # Data
    p.add_argument("--drywall_root",  type=Path, required=True)
    p.add_argument("--cracks_root",   type=Path, required=True)
    p.add_argument("--train_splits",  nargs="+", default=["train"],
                   help="Splits to use for training (default: train)")
    p.add_argument("--val_splits",    nargs="+", default=["val"],
                   help="Splits to use for validation (default: val)")

    # Model
    p.add_argument("--model_id",      type=str, default=MODEL_ID)
    p.add_argument("--unfreeze_backbone", action="store_true",
                   help="Also fine-tune the CLIP backbone (uses more GPU memory)")
    p.add_argument("--resume",        type=Path, default=None,
                   help="Path to a checkpoint to resume from")

    # Training
    p.add_argument("--epochs",        type=int,   default=30)
    p.add_argument("--batch_size",    type=int,   default=8)
    p.add_argument("--lr",            type=float, default=1e-5)
    p.add_argument("--weight_decay",  type=float, default=0.01)
    p.add_argument("--alpha",         type=float, default=0.5,
                   help="BCE weight in combined_loss (Dice weight = 1-alpha)")
    p.add_argument("--grad_clip",     type=float, default=1.0)
    p.add_argument("--warmup_steps",  type=int,   default=100)
    p.add_argument("--num_workers",   type=int,   default=4)
    p.add_argument("--use_amp",       action="store_true",
                   help="Enable mixed-precision training (CUDA only)")

    # Output
    p.add_argument("--out_dir",       type=Path, default=Path("results/clipseg"))
    p.add_argument("--save_every",    type=int,  default=0,
                   help="Save a checkpoint every N epochs (0 = disabled)")
    p.add_argument("--seed",          type=int,  default=42)
    p.add_argument("--device",        type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")

    return p.parse_args()


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def freeze_backbone(model: CLIPSegForImageSegmentation) -> None:
    """Freeze the CLIP vision + text encoders; only train the decoder."""
    for name, param in model.named_parameters():
        if "decoder" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False


def log_trainable_params(model: CLIPSegForImageSegmentation) -> None:
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters — total: {total/1e6:.1f}M  trainable: {trainable/1e6:.1f}M")


def main() -> None:
    args = parse_args()
    set_seeds(args.seed)

    print("CLIPSeg fine-tuning — Drywall QA")
    print(f"  model   : {args.model_id}")
    print(f"  device  : {args.device}")
    print(f"  epochs  : {args.epochs}")
    print(f"  batch   : {args.batch_size}")
    print(f"  lr      : {args.lr}")
    print(f"  seed    : {args.seed}")
    print(f"  out_dir : {args.out_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nLoading {args.model_id}…")
    processor = CLIPSegProcessor.from_pretrained(args.model_id)
    model     = CLIPSegForImageSegmentation.from_pretrained(args.model_id)

    # if not args.unfreeze_backbone:
    #     freeze_backbone(model)
    # log_trainable_params(model)
    # LoRA Setup 
    print("\nApplying LoRA to CLIP backbone...")
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"], # Targets attention layers in CLIP
        modules_to_save=["decoder"],         # Keeps the segmentation decoder fully trainable
        lora_dropout=0.05,
        bias="none",
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()



    model.to(args.device)

    train_ds = DrywallQADataset(
        drywall_root = args.drywall_root,
        cracks_root  = args.cracks_root,
        splits       = args.train_splits,
        processor    = processor,
        augment      = True,
        eval_mode    = False,
    )
    print(train_ds.summary())

    val_ds = DrywallQADataset(
        drywall_root = args.drywall_root,
        cracks_root  = args.cracks_root,
        splits       = args.val_splits,
        processor    = processor,
        augment      = False,
        eval_mode    = True,       # always canonical prompts
    )
    print(val_ds.summary())

    sampler = train_ds.make_balanced_sampler()
    train_loader = DataLoader(
        train_ds,
        batch_size  = args.batch_size,
        sampler     = sampler,          # balanced class sampling
        num_workers = args.num_workers,
        pin_memory  = (args.device == "cuda"),
        drop_last   = True,
    )

    optimiser = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr           = args.lr,
        weight_decay = args.weight_decay,
    )

    total_steps   = len(train_loader) * args.epochs
    warmup_steps  = min(args.warmup_steps, total_steps)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / float(max(warmup_steps, 1))
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        # cosine decay to 10% of peak lr
        return max(0.1, 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lr_lambda)

    use_amp = args.use_amp and args.device.startswith("cuda")
    scaler  = torch.cuda.amp.GradScaler() if use_amp else None
    if use_amp:
        print("  Mixed-precision (AMP) enabled")

    start_epoch = 1
    if args.resume:
        ckpt        = load_checkpoint(args.resume, model, optimiser)
        start_epoch = ckpt["epoch"] + 1

    best_miou    = -1.0
    best_metrics: dict = {}
    log_rows: List[dict] = []

    ckpt_dir = args.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()

        train_loss = train_one_epoch(
            model, train_loader, optimiser, scheduler,
            args.device, args.alpha, args.grad_clip, scaler,
        )

        val_loss, per_class = validate(
            model, processor, val_ds,
            args.device, args.out_dir, epoch, args.alpha,
        )

        elapsed = time.perf_counter() - t0
        print_epoch_summary(epoch, args.epochs, train_loss, val_loss,
                            per_class, elapsed)

        row = {
            "epoch":      epoch,
            "train_loss": round(train_loss, 5),
            "val_loss":   round(val_loss,   5),
            "lr":         round(optimiser.param_groups[0]["lr"], 8),
        }
        for class_key, m in per_class.items():
            row[f"{class_key}_miou"] = round(m["miou"], 4)
            row[f"{class_key}_dice"] = round(m["dice"], 4)
        log_rows.append(row)

        miou = np.mean([v["miou"] for v in per_class.values()])
        if miou > best_miou:
            best_miou    = miou
            best_metrics = {"epoch": epoch, "overall_miou": round(float(miou), 4),
                            "per_class": per_class}
            save_checkpoint(model, optimiser, epoch,
                            best_metrics, ckpt_dir / "best.pt", args)
            print(f"  ✓ New best  mIoU={miou:.4f}  → saved to checkpoints/best.pt")

        if args.save_every > 0 and epoch % args.save_every == 0:
            save_checkpoint(model, optimiser, epoch,
                            {"per_class": per_class},
                            ckpt_dir / f"epoch_{epoch:03d}.pt", args)

    save_checkpoint(model, optimiser, args.epochs,
                    best_metrics, ckpt_dir / "last.pt", args)

    save_final_report(log_rows, best_metrics, args.out_dir)

    print("\n" + "═" * 55)
    print(f"Training complete.  Best val mIoU = {best_miou:.4f}")
    print(f"  Best checkpoint → {ckpt_dir / 'best.pt'}")
    print("═" * 55)


if __name__ == "__main__":
    main()
