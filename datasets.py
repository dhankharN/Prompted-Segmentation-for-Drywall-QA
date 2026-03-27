

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from pycocotools import mask as coco_mask_utils
from torch.utils.data import Dataset, WeightedRandomSampler
from transformers import CLIPSegProcessor


PROMPTS: Dict[str, List[str]] = {
    "crack": [
        "segment crack",
        "segment wall crack",
        "crack in wall",
        "fracture on wall",
        "segment surface crack",
        "wall damage crack",
        "concrete crack",
    ],
    "taping": [
        "segment taping area",
        "segment joint tape",
        "segment drywall seam",
        "drywall tape joint",
        "segment wall seam",
        "joint tape on drywall",
        "drywall joint area",
    ],
}

# Human-readable canonical prompts used in filenames and metric tables
CANONICAL: Dict[str, str] = {
    "crack":  PROMPTS["crack"][0],   # "segment crack"
    "taping": PROMPTS["taping"][0],  # "segment taping area"
}

# CLIPSeg native output size
CLIPSEG_SIZE = 352


def load_coco_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def build_gt_mask(annotations: List[dict], height: int, width: int) -> np.ndarray:
    """Union all annotation polygons/RLEs into a single H×W uint8 mask {0,255}."""
    canvas = np.zeros((height, width), dtype=np.uint8)
    for ann in annotations:
        seg = ann.get("segmentation")
        if not seg:
            continue
        if isinstance(seg, dict):                        # RLE
            rle = seg
            if isinstance(rle.get("counts"), list):
                rle = coco_mask_utils.frPyObjects(rle, height, width)
            m = coco_mask_utils.decode(rle)
        elif isinstance(seg, list):                      # polygon(s)
            rles = coco_mask_utils.frPyObjects(seg, height, width)
            m    = coco_mask_utils.decode(rles)
            if m.ndim == 3:
                m = m.max(axis=2)
        else:
            continue
        canvas = np.maximum(canvas, (m > 0).astype(np.uint8))
    return (canvas * 255).astype(np.uint8)


def _load_split(root: Path, split: str, class_key: str) -> List[dict]:
    """
    Load all valid (image_path, gt_mask_array, class_key) records for one split.
    Returns a list of dicts; masks are stored as uint8 numpy arrays {0,255}.
    """
    actual_split = "valid" if split == "val" else split
    ann_path = root / actual_split / "_annotations.coco.json"
    if not ann_path.exists():
        print(f"  [skip] {ann_path} not found")
        return []

    coco       = load_coco_json(ann_path)
    id_to_info = {img["id"]: img for img in coco["images"]}
    id_to_anns: Dict[int, list] = {}
    for ann in coco["annotations"]:
        id_to_anns.setdefault(ann["image_id"], []).append(ann)

    records: List[dict] = []
    img_dir = root / actual_split

    for img_id, info in id_to_info.items():
        img_path = img_dir / info["file_name"]
        if not img_path.exists():
            hits = list(img_dir.rglob(info["file_name"]))
            if not hits:
                continue
            img_path = hits[0]

        anns    = id_to_anns.get(img_id, [])
        h, w    = info["height"], info["width"]
        gt_mask = build_gt_mask(anns, h, w)

        if gt_mask.max() == 0:          # no annotation — skip
            continue

        records.append({
            "image_id":  img_id,
            "image_path": img_path,
            "gt_mask":   gt_mask,       # H×W uint8
            "class_key": class_key,
        })

    return records


def _augment(
    image: Image.Image,
    mask:  Image.Image,
    hflip_p:  float = 0.5,
    vflip_p:  float = 0.2,
    rot_deg:  float = 15.0,
    crop_scale: Tuple[float,float] = (0.8, 1.0),
    jitter_p: float = 0.5,
) -> Tuple[Image.Image, Image.Image]:
    """
    Apply identical spatial transforms to both image and mask.
    Colour jitter is image-only (doesn't affect binary mask).
    """
    W, H = image.size

    if random.random() < hflip_p:
        image = TF.hflip(image)
        mask  = TF.hflip(mask)

    if random.random() < vflip_p:
        image = TF.vflip(image)
        mask  = TF.vflip(mask)

    angle = random.uniform(-rot_deg, rot_deg)
    image = TF.rotate(image, angle, interpolation=TF.InterpolationMode.BILINEAR,
                      fill=0)
    mask  = TF.rotate(mask,  angle, interpolation=TF.InterpolationMode.NEAREST,
                      fill=0)

    scale = random.uniform(*crop_scale)
    cw, ch = int(W * scale), int(H * scale)
    # ensure crop fits
    cw, ch = min(cw, W), min(ch, H)
    left   = random.randint(0, W - cw)
    top    = random.randint(0, H - ch)
    image  = TF.crop(image, top, left, ch, cw)
    mask   = TF.crop(mask,  top, left, ch, cw)
    image  = TF.resize(image, (H, W), interpolation=TF.InterpolationMode.BILINEAR,
                       antialias=True)
    mask   = TF.resize(mask,  (H, W), interpolation=TF.InterpolationMode.NEAREST)

    if random.random() < jitter_p:
        image = TF.adjust_brightness(image, 1 + random.uniform(-0.3, 0.3))
        image = TF.adjust_contrast(  image, 1 + random.uniform(-0.3, 0.3))
        image = TF.adjust_saturation(image, 1 + random.uniform(-0.2, 0.2))

    return image, mask


class DrywallQADataset(Dataset):
    """
    Unified dataset for CLIPSeg fine-tuning on both drywall-join and crack data.

    Parameters
    ----------
    drywall_root : Path
        Root of the Drywall-Join-Detect.v2i.coco dataset.
    cracks_root : Path
        Root of the cracks-3ii36 dataset.
    splits : list[str]
        Which splits to load, e.g. ["train"] or ["val", "test"].
    processor : CLIPSegProcessor
        HuggingFace processor; handles image normalisation + text tokenisation.
    augment : bool
        Whether to apply spatial + colour augmentations.
    eval_mode : bool
        If True, always use the canonical (index-0) prompt.
        If False (training), sample a prompt uniformly at random.
    mask_size : int
        Target size for resized GT masks (matches CLIPSeg output, default 352).
    """

    def __init__(
        self,
        drywall_root: Path,
        cracks_root:  Path,
        splits:       List[str],
        processor:    CLIPSegProcessor,
        augment:      bool = False,
        eval_mode:    bool = False,
        mask_size:    int  = CLIPSEG_SIZE,
    ):
        self.processor  = processor
        self.augment    = augment
        self.eval_mode  = eval_mode
        self.mask_size  = mask_size

        self.records: List[dict] = []

        print(f"\nLoading DrywallQADataset  splits={splits}  augment={augment}")

        for split in splits:
            r = _load_split(drywall_root, split, "taping")
            print(f"  drywall/{split}: {len(r)} samples")
            self.records += r

        for split in splits:
            r = _load_split(cracks_root, split, "crack")
            print(f"  cracks/{split}:  {len(r)} samples")
            self.records += r

        print(f"  Total: {len(self.records)} samples")

        # Pre-compute per-class counts for WeightedRandomSampler
        self._class_counts = {
            "crack":  sum(1 for r in self.records if r["class_key"] == "crack"),
            "taping": sum(1 for r in self.records if r["class_key"] == "taping"),
        }


    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec       = self.records[idx]
        class_key = rec["class_key"]

        if self.eval_mode:
            prompt = PROMPTS[class_key][0]       # always canonical
        else:
            prompt = random.choice(PROMPTS[class_key])

        image    = Image.open(rec["image_path"]).convert("RGB")
        gt_pil   = Image.fromarray(rec["gt_mask"])   # H×W uint8

        orig_W, orig_H = image.size

        if self.augment:
            image, gt_pil = _augment(image, gt_pil)

        #   Returns pixel_values (3×352×352), input_ids, attention_mask
        encoding = self.processor(
            text   = [prompt],
            images = [image],
            return_tensors = "pt",
            padding = "max_length",
            truncation = True,
        )

        # Remove the leading batch dimension added by the processor
        pixel_values   = encoding["pixel_values"].squeeze(0)      # 3×352×352
        input_ids      = encoding["input_ids"].squeeze(0)         # (seq_len,)
        attention_mask = encoding["attention_mask"].squeeze(0)    # (seq_len,)

        gt_resized = gt_pil.resize(
            (self.mask_size, self.mask_size),
            resample=Image.NEAREST,
        )
        gt_tensor = torch.from_numpy(
            np.array(gt_resized, dtype=np.float32)
        ) / 255.0    # float32 in [0,1]

        return {
            "pixel_values":   pixel_values,    # float32 (3, 352, 352)
            "input_ids":      input_ids,        # int64  (seq_len,)
            "attention_mask": attention_mask,   # int64  (seq_len,)
            "gt_mask":        gt_tensor,        # float32 (352, 352)
            "orig_size":      (orig_H, orig_W),
            "image_id":       rec["image_id"],
            "class_key":      class_key,
            "prompt":         prompt,
            "image_path":     str(rec["image_path"]),
        }


    def make_balanced_sampler(self) -> WeightedRandomSampler:
        """
        Return a WeightedRandomSampler that gives each class equal expected
        frequency per batch, regardless of dataset size imbalance.
        """
        n_crack  = self._class_counts["crack"]
        n_taping = self._class_counts["taping"]
        w_crack  = 1.0 / n_crack  if n_crack  > 0 else 0.0
        w_taping = 1.0 / n_taping if n_taping > 0 else 0.0

        weights = [
            w_crack if r["class_key"] == "crack" else w_taping
            for r in self.records
        ]
        return WeightedRandomSampler(
            weights     = weights,
            num_samples = len(weights),
            replacement = True,
        )


    def summary(self) -> str:
        lines = ["DrywallQADataset summary:"]
        for k, v in self._class_counts.items():
            prompts = PROMPTS[k]
            lines.append(
                f"  {k:<8} {v:>5} samples  "
                f"canonical='{prompts[0]}'  variants={len(prompts)}"
            )
        lines.append(f"  total   {len(self.records):>5} samples")
        return "\n".join(lines)
