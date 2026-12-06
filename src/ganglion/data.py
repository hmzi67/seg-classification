"""Stratified splitting, YOLO-polygon -> COCO conversion, datasets and loaders."""
import json
import os
import shutil
from collections import defaultdict
from glob import glob

import albumentations as A
import numpy as np
import torch
from PIL import Image as PILImage
from PIL import ImageDraw
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import Mask2FormerImageProcessor

from .config import CATEGORY_ID_TO_LABEL, DISEASED_COMBOS, M2F_MODEL_NAME, NON_DISEASED_COMBOS

SPLITS = ("train", "val", "test")


# ---------------------------------------------------------------------------
# Step 0: stratified split  +  Step 1: COCO jsons
# ---------------------------------------------------------------------------
def collect_samples(image_dir, label_dir):
    """(base, img_path, lbl_path, disease_label) for every usable image."""
    samples = []
    for lbl_file in sorted(glob(os.path.join(label_dir, "*.txt"))):
        with open(lbl_file) as f:
            classes = set(int(l.split()[0]) for l in f if l.strip())
        if not classes:
            continue
        disease_label = 1 if classes in DISEASED_COMBOS else (
            0 if classes in NON_DISEASED_COMBOS else None)
        if disease_label is None:
            continue

        base = os.path.splitext(os.path.basename(lbl_file))[0]
        img_path = next((p for ext in (".jpg", ".jpeg", ".png")
                         if os.path.exists(p := os.path.join(image_dir, base + ext))), None)
        if img_path is None:
            continue
        samples.append((base, img_path, lbl_file, disease_label))
    return samples


def build_coco_json(split_root, split_name, meta):
    images_dir = os.path.join(split_root, split_name, "images")
    labels_dir = os.path.join(split_root, split_name, "labels")
    coco = {
        "images": [], "annotations": [],
        "categories": [{"id": 1, "name": "ganglion_cell", "supercategory": "cell"}],
    }
    ann_id = 1
    for img_id, record in enumerate(meta, 1):
        img_path = os.path.join(images_dir, record["img"])
        lbl_path = os.path.join(labels_dir, record["lbl"])
        if not os.path.exists(img_path) or not os.path.exists(lbl_path):
            continue

        iw, ih = PILImage.open(img_path).size
        coco["images"].append({
            "id": img_id, "file_name": record["img"],
            "width": iw, "height": ih, "disease_label": record["disease_label"],
        })

        with open(lbl_path) as f:
            lines = [l.strip().split() for l in f if l.strip()]
        for parts in lines:
            if len(parts) < 5:
                continue
            poly_norm = list(map(float, parts[1:]))
            poly_px = []
            for k in range(0, len(poly_norm), 2):
                poly_px.append(poly_norm[k] * iw)
                poly_px.append(poly_norm[k + 1] * ih)
            xs, ys = poly_px[0::2], poly_px[1::2]
            x_min, y_min = min(xs), min(ys)
            bw, bh = max(xs) - x_min, max(ys) - y_min
            coco["annotations"].append({
                "id": ann_id, "image_id": img_id, "category_id": 1,
                "segmentation": [poly_px], "bbox": [x_min, y_min, bw, bh],
                "area": bw * bh, "iscrowd": 0,
            })
            ann_id += 1

    out = os.path.join(split_root, f"seg_instances_{split_name}.json")
    with open(out, "w") as f:
        json.dump(coco, f, indent=2)
    print(f"✓ {split_name}: {len(coco['images'])} images, {len(coco['annotations'])} annotations")
    return out


def prepare_splits(image_dir, label_dir, split_root, seed=42):
    """70/15/15 stratified split (same seeds/ratios as the notebook), copied to split_root."""
    samples = collect_samples(image_dir, label_dir)
    print(f"Total samples: {len(samples)}")
    if not samples:
        raise SystemExit(f"No usable image/label pairs in {image_dir} / {label_dir}")

    train_val, test = train_test_split(samples, test_size=0.15,
                                       stratify=[s[3] for s in samples], random_state=seed)
    train, val = train_test_split(train_val, test_size=0.176,
                                  stratify=[s[3] for s in train_val], random_state=seed)
    print(f"Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")

    for split_name, split_list in zip(SPLITS, (train, val, test)):
        for _, img_path, lbl_path, _ in split_list:
            for subdir, src in (("images", img_path), ("labels", lbl_path)):
                dst = os.path.join(split_root, split_name, subdir)
                os.makedirs(dst, exist_ok=True)
                shutil.copy2(src, dst)
        meta = [{"base": s[0], "img": os.path.basename(s[1]),
                 "lbl": os.path.basename(s[2]), "disease_label": s[3]} for s in split_list]
        with open(os.path.join(split_root, f"{split_name}_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        build_coco_json(split_root, split_name, meta)


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
TRAIN_AUGMENTATION = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
])


def build_processor():
    # shortcut: stages 5-6 use 4x4 windows, so processed H and W must be multiples of 512
    # (square 512 tiles in the original data); other sizes crash in the window reshape.
    return Mask2FormerImageProcessor.from_pretrained(
        M2F_MODEL_NAME, do_resize=True,
        size={"shortest_edge": 512, "longest_edge": 1024}, do_normalize=True)


class Mask2FormerDataset(Dataset):
    def __init__(self, json_path, images_dir, processor):
        with open(json_path) as f:
            self.coco = json.load(f)
        self.images_dir = images_dir
        self.processor = processor
        self.img_to_anns = defaultdict(list)
        for ann in self.coco["annotations"]:
            self.img_to_anns[ann["image_id"]].append(ann)

    def __len__(self):
        return len(self.coco["images"])

    @staticmethod
    def _poly_to_mask(segmentation, height, width):
        mask = PILImage.new("L", (width, height), 0)
        draw = ImageDraw.Draw(mask)
        for poly in segmentation:
            coords = [(poly[i], poly[i + 1]) for i in range(0, len(poly), 2)]
            if len(coords) >= 3:
                draw.polygon(coords, fill=1)
        return np.array(mask, dtype=np.uint8)

    def _load_and_process(self, info, augment=False):
        img = PILImage.open(os.path.join(self.images_dir, info["file_name"])).convert("RGB")
        iw, ih = info["width"], info["height"]
        anns = self.img_to_anns[info["id"]]

        orig_masks = [self._poly_to_mask(a["segmentation"], ih, iw) for a in anns]
        cat_ids = [int(CATEGORY_ID_TO_LABEL.get(a["category_id"], 0)) for a in anns]

        if augment:
            img_np = np.array(img)
            masks_np = (np.stack(orig_masks, axis=-1) if orig_masks
                        else np.zeros((ih, iw, 1), dtype=np.uint8))
            result = TRAIN_AUGMENTATION(image=img_np, mask=masks_np)
            img = PILImage.fromarray(result["image"])
            if orig_masks:
                orig_masks = [result["mask"][:, :, i] for i in range(result["mask"].shape[2])]

        inputs = self.processor(images=[img], return_tensors="pt")
        _, _, proc_h, proc_w = inputs["pixel_values"].shape
        if proc_h % 512 or proc_w % 512:
            raise ValueError(f"{info['file_name']}: processed size {proc_h}x{proc_w} is not a multiple "
                             "of 512 (needed by Swin stages 5-6); use square 512-multiple tiles.")

        mask_list = []
        for orig_mask in orig_masks:
            mask_pil = PILImage.fromarray(orig_mask * 255).resize(
                (proc_w, proc_h), resample=PILImage.NEAREST)
            mask_list.append((np.array(mask_pil) > 127).astype(np.float32))

        if mask_list:
            mask_labels = torch.as_tensor(np.stack(mask_list, 0), dtype=torch.float32)
            class_labels = torch.tensor(cat_ids, dtype=torch.long)
        else:
            mask_labels = torch.zeros((0, proc_h, proc_w), dtype=torch.float32)
            class_labels = torch.zeros((0,), dtype=torch.long)

        return {
            "pixel_values": inputs["pixel_values"].squeeze(0),
            "pixel_mask": inputs["pixel_mask"].squeeze(0),
            "mask_labels": mask_labels,
            "class_labels": class_labels,
            "disease_label": torch.tensor(info["disease_label"], dtype=torch.long),
            "image_id": info["id"],
        }

    def __getitem__(self, idx):
        return self._load_and_process(self.coco["images"][idx], augment=False)


class BalancedMask2FormerDataset(Mask2FormerDataset):
    """Oversamples non-diseased images (augmented) up to the diseased count."""

    def __init__(self, json_path, images_dir, processor):
        super().__init__(json_path, images_dir, processor)
        imgs = self.coco["images"]
        diseased_idx = [i for i, im in enumerate(imgs) if im["disease_label"] == 1]
        non_diseased_idx = [i for i, im in enumerate(imgs) if im["disease_label"] == 0]
        if not diseased_idx or not non_diseased_idx:
            raise ValueError("Training split needs both diseased and non-diseased images.")
        n_extra = max(0, len(diseased_idx) - len(non_diseased_idx))
        print(f"[BalancedDataset] Diseased: {len(diseased_idx)} | "
              f"Non-diseased: {len(non_diseased_idx)} | Extra augmented copies: {n_extra}")
        self.index_map = (
            [(i, True) for i in diseased_idx]
            + [(i, True) for i in non_diseased_idx]
            + [(non_diseased_idx[i % len(non_diseased_idx)], True) for i in range(n_extra)]
        )
        np.random.default_rng(42).shuffle(self.index_map)
        print(f"[BalancedDataset] Total samples: {len(self.index_map)}")

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        img_idx, augment = self.index_map[idx]
        return self._load_and_process(self.coco["images"][img_idx], augment=augment)


def m2f_collate_fn(batch):
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "pixel_mask": torch.stack([b["pixel_mask"] for b in batch]),
        "mask_labels": [b["mask_labels"] for b in batch],
        "class_labels": [b["class_labels"] for b in batch],
        "disease_labels": torch.stack([b["disease_label"] for b in batch]),
    }


def build_loaders(split_root, processor, batch_size, num_workers=2):
    """Balanced+augmented train loader, plain val/test loaders."""
    def ds(cls, split):
        return cls(os.path.join(split_root, f"seg_instances_{split}.json"),
                   os.path.join(split_root, split, "images"), processor)

    kw = dict(batch_size=batch_size, collate_fn=m2f_collate_fn,
              num_workers=num_workers, pin_memory=torch.cuda.is_available())
    return (DataLoader(ds(BalancedMask2FormerDataset, "train"), shuffle=True, **kw),
            DataLoader(ds(Mask2FormerDataset, "val"), shuffle=False, **kw),
            DataLoader(ds(Mask2FormerDataset, "test"), shuffle=False, **kw))
