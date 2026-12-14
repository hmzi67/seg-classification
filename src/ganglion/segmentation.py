"""Stage 1: train / evaluate the hybrid Mask2Former for ganglion-cell instance segmentation."""
import itertools
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from . import resume
from .config import SEG_CONFIG, get_device, seed_everything
from .data import build_loaders, build_processor
from .models import build_hybrid_m2f, load_checkpoint

BEST_CKPT = "best_m2f_swin_extended_f1.pth"


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def mask_iou(pred_mask, gt_mask):
    inter = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    return float(inter / union) if union > 0 else 0.0


def mask_dice(pred_mask, gt_mask):
    inter = np.logical_and(pred_mask, gt_mask).sum()
    denom = pred_mask.sum() + gt_mask.sum()
    return float(2 * inter / denom) if denom > 0 else 0.0


def evaluate_mask2former(model, loader, processor, device, score_thr=0.5):
    """Instance metrics with greedy GT-centric matching; TP when IoU >= 0.5."""
    model.eval()
    ious, dices = [], []
    tp = fp = fn = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc="Eval", leave=False):
            pv = batch["pixel_values"].to(device)
            out = model(pixel_values=pv, pixel_mask=batch["pixel_mask"].to(device))
            results = processor.post_process_instance_segmentation(
                out, target_sizes=[tuple(pv.shape[-2:])] * pv.shape[0], threshold=score_thr)

            for i, result in enumerate(results):
                gt_masks = batch["mask_labels"][i].numpy()
                if gt_masks.ndim == 2:
                    gt_masks = gt_masks[np.newaxis]
                pred_seg = result["segmentation"].cpu().numpy()
                pred_masks = [(pred_seg == s["id"]).astype(np.uint8) for s in result["segments_info"]]

                if len(gt_masks) == 0:
                    fp += len(pred_masks)
                    continue
                if not pred_masks:
                    fn += len(gt_masks)
                    continue

                matched = set()
                for gt_m in gt_masks:
                    best_iou, best_pi = 0.0, -1
                    for pi, pm in enumerate(pred_masks):
                        if pi not in matched and (iou := mask_iou(pm, gt_m)) > best_iou:
                            best_iou, best_pi = iou, pi
                    if best_iou >= 0.5:
                        tp += 1
                        matched.add(best_pi)
                        ious.append(best_iou)
                        dices.append(mask_dice(pred_masks[best_pi], gt_m))
                    else:
                        fn += 1
                fp += len(pred_masks) - len(matched)

    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {
        "iou": float(np.mean(ious)) if ious else 0.0,
        "dice": float(np.mean(dices)) if dices else 0.0,
        "precision": prec,
        "recall": rec,
        "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
    }


def validation_loss(model, loader, device):
    """Mask2Former loss (no aux term) on a held-out loader."""
    model.eval()
    total = 0.0
    with torch.no_grad():
        for batch in loader:
            total += model(pixel_values=batch["pixel_values"].to(device),
                           pixel_mask=batch["pixel_mask"].to(device),
                           mask_labels=[m.to(device) for m in batch["mask_labels"]],
                           class_labels=[c.to(device) for c in batch["class_labels"]]).loss.item()
    return total / len(loader)


def plot_curves(history, num_epochs, path):
    """Train vs validation: loss (every epoch), Dice and F1 (eval epochs)."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    for ax, title, keys, epochs in (
            (axes[0], "Loss", ("train_m2f_loss", "val_loss"), range(1, num_epochs + 1)),
            (axes[1], "Dice", ("train_dice", "val_dice"), history["eval_epochs"]),
            (axes[2], "F1", ("train_f1", "val_f1"), history["eval_epochs"])):
        for key, label in zip(keys, ("train", "validation")):
            if history[key]:  # a run resumed from an older resume.pt has only the later epochs
                ax.plot(list(epochs)[-len(history[key]):], history[key], label=label)
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def print_metrics(metrics, split="Validation"):
    print(f"\n{'=' * 45}\n  {split} Results\n{'=' * 45}")
    for k in ("iou", "dice", "precision", "recall", "f1"):
        print(f"  {k.capitalize():<10}: {metrics[k]:.4f}")
    print("=" * 45)


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------
def build_aux_targets(mask_labels_list, target_hw):
    """Union of instance masks, max-pooled to the aux head's resolution -> (B, 1, h, w)."""
    h, w = target_hw
    targets = []
    for masks in mask_labels_list:
        if masks.numel() == 0:
            targets.append(torch.zeros(1, h, w, device=masks.device))
            continue
        union = masks.amax(dim=0, keepdim=True).unsqueeze(0)
        targets.append(F.adaptive_max_pool2d(union, output_size=(h, w)).squeeze(0))
    return torch.stack(targets, dim=0)


def _new_swin_modules(plm):
    return [plm.encoder.stage5_blocks, plm.encoder.stage6_blocks,
            plm.encoder.patch_merge_5, plm.encoder.patch_merge_6, plm.aux_head]


def build_optimizer(model, cfg):
    """Main optimizer. Stages 5-6 + aux head are excluded: they get their own optimizer."""
    plm = model.model.pixel_level_module
    new_swin = [p for m in _new_swin_modules(plm) for p in m.parameters()]
    fusion = list(plm.fusions.parameters())
    resnet = list(plm.resnet.parameters())
    fpn = list(plm.decoder.parameters())
    orig_swin = list(plm.encoder.encoder_original.parameters())
    excluded = {id(p) for group in (new_swin, fusion, resnet, fpn, orig_swin) for p in group}
    other = [p for p in model.parameters() if id(p) not in excluded and p.requires_grad]
    return torch.optim.AdamW([
        {"params": other, "lr": cfg["lr"]},
        {"params": fusion, "lr": cfg["lr_fusion"]},
        {"params": resnet, "lr": cfg["lr_resnet"]},
        {"params": fpn, "lr": cfg["lr_backbone"]},
        {"params": orig_swin, "lr": cfg["lr_backbone"]},
    ], weight_decay=cfg["weight_decay"])


def build_swin_new_optimizer_and_scheduler(plm, cfg, epoch):
    """AdamW + linear warmup then cosine, for stages 5-6 + aux head."""
    params = [p for m in _new_swin_modules(plm) for p in m.parameters()]
    opt = torch.optim.AdamW(params, lr=cfg["lr_swin_new"], weight_decay=cfg["weight_decay"])
    remaining = cfg["num_epochs"] - epoch
    warmup_epochs = max(1, min(cfg["swin_new_warmup_epochs"], remaining - 1))
    cosine_epochs = max(1, remaining - warmup_epochs)
    sched = torch.optim.lr_scheduler.SequentialLR(opt, schedulers=[
        torch.optim.lr_scheduler.LinearLR(
            opt, start_factor=cfg["lr_swin_new_warmup_start"] / cfg["lr_swin_new"],
            end_factor=1.0, total_iters=warmup_epochs),
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cosine_epochs, eta_min=1e-6),
    ], milestones=[warmup_epochs])
    print(f"  Stages 5-6 optimizer: {warmup_epochs}-epoch warmup, then cosine over {cosine_epochs}.")
    return opt, sched


def set_trainable(module, flag, label=None):
    for p in module.parameters():
        p.requires_grad = flag
    if label:
        print(f"  🔓 Unfrozen: {label} ({sum(p.numel() for p in module.parameters()):,} params)")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def train_segmentation(split_root, out_dir, cfg=None, num_workers=2):
    cfg = {**SEG_CONFIG, **(cfg or {})}
    seed_everything(42)
    device = get_device()
    print(f"Using device: {device}")
    os.makedirs(out_dir, exist_ok=True)
    state = resume.load(out_dir, cfg["num_epochs"])
    if state is None and os.path.exists(os.path.join(out_dir, BEST_CKPT)):
        os.remove(os.path.join(out_dir, BEST_CKPT))  # never hand a previous run's weights on

    processor = build_processor()
    train_loader, val_loader, test_loader = build_loaders(
        split_root, processor, cfg["batch_size"], num_workers)

    model = build_hybrid_m2f(resnet_pretrained=True, use_resnet=cfg["use_resnet"],
                             gated_fusion=cfg["gated_fusion"]).to(device)
    plm = model.model.pixel_level_module
    # Pretrained Swin 1-4 and the new stages 5-6 + aux head start frozen.
    set_trainable(plm.encoder.encoder_original, False)
    for m in _new_swin_modules(plm):
        set_trainable(m, False)

    def cosine(opt, epoch):
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=cfg["num_epochs"] - epoch, eta_min=1e-6)

    optimizer = build_optimizer(model, cfg)
    scheduler = cosine(optimizer, 0)
    swin_new_opt = swin_new_sched = None

    best_loss, best_val_f1 = float("inf"), 0.0
    history = {"train_loss": [], "val_iou": [], "val_dice": [], "val_f1": [],
               "val_precision": [], "val_recall": [],
               "train_m2f_loss": [], "val_loss": [], "train_dice": [], "train_f1": [], "eval_epochs": []}

    start = 0
    if state is not None:
        # Replay the unfreezing done in epochs 0..epoch, rebuild the optimizers for that phase, load their state.
        done = state["epoch"]
        model.load_state_dict(state["model"])
        if done >= cfg["unfreeze_resnet_epoch"]:
            set_trainable(plm.resnet.layer3, True)
            set_trainable(plm.resnet.layer4, True)
        if done >= cfg["unfreeze_swin_new_epoch"]:
            for m in _new_swin_modules(plm):
                set_trainable(m, True)
            swin_new_opt, swin_new_sched = build_swin_new_optimizer_and_scheduler(
                plm, cfg, cfg["unfreeze_swin_new_epoch"])
            swin_new_opt.load_state_dict(state["swin_new_opt"])
            swin_new_sched.load_state_dict(state["swin_new_sched"])
        if done >= cfg["unfreeze_fpn_epoch"]:
            set_trainable(plm.decoder, True)
        if done >= cfg["unfreeze_swin_stage4_epoch"]:
            set_trainable(plm.encoder.encoder_original, True)
        optimizer = build_optimizer(model, cfg)
        scheduler = cosine(optimizer, 0)  # T_max/last_epoch come back from the saved state
        scheduler.load_state_dict(state["scheduler"])
        optimizer.load_state_dict(state["optimizer"])  # after the scheduler: restores the current lrs
        best_loss, best_val_f1, start = state["best_loss"], state["best_val_f1"], done + 1
        history.update(state["history"])
        if not history["eval_epochs"]:  # older resume.pt: recover the epochs already evaluated
            history["eval_epochs"] = [e for e in range(1, start + 1) if e == 1 or e % cfg["eval_every"] == 0]
        del state

    for epoch in range(start, cfg["num_epochs"]):
        # Progressive unfreezing. ResNet and the FPN decoder are trainable from epoch 0
        # (as in the notebook), so their "unfreeze" steps only rebuild the optimizer.
        if epoch == cfg["unfreeze_resnet_epoch"]:
            set_trainable(plm.resnet.layer3, True, "ResNet layer3")
            set_trainable(plm.resnet.layer4, True, "ResNet layer4")
            optimizer = build_optimizer(model, cfg)
            scheduler = cosine(optimizer, epoch)
        if epoch == cfg["unfreeze_swin_new_epoch"]:
            for m, label in zip(_new_swin_modules(plm), ("Swin stage 5 blocks", "Swin stage 6 blocks",
                                                          "Patch merge 5", "Patch merge 6", "Aux head")):
                set_trainable(m, True, label)
            swin_new_opt, swin_new_sched = build_swin_new_optimizer_and_scheduler(plm, cfg, epoch)
        if epoch == cfg["unfreeze_fpn_epoch"]:
            set_trainable(plm.decoder, True, "FPN decoder")
            optimizer = build_optimizer(model, cfg)
            scheduler = cosine(optimizer, epoch)
        if epoch == cfg["unfreeze_swin_stage4_epoch"]:
            set_trainable(plm.encoder.encoder_original, True, "Original Swin stages 1-4")
            optimizer = build_optimizer(model, cfg)
            scheduler = cosine(optimizer, epoch)

        model.train()
        epoch_loss = epoch_m2f = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1:3d}/{cfg['num_epochs']}"):
            ml = [m.to(device) for m in batch["mask_labels"]]
            outputs = model(pixel_values=batch["pixel_values"].to(device),
                            pixel_mask=batch["pixel_mask"].to(device),
                            mask_labels=ml, class_labels=[c.to(device) for c in batch["class_labels"]])
            loss = outputs.loss
            epoch_m2f += loss.item()
            if swin_new_opt is not None:  # aux loss is on once stages 5-6 are unfrozen
                aux_logits = plm._last_aux_logits
                loss = loss + cfg["aux_loss_weight"] * F.binary_cross_entropy_with_logits(
                    aux_logits, build_aux_targets(ml, aux_logits.shape[-2:]))

            optimizer.zero_grad()
            if swin_new_opt is not None:
                swin_new_opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()
            if swin_new_opt is not None:
                swin_new_opt.step()
            epoch_loss += loss.item()

        scheduler.step()
        if swin_new_sched is not None:
            swin_new_sched.step()

        avg_loss = epoch_loss / len(train_loader)
        history["train_loss"].append(avg_loss)
        history["train_m2f_loss"].append(epoch_m2f / len(train_loader))
        history["val_loss"].append(validation_loss(model, val_loader, device))
        print(f"Epoch {epoch + 1:3d} | train_loss={avg_loss:.4f} | val_loss={history['val_loss'][-1]:.4f}")

        if (epoch + 1) % cfg["eval_every"] == 0 or epoch == 0:
            val_m = evaluate_mask2former(model, val_loader, processor, device, cfg["score_thr"])
            print_metrics(val_m, split=f"Validation (epoch {epoch + 1})")
            for k in ("iou", "dice", "f1", "precision", "recall"):
                history[f"val_{k}"].append(val_m[k])
            # Capped at val size: the whole train set would be ~6x the val pass on every eval epoch.
            train_m = evaluate_mask2former(model, itertools.islice(train_loader, len(val_loader)),
                                           processor, device, cfg["score_thr"])
            history["train_dice"].append(train_m["dice"])
            history["train_f1"].append(train_m["f1"])
            history["eval_epochs"].append(epoch + 1)
            if val_m["f1"] > best_val_f1:
                best_val_f1 = val_m["f1"]
                torch.save(model.state_dict(), os.path.join(out_dir, BEST_CKPT))
                print(f"  ⭐ New best val F1: {best_val_f1:.4f} -> checkpoint saved.")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), os.path.join(out_dir, "best_m2f_swin_extended_loss.pth"))

        if (epoch + 1) % cfg["resume_every"] == 0 and epoch + 1 < cfg["num_epochs"]:
            resume.save(out_dir, {
                "num_epochs": cfg["num_epochs"], "epoch": epoch, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "swin_new_opt": swin_new_opt.state_dict() if swin_new_opt else None,
                "swin_new_sched": swin_new_sched.state_dict() if swin_new_sched else None,
                "best_loss": best_loss, "best_val_f1": best_val_f1, "history": history})

    torch.save(model.state_dict(), os.path.join(out_dir, "final_m2f_swin_extended.pth"))
    with open(os.path.join(out_dir, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)
    plot_curves(history, cfg["num_epochs"], os.path.join(out_dir, "training_curves.png"))
    print(f"\n✅ Training complete. Best train loss {best_loss:.4f} | best val F1 {best_val_f1:.4f}")

    # Held-out test on the best-F1 checkpoint.
    best_ckpt = os.path.join(out_dir, BEST_CKPT)
    if os.path.exists(best_ckpt):
        load_checkpoint(model, best_ckpt)
    else:
        print("⚠ best-F1 checkpoint not found (val F1 never > 0) — using final weights.")
        best_ckpt = os.path.join(out_dir, "final_m2f_swin_extended.pth")
    test_metrics = evaluate_mask2former(model, test_loader, processor, device, cfg["score_thr"])
    print_metrics(test_metrics, split="TEST (held-out)")
    with open(os.path.join(out_dir, "test_metrics.json"), "w") as f:
        json.dump(test_metrics, f, indent=2)
    resume.clear(out_dir)
    return best_ckpt
