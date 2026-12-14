"""Stage 2: fine-tune the trained segmentation model into a diseased / non-diseased classifier."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report, confusion_matrix,
                             f1_score, roc_auc_score)
from tqdm import tqdm

from . import resume
from .config import CLS_CONFIG, get_device, seed_everything
from .data import build_loaders, build_processor
from .models import HybridMask2FormerClassifier, build_hybrid_m2f, load_checkpoint

BEST_CKPT = "best_hybrid_classifier.pth"
CLASS_NAMES = ["non_diseased", "diseased"]


def predict(model, loader, device):
    """-> (true labels, predicted labels, P(diseased))."""
    model.eval()
    y_true, y_pred, y_prob = [], [], []
    with torch.no_grad():
        for batch in loader:
            logits, _ = model(batch["pixel_values"].to(device), batch["pixel_mask"].to(device))
            probs = torch.softmax(logits, dim=1).cpu()
            y_pred += probs.argmax(dim=1).tolist()
            y_prob += probs[:, 1].tolist()
            y_true += batch["disease_labels"].tolist()
    return y_true, y_pred, y_prob


def train_classifier(split_root, seg_ckpt, out_dir, cfg=None, num_workers=2):
    cfg = {**CLS_CONFIG, **(cfg or {})}
    seed_everything(42)
    device = get_device()
    print(f"Using device: {device}")
    os.makedirs(out_dir, exist_ok=True)
    if not os.path.exists(seg_ckpt):
        raise SystemExit(f"Segmentation checkpoint not found: {seg_ckpt}")

    processor = build_processor()
    train_loader, val_loader, test_loader = build_loaders(
        split_root, processor, cfg["batch_size"], num_workers)

    # ResNet weights come from the checkpoint, so skip the ImageNet download.
    m2f = build_hybrid_m2f(resnet_pretrained=False, use_resnet=cfg["use_resnet"],
                           gated_fusion=cfg["gated_fusion"])
    missing, _ = load_checkpoint(m2f, seg_ckpt, strict=False)  # tolerate HF-internal key drift only
    if any(k.startswith("model.pixel_level_module.") for k in missing):
        # ResNet was built without ImageNet weights, so these must come from the checkpoint.
        raise SystemExit(f"{seg_ckpt} is not a hybrid segmentation checkpoint (pixel-level keys missing).")
    model = HybridMask2FormerClassifier(m2f, num_classes=2, branches=cfg["cls_branches"]).to(device)
    model.requires_grad_(True)

    optimizer = torch.optim.AdamW(model.get_param_groups(cfg), weight_decay=cfg["weight_decay"])
    warmup = min(cfg["warmup_epochs"], max(1, cfg["num_epochs"] - 1))
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[
        torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup),
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, cfg["num_epochs"] - warmup), eta_min=1e-7),
    ], milestones=[warmup])
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])

    best_acc, best_f1 = 0.0, 0.0
    history = {"loss": [], "val_acc": [], "val_f1": [], "train_ce": [], "train_acc": [], "val_loss": []}
    start = 0
    if (state := resume.load(out_dir, cfg["num_epochs"])) is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        best_acc, best_f1, start = state["best_acc"], state["best_f1"], state["epoch"] + 1
        history.update(state["history"])
        del state
    for epoch in range(start, cfg["num_epochs"]):
        model.train()
        epoch_loss = epoch_ce = 0.0
        correct = seen = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{cfg['num_epochs']}", leave=False):
            logits, seg_loss = model(batch["pixel_values"].to(device), batch["pixel_mask"].to(device),
                                     [m.to(device) for m in batch["mask_labels"]],
                                     [c.to(device) for c in batch["class_labels"]])
            labels = batch["disease_labels"].to(device)
            loss = criterion(logits, labels)
            epoch_ce += loss.item()
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += len(labels)
            if seg_loss is not None:
                loss = loss + cfg["seg_loss_w"] * seg_loss
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()

        y_true, y_pred, y_prob = predict(model, val_loader, device)
        # softmax(log p) == p, so log-probabilities stand in for the logits predict() does not return.
        p = torch.tensor(y_prob).clamp(1e-7, 1 - 1e-7)
        val_loss = criterion(torch.stack([1 - p, p], dim=1).log(), torch.tensor(y_true)).item()
        history["val_loss"].append(val_loss)
        history["train_ce"].append(epoch_ce / len(train_loader))  # same quantity as val_loss
        history["train_acc"].append(correct / seen)  # on the augmented, balanced train set
        acc = sum(p == t for p, t in zip(y_pred, y_true)) / len(y_true)
        f1 = f1_score(y_true, y_pred, average="macro")
        avg_loss = epoch_loss / len(train_loader)
        history["loss"].append(avg_loss)
        history["val_acc"].append(acc)
        history["val_f1"].append(f1)
        print(f"Epoch {epoch + 1:3d} | loss={avg_loss:.4f} | lr={optimizer.param_groups[0]['lr']:.2e} "
              f"| train_acc={correct / seen:.4f} | val_loss={val_loss:.4f} | val_acc={acc:.4f} | val_f1={f1:.4f}")

        if acc > best_acc or (acc == best_acc and f1 > best_f1) or epoch == 0:
            best_acc, best_f1 = acc, f1
            torch.save(model.state_dict(), os.path.join(out_dir, BEST_CKPT))
            print(f"  ✅ Saved best -> acc={best_acc:.4f} f1={best_f1:.4f}")
        if (epoch + 1) % cfg["resume_every"] == 0 and epoch + 1 < cfg["num_epochs"]:
            resume.save(out_dir, {"num_epochs": cfg["num_epochs"], "epoch": epoch, "model": model.state_dict(),
                                  "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                                  "best_acc": best_acc, "best_f1": best_f1, "history": history})

    with open(os.path.join(out_dir, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"\n✅ Training complete. Best val acc {best_acc:.4f} | macro F1 {best_f1:.4f}")

    # Held-out test on the best checkpoint (same architecture, so strict load).
    load_checkpoint(model, os.path.join(out_dir, BEST_CKPT), strict=True)
    y_true, y_pred, y_prob = predict(model, test_loader, device)
    print("\n" + "=" * 60 + "\nTEST SET RESULTS\n" + "=" * 60)
    print(classification_report(y_true, y_pred, labels=[0, 1], target_names=CLASS_NAMES, zero_division=0))
    report = classification_report(y_true, y_pred, labels=[0, 1], target_names=CLASS_NAMES,
                                   zero_division=0, output_dict=True)
    try:
        report["auc_roc"] = roc_auc_score(y_true, y_prob)
        print(f"AUC-ROC: {report['auc_roc']:.4f}")
    except ValueError as e:  # only one class present in y_true
        print(f"AUC-ROC: could not compute ({e})")
    with open(os.path.join(out_dir, "test_metrics.json"), "w") as f:
        json.dump(report, f, indent=2)
    resume.clear(out_dir)

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred, labels=[0, 1]),
                           display_labels=CLASS_NAMES).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion Matrix — Test Set (Hybrid M2F, extended Swin)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrix_hybrid.png"), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, keys, title in ((axes[0], ("train_ce", "val_loss"), "Loss"),
                            (axes[1], ("train_acc", "val_acc"), "Accuracy")):
        for key, label in zip(keys, ("train", "validation")):
            n = cfg["num_epochs"]
            ax.plot(range(n - len(history[key]) + 1, n + 1), history[key], label=label)
        ax.set_title(title)
    for a in axes:
        a.set_xlabel("Epoch")
        a.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "training_curves_hybrid.png"), dpi=150)
    plt.close(fig)
    print(f"✅ Saved plots and metrics to {out_dir}")
