"""Ablation study: retrain with one component switched off, tabulate test metrics.

Each variant lives in <out>/<name>/ (variant.json, seg/, cls/). A stage whose test_metrics.json
exists is skipped, so an interrupted run resumes. Variants that only change the classifier reuse
the `full` segmentation checkpoint. Single seed (42): differences of a few points on a small test
split are noise, so don't over-read them.
"""
import csv
import json
import os

from .classification import train_classifier
from .config import CLS_CONFIG, SEG_CONFIG
from .segmentation import BEST_CKPT, train_segmentation

BASE = "full"
# arch: flags applied to BOTH stages (a seg checkpoint must be paired with the same arch);
# seg / cls: config overrides for that stage only.
VARIANTS = {
    BASE: {},
    "no_resnet": {"arch": {"use_resnet": False}},
    "no_gate": {"arch": {"gated_fusion": False}},
    # The decoder ignores Swin stages 5-6, so with aux weight 0 they stay at random init:
    # this row measures "untrained deep features", not only "no aux head".
    "no_aux_loss": {"seg": {"aux_loss_weight": 0.0}},
    "cls_fpn_only": {"cls": {"cls_branches": ("fpn",)}},
    "cls_deep_only": {"cls": {"cls_branches": ("deep5", "deep6")}},
    "cls_no_seg_loss": {"cls": {"seg_loss_w": 0.0}},
}
COLUMNS = ["variant", "seg_f1", "seg_iou", "seg_dice", "cls_acc", "cls_macro_f1", "cls_auc"]


def _scaled(cfg, epochs):
    """Shorter runs: scale the absolute unfreeze/warmup/eval epochs, or later stages never switch on."""
    r = epochs / cfg["num_epochs"]
    out = {"num_epochs": epochs}
    for k, v in cfg.items():
        if k.startswith("unfreeze_") or k in ("warmup_epochs", "swin_new_warmup_epochs", "eval_every"):
            out[k] = min(max(1, round(v * r)), max(1, epochs - 1))
    return out


def _read(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _owns_seg(name, spec):
    return name == BASE or bool(spec["arch"] or spec["seg"])


def _seg_ckpt(seg_dir):
    for f in (BEST_CKPT, "final_m2f_swin_extended.pth"):  # train_segmentation falls back to final
        if os.path.exists(os.path.join(seg_dir, f)):
            return os.path.join(seg_dir, f)
    raise SystemExit(f"No segmentation checkpoint in {seg_dir}")


def _spec(v, overrides):
    spec = {"overrides": overrides, **{k: v.get(k, {}) for k in ("arch", "seg", "cls")}}
    return json.loads(json.dumps(spec))  # tuples -> lists, so it compares equal to the file


def run_variant(name, splits, out, overrides, num_workers):
    v = VARIANTS[name]
    vdir = os.path.join(out, name)
    os.makedirs(vdir, exist_ok=True)
    spec = _spec(v, overrides)
    spec_path = os.path.join(vdir, "variant.json")
    old = _read(spec_path)
    if old is not None and old != spec:
        raise SystemExit(f"{spec_path} differs from the requested variant/epochs; delete {vdir} to rerun.")
    with open(spec_path, "w") as f:
        json.dump(spec, f, indent=2)

    epochs = overrides.get("num_epochs")
    seg_cfg = {**(_scaled(SEG_CONFIG, epochs) if epochs else {}), **overrides}
    cls_cfg = {**(_scaled(CLS_CONFIG, epochs) if epochs else {}), **overrides}

    owner = name if _owns_seg(name, spec) else BASE
    seg_dir = os.path.join(out, owner, "seg")
    if owner == name and _read(os.path.join(seg_dir, "test_metrics.json")) is None:
        train_segmentation(splits, seg_dir, {**seg_cfg, **spec["arch"], **v.get("seg", {})}, num_workers)
    # Take arch from the variant.json of the run that produced the checkpoint, never rebuild it.
    arch = _read(os.path.join(out, owner, "variant.json"))["arch"]

    cls_dir = os.path.join(vdir, "cls")
    if _read(os.path.join(cls_dir, "test_metrics.json")) is None:
        train_classifier(splits, _seg_ckpt(seg_dir), cls_dir,
                         {**cls_cfg, **arch, **v.get("cls", {})}, num_workers)


def collect(out, names):
    rows = []
    for name in names:
        spec = _read(os.path.join(out, name, "variant.json"))
        owner = name if _owns_seg(name, spec) else BASE
        seg = _read(os.path.join(out, owner, "seg", "test_metrics.json")) or {}
        cls = _read(os.path.join(out, name, "cls", "test_metrics.json")) or {}
        rows.append({
            "variant": name, "seg_f1": seg.get("f1"), "seg_iou": seg.get("iou"),
            "seg_dice": seg.get("dice"), "cls_acc": cls.get("accuracy"),
            "cls_macro_f1": cls.get("macro avg", {}).get("f1-score"), "cls_auc": cls.get("auc_roc"),
        })
    return rows


def _fmt(x):
    return "" if x is None else f"{x:.4f}" if isinstance(x, float) else str(x)


def run_ablation(splits, out, overrides=None, num_workers=2, only=None):
    overrides = overrides or {}
    only = only or list(VARIANTS)
    unknown = [n for n in only if n not in VARIANTS]
    if unknown:
        raise SystemExit(f"Unknown variants {unknown}; choose from {list(VARIANTS)}")
    names = [n for n in VARIANTS if n in only or n == BASE]  # baseline first: others reuse its seg ckpt
    for name in names:
        print(f"\n{'#' * 60}\n# ablation: {name}\n{'#' * 60}")
        run_variant(name, splits, out, overrides, num_workers)

    rows = collect(out, names)
    with open(os.path.join(out, "ablation_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print("\n| " + " | ".join(COLUMNS) + " |\n|" + "---|" * len(COLUMNS))
    for r in rows:
        print("| " + " | ".join(_fmt(r[c]) for c in COLUMNS) + " |")
    return rows
