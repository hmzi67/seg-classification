import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from ganglion.data import prepare_splits


def make_synthetic(root, n=20, size=512):
    """n square images with one YOLO-polygon cell each; half diseased ({3}), half not ({2})."""
    img_dir, lbl_dir = os.path.join(root, "images"), os.path.join(root, "labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)
    rng = np.random.default_rng(0)
    for i in range(n):
        Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8)).save(
            os.path.join(img_dir, f"img{i:02d}.png"))
        cls = 3 if i % 2 else 2
        with open(os.path.join(lbl_dir, f"img{i:02d}.txt"), "w") as f:
            f.write(f"{cls} 0.25 0.25 0.5 0.25 0.5 0.5 0.25 0.5\n")
    # filtered out: unknown class combo, and a label without an image
    with open(os.path.join(lbl_dir, "skip_combo.txt"), "w") as f:
        f.write("0 0.1 0.1 0.2 0.1 0.2 0.2\n")
    Image.new("RGB", (size, size)).save(os.path.join(img_dir, "skip_combo.png"))
    with open(os.path.join(lbl_dir, "no_image.txt"), "w") as f:
        f.write("3 0.1 0.1 0.2 0.1 0.2 0.2\n")
    return img_dir, lbl_dir


def test_split_and_coco(tmp_path):
    img_dir, lbl_dir = make_synthetic(tmp_path / "raw")
    out = tmp_path / "splits"
    prepare_splits(img_dir, lbl_dir, str(out))

    counts = {}
    for split in ("train", "val", "test"):
        coco = json.loads((out / f"seg_instances_{split}.json").read_text())
        counts[split] = len(coco["images"])
        assert {im["disease_label"] for im in coco["images"]} == {0, 1}  # stratified
        ann = coco["annotations"][0]
        assert ann["bbox"] == [128.0, 128.0, 128.0, 128.0]  # normalised -> pixels
    assert sum(counts.values()) == 20


def test_model_forward_and_checkpoint_keys():
    from ganglion.models import HybridMask2FormerClassifier, build_hybrid_m2f

    m2f = build_hybrid_m2f(resnet_pretrained=False, pretrained=False)
    keys = m2f.state_dict().keys()
    # Parameter paths the Kaggle checkpoints were saved with.
    for k in ("model.pixel_level_module.encoder.encoder_original.embeddings.patch_embeddings.projection.weight",
              "model.pixel_level_module.encoder.stage6_blocks.1.attn.qkv.weight",
              "model.pixel_level_module.resnet.layer4.2.conv3.weight",
              "model.pixel_level_module.fusions.3.gate.0.weight",
              "model.pixel_level_module.aux_head.3.weight",
              "class_predictor.weight"):
        assert k in keys, k

    clf = HybridMask2FormerClassifier(m2f)
    mask = torch.zeros(1, 512, 512)
    mask[0, 100:200, 100:200] = 1
    logits, seg_loss = clf(torch.randn(1, 3, 512, 512), torch.ones(1, 512, 512, dtype=torch.long),
                           [mask], [torch.tensor([0])])
    assert logits.shape == (1, 2)
    assert torch.isfinite(seg_loss)
    assert m2f.model.pixel_level_module._last_aux_logits.shape == (1, 1, 4, 4)


def test_ablation_flags_forward():
    from ganglion.models import HybridMask2FormerClassifier, build_hybrid_m2f

    mask = torch.zeros(1, 512, 512)
    mask[0, 100:200, 100:200] = 1
    for arch, branches in [({"use_resnet": False}, ("fpn", "deep5", "deep6")),
                           ({"gated_fusion": False}, ("fpn", "deep5", "deep6")),
                           ({}, ("fpn",)), ({}, ("deep5", "deep6"))]:
        m2f = build_hybrid_m2f(resnet_pretrained=False, pretrained=False, **arch)
        clf = HybridMask2FormerClassifier(m2f, branches=branches)
        logits, seg_loss = clf(torch.randn(1, 3, 512, 512), torch.ones(1, 512, 512, dtype=torch.long),
                               [mask], [torch.tensor([0])])
        assert logits.shape == (1, 2) and torch.isfinite(seg_loss), (arch, branches)


def test_ablation_orchestration(tmp_path, monkeypatch):
    from ganglion import ablation

    calls = []

    def fake_seg(splits, out, cfg, nw):
        calls.append(("seg", out, cfg))
        os.makedirs(out, exist_ok=True)
        open(os.path.join(out, "final_m2f_swin_extended.pth"), "w").close()  # best-F1 fallback path
        json.dump({"f1": 0.5, "iou": 0.6, "dice": 0.7}, open(os.path.join(out, "test_metrics.json"), "w"))

    def fake_cls(splits, ckpt, out, cfg, nw):
        calls.append(("cls", out, cfg, ckpt))
        os.makedirs(out, exist_ok=True)
        json.dump({"accuracy": 0.8, "macro avg": {"f1-score": 0.75}},  # no auc_roc: must tolerate
                  open(os.path.join(out, "test_metrics.json"), "w"))

    monkeypatch.setattr(ablation, "train_segmentation", fake_seg)
    monkeypatch.setattr(ablation, "train_classifier", fake_cls)
    out = str(tmp_path)
    rows = ablation.run_ablation("splits", out, {"num_epochs": 20}, only=["no_resnet", "cls_fpn_only"])

    segs = [c for c in calls if c[0] == "seg"]
    assert [os.path.basename(os.path.dirname(c[1])) for c in segs] == ["full", "no_resnet"]  # full first, reused
    assert segs[1][2]["use_resnet"] is False and segs[1][2]["unfreeze_swin_new_epoch"] == 2  # scaled 12 -> 2
    cls = {os.path.basename(os.path.dirname(c[1])): c for c in calls if c[0] == "cls"}
    assert cls["no_resnet"][2]["use_resnet"] is False              # arch read back for the cls stage
    assert cls["cls_fpn_only"][2].get("use_resnet", True) is True
    assert cls["cls_fpn_only"][3].endswith(os.path.join("full", "seg", "final_m2f_swin_extended.pth"))
    assert {r["variant"] for r in rows} == {"full", "no_resnet", "cls_fpn_only"}
    assert rows[0]["cls_auc"] is None and rows[0]["cls_macro_f1"] == 0.75

    calls.clear()  # resume: everything finished -> nothing retrained
    ablation.run_ablation("splits", out, {"num_epochs": 20}, only=["no_resnet", "cls_fpn_only"])
    assert calls == []
    with pytest.raises(SystemExit):  # changed epochs vs saved variant.json
        ablation.run_ablation("splits", out, {"num_epochs": 30}, only=["no_resnet"])


def _ns(**children):
    m = torch.nn.Module()
    for name, child in children.items():
        m.add_module(name, child)
    return m


class TinySeg(torch.nn.Module):
    """Same submodule names the training loop touches, a few dozen weights instead of 422M."""

    def __init__(self):
        super().__init__()
        lin = lambda: torch.nn.Linear(2, 2)
        encoder = _ns(encoder_original=lin(), stage5_blocks=lin(), stage6_blocks=lin(),
                      patch_merge_5=lin(), patch_merge_6=lin())
        self.model = _ns(pixel_level_module=_ns(
            encoder=encoder, resnet=_ns(layer3=lin(), layer4=lin()), fusions=lin(), decoder=lin(),
            aux_head=torch.nn.Conv2d(1, 1, 1)), head=lin())

    def forward(self, pixel_values, pixel_mask=None, mask_labels=None, class_labels=None):
        plm = self.model.pixel_level_module
        plm._last_aux_logits = plm.aux_head(pixel_values)
        return SimpleNamespace(loss=sum(p.pow(2).sum() for p in self.parameters()))


class TinyCls(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(16, 2)

    def forward(self, pixel_values, pixel_mask=None, mask_labels=None, class_labels=None):
        return self.fc(pixel_values.flatten(1)), None

    def get_param_groups(self, cfg):
        return [{"params": list(self.parameters()), "lr": cfg["lr_head"]}]


BATCH = {"pixel_values": torch.ones(1, 1, 4, 4), "pixel_mask": torch.ones(1, 4, 4, dtype=torch.long),
         "mask_labels": [torch.ones(1, 8, 8)], "class_labels": [torch.tensor([0])],
         "disease_labels": torch.tensor([1])}


def _interrupting(fn, calls):
    def wrapper(*a, **k):
        calls["n"] += 1
        if calls["n"] == calls["boom_at"]:
            raise KeyboardInterrupt("simulated stop")
        return fn(*a, **k)
    return wrapper


def test_segmentation_resume(tmp_path, monkeypatch, capsys):
    """Interrupt after the unfreeze milestones, resume from resume.pt, finish the remaining epochs."""
    from ganglion import resume, segmentation

    monkeypatch.setattr(segmentation, "build_processor", lambda: None)
    monkeypatch.setattr(segmentation, "build_loaders", lambda *a, **k: ([BATCH], [BATCH], [BATCH]))
    monkeypatch.setattr(segmentation, "build_hybrid_m2f", lambda **kw: TinySeg())
    calls = {"n": 0, "boom_at": 7}  # eval runs twice per epoch (val, then train)
    scores = {"iou": 0.5, "dice": 0.5, "precision": 0.5, "recall": 0.5}
    monkeypatch.setattr(segmentation, "evaluate_mask2former",
                        _interrupting(lambda *a, **k: {**scores, "f1": 0.1 * calls["n"]}, calls))
    cfg = {"num_epochs": 4, "eval_every": 1, "resume_every": 3, "unfreeze_resnet_epoch": 1,
           "unfreeze_swin_new_epoch": 1, "unfreeze_fpn_epoch": 2, "unfreeze_swin_stage4_epoch": 3,
           "swin_new_warmup_epochs": 1}
    out = str(tmp_path / "seg")
    with pytest.raises(KeyboardInterrupt):
        segmentation.train_segmentation("splits", out, cfg)
    assert os.path.exists(os.path.join(out, resume.NAME))  # saved after epoch index 2

    calls["boom_at"] = -1
    segmentation.train_segmentation("splits", out, cfg)
    assert "Resuming" in capsys.readouterr().out
    assert not os.path.exists(os.path.join(out, resume.NAME))  # cleared once the stage ends
    h = json.load(open(os.path.join(out, "training_history.json")))
    assert all(len(h[k]) == 4 for k in ("train_loss", "train_m2f_loss", "val_loss", "train_dice", "val_dice"))
    assert os.path.exists(os.path.join(out, "training_curves.png"))


def test_classifier_resume(tmp_path, monkeypatch, capsys):
    from ganglion import classification, resume

    real_load = classification.load_checkpoint
    monkeypatch.setattr(classification, "build_processor", lambda: None)
    monkeypatch.setattr(classification, "build_loaders", lambda *a, **k: ([BATCH], [BATCH], [BATCH]))
    monkeypatch.setattr(classification, "build_hybrid_m2f", lambda **kw: None)
    monkeypatch.setattr(classification, "HybridMask2FormerClassifier", lambda m2f, **kw: TinyCls())
    monkeypatch.setattr(classification, "load_checkpoint",
                        lambda m, p, strict=True: ([], []) if p.endswith("seg.pth") else real_load(m, p, strict))
    calls = {"n": 0, "boom_at": 3}
    monkeypatch.setattr(classification, "predict", _interrupting(classification.predict, calls))
    seg_ckpt = tmp_path / "seg.pth"
    seg_ckpt.write_text("")
    out = str(tmp_path / "cls")
    cfg = {"num_epochs": 4, "resume_every": 2, "warmup_epochs": 1}
    with pytest.raises(KeyboardInterrupt):
        classification.train_classifier("splits", str(seg_ckpt), out, cfg)
    assert os.path.exists(os.path.join(out, resume.NAME))  # saved after epoch index 1

    calls["boom_at"] = -1
    classification.train_classifier("splits", str(seg_ckpt), out, cfg)
    assert "Resuming" in capsys.readouterr().out
    assert not os.path.exists(os.path.join(out, resume.NAME))
    h = json.load(open(os.path.join(out, "training_history.json")))
    assert all(len(h[k]) == 4 for k in ("train_ce", "val_loss", "train_acc", "val_acc"))
