import json
import os

import numpy as np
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
