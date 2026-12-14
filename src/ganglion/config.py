"""Hyper-parameters and constants, copied from the two Kaggle notebooks."""
import random

import numpy as np
import torch

M2F_MODEL_NAME = "facebook/mask2former-swin-small-coco-instance"

# YOLO class-id sets per image -> disease label. Images matching neither are skipped.
DISEASED_COMBOS = [{3}, {1}, {0, 3}]
NON_DISEASED_COMBOS = [{2}, {4}]

CATEGORY_ID_TO_LABEL = {1: 0}
ID2LABEL = {0: "ganglion_cell"}
LABEL2ID = {"ganglion_cell": 0}

SEG_CONFIG = {
    "batch_size": 2,
    "num_epochs": 100,
    "lr": 1e-4,
    "lr_backbone": 1e-5,
    "lr_resnet": 5e-5,
    "lr_fusion": 1e-4,
    "lr_swin_new": 1e-4,               # target LR for new Swin stages 5-6, reached after warmup
    "lr_swin_new_warmup_start": 1e-6,  # LR right when stages 5-6 unfreeze
    "swin_new_warmup_epochs": 5,
    "weight_decay": 1e-4,
    "grad_clip": 0.1,
    "unfreeze_resnet_epoch": 10,
    "unfreeze_swin_new_epoch": 12,     # new Swin stages 5-6 + aux head
    "unfreeze_fpn_epoch": 20,
    "unfreeze_swin_stage4_epoch": 35,  # pretrained Swin stages 1-4
    "aux_loss_weight": 0.2,
    "score_thr": 0.5,
    "eval_every": 5,
    "resume_every": 5,  # epochs between resume.pt saves (see resume.py)
    # Architecture switches (the ablation turns them off). Both train stages must agree.
    "use_resnet": True,
    "gated_fusion": True,
}

CLS_CONFIG = {
    "batch_size": 2,
    "num_epochs": 100,
    "warmup_epochs": 5,
    "lr_head": 3e-4,      # cls_head + DeepStagePool
    "lr_fusion": 1e-4,    # ScaleFusion gates
    "lr_stages56": 5e-6,  # Swin stages 5-6
    "lr_fpn": 2e-6,       # FPN decoder + transformer module
    "lr_backbone": 1e-6,  # ResNet + Swin stages 1-4
    "weight_decay": 1e-4,
    "seg_loss_w": 0.05,
    "grad_clip": 1.0,
    "label_smoothing": 0.1,
    "resume_every": 5,
    "use_resnet": True,
    "gated_fusion": True,
    "cls_branches": ("fpn", "deep5", "deep6"),
}


def get_device() -> torch.device:
    if torch.cuda.is_available():
        # TF32 matmuls: big speedup on Ampere+ GPUs (A10G/L4/L40S/A100/H100); no effect on T4.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return torch.device("cuda")
    return torch.device("cpu")


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
