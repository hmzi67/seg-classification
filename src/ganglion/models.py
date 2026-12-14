"""Hybrid Mask2Former (6-stage Swin + ResNet-50 + ScaleFusion) and the disease classifier.

Attribute names and nesting are kept identical to the Kaggle notebooks so their
saved checkpoints (best_m2f_swin_extended_f1.pth, best_hybrid_classifier.pth) load as-is.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from transformers import Mask2FormerForUniversalSegmentation
from transformers.models.mask2former.modeling_mask2former import Mask2FormerPixelLevelModuleOutput

from .config import ID2LABEL, LABEL2ID, M2F_MODEL_NAME


# ---------------------------------------------------------------------------
# Extended Swin (stages 5-6)
# ---------------------------------------------------------------------------
class PatchMergingExtended(nn.Module):
    """2x2 patch merge: (B, in_dim, H, W) -> (B, out_dim, H/2, W/2)."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.norm = nn.LayerNorm(in_dim * 4)
        self.linear = nn.Linear(in_dim * 4, out_dim, bias=False)

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.reshape(B, C, H // 2, 2, W // 2, 2).permute(0, 2, 4, 1, 3, 5).contiguous()
        x = self.linear(self.norm(x.reshape(B, (H // 2) * (W // 2), C * 4)))
        return x.reshape(B, H // 2, W // 2, self.out_dim).permute(0, 3, 1, 2).contiguous()


class WindowAttentionExtended(nn.Module):
    """Window multi-head self-attention on (B, H, W, C)."""

    def __init__(self, dim, window_size=7, num_heads=8, qkv_bias=True,
                 attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, H, W, C = x.shape
        ws = self.window_size
        nW = (H // ws) * (W // ws)
        x_win = (x.reshape(B, H // ws, ws, W // ws, ws, C)
                 .permute(0, 1, 3, 2, 4, 5).contiguous().reshape(B * nW, ws * ws, C))

        qkv = self.qkv(x_win).reshape(B * nW, ws * ws, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        attn = self.attn_drop(((q @ k.transpose(-2, -1)) * self.head_dim ** -0.5).softmax(dim=-1))

        x_attn = (attn @ v).transpose(1, 2).contiguous().reshape(B * nW, ws * ws, C)
        x_attn = self.proj_drop(self.proj(x_attn))
        return (x_attn.reshape(B, H // ws, W // ws, ws, ws, C)
                .permute(0, 1, 3, 2, 4, 5).contiguous().reshape(B, H, W, C))


class SwinTransformerBlockExtended(nn.Module):
    """Window-MHSA (optional cyclic shift) + MLP on (B, C, H, W)."""

    def __init__(self, dim, num_heads, window_size=7, shift_size=0, mlp_ratio=4.0,
                 qkv_bias=True, attn_drop=0.0, proj_drop=0.0, drop_path=0.0):
        super().__init__()
        self.shift_size = shift_size
        self.window_size = window_size
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttentionExtended(dim, window_size=window_size, num_heads=num_heads,
                                            qkv_bias=qkv_bias, attn_drop=attn_drop,
                                            proj_drop=proj_drop)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x):
        B, C, H, W = x.shape
        s = self.shift_size
        x_t = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
        if s > 0:
            x_t = torch.roll(x_t.reshape(B, H, W, C), shifts=(-s, -s), dims=(1, 2)).reshape(B, H * W, C)

        attn_out = self.attn(self.norm1(x_t).reshape(B, H, W, C)).reshape(B, H * W, C)
        if s > 0:
            attn_out = torch.roll(attn_out.reshape(B, H, W, C), shifts=(s, s), dims=(1, 2)).reshape(B, H * W, C)

        x_t = x_t + attn_out
        x_t = x_t + self.mlp(self.norm2(x_t))
        return x_t.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()


class SwinEncoderExtended(nn.Module):
    """Pretrained Swin stages 1-4 + new stages 5-6.

    Channels [96, 192, 384, 768, 1536, 3072] at strides [4, 8, 16, 32, 64, 128].
    """

    def __init__(self, original_swin_encoder, config=None):
        super().__init__()
        self.encoder_original = original_swin_encoder
        self.config = config
        self.patch_merge_5 = PatchMergingExtended(768, 1536)
        self.stage5_blocks = nn.ModuleList([
            SwinTransformerBlockExtended(dim=1536, num_heads=24, window_size=4,
                                         shift_size=0 if i % 2 == 0 else 2)
            for i in range(2)])
        self.patch_merge_6 = PatchMergingExtended(1536, 3072)
        self.stage6_blocks = nn.ModuleList([
            SwinTransformerBlockExtended(dim=3072, num_heads=48, window_size=4, shift_size=0)
            for _ in range(2)])

    def forward(self, x, output_hidden_states=False):
        feature_maps = list(self.encoder_original(x, output_hidden_states=True).feature_maps)
        x5 = self.patch_merge_5(feature_maps[-1])
        for blk in self.stage5_blocks:
            x5 = blk(x5)
        feature_maps.append(x5)
        x6 = self.patch_merge_6(x5)
        for blk in self.stage6_blocks:
            x6 = blk(x6)
        feature_maps.append(x6)
        return type("SwinOutput", (), {"feature_maps": feature_maps})()


# ---------------------------------------------------------------------------
# ResNet branch + fusion
# ---------------------------------------------------------------------------
class ResNetMultiScaleEncoderExtended(nn.Module):
    """ResNet-50 giving 4 feature maps: [256, 512, 1024, 2048] channels."""

    def __init__(self, pretrained=True):
        super().__init__()
        base = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = (
            base.layer1, base.layer2, base.layer3, base.layer4)

    def forward(self, x):
        r1 = self.layer1(self.stem(x))
        r2 = self.layer2(r1)
        r3 = self.layer3(r2)
        return [r1, r2, r3, self.layer4(r3)]


class ScaleFusion(nn.Module):
    """Gated fusion: alpha * Swin + (1 - alpha) * proj(ResNet)."""

    def __init__(self, swin_ch: int, resnet_ch: int):
        super().__init__()
        self.gated = True  # False (ablation): fixed alpha = 0.5; the gate stays built but unused
        gn = min(32, swin_ch // 4)
        self.resnet_proj = nn.Sequential(
            nn.Conv2d(resnet_ch, swin_ch, 1, bias=False), nn.GroupNorm(gn, swin_ch), nn.GELU())
        self.gate = nn.Sequential(
            nn.Conv2d(swin_ch * 2, swin_ch, 3, padding=1, bias=False), nn.GroupNorm(gn, swin_ch),
            nn.GELU(), nn.Conv2d(swin_ch, 1, 1), nn.Sigmoid())

    def forward(self, swin_feat, resnet_feat):
        if resnet_feat.shape[-2:] != swin_feat.shape[-2:]:
            resnet_feat = F.interpolate(resnet_feat, size=swin_feat.shape[-2:],
                                        mode="bilinear", align_corners=False)
        r_proj = self.resnet_proj(resnet_feat)
        alpha = self.gate(torch.cat([swin_feat, r_proj], dim=1)) if self.gated else 0.5
        return alpha * swin_feat + (1 - alpha) * r_proj


class HybridPixelLevelModuleWithExtendedSwin(nn.Module):
    """6-stage Swin + 4-stage ResNet, fused on stages 1-4, original FPN decoder.

    The FPN decoder only takes the 4 fused maps, so stages 5-6 never reach the
    Mask2Former loss. `aux_head` (stage 6 -> coarse cell-presence map) gives them
    a gradient path during segmentation training; the classifier pools them directly.
    """

    SWIN_CHANNELS = [96, 192, 384, 768, 1536, 3072]
    RESNET_CHANNELS = [256, 512, 1024, 2048]

    def __init__(self, original_pixel_level_module, resnet_pretrained=True,
                 use_resnet=True, gated_fusion=True):
        super().__init__()
        # Ablation flags only skip computation: every module (and state-dict key) is still built,
        # so checkpoints stay interchangeable. A mismatched flag therefore does NOT error on load.
        self.use_resnet = use_resnet
        self.encoder = SwinEncoderExtended(original_pixel_level_module.encoder, None)
        self.decoder = original_pixel_level_module.decoder
        self.resnet = ResNetMultiScaleEncoderExtended(pretrained=resnet_pretrained)
        self.fusions = nn.ModuleList([ScaleFusion(s, r) for s, r in
                                      zip(self.SWIN_CHANNELS[:4], self.RESNET_CHANNELS)])
        self.aux_head = nn.Sequential(
            nn.Conv2d(self.SWIN_CHANNELS[-1], 256, 3, padding=1), nn.GroupNorm(32, 256),
            nn.GELU(), nn.Conv2d(256, 1, 1))
        for f in self.fusions:
            f.gated = gated_fusion
        self._last_aux_logits = None  # read by the segmentation training loop

    def forward(self, pixel_values, output_hidden_states=False):
        swin_feats = self.encoder(pixel_values, output_hidden_states=True).feature_maps
        if self.use_resnet:
            fused_4 = [f(sf, rf) for f, sf, rf in
                       zip(self.fusions, swin_feats[:4], self.resnet(pixel_values))]
        else:
            fused_4 = list(swin_feats[:4])
        decoder_out = self.decoder(fused_4, output_hidden_states=output_hidden_states)
        self._last_aux_logits = self.aux_head(swin_feats[-1])
        return Mask2FormerPixelLevelModuleOutput(
            encoder_last_hidden_state=swin_feats[-1],
            encoder_hidden_states=tuple(swin_feats),
            decoder_last_hidden_state=decoder_out.mask_features,
            decoder_hidden_states=decoder_out.multi_scale_features,
        )


def build_hybrid_m2f(resnet_pretrained=True, pretrained=True, use_resnet=True, gated_fusion=True):
    """Mask2Former (COCO swin-small) with the hybrid pixel-level module injected.

    pretrained=False builds random weights from the config only (used by tests).
    """
    kw = dict(id2label=ID2LABEL, label2id=LABEL2ID)
    if pretrained:
        m2f = Mask2FormerForUniversalSegmentation.from_pretrained(
            M2F_MODEL_NAME, ignore_mismatched_sizes=True, **kw)
    else:
        from transformers import Mask2FormerConfig
        m2f = Mask2FormerForUniversalSegmentation(Mask2FormerConfig.from_pretrained(M2F_MODEL_NAME, **kw))
    m2f.model.pixel_level_module = HybridPixelLevelModuleWithExtendedSwin(
        m2f.model.pixel_level_module, resnet_pretrained=resnet_pretrained,
        use_resnet=use_resnet, gated_fusion=gated_fusion)
    print(f"Hybrid Mask2Former (6-stage Swin) built: {sum(p.numel() for p in m2f.parameters()):,} params")
    return m2f


def load_checkpoint(model, path, strict=True):
    state = torch.load(path, map_location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=strict)
    if missing:
        print(f"  ⚠ Missing keys ({len(missing)}): {missing[:5]}")
    if unexpected:
        print(f"  ⚠ Unexpected keys ({len(unexpected)}): {unexpected[:5]}")
    print(f"✓ Loaded {path}")
    return missing, unexpected


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------
class DeepStagePool(nn.Module):
    """GAP -> Linear + GELU for one deep Swin stage."""

    def __init__(self, in_channels: int, proj_dim: int = 128):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_channels, proj_dim), nn.GELU())

    def forward(self, feat):
        return self.proj(feat.mean(dim=(-2, -1)))


class HybridMask2FormerClassifier(nn.Module):
    """Diseased vs non-diseased from three pooled branches:
    FPN mask features (256) + Swin stage 5 (proj 128) + Swin stage 6 (proj 128).
    The whole segmentation model is fine-tuned too (low LRs, see get_param_groups),
    with its Mask2Former loss kept as a small auxiliary term.
    """

    def __init__(self, m2f_backbone, proj_dim: int = 128, num_classes: int = 2,
                 branches=("fpn", "deep5", "deep6")):
        super().__init__()
        self.branches = tuple(branches)  # ablation: pooled branches kept in the head's input
        self.m2f = m2f_backbone
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.deep5_pool = DeepStagePool(1536, proj_dim)
        self.deep6_pool = DeepStagePool(3072, proj_dim)
        self.cls_head = nn.Sequential(
            nn.Flatten(), nn.Linear(256 * ("fpn" in self.branches) + proj_dim * ("deep5" in self.branches)
                      + proj_dim * ("deep6" in self.branches), 256), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, pixel_values, pixel_mask=None, mask_labels=None, class_labels=None):
        outputs = self.m2f(pixel_values=pixel_values, pixel_mask=pixel_mask,
                           mask_labels=mask_labels, class_labels=class_labels,
                           output_hidden_states=True)
        feats = {
            "fpn": lambda: self.pool(outputs.pixel_decoder_last_hidden_state).flatten(1),
            "deep5": lambda: self.deep5_pool(outputs.encoder_hidden_states[4]),
            "deep6": lambda: self.deep6_pool(outputs.encoder_hidden_states[5]),
        }
        cls_logits = self.cls_head(torch.cat([feats[b]() for b in ("fpn", "deep5", "deep6")
                                              if b in self.branches], dim=1))
        return cls_logits, (outputs.loss if mask_labels is not None else None)

    def get_param_groups(self, cfg):
        """Every parameter trains; LR reflects how generic each part is."""
        plm = self.m2f.model.pixel_level_module
        head = [*self.cls_head.parameters(), *self.deep5_pool.parameters(), *self.deep6_pool.parameters()]
        fusion = list(plm.fusions.parameters())
        stages56 = [*plm.encoder.stage5_blocks.parameters(), *plm.encoder.stage6_blocks.parameters(),
                    *plm.encoder.patch_merge_5.parameters(), *plm.encoder.patch_merge_6.parameters(),
                    *plm.aux_head.parameters()]
        fpn = [*plm.decoder.parameters(), *self.m2f.model.transformer_module.parameters()]
        backbone = [*plm.encoder.encoder_original.parameters(), *plm.resnet.parameters()]
        assigned = {id(p) for group in (head, fusion, stages56, fpn, backbone) for p in group}
        other = [p for p in self.parameters() if id(p) not in assigned]
        return [
            {"params": head, "lr": cfg["lr_head"], "name": "head"},
            {"params": fusion, "lr": cfg["lr_fusion"], "name": "fusion"},
            {"params": stages56, "lr": cfg["lr_stages56"], "name": "stages56"},
            {"params": fpn, "lr": cfg["lr_fpn"], "name": "fpn"},
            {"params": backbone, "lr": cfg["lr_backbone"], "name": "backbone"},
            {"params": other, "lr": cfg["lr_head"], "name": "other"},
        ]
