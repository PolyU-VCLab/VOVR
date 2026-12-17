"""
Unified optical flow estimation wrapper for GMFlow, RAFT and UniMatch.

All networks share the same high-level interface:
  - Input:  two images [B, 3, H, W] in [0, 255]
  - Output: optical flow  [B, 2, H, W] at full resolution
  - Warp:   backward warp via F.grid_sample
"""

import sys
import os
import json
from abc import ABC, abstractmethod

import torch
import torch.nn as nn
import torch.nn.functional as F

GROUPED_FLOW_CONDITION_FORMAT = "grouped_normalized_positioned_v1"


# ---------------------------------------------------------------------------
# Utility: backward warp (shared by all estimators)
# ---------------------------------------------------------------------------

def coords_grid(b, h, w, device):
    """Pixel coordinate grid [B, 2, H, W]."""
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    grid = torch.stack([xx, yy], dim=0)          # [2, H, W]
    return grid.unsqueeze(0).repeat(b, 1, 1, 1)  # [B, 2, H, W]


def backward_warp(img, flow, padding_mode="zeros"):
    """
    Warp *img* according to *flow* (backward warp).

    Args:
        img:  [B, C, H, W]
        flow: [B, 2, H, W]  – displacement field (dx, dy)
    Returns:
        warped: [B, C, H, W]
    """
    b, _, h, w = img.shape
    grid = coords_grid(b, h, w, device=flow.device) + flow   # [B, 2, H, W]

    # normalise to [-1, 1] for grid_sample
    grid_x = 2.0 * grid[:, 0] / (w - 1) - 1.0
    grid_y = 2.0 * grid[:, 1] / (h - 1) - 1.0
    grid_norm = torch.stack([grid_x, grid_y], dim=-1)         # [B, H, W, 2]

    return F.grid_sample(
        img, grid_norm, mode="bilinear",
        padding_mode=padding_mode, align_corners=True,
    )


def pad_to_divisible(img, divisor):
    """Pad H, W so they are divisible by *divisor*. Returns (padded, (pad_h, pad_w))."""
    _, _, h, w = img.shape
    pad_h = (divisor - h % divisor) % divisor
    pad_w = (divisor - w % divisor) % divisor
    if pad_h == 0 and pad_w == 0:
        return img, (0, 0)
    img = F.pad(img, [0, pad_w, 0, pad_h], mode="replicate")
    return img, (pad_h, pad_w)


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class BaseFlowEstimator(ABC, nn.Module):
    """Abstract base for optical‑flow estimators."""

    def __init__(self):
        super().__init__()

    # ------ public API ------

    @torch.no_grad()
    def estimate_flow(self, img1, img2):
        """
        Compute optical flow from *img1* to *img2*.

        Args:
            img1, img2: [B, 3, H, W] in **[0, 255]** float tensors.
        Returns:
            flow: [B, 2, H, W] at full resolution.
        """
        return self._estimate_flow_impl(img1, img2)

    @staticmethod
    def warp(img, flow, padding_mode="zeros"):
        """Backward‑warp *img* using *flow*. See `backward_warp`."""
        return backward_warp(img, flow, padding_mode=padding_mode)

    # ------ subclass hook ------

    @abstractmethod
    def _estimate_flow_impl(self, img1, img2):
        raise NotImplementedError


# ---------------------------------------------------------------------------
# GMFlow adapter
# ---------------------------------------------------------------------------

class GMFlowEstimator(BaseFlowEstimator):
    """
    Wraps `haofeixu/gmflow`.

    Expected repo layout after cloning:
        <gmflow_root>/gmflow/gmflow.py   (contains class GMFlow)
    """

    def __init__(
        self,
        checkpoint_path: str,
        gmflow_root: str = None,
        feature_channels: int = 128,
        num_scales: int = 1,
        upsample_factor: int = 8,
        num_transformer_layers: int = 6,
        num_head: int = 1,
        attention_type: str = "swin",
        ffn_dim_expansion: int = 4,
        attn_splits_list: list = None,
        corr_radius_list: list = None,
        prop_radius_list: list = None,
        padding_factor: int = 32,
    ):
        super().__init__()

        if attn_splits_list is None:
            attn_splits_list = [2]
        if corr_radius_list is None:
            corr_radius_list = [-1]
        if prop_radius_list is None:
            prop_radius_list = [-1]

        self.attn_splits_list = attn_splits_list
        self.corr_radius_list = corr_radius_list
        self.prop_radius_list = prop_radius_list
        self.padding_factor = padding_factor

        if gmflow_root is not None:
            sys.path.insert(0, gmflow_root)

        from gmflow.gmflow import GMFlow  # noqa: E402

        self.model = GMFlow(
            feature_channels=feature_channels,
            num_scales=num_scales,
            upsample_factor=upsample_factor,
            num_transformer_layers=num_transformer_layers,
            num_head=num_head,
            attention_type=attention_type,
            ffn_dim_expansion=ffn_dim_expansion,
        )

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        weights = ckpt["model"] if "model" in ckpt else ckpt
        self.model.load_state_dict(weights, strict=False)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def _estimate_flow_impl(self, img1, img2):
        img1_p, (ph, pw) = pad_to_divisible(img1, self.padding_factor)
        img2_p, _ = pad_to_divisible(img2, self.padding_factor)

        results = self.model(
            img1_p, img2_p,
            attn_splits_list=self.attn_splits_list,
            corr_radius_list=self.corr_radius_list,
            prop_radius_list=self.prop_radius_list,
        )
        flow = results["flow_preds"][-1]  # [B, 2, H_pad, W_pad]

        if ph > 0 or pw > 0:
            flow = flow[:, :, :flow.shape[2] - ph, :flow.shape[3] - pw]
        return flow


# ---------------------------------------------------------------------------
# RAFT adapter
# ---------------------------------------------------------------------------

class RAFTEstimator(BaseFlowEstimator):
    """
    Wraps `princeton-vl/RAFT`.

    Expected repo layout after cloning:
        <raft_root>/core/raft.py   (contains class RAFT)
    """

    def __init__(
        self,
        checkpoint_path: str,
        raft_root: str = None,
        small: bool = False,
        iters: int = 20,
        padding_factor: int = 8,
    ):
        super().__init__()
        self.iters = iters
        self.padding_factor = padding_factor

        if raft_root is not None:
            core_path = os.path.join(raft_root, "core")
            if core_path not in sys.path:
                sys.path.insert(0, core_path)

        from argparse import Namespace
        from raft import RAFT  # noqa: E402

        args = Namespace(
            small=small,
            mixed_precision=True,
            dropout=0,
            alternate_corr=False,
        )
        self.model = RAFT(args)

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        weights = ckpt if not any(k.startswith("module.") for k in ckpt) else {
            k.replace("module.", ""): v for k, v in ckpt.items()
        }
        self.model.load_state_dict(weights, strict=False)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def _estimate_flow_impl(self, img1, img2):
        img1_p, (ph, pw) = pad_to_divisible(img1, self.padding_factor)
        img2_p, _ = pad_to_divisible(img2, self.padding_factor)

        _, flow_up = self.model(img1_p, img2_p, iters=self.iters, test_mode=True)

        if ph > 0 or pw > 0:
            flow_up = flow_up[:, :, :flow_up.shape[2] - ph, :flow_up.shape[3] - pw]
        return flow_up


# ---------------------------------------------------------------------------
# UniMatch adapter
# ---------------------------------------------------------------------------

class UniMatchEstimator(BaseFlowEstimator):
    """
    Wraps `autonomousvision/unimatch` in optical‑flow mode (task='flow').

    UniMatch is the same author's extension of GMFlow to stereo and depth.
    The flow interface is very similar but adds `attn_type`, `num_reg_refine`
    and `reg_refine` on top of GMFlow's parameters.

    Expected repo layout after cloning:
        <unimatch_root>/unimatch/unimatch.py   (contains class UniMatch)
    """

    def __init__(
        self,
        checkpoint_path: str,
        unimatch_root: str = None,
        feature_channels: int = 128,
        num_scales: int = 2,
        upsample_factor: int = 4,
        num_transformer_layers: int = 6,
        num_head: int = 1,
        ffn_dim_expansion: int = 4,
        reg_refine: bool = True,
        num_reg_refine: int = 6,
        attn_type: str = "swin",
        attn_splits_list: list = None,
        corr_radius_list: list = None,
        prop_radius_list: list = None,
        padding_factor: int = 32,
    ):
        super().__init__()

        if attn_splits_list is None:
            attn_splits_list = [2, 8]
        if corr_radius_list is None:
            corr_radius_list = [-1, 4]
        if prop_radius_list is None:
            prop_radius_list = [-1, 1]

        self.attn_type = attn_type
        self.attn_splits_list = attn_splits_list
        self.corr_radius_list = corr_radius_list
        self.prop_radius_list = prop_radius_list
        self.num_reg_refine = num_reg_refine
        self.padding_factor = padding_factor

        if unimatch_root is not None:
            if unimatch_root not in sys.path:
                sys.path.insert(0, unimatch_root)

        from unimatch.unimatch import UniMatch  # noqa: E402

        self.model = UniMatch(
            feature_channels=feature_channels,
            num_scales=num_scales,
            upsample_factor=upsample_factor,
            num_transformer_layers=num_transformer_layers,
            num_head=num_head,
            ffn_dim_expansion=ffn_dim_expansion,
            reg_refine=reg_refine,
            task='flow',
        )

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        weights = ckpt["model"] if "model" in ckpt else ckpt
        self.model.load_state_dict(weights, strict=False)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def _estimate_flow_impl(self, img1, img2):
        img1_p, (ph, pw) = pad_to_divisible(img1, self.padding_factor)
        img2_p, _ = pad_to_divisible(img2, self.padding_factor)

        results = self.model(
            img1_p, img2_p,
            attn_type=self.attn_type,
            attn_splits_list=self.attn_splits_list,
            corr_radius_list=self.corr_radius_list,
            prop_radius_list=self.prop_radius_list,
            num_reg_refine=self.num_reg_refine,
            task='flow',
        )
        flow = results["flow_preds"][-1]  # [B, 2, H_pad, W_pad]

        if ph > 0 or pw > 0:
            flow = flow[:, :, :flow.shape[2] - ph, :flow.shape[3] - pw]
        return flow


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_flow_estimator(flow_type: str, checkpoint_path: str, **kwargs):
    """
    Create a flow estimator by name.

    Args:
        flow_type: "gmflow" | "raft" | "unimatch"
        checkpoint_path: path to pretrained weights
        **kwargs: forwarded to the estimator constructor
    Returns:
        BaseFlowEstimator instance (already eval, frozen)
    """
    flow_type = flow_type.lower()
    if flow_type == "gmflow":
        return GMFlowEstimator(checkpoint_path=checkpoint_path, **kwargs)
    elif flow_type == "raft":
        return RAFTEstimator(checkpoint_path=checkpoint_path, **kwargs)
    elif flow_type == "unimatch":
        return UniMatchEstimator(checkpoint_path=checkpoint_path, **kwargs)
    else:
        raise ValueError(f"Unknown flow_type '{flow_type}'. Choose from: gmflow, raft, unimatch")


# ---------------------------------------------------------------------------
# Chunk-wise video warping
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_warped_video(lq_video, flow_estimator, chunk_size=4):
    """
    Warp LQ video frames chunk-by-chunk using optical flow alignment.

    The VAE encodes 9 pixel frames into 3 latent frames:
        frame 0           -> latent 0   (standalone, no temporal compression)
        frames 1-4        -> latent 1   (4 frames compressed into 1)
        frames 5-8        -> latent 2   (4 frames compressed into 1)

    Within each 4-frame chunk [anchor, f1, f2, f3]:
        - anchor is kept as-is
        - f1, f2, f3 are warped toward anchor to reduce intra-chunk motion

    Args:
        lq_video: [B, C, T, H, W] in [-1, 1], T should be 1 + N*chunk_size
        flow_estimator: BaseFlowEstimator instance
        chunk_size: number of frames per chunk (default 4)
    Returns:
        warped_video: [B, C, T, H, W] in [-1, 1], same shape as input
    """
    B, C, T, H, W = lq_video.shape
    device = lq_video.device

    n_chunks = (T - 1) // chunk_size
    assert T == 1 + n_chunks * chunk_size, (
        f"Expected T = 1 + N*{chunk_size}, got T={T}"
    )

    warped = lq_video.clone()

    # Convert [-1,1] → [0,255] for flow estimation (networks expect this range)
    lq_255 = (lq_video + 1.0) * 0.5 * 255.0  # [B, C, T, H, W]

    for c_idx in range(n_chunks):
        start = 1 + c_idx * chunk_size
        anchor_idx = start
        target_indices = list(range(start + 1, start + chunk_size))

        if not target_indices:
            continue

        n_pairs = len(target_indices)

        anchor_frames = lq_255[:, :, anchor_idx].unsqueeze(0).expand(
            n_pairs, -1, -1, -1, -1
        ).reshape(n_pairs * B, C, H, W)  # [n_pairs*B, 3, H, W]

        target_frames = torch.stack(
            [lq_255[:, :, ti] for ti in target_indices], dim=0
        ).reshape(n_pairs * B, C, H, W)  # [n_pairs*B, 3, H, W]

        flows = flow_estimator.estimate_flow(target_frames, anchor_frames)
        warped_anchors = flow_estimator.warp(anchor_frames, flows)

        # Convert back to [-1, 1]
        warped_anchors = warped_anchors / 255.0 * 2.0 - 1.0
        warped_anchors = warped_anchors.reshape(n_pairs, B, C, H, W)

        for i, ti in enumerate(target_indices):
            warped[:, :, ti] = warped_anchors[i]

    return warped


# flow token 的两种排布。"permuted" 是正确的：每个 token 是同一空间位置的 (dx, dy)。
# "wrong_permute" 是 2026-09-10 20:24 修复之前的排布，每个 token 是同一分量在水平
# 相邻两点的值，dx 与 dy 被拆进序列的前后两半。cross-attn 的 context 没有位置编码，
# 所以两者的差别不在 token 顺序，而在每个 token 的两个数是什么。
# 修复之前训练的 checkpoint 必须继续用 "wrong_permute" 推理/续训，否则条件语义错位。
FLOW_FLAT_LAYOUTS = ("permuted", "wrong_permute")
DEFAULT_FLOW_FLAT_LAYOUT = "permuted"
# 多帧 flatten 的历史 args.json 若没有该字段，按修复前旧排布兼容。
# 单帧实验没有 flow token，layout 对它不适用。
LEGACY_FLOW_FLAT_LAYOUT = "wrong_permute"


def checkpoint_flow_flat_layout(ckpt_path, legacy_fallback=True):
    """读取 checkpoint 同源 args.json；训练可兼容推断，测试可要求显式标记。"""
    args_json = os.path.join(os.path.dirname(os.path.dirname(str(ckpt_path))), "args.json")
    if not os.path.isfile(args_json):
        return None
    with open(args_json) as f:
        src_args = json.load(f)

    # 单帧 checkpoint 不会生成 flow token，因此没有旧/新排布语义。它可以安全地
    # 初始化默认使用正确 permuted 排布的新多帧实验。其余缺字段的历史实验仍按
    # 修复前的 wrong_permute 处理，避免旧多帧权重被静默换掉条件语义。
    num_frames = src_args.get("train_num_frames")
    if num_frames is not None and int(num_frames) <= 1:
        return None
    if "flow_flat_layout" in src_args:
        return src_args["flow_flat_layout"]
    return LEGACY_FLOW_FLAT_LAYOUT if legacy_fallback else None


def validate_checkpoint_flow_flat_layout(ckpt_path, checkpoint, layout=None):
    """强制校验多帧 flatten checkpoint 的内嵌/同目录 layout 元数据。"""
    checkpoint_args = checkpoint.get("args")
    embedded_layout = None
    if checkpoint_args is not None:
        if isinstance(checkpoint_args, dict):
            num_frames = checkpoint_args.get("train_num_frames")
            embedded_layout = checkpoint_args.get("flow_flat_layout")
        else:
            num_frames = getattr(checkpoint_args, "train_num_frames", None)
            embedded_layout = getattr(checkpoint_args, "flow_flat_layout", None)
        if num_frames is not None and int(num_frames) <= 1:
            embedded_layout = None

    sidecar_layout = checkpoint_flow_flat_layout(
        ckpt_path, legacy_fallback=False
    )
    if (
        embedded_layout is not None
        and sidecar_layout is not None
        and embedded_layout != sidecar_layout
    ):
        raise ValueError(
            "checkpoint 内嵌 args 与同目录 args.json 的 flow_flat_layout "
            f"不一致：{embedded_layout!r} vs {sidecar_layout!r}。"
            "请先修正 checkpoint 元数据。"
        )

    checkpoint_layout = embedded_layout or sidecar_layout
    if checkpoint_layout is None:
        raise ValueError(
            "无法确定多帧 flatten checkpoint 的 flow_flat_layout："
            "checkpoint 内嵌 args 和同目录 args.json 均无有效标记。"
        )
    if checkpoint_layout not in FLOW_FLAT_LAYOUTS:
        raise ValueError(
            f"checkpoint flow_flat_layout 必须是 {FLOW_FLAT_LAYOUTS} 之一，"
            f"实际为 {checkpoint_layout!r}"
        )
    if layout is not None and checkpoint_layout != layout:
        raise ValueError(
            "测试 flow_flat_layout 与 checkpoint 不一致："
            f"测试配置为 {layout!r}，checkpoint 为 {checkpoint_layout!r}。"
        )
    return checkpoint_layout


def resolve_flow_flat_layout(args, resume_ckpt=None):
    """
    解析本次运行使用的 flow token 排布，并在 resume 时校验与来源 checkpoint 一致。

    用旧排布训出来的权重配新排布续训，条件语义会静默错位、模型直接崩，且不会报错，
    所以这里宁可停下来让人确认，也不自动沿用。
    """
    layout = getattr(args, "flow_flat_layout", None) or DEFAULT_FLOW_FLAT_LAYOUT
    if layout not in FLOW_FLAT_LAYOUTS:
        raise ValueError(
            f"flow_flat_layout must be one of {FLOW_FLAT_LAYOUTS}, got {layout!r}")

    if resume_ckpt is not None:
        src = checkpoint_flow_flat_layout(resume_ckpt)
        if src is not None and src != layout:
            raise ValueError(
                f"flow_flat_layout 不一致：本次运行为 {layout!r}，但 resume 来源 "
                f"{resume_ckpt} 是用 {src!r} 训练的。用另一种排布续训会让 flow 条件的"
                f"语义静默错位。请在 config 里写 flow_flat_layout: {src!r} 继续沿用，"
                "若确需切换排布，请不要直接 resume，需使用单独的显式迁移流程。"
            )
    return layout


@torch.no_grad()
def compute_flow_flattened(lq_video, flow_estimator, chunk_size=4, target_size=None,
                           layout=DEFAULT_FLOW_FLAT_LAYOUT):
    """
    计算 chunk 内每非首帧与首帧(anchor)之间的光流，并展平为 [B, L_flow, 2]。

    Args:
        lq_video: [B, C, T, H, W] in [-1, 1], T = 1 + n_chunks * chunk_size
        flow_estimator: BaseFlowEstimator instance
        chunk_size: 每 chunk 帧数（不含首帧时 anchor 为 chunk 首帧）
        target_size: (h, w) 将光流下采样到此尺寸再展平，以控制 L_flow；None 则用原始 H,W
        layout: token 排布，见 FLOW_FLAT_LAYOUTS
    Returns:
        flow_flat: [B, L_flow, 2]，L_flow = n_chunks*(chunk_size-1)*h*w（或原始 H*W）
    """
    if layout not in FLOW_FLAT_LAYOUTS:
        raise ValueError(f"layout must be one of {FLOW_FLAT_LAYOUTS}, got {layout!r}")
    B, C, T, H, W = lq_video.shape
    device = lq_video.device
    n_chunks = (T - 1) // chunk_size
    assert T == 1 + n_chunks * chunk_size, (
        f"Expected T = 1 + N*{chunk_size}, got T={T}"
    )

    lq_255 = (lq_video + 1.0) * 0.5 * 255.0

    flow_list = []
    for c_idx in range(n_chunks):
        start = 1 + c_idx * chunk_size
        anchor_idx = start
        target_indices = list(range(start + 1, start + chunk_size))
        if not target_indices:
            continue
        n_pairs = len(target_indices)
        anchor_frames = lq_255[:, :, anchor_idx].unsqueeze(0).expand(
            n_pairs, -1, -1, -1, -1
        ).reshape(n_pairs * B, C, H, W)
        target_frames = torch.stack(
            [lq_255[:, :, ti] for ti in target_indices], dim=0
        ).reshape(n_pairs * B, C, H, W)
        flows = flow_estimator.estimate_flow(target_frames, anchor_frames)
        flows = flows.reshape(n_pairs, B, 2, H, W)
        for i in range(n_pairs):
            flow_list.append(flows[i])
    if not flow_list:
        h = target_size[0] if target_size else H
        w = target_size[1] if target_size else W
        return torch.zeros(B, 0, 2, device=device, dtype=lq_video.dtype)
    flow_stack = torch.stack(flow_list, dim=0)
    flow_stack = flow_stack.permute(1, 0, 2, 3, 4)
    flow_stack = flow_stack.reshape(B, -1, 2, H, W)
    if target_size is not None:
        nh, nw = target_size[0], target_size[1]
        nf = flow_stack.size(1)
        flow_stack = flow_stack.reshape(B, nf * 2, H, W)
        flow_stack = F.interpolate(
            flow_stack, size=(nh, nw), mode="bilinear", align_corners=False
        )
        flow_stack = flow_stack.reshape(B, nf, 2, nh, nw)
    if layout == "permuted":
        # Move the flow-component axis last before flattening, so every token is
        # the (dx, dy) vector from one flow field and one spatial location.
        flow_flat = flow_stack.permute(0, 1, 3, 4, 2).contiguous().reshape(B, -1, 2)
    else:
        # 2026-09-10 20:24 之前的排布：不 permute 直接 reshape，每个 token 变成
        # 「同一分量在水平相邻两点的值」，序列前半是 dx 对、后半是 dy 对。
        flow_flat = flow_stack.reshape(B, -1, 2).contiguous()
    return flow_flat


@torch.no_grad()
def compute_grouped_normalized_flow(
    lq_video,
    flow_estimator,
    temporal_factor,
    target_size,
):
    """Build target->anchor motion tokens aligned with the compressed token grid.

    Returns [B, groups*target_h*target_w, 2*(temporal_factor-1)] ordered by
    group, y, x. Displacements are normalized by the source image width/height.
    """
    if temporal_factor not in (2, 4):
        raise ValueError(f"temporal_factor must be 2 or 4, got {temporal_factor}")
    if lq_video.ndim != 5:
        raise ValueError(f"lq_video must be [B,C,T,H,W], got {tuple(lq_video.shape)}")
    if not torch.is_floating_point(lq_video):
        raise TypeError(f"lq_video must be floating point, got {lq_video.dtype}")
    if not isinstance(target_size, (tuple, list)) or len(target_size) != 2:
        raise ValueError(f"target_size must be (H,W), got {target_size!r}")

    B, C, T, H, W = lq_video.shape
    target_h, target_w = (int(target_size[0]), int(target_size[1]))
    if B <= 0 or C != 3 or T <= 1 or H <= 0 or W <= 0:
        raise ValueError(f"Invalid lq_video shape {tuple(lq_video.shape)}")
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"target_size must be positive, got {(target_h, target_w)}")
    if (T - 1) % temporal_factor != 0:
        raise ValueError(
            f"T={T} must satisfy T=1+groups*{temporal_factor}"
        )
    groups = (T - 1) // temporal_factor
    if T != 1 + groups * temporal_factor:
        raise RuntimeError("Internal temporal grouping mismatch")

    lq_255 = (lq_video + 1.0) * 0.5 * 255.0
    grouped_flows = []
    for group_idx in range(groups):
        anchor_idx = 1 + group_idx * temporal_factor
        target_indices = range(anchor_idx + 1, anchor_idx + temporal_factor)
        anchor = lq_255[:, :, anchor_idx]
        targets = torch.stack(
            [lq_255[:, :, target_idx] for target_idx in target_indices],
            dim=1,
        )  # [B, tf-1, C, H, W]
        pair_count = temporal_factor - 1
        targets = targets.reshape(B * pair_count, C, H, W)
        anchors = (
            anchor[:, None]
            .expand(B, pair_count, C, H, W)
            .reshape(B * pair_count, C, H, W)
        )
        flows = flow_estimator.estimate_flow(targets, anchors)
        expected_shape = (B * pair_count, 2, H, W)
        if tuple(flows.shape) != expected_shape:
            raise RuntimeError(
                f"Flow estimator returned {tuple(flows.shape)}, expected {expected_shape}"
            )
        flows = flows.reshape(B, pair_count, 2, H, W).float()
        flows[:, :, 0].div_(float(W))
        flows[:, :, 1].div_(float(H))
        grouped_flows.append(flows)

    flow = torch.stack(grouped_flows, dim=1)  # [B,G,P,2,H,W]
    if not torch.isfinite(flow).all():
        raise ValueError("Optical flow contains NaN or Inf before downsampling")
    pair_count = temporal_factor - 1
    flow = flow.reshape(B * groups * pair_count, 2, H, W)
    flow = F.interpolate(
        flow,
        size=(target_h, target_w),
        mode="bilinear",
        align_corners=False,
    )
    flow = flow.reshape(B, groups, pair_count, 2, target_h, target_w)
    flow = flow.permute(0, 1, 4, 5, 2, 3).contiguous()
    flow = flow.reshape(
        B,
        groups * target_h * target_w,
        2 * pair_count,
    )
    expected = (B, groups * target_h * target_w, 2 * pair_count)
    if tuple(flow.shape) != expected:
        raise RuntimeError(f"Grouped flow shape {tuple(flow.shape)}, expected {expected}")
    if not torch.isfinite(flow).all():
        raise ValueError("Grouped optical flow contains NaN or Inf")
    return flow.to(dtype=lq_video.dtype)
