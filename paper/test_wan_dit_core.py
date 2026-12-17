"""统一 DiT 离线测试核心。

按 VAE 类型由入口脚本调用：
  - test_wan_dit_bivae.py
  - test_wan_dit_causal.py
  - test_wan_dit_wan21vae.py

数据默认：
  - num_frames == 1: RealSR test_LR（单帧图像目录）
  - num_frames  > 1: VideoLQ_centercrop_fullvideo（每个子目录取前 N 帧）
"""
import os
import sys
import yaml
import torch
import json
import time
import math
from pathlib import Path
from argparse import Namespace
from torchvision import transforms
from torchvision.transforms import Normalize
from PIL import Image
import pyiqa
import timm
from tqdm import tqdm
from accelerate.utils import set_seed
from contextlib import nullcontext

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.transformer_wan_22_opticalflow_distill import WanModel
from lora_utils import inject_lora_into_wanmodel
from meanflow_v3_video_opticalflow_distill import MeanFlowIR_MemoryEfficient_Video_OpticalFlow_Distill as MeanFlowDistill
from meanflow_v3_video_opticalflow import MeanFlowIR_MemoryEfficient_Video_OpticalFlow
from optical_flow import (
    create_flow_estimator,
    compute_warped_video,
    compute_flow_flattened,
    FLOW_FLAT_LAYOUTS,
    DEFAULT_FLOW_FLAT_LAYOUT,
    validate_checkpoint_flow_flat_layout,
)
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

CLIP_DEFAULT_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_DEFAULT_STD = (0.26862954, 0.26130258, 0.27577711)
SIGLIPV2_DEFAULT_MEAN = (0.5, 0.5, 0.5)
SIGLIPV2_DEFAULT_STD = (0.5, 0.5, 0.5)

DEFAULT_REALSR_DIR = (
    "/home/notebook/data/group/wry/MeanFlow/preset/benchmark_realsr/RealSR/test_LR"
)
DEFAULT_VIDEOLQ_DIR = "/home/notebook/data/group/syj/VideoLQ_centercrop_fullvideo"

VAE_TYPES = ("bivae", "causal", "wan21")


def get_autocast_ctx(mp, device="cuda"):
    mp = (mp or "fp32").lower()
    if mp == "bf16":
        return torch.autocast(device_type=device, dtype=torch.bfloat16)
    if mp == "fp16":
        return torch.autocast(device_type=device, dtype=torch.float16)
    return nullcontext()


def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _checkpoint_lora_rank(state_dict):
    """Return the LoRA rank stored in a checkpoint, or None if it holds no LoRA."""
    for key, tensor in state_dict.items():
        if key.endswith("lora_down.weight"):
            return int(tensor.shape[0])
    return None


def load_siglipv2(args, device):
    if "siglipv2b" in args.enc_type:
        if "256" in args.enc_type:
            model = timm.create_model("vit_base_patch16_siglip_256.v2_webli", pretrained=True)
        elif "512" in args.enc_type:
            model = timm.create_model("vit_base_patch16_siglip_512.v2_webli", pretrained=True)
    elif "siglipv2l" in args.enc_type:
        if "256" in args.enc_type:
            model = timm.create_model("vit_large_patch16_siglip_256.v2_webli", pretrained=True)
        elif "512" in args.enc_type:
            model = timm.create_model("vit_large_patch16_siglip_512.v2_webli", pretrained=True)
    elif "siglipv2so" in args.enc_type:
        if "256" in args.enc_type:
            model = timm.create_model("vit_so400m_patch16_siglip_256.v2_webli", pretrained=True)
        elif "512" in args.enc_type:
            model = timm.create_model("vit_so400m_patch16_siglip_512.v2_webli", pretrained=True)
    elif "siglipv2g" in args.enc_type:
        if "256" in args.enc_type:
            model = timm.create_model("vit_giantopt_patch16_siglip_256.v2_webli", pretrained=True)
        elif "384" in args.enc_type:
            model = timm.create_model("vit_giantopt_patch16_siglip_384.v2_webli", pretrained=True)

    model = model.to(device).eval()

    def forward_with_features(self, x):
        features = {}
        x = self.patch_embed(x)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            features[f"layer_{i}"] = x
        x = self.norm(x)
        pooled = x.mean(dim=1, keepdim=True)
        return features, x, pooled

    import types

    model.forward_with_features = types.MethodType(forward_with_features, model)
    return model


def load_dinov2(args, device):
    encoder = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
    del encoder.head
    from timm.layers.pos_embed import resample_abs_pos_embed

    patch_resolution = 16 * (args.resolution // 256)
    encoder.pos_embed.data = resample_abs_pos_embed(
        encoder.pos_embed.data, [patch_resolution, patch_resolution]
    )
    encoder.head = torch.nn.Identity()

    def forward_with_features(self, x, masks=None):
        features = {}
        x = self.prepare_tokens_with_masks(x, masks)
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            features[f"layer_{i}"] = x[:, 1:]
        x_norm = self.norm(x)
        return features, x_norm[:, 1:]

    import types

    encoder.forward_with_features = types.MethodType(forward_with_features, encoder)
    return encoder.to(device).eval()


def load_mae(args, device):
    model = timm.create_model("vit_base_patch16_224.mae", pretrained=True)

    def forward_with_features(self, x, mask_ratio=0.0):
        features = {}
        x = self.patch_embed(x)
        if hasattr(self, "pos_embed"):
            x = x + self.pos_embed[:, 1:, :]
        if hasattr(self, "cls_token"):
            cls_token = self.cls_token.expand(x.shape[0], -1, -1)
            x = torch.cat((cls_token, x), dim=1)
            if hasattr(self, "pos_embed"):
                x = x + self.pos_embed
        if hasattr(self, "pos_drop"):
            x = self.pos_drop(x)
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            features[f"layer_{i}"] = x[:, 1:] if hasattr(self, "cls_token") else x
        x_norm = self.norm(x) if hasattr(self, "norm") else x
        final_features = x_norm[:, 1:] if hasattr(self, "cls_token") else x_norm
        return features, final_features

    import types

    model.forward_with_features = types.MethodType(forward_with_features, model)
    return model.to(device).eval()


def load_convnext(args, device):
    if args.enc_type == "convnextt":
        encoder = timm.create_model(
            "convnext_tiny", pretrained=True, features_only=True, out_indices=(0, 1, 2, 3)
        )
    elif args.enc_type == "convnextb":
        encoder = timm.create_model(
            "convnext_base", pretrained=True, features_only=True, out_indices=(0, 1, 2, 3)
        )
    else:
        raise ValueError(f"Unknown convnext enc_type: {args.enc_type}")
    return encoder.to(device).eval()


def preprocess_raw_image(x, args, enc_type="dinov2"):
    if "clip" in enc_type:
        x = x / 255.0
        x = torch.nn.functional.interpolate(x, 224, mode="bicubic")
        x = Normalize(CLIP_DEFAULT_MEAN, CLIP_DEFAULT_STD)(x)
    elif "dinov2" in enc_type or "convnext" in enc_type or "mae" in enc_type:
        x = x / 255.0
        x = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)(x)
        x = torch.nn.functional.interpolate(
            x, 224 * (args.resolution // 256), mode="bicubic"
        )
    elif "siglipv2" in enc_type:
        x = x / 255.0
        x = Normalize(SIGLIPV2_DEFAULT_MEAN, SIGLIPV2_DEFAULT_STD)(x)
        if "256" in enc_type:
            x = torch.nn.functional.interpolate(x, 256, mode="bicubic")
        elif "384" in enc_type:
            x = torch.nn.functional.interpolate(x, 384, mode="bicubic")
        elif "512" in enc_type:
            x = torch.nn.functional.interpolate(x, 512, mode="bicubic")
    return x


DINO_COND_MODES = ("train", "first", "all_avg")


def get_dino_condition_frame_indices(num_frames: int):
    """
    DINO 条件帧选择规则（与训练脚本一致）：
    - 前 5 帧整体只用第 1 帧（0-based index 0）；
    - 从第 6 帧开始，每 4 帧一组，取每组第 1 帧。
    例：5->[0], 9->[0,5], 13->[0,5,9], 17->[0,5,9,13], 21->[0,5,9,13,17]。
    """
    assert num_frames >= 1, f"num_frames 必须 >= 1，当前为 {num_frames}"
    indices = [0]
    next_idx = 5
    while next_idx < num_frames:
        indices.append(next_idx)
        next_idx += 4
    return indices


def resolve_dino_cond_frame_indices(num_frames, args):
    mode = getattr(args, "dino_cond_mode", "train")
    if mode == "train":
        return get_dino_condition_frame_indices(num_frames)
    if mode == "first":
        return [0]
    if mode == "all_avg":
        return list(range(num_frames))
    raise ValueError(f"dino_cond_mode must be one of {DINO_COND_MODES}, got {mode}")


def build_visual_condition_for_video(raw_lq_vid_255, args, venc):
    """
    raw_lq_vid_255: [B,C,T,H,W], 值域[0,255]
    返回 [B, N, D]：按 dino_cond_mode 选若干帧分别计算 DINO，再在时间维平均，
    保持与单帧 condition 相同长度。
    """
    if not args.enc_type.startswith("dinov2"):
        raise NotImplementedError("请提供所用 venc 的分支实现或指定 enc_type=dinov2b")

    T = raw_lq_vid_255.shape[2]
    z_conds = []
    for frame_idx in resolve_dino_cond_frame_indices(T, args):
        frame = raw_lq_vid_255[:, :, frame_idx, :, :]  # [B,C,H,W]
        frame_proc = preprocess_raw_image(frame, args, enc_type=args.enc_type)
        fdict, x_norm = venc.forward_with_features(frame_proc)
        if getattr(args, "layer_dinov2b", -1) == -1:
            z_conds.append(x_norm)  # [B, N, D]
        else:
            z_conds.append(fdict[f"layer_{args.layer_dinov2b}"])  # [B, N, D]
    return torch.stack(z_conds, dim=2).mean(dim=2)


def load_video(frame_list, resolution=512, upscale=4, full_resolution=False):
    if len(frame_list) == 0:
        raise ValueError("Empty frame list for video.")

    if full_resolution:
        first_img = Image.open(str(frame_list[0])).convert("RGB")
        w, h = first_img.size
        out_h, out_w = h * upscale, w * upscale
        align = 16
        out_h = math.ceil(out_h / align) * align
        out_w = math.ceil(out_w / align) * align
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Resize((out_h, out_w), Image.BILINEAR),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )
    else:
        crop_size = resolution // upscale
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.CenterCrop(crop_size),
                transforms.Resize((resolution, resolution), Image.BILINEAR),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )
    frames = []
    for path in frame_list:
        img = Image.open(str(path)).convert("RGB")
        frames.append(transform(img))
    video_tensor = torch.stack(frames, dim=0).permute(1, 0, 2, 3).contiguous()
    return video_tensor


def save_video(video_tensor, frame_list, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    video_tensor = video_tensor.detach().cpu().float()
    video_tensor = torch.clamp((video_tensor + 1.0) / 2.0, 0.0, 1.0)
    if video_tensor.dim() != 4:
        raise ValueError(f"Expected 4D video tensor, got shape {video_tensor.shape}")
    if video_tensor.shape[0] == 3:
        video_tensor = video_tensor.permute(1, 0, 2, 3).contiguous()
    elif video_tensor.shape[1] != 3:
        raise ValueError(f"Expected C=3, got shape {video_tensor.shape}")
    to_pil = transforms.ToPILImage()
    t_eff = min(video_tensor.shape[0], len(frame_list))
    for i in range(t_eff):
        img = to_pil(video_tensor[i])
        img.save(os.path.join(save_dir, os.path.basename(str(frame_list[i]))))


def find_image_files(directory):
    image_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}
    image_files = []
    for root, _, files in os.walk(directory):
        for file in files:
            if Path(file).suffix.lower() in image_extensions:
                image_files.append(Path(root) / file)
    return sorted(image_files)


def organize_images_by_subdirs(image_files):
    subdirs = {}
    for img_path in image_files:
        parent_dir = img_path.parent
        subdirs.setdefault(parent_dir, []).append(img_path)
    for key in subdirs:
        subdirs[key] = sorted(subdirs[key])
    return subdirs


def _sync_cuda_for_timing(device):
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def _time_now(device):
    _sync_cuda_for_timing(device)
    return time.perf_counter()


def _elapsed_since(start, device):
    _sync_cuda_for_timing(device)
    return time.perf_counter() - start


def _pad_len_for_wanvae(T, group=4):
    if T <= 0:
        return 0
    return (group - ((T - 1) % group)) % group


def _frame_to_latent_idx_wanvae(f, group=4):
    if f <= 0:
        return 0
    return 1 + (f - 1) // group


def _make_time_window_weights(win_len, overlap, is_first, is_last, device):
    w = torch.ones(win_len, device=device, dtype=torch.float32)
    if overlap <= 0:
        return w
    if not is_first and win_len > 1:
        L = min(overlap, win_len)
        ramp = torch.linspace(0.0, 1.0, steps=L, device=device, dtype=torch.float32)
        w[:L] = torch.minimum(w[:L], ramp)
    if not is_last and win_len > 1:
        L = min(overlap, win_len)
        ramp = torch.linspace(1.0, 0.0, steps=L, device=device, dtype=torch.float32)
        w[-L:] = torch.minimum(w[-L:], ramp)
    w = torch.clamp(w, min=1e-6)
    return w


def make_frame_windows_with_indices(frame_list, clip_len, stride):
    T = len(frame_list)
    if T < clip_len:
        return [(0, frame_list)]
    starts = list(range(0, T - clip_len + 1, stride))
    last_start = T - clip_len
    if starts[-1] != last_start:
        starts.append(last_start)
    starts = sorted(set(starts))
    return [(s, frame_list[s : s + clip_len]) for s in starts]


def detect_directory_type(directory):
    image_files = find_image_files(directory)
    root_dir = Path(directory)
    root_images = [f for f in image_files if f.parent == root_dir]
    if len(root_images) == len(image_files):
        return "images"
    return "videos"


def get_middle_image(image_list):
    if not image_list:
        return None
    return image_list[len(image_list) // 2]


def resolve_default_input_dir(num_frames):
    if num_frames <= 1:
        return DEFAULT_REALSR_DIR
    return DEFAULT_VIDEOLQ_DIR


def build_autoencoder(vae_type, args, device):
    if vae_type == "wan21":
        from diffusers import AutoencoderKLWan

        wan_vae_path = getattr(
            args,
            "wan_vae_path",
            "/home/notebook/data/group/syj/Wan2.1/Wan2.1-T2V-1.3B-Diffusers",
        )
        model_ae = AutoencoderKLWan.from_pretrained(wan_vae_path, subfolder="vae")
        return model_ae.to(device).eval()

    if vae_type == "bivae":
        from vae.bivae_autoencoder import AutoencoderWan
    elif vae_type == "causal":
        from train_wan_ae_9frame_512_webdataset_spatialvidhq_sft_arbilength_with3dgan_onlydec import (
            AutoencoderWan,
        )
    else:
        raise ValueError(f"Unknown vae_type: {vae_type}")

    if not getattr(args, "ae_checkpoint", None):
        raise ValueError(f"{vae_type} 测试需要 config 中的 ae_checkpoint")

    model_ae = AutoencoderWan(
        base_dim=96,
        z_dim=16,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        temperal_downsample=[False, True, True],
        dropout=0.0,
        in_channels=3,
        out_channels=3,
        patch_size=None,
        is_residual=False,
    )
    ckpt_ae = torch.load(args.ae_checkpoint, map_location="cpu", weights_only=False)
    state_dict_model_ae = ckpt_ae["ema"] if "ema" in ckpt_ae else ckpt_ae["model"]
    model_ae.load_state_dict(state_dict_model_ae)
    return model_ae.to(device).eval()


class VideoSuperResolutionTester:
    def __init__(
        self,
        config_path,
        checkpoint_path,
        vae_type,
        device="cuda",
        cfg_scale=None,
        num_frames=None,
        resolution=None,
        wcs=None,
        dino_cond_mode=None,
        flow_flat_layout=None,
        vae_only=False,
    ):
        if vae_type not in VAE_TYPES:
            raise ValueError(f"vae_type must be one of {VAE_TYPES}, got {vae_type}")
        self.vae_type = vae_type
        self.device = device
        self.config = load_config(config_path)
        self.args = Namespace(**self.config)
        if cfg_scale is not None:
            self.args.cfg_scale = cfg_scale
        if num_frames is not None:
            self.args.train_num_frames = num_frames
        if resolution is not None:
            self.args.resolution = int(resolution)
        if wcs is not None:
            self.args.weak_cond_strength = wcs
        if dino_cond_mode is not None:
            self.args.dino_cond_mode = dino_cond_mode
        if getattr(self.args, "dino_cond_mode", None) is None:
            self.args.dino_cond_mode = "train"
        if self.args.dino_cond_mode not in DINO_COND_MODES:
            raise ValueError(
                f"dino_cond_mode must be one of {DINO_COND_MODES}, "
                f"got {self.args.dino_cond_mode}"
            )
        if flow_flat_layout is not None:
            self.args.flow_flat_layout = flow_flat_layout
        if getattr(self.args, "flow_flat_layout", None) is None:
            self.args.flow_flat_layout = DEFAULT_FLOW_FLAT_LAYOUT
        if self.args.flow_flat_layout not in FLOW_FLAT_LAYOUTS:
            raise ValueError(
                f"flow_flat_layout must be one of {FLOW_FLAT_LAYOUTS}, "
                f"got {self.args.flow_flat_layout}"
            )

        self.seed = getattr(self.args, "seed", 42)
        self.input_num_frames = int(getattr(self.args, "train_num_frames", 1))
        if self.input_num_frames <= 0:
            raise ValueError(f"num_frames/train_num_frames must be > 0, got {self.input_num_frames}")
        self.latent_num_frames = self.input_num_frames // 4 + 1
        if int(self.args.resolution) <= 0:
            raise ValueError(f"resolution must be > 0, got {self.args.resolution}")

        self.vae_only = bool(vae_only)
        if self.vae_only:
            self.iqa_psnr = None
            self.iqa_musiq = None
            self.model = None
            self.meanflow = None
            self.venc = None
            self.flow_estimator = None
            self.use_optical_flow_warplr = False
            self.use_optical_flow_flatten = False
            self.distill_type = None
            print("Loading VAE only (skip DiT / DINO / flow / IQA)...")
            self.model_ae = build_autoencoder(self.vae_type, self.args, self.device)
            print("VAE loaded.")
        else:
            self.iqa_psnr = pyiqa.create_metric(
                "psnr", test_y_channel=True, color_space="ycbcr"
            ).to(device)
            self.iqa_musiq = pyiqa.create_metric("musiq", device=device)
            self._load_models(checkpoint_path)

    def _encode_ae(self, video):
        if self.vae_type == "wan21":
            return self.model_ae.encode(video).latent_dist.sample()
        return self.model_ae.encode(video)

    def _decode_ae(self, latent):
        if self.vae_type == "wan21":
            return self.model_ae.decode(latent, return_dict=False)[0].clamp(-1, 1)
        return self.model_ae.decode(latent).clamp(-1, 1)

    def _sample_gan_one_step(
        self, z_lq, venc_fea=None, lq_warped_video=None, flow_flat=None, init_z=None
    ):
        """
        GAN 蒸馏一步推理，与训练端验证逻辑一致：固定 t=gan_t，不做 CFG。
        GAN student 从未在 CFG 外推下训练，套 cfg_scale 会显著过锐。
        """
        gan_t = float(getattr(self.args, "gan_t", 1.0))
        noise_scale = float(getattr(self.args, "gan_noise_scale", 1.0))
        target_dtype = next(self.model.parameters()).dtype

        z_t = init_z if init_z is not None else torch.randn_like(z_lq)
        z_t = (z_t * noise_scale).to(target_dtype)

        if lq_warped_video is not None:
            inp = torch.cat([z_lq, z_t, lq_warped_video], dim=1)
        else:
            inp = torch.cat([z_lq, z_t], dim=1)
        seq_len = inp.shape[2] * (inp.shape[3] // 2) * (inp.shape[4] // 2)
        t_vec = torch.full(
            (z_lq.shape[0],), gan_t, device=z_lq.device, dtype=target_dtype
        )

        u = self.model(
            x=inp.to(target_dtype),
            t=t_vec,
            seq_len=seq_len,
            clip_fea=venc_fea.to(target_dtype) if venc_fea is not None else None,
            flow_flat=flow_flat.to(target_dtype) if flow_flat is not None else None,
        )
        return z_t - gan_t * u

    def _load_models(self, checkpoint_path):
        print(f"Loading models (vae_type={self.vae_type})...")
        self.model_ae = build_autoencoder(self.vae_type, self.args, self.device)
        cz = self.model_ae.config.z_dim if self.vae_type == "wan21" else self.model_ae.z_dim

        optical_flow_mode = getattr(self.args, "optical_flow_mode", None)
        if optical_flow_mode is None and getattr(self.args, "optical_flow_type", None) is not None:
            optical_flow_mode = "warplr"
        if self.input_num_frames <= 1:
            self.use_optical_flow_warplr = False
            self.use_optical_flow_flatten = False
        else:
            self.use_optical_flow_warplr = optical_flow_mode == "warplr"
            self.use_optical_flow_flatten = optical_flow_mode == "flatten"
        use_flow_estimator = self.use_optical_flow_warplr or self.use_optical_flow_flatten

        if use_flow_estimator:
            flow_kwargs = getattr(self.args, "optical_flow_kwargs", {}) or {}
            self.flow_estimator = create_flow_estimator(
                flow_type=self.args.optical_flow_type,
                checkpoint_path=self.args.optical_flow_ckpt,
                **flow_kwargs,
            )
            self.flow_estimator = self.flow_estimator.to(self.device).eval()
            print(
                f"===> Optical flow: mode={optical_flow_mode}, "
                f"estimator={self.args.optical_flow_type}"
                + (
                    f", flow_flat_layout={self.args.flow_flat_layout}"
                    if self.use_optical_flow_flatten
                    else ""
                )
            )
        else:
            self.flow_estimator = None
            print("===> Optical flow: disabled")

        in_dim = cz * 3 if self.use_optical_flow_warplr else cz * 2
        dim = getattr(self.args, "dim", 1536)
        num_heads = getattr(self.args, "num_heads", 12)
        num_layers = getattr(self.args, "num_layers", None) or getattr(self.args, "depth", 30)

        self.distill_type = getattr(self.args, "distill_type", None)
        use_auxiliary_time = self.distill_type in ("rcgm", "shortcut")

        self.model = WanModel(
            model_type="i2v",
            patch_size=tuple(getattr(self.args, "patch_size_3d", (1, 2, 2))),
            text_len=512,
            in_dim=in_dim,
            use_flow_flat_cond=self.use_optical_flow_flatten,
            dim=dim,
            ffn_dim=getattr(self.args, "ffn_dim", 8960),
            freq_dim=getattr(self.args, "freq_dim", 256),
            text_dim=self.args.enc_dim,
            out_dim=cz,
            num_heads=num_heads,
            num_layers=num_layers,
            window_size=(-1, -1),
            qk_norm=True,
            cross_attn_norm=True,
            eps=1e-6,
            auxiliary_time_cond=use_auxiliary_time,
        ).to(self.device).eval()
        print(f"===> DiT: dim={dim}, depth={num_layers}, heads={num_heads}, in_dim={in_dim}"
              f", auxiliary_time_cond={use_auxiliary_time}")
        if self.distill_type == "gan":
            print(
                f"===> Sampler: GAN one-step (t={float(getattr(self.args, 'gan_t', 1.0))}, "
                f"no CFG), infer_steps 被忽略"
            )

        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
        if self.use_optical_flow_flatten:
            validate_checkpoint_flow_flat_layout(
                checkpoint_path,
                checkpoint,
                layout=self.args.flow_flat_layout,
            )
        if "ema" in checkpoint and getattr(self.args, "use_ema", True):
            state_dict, weight_source = checkpoint["ema"], "EMA"
        else:
            state_dict, weight_source = checkpoint["model"], "model"

        use_lora = (
            self.distill_type == "gan"
            and getattr(self.args, "gan_train_mode", "full") == "lora"
        )
        ckpt_rank = _checkpoint_lora_rank(state_dict)
        assert use_lora == (ckpt_rank is not None), (
            f"config 与 checkpoint 不匹配：config 期望 "
            f"{'LoRA' if use_lora else '全参'} 权重，但 checkpoint 是"
            f"{'LoRA' if ckpt_rank is not None else '全参'}的。"
            f"请改用与该 checkpoint 对应的训练 config。"
        )
        if use_lora:
            lora_rank = int(getattr(self.args, "lora_rank", 32))
            assert lora_rank == ckpt_rank, (
                f"config 的 lora_rank={lora_rank} 与 checkpoint 的 rank={ckpt_rank} 不一致，"
                f"请改用与该 checkpoint 对应的训练 config。"
            )
            injected = inject_lora_into_wanmodel(
                self.model,
                rank=lora_rank,
                alpha=getattr(self.args, "lora_alpha", None),
                dropout=0.0,
            )
            self.model = self.model.to(self.device).eval()
            print(f"===> LoRA: injected {injected} layers (rank={lora_rank})")

        self.model.load_state_dict(state_dict)
        print(f"Loaded {weight_source} weights")

        if self.args.use_venc:
            if self.args.enc_type == "dinov2b":
                self.venc = load_dinov2(self.args, self.device)
            elif self.args.enc_type == "mae":
                self.venc = load_mae(self.args, self.device)
            elif "siglipv2" in self.args.enc_type:
                self.venc = load_siglipv2(self.args, self.device)
            elif "convnext" in self.args.enc_type:
                self.venc = load_convnext(self.args, self.device)
            else:
                raise ValueError(f"Unsupported enc_type: {self.args.enc_type}")
            print(
                f"Loaded visual encoder: {self.args.enc_type}, "
                f"dino_cond_mode={self.args.dino_cond_mode}, "
                f"cond_frames={resolve_dino_cond_frame_indices(self.input_num_frames, self.args)}"
            )
        else:
            self.venc = None

        _meanflow_kwargs = dict(
            flow_ratio=self.args.flow_ratio,
            u_weight=self.args.u_weight,
            time_dist=self.args.time_dist,
            alpha=self.args.alpha,
            z_start=self.args.z_start,
            cfg_ratio=self.args.cfg_ratio,
            cfg_scale=self.args.cfg_scale,
            weak_cond_strength=self.args.weak_cond_strength,
            image_size=self.args.resolution // self.args.downsample_scale,
            channels=self.args.latent_channels,
            channels_infer=self.args.latent_channels,
            interp_type=self.args.interp_type,
            uncond_type=self.args.uncond_type,
            a=self.args.a,
            b=self.args.b,
            norm_p=self.args.normp,
            train_steps=self.args.train_steps,
            accelerator=None,
            t_start=self.args.t_start,
            t_end=self.args.t_end,
            use_cos=self.args.use_cos,
            num_frames=self.latent_num_frames,
            temporal_strategy="shared",
        )
        if self.distill_type in ("rcgm", "shortcut"):
            self.meanflow = MeanFlowDistill(**_meanflow_kwargs, distill_type=self.distill_type)
        else:
            self.meanflow = MeanFlowIR_MemoryEfficient_Video_OpticalFlow(**_meanflow_kwargs)

        if self.vae_type == "wan21":
            self.latents_mean = (
                torch.tensor(self.model_ae.config.latents_mean)
                .view(1, self.model_ae.config.z_dim, 1, 1, 1)
                .to(self.device)
            )
            self.latents_std = (
                1.0
                / torch.tensor(self.model_ae.config.latents_std).view(
                    1, self.model_ae.config.z_dim, 1, 1, 1
                )
            ).to(self.device)
        else:
            mean_cfg = getattr(self.args, "latents_mean", None)
            std_cfg = getattr(self.args, "latents_std", None)
            if mean_cfg is None or std_cfg is None:
                raise ValueError(f"{self.vae_type} 测试需要 config 中的 latents_mean / latents_std")
            if len(mean_cfg) != cz or len(std_cfg) != cz:
                raise ValueError(
                    f"latents_mean/std 长度须为 z_dim={cz}，"
                    f"当前 mean={len(mean_cfg)}, std={len(std_cfg)}"
                )
            self.latents_mean = (
                torch.tensor(mean_cfg[:cz], dtype=torch.float32, device=self.device).view(
                    1, cz, 1, 1, 1
                )
            )
            self.latents_std = (
                torch.ones(1, cz, 1, 1, 1, dtype=torch.float32, device=self.device)
                / torch.tensor(std_cfg[:cz], dtype=torch.float32, device=self.device).view(
                    1, cz, 1, 1, 1
                )
            )

        print(
            f"All models loaded. resolution={self.args.resolution}, "
            f"input_num_frames={self.input_num_frames}, "
            f"latent_num_frames={self.latent_num_frames}"
        )

    def process_single_video(self, frame_list, output_dir=None, return_metrics=True):
        with torch.no_grad():
            set_seed(self.seed)
            lq_video = load_video(frame_list, resolution=self.args.resolution).unsqueeze(0).to(
                self.device
            )
            lq_vid = lq_video
            b_img, c_img, _, _, _ = lq_video.shape
            assert b_img == 1 and c_img == 3, "当前实现假设 batch=1, C=3"

            with get_autocast_ctx(
                "fp32",
                device=self.device.type if hasattr(self.device, "type") else "cuda",
            ):
                if self.args.use_venc:
                    raw_video_255 = (0.5 * lq_video + 0.5) * 255.0
                    z_cond = build_visual_condition_for_video(raw_video_255, self.args, self.venc)
                else:
                    z_cond = None

                z_lq_warped = None
                flow_flat = None
                if self.use_optical_flow_warplr and self.flow_estimator is not None:
                    chunk_size = getattr(self.args, "optical_flow_chunk_size", 4)
                    lq_vid_warped = compute_warped_video(
                        lq_vid, self.flow_estimator, chunk_size=chunk_size
                    )
                    z_lq_warped = self._encode_ae(lq_vid_warped)
                    z_lq_warped = (z_lq_warped - self.latents_mean) * self.latents_std
                if self.use_optical_flow_flatten and self.flow_estimator is not None:
                    chunk_size = getattr(self.args, "optical_flow_chunk_size", 4)
                    target_size = getattr(self.args, "optical_flow_flatten_size", None)
                    flow_flat = compute_flow_flattened(
                        lq_vid,
                        self.flow_estimator,
                        chunk_size=chunk_size,
                        target_size=target_size,
                        layout=self.args.flow_flat_layout,
                    )

                z_lq = self._encode_ae(lq_vid)
                z_lq = (z_lq - self.latents_mean) * self.latents_std
                if self.distill_type == "gan":
                    sr_latent = self._sample_gan_one_step(
                        z_lq,
                        venc_fea=z_cond,
                        lq_warped_video=z_lq_warped,
                        flow_flat=flow_flat,
                    )
                elif self.distill_type in ("rcgm", "shortcut"):
                    sr_latent = self.meanflow.sample_shortcut_fm_video(
                        self.model,
                        z_lq,
                        n_steps=self.args.infer_steps,
                        venc_fea=z_cond,
                        lq_warped_video=z_lq_warped,
                        flow_flat=flow_flat,
                    )
                else:
                    sr_latent = self.meanflow.sample_multistep_fm_video(
                        self.model,
                        z_lq,
                        n_steps=self.args.infer_steps,
                        venc_fea=z_cond,
                        lq_warped_video=z_lq_warped,
                        flow_flat=flow_flat,
                    )
                sr_latent = sr_latent / self.latents_std + self.latents_mean
                sr_vid = self._decode_ae(sr_latent)

            sr_vid = sr_vid.float()
            if output_dir is not None:
                save_video(sr_vid.squeeze(0), frame_list, output_dir)

            metrics = {}
            if return_metrics:
                sr = sr_vid.squeeze(0) if sr_vid.dim() == 5 else sr_vid
                lq = lq_vid.squeeze(0) if lq_vid.dim() == 5 else lq_vid
                sr = sr.permute(1, 0, 2, 3).contiguous()
                lq = lq.permute(1, 0, 2, 3).contiguous()
                t_len = sr.size(0)
                psnr_list, musiq_list = [], []
                for t in range(t_len):
                    sr_01 = ((sr[t] + 1.0) / 2.0).clamp(0.0, 1.0).unsqueeze(0)
                    lq_01 = ((lq[t] + 1.0) / 2.0).clamp(0.0, 1.0).unsqueeze(0)
                    psnr_list.append(self.iqa_psnr(lq_01, sr_01).item())
                    musiq_list.append(self.iqa_musiq(sr_01).item())
                metrics["psnr_per_frame"] = psnr_list
                metrics["musiq_per_frame"] = musiq_list
                metrics["psnr"] = sum(psnr_list) / t_len
                metrics["musiq"] = sum(musiq_list) / t_len
            return sr_vid, metrics

    def _compute_flow_flat_for_clip(self, lq_clip):
        if not self.use_optical_flow_flatten or self.flow_estimator is None:
            return None
        chunk_size = getattr(self.args, "optical_flow_chunk_size", 4)
        target_size = getattr(self.args, "optical_flow_flatten_size", None)
        return compute_flow_flattened(
            lq_clip,
            self.flow_estimator,
            chunk_size=chunk_size,
            target_size=target_size,
            layout=self.args.flow_flat_layout,
        )

    def process_video_with_sliding_window(
        self,
        frame_list,
        output_dir=None,
        clip_len=None,
        stride=None,
        return_metrics=True,
        upscale=4,
        full_resolution=False,
    ):
        """全视频滑窗推理：全局噪声对齐 + 时间窗权重融合。"""
        set_seed(self.seed)
        device = self.device
        group = 4
        timing = {
            "total": 0.0, "load_full": 0.0, "full_encode_for_shape": 0.0,
            "noise_init": 0.0, "window_load": 0.0, "venc": 0.0, "encode": 0.0,
            "dit": 0.0, "decode": 0.0, "blend": 0.0, "save": 0.0, "metrics": 0.0,
            "pure_encode_dit_decode": 0.0, "per_window": [],
        }
        total_t0 = _time_now(device)

        if clip_len is None:
            clip_len = self.input_num_frames
        if stride is None:
            stride = clip_len

        T_orig = len(frame_list)
        if T_orig == 0:
            raise ValueError("Empty frame list.")

        pad = _pad_len_for_wanvae(T_orig, group=group)
        if pad > 0:
            frame_list_pad = list(frame_list) + [frame_list[-1]] * pad
        else:
            frame_list_pad = list(frame_list)
        T_pad = len(frame_list_pad)

        t0 = _time_now(device)
        with torch.no_grad():
            lq_full_pad = (
                load_video(
                    frame_list_pad,
                    resolution=self.args.resolution,
                    upscale=upscale,
                    full_resolution=full_resolution,
                )
                .unsqueeze(0)
                .to(device)
            )
        timing["load_full"] += _elapsed_since(t0, device)
        B, C, T_check, H, W = lq_full_pad.shape
        assert T_check == T_pad

        T_lat_total = 1 + (T_pad - 1) // group

        t0 = _time_now(device)
        with torch.no_grad():
            with get_autocast_ctx(
                "bf16",
                device=device.type if hasattr(device, "type") else "cuda",
            ):
                z_lq_full = self._encode_ae(lq_full_pad)
                z_lq_full = (z_lq_full - self.latents_mean) * self.latents_std
        timing["full_encode_for_shape"] += _elapsed_since(t0, device)

        assert z_lq_full.shape[2] == T_lat_total, (
            f"Latent T mismatch: {z_lq_full.shape[2]} vs {T_lat_total}"
        )
        _, Cz, _, H_lat, W_lat = z_lq_full.shape

        target_dtype = next(self.model.parameters()).dtype

        t0 = _time_now(device)
        channels_infer = (
            self.meanflow.channels_infer
            if hasattr(self.meanflow, "channels_infer")
            else Cz
        )
        z0_global = torch.randn(
            (1, channels_infer, T_lat_total, H_lat, W_lat),
            device=device,
            dtype=target_dtype,
        )
        timing["noise_init"] += _elapsed_since(t0, device)

        sum_frames = torch.zeros((T_pad, 3, H, W), device=device, dtype=torch.float32)
        sum_weights = torch.zeros((T_pad, 1, 1, 1), device=device, dtype=torch.float32)

        overlap = max(0, clip_len - stride)

        windows = make_frame_windows_with_indices(frame_list_pad, clip_len, stride)
        if len(windows) == 0:
            raise ValueError("No windows generated.")

        for w_idx, (start_idx, sub_list) in enumerate(windows):
            win_len = len(sub_list)
            end_idx = start_idx + win_len - 1
            window_timing = {
                "index": w_idx, "start_frame": start_idx, "num_frames": win_len,
                "load": 0.0, "venc": 0.0, "encode": 0.0, "flow": 0.0,
                "dit": 0.0, "decode": 0.0, "blend": 0.0,
                "pure_encode_dit_decode": 0.0,
            }

            is_first = w_idx == 0
            is_last = w_idx == len(windows) - 1

            t0 = _time_now(device)
            with torch.no_grad():
                lq_clip = (
                    load_video(
                        sub_list,
                        resolution=self.args.resolution,
                        upscale=upscale,
                        full_resolution=full_resolution,
                    )
                    .unsqueeze(0)
                    .to(device)
                )
            window_timing["load"] = _elapsed_since(t0, device)
            timing["window_load"] += window_timing["load"]

            with torch.no_grad():
                with get_autocast_ctx(
                    "bf16",
                    device=device.type if hasattr(device, "type") else "cuda",
                ):
                    if getattr(self.args, "use_venc", False) and self.venc is not None:
                        t0 = _time_now(device)
                        raw_clip_255 = (0.5 * lq_clip + 0.5) * 255.0
                        z_cond_clip = build_visual_condition_for_video(
                            raw_clip_255, self.args, self.venc
                        )
                        window_timing["venc"] = _elapsed_since(t0, device)
                        timing["venc"] += window_timing["venc"]
                    else:
                        z_cond_clip = None

                    t0 = _time_now(device)
                    flow_flat_clip = self._compute_flow_flat_for_clip(lq_clip)
                    window_timing["flow"] = _elapsed_since(t0, device)

                    t0 = _time_now(device)
                    z_lq_clip = self._encode_ae(lq_clip)
                    z_lq_clip = (z_lq_clip - self.latents_mean) * self.latents_std
                    window_timing["encode"] = _elapsed_since(t0, device)
                    timing["encode"] += window_timing["encode"]

                    ls = _frame_to_latent_idx_wanvae(start_idx, group=group)
                    le = _frame_to_latent_idx_wanvae(end_idx, group=group) + 1
                    z0_clip = z0_global[:, :, ls:le]

                    if z0_clip.shape[2] != z_lq_clip.shape[2]:
                        raise RuntimeError(
                            f"[Noise Align Error] window pixel [{start_idx},{end_idx}] "
                            f"-> latent [{ls},{le}) gives T={z0_clip.shape[2]}, "
                            f"but z_lq_clip T={z_lq_clip.shape[2]}."
                        )

                    z_lq_warped_clip = None
                    if self.use_optical_flow_warplr and self.flow_estimator is not None:
                        chunk_size = getattr(self.args, "optical_flow_chunk_size", 4)
                        lq_clip_warped = compute_warped_video(
                            lq_clip, self.flow_estimator, chunk_size=chunk_size
                        )
                        z_lq_warped_clip = self._encode_ae(lq_clip_warped)
                        z_lq_warped_clip = (
                            z_lq_warped_clip - self.latents_mean
                        ) * self.latents_std

                    t0 = _time_now(device)
                    if self.distill_type == "gan":
                        sr_latent = self._sample_gan_one_step(
                            z_lq_clip,
                            venc_fea=z_cond_clip,
                            lq_warped_video=z_lq_warped_clip,
                            flow_flat=flow_flat_clip,
                            init_z=z0_clip,
                        )
                    elif self.distill_type in ("rcgm", "shortcut"):
                        sr_latent = self.meanflow.sample_shortcut_fm_video(
                            model=self.model,
                            lq_video=z_lq_clip,
                            venc_fea=z_cond_clip,
                            n_steps=getattr(self.args, "infer_steps", 1),
                            schedule="linear",
                            lq_warped_video=z_lq_warped_clip,
                            flow_flat=flow_flat_clip,
                            init_z=z0_clip,
                        )
                    else:
                        sr_latent = self.meanflow.sample_multistep_fm_video_fullvideo(
                            model=self.model,
                            lq_video=z_lq_clip,
                            venc_fea=z_cond_clip,
                            n_steps=getattr(self.args, "infer_steps", 10),
                            schedule="linear",
                            init_z=z0_clip,
                            lq_warped_video=z_lq_warped_clip,
                            flow_flat=flow_flat_clip,
                        )
                    window_timing["dit"] = _elapsed_since(t0, device)
                    timing["dit"] += window_timing["dit"]

                    t0 = _time_now(device)
                    sr_latent = sr_latent / self.latents_std + self.latents_mean
                    sr_clip = self._decode_ae(sr_latent)
                    sr_clip = sr_clip[:, :, :win_len]
                    window_timing["decode"] = _elapsed_since(t0, device)
                    timing["decode"] += window_timing["decode"]

            t0 = _time_now(device)
            sr_clip = sr_clip.squeeze(0).float()
            sr_clip = sr_clip.permute(1, 0, 2, 3).contiguous()

            w_t = _make_time_window_weights(
                win_len, overlap, is_first, is_last, device=device
            )
            w_t = w_t.view(win_len, 1, 1, 1)

            t_slice = slice(start_idx, start_idx + win_len)
            sum_frames[t_slice] += sr_clip * w_t
            sum_weights[t_slice] += w_t
            window_timing["blend"] = _elapsed_since(t0, device)
            timing["blend"] += window_timing["blend"]
            window_timing["pure_encode_dit_decode"] = (
                window_timing["encode"] + window_timing["dit"] + window_timing["decode"]
            )
            timing["per_window"].append(window_timing)

        sum_weights = torch.clamp(sum_weights, min=1e-6)
        sr_full_pad = sum_frames / sum_weights
        sr_full = sr_full_pad[:T_orig]
        sr_full_vid = sr_full.permute(1, 0, 2, 3).unsqueeze(0).contiguous()

        if output_dir is not None:
            t0 = _time_now(device)
            save_video(sr_full, frame_list[:T_orig], output_dir)
            timing["save"] += _elapsed_since(t0, device)

        metrics = {}
        if return_metrics:
            t0 = _time_now(device)
            lq_full = lq_full_pad[:, :, :T_orig].float()

            sr = sr_full_vid.squeeze(0).permute(1, 0, 2, 3).contiguous()
            lq = lq_full.squeeze(0).permute(1, 0, 2, 3).contiguous()

            T_eff = sr.shape[0]
            psnr_list, musiq_list = [], []
            for t in range(T_eff):
                sr_01 = ((sr[t] + 1.0) / 2.0).clamp(0.0, 1.0).unsqueeze(0)
                lq_01 = ((lq[t] + 1.0) / 2.0).clamp(0.0, 1.0).unsqueeze(0)
                psnr_list.append(self.iqa_psnr(lq_01, sr_01).item())
                musiq_list.append(self.iqa_musiq(sr_01).item())

            metrics["psnr_per_frame"] = psnr_list
            metrics["musiq_per_frame"] = musiq_list
            metrics["psnr"] = sum(psnr_list) / T_eff
            metrics["musiq"] = sum(musiq_list) / T_eff
            timing["metrics"] += _elapsed_since(t0, device)

        timing["pure_encode_dit_decode"] = (
            timing["encode"] + timing["dit"] + timing["decode"]
        )
        timing["total"] = _elapsed_since(total_t0, device)
        metrics["timing"] = timing
        print(
            "[TIMING] "
            f"total={timing['total']:.3f}s, "
            f"load_full={timing['load_full']:.3f}s, "
            f"full_encode={timing['full_encode_for_shape']:.3f}s, "
            f"window_load={timing['window_load']:.3f}s, "
            f"venc={timing['venc']:.3f}s, "
            f"encode={timing['encode']:.3f}s, "
            f"dit={timing['dit']:.3f}s, "
            f"decode={timing['decode']:.3f}s, "
            f"pure_encode_dit_decode={timing['pure_encode_dit_decode']:.3f}s, "
            f"blend={timing['blend']:.3f}s, "
            f"save={timing['save']:.3f}s, "
            f"metrics={timing['metrics']:.3f}s"
        )
        return sr_full_vid, metrics

    def test_directory(
        self,
        input_dir,
        output_dir,
        test_mode="all",
        max_images=None,
        full_video=False,
        clip_stride=None,
        upscale=4,
        full_resolution=False,
    ):
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        dir_type = detect_directory_type(input_path)
        print(f"Detected directory type: {dir_type}")
        if self.input_num_frames > 1 and dir_type != "videos":
            raise ValueError(
                f"num_frames={self.input_num_frames} 需要视频子目录输入，"
                f"但 {input_dir} 被识别为 images。请使用 VideoLQ_centercrop_fullvideo。"
            )
        if self.input_num_frames <= 1 and dir_type != "images":
            print(
                f"[warn] num_frames=1 但输入不是纯图像目录（检测到 {dir_type}），"
                "将按 videos 逻辑处理每个子目录的首帧。"
            )

        clip_len = self.input_num_frames
        if full_video:
            stride_val = clip_stride if clip_stride else max(1, clip_len - 3)
            print(
                f"[INFO] full_video mode: clip_len={clip_len}, "
                f"stride={stride_val}"
            )
        else:
            stride_val = clip_len

        image_files = find_image_files(input_path)
        if dir_type == "images":
            subdirs = {input_path: image_files}
            print(f"Found {len(image_files)} individual images")
        else:
            subdirs = organize_images_by_subdirs(image_files)
            print(f"Found {len(subdirs)} subdirectories with images")

        all_metrics = {"psnr": [], "musiq": []}
        all_timings = []
        processed_count = 0

        for subdir, images in tqdm(subdirs.items(), desc="Processing"):
            if max_images and processed_count >= max_images:
                break
            if not images:
                continue

            if dir_type == "images":
                out_subdir = output_path
                if test_mode == "middle":
                    frame_groups = [[get_middle_image(images)]] if images else []
                elif test_mode == "all":
                    frame_groups = [[img] for img in images]
                else:
                    raise ValueError(f"Unknown test_mode: {test_mode}")

                for grp in frame_groups:
                    if max_images and processed_count >= max_images:
                        break
                    if not grp or grp[0] is None:
                        continue
                    try:
                        _, metrics = self.process_single_video(
                            frame_list=grp, output_dir=out_subdir, return_metrics=True
                        )
                        for key in all_metrics:
                            if key in metrics:
                                all_metrics[key].append(metrics[key])
                        processed_count += 1
                        print(
                            f"Processed image: {grp[0]} -> {out_subdir} | "
                            f"PSNR: {metrics.get('psnr', 0):.2f}, "
                            f"MUSIQ: {metrics.get('musiq', 0):.2f}"
                        )
                    except Exception as e:
                        import traceback

                        print(f"Error processing image {grp[0]}: {e}")
                        print(traceback.format_exc())
                        raise
            else:
                rel_path = subdir.relative_to(input_path)
                out_subdir = output_path / rel_path
                out_subdir.mkdir(parents=True, exist_ok=True)

                if full_video:
                    frame_list = images
                    T_total = len(frame_list)
                    try:
                        _, metrics = self.process_video_with_sliding_window(
                            frame_list=frame_list,
                            output_dir=out_subdir,
                            clip_len=clip_len,
                            stride=stride_val,
                            return_metrics=True,
                            upscale=upscale,
                            full_resolution=full_resolution,
                        )
                        for key in all_metrics:
                            if key in metrics:
                                all_metrics[key].append(metrics[key])
                        if "timing" in metrics:
                            all_timings.append(metrics["timing"])
                        processed_count += 1
                        print(
                            f"Processed video: {subdir} ({T_total} frames, "
                            f"sliding window) -> {out_subdir} | "
                            f"PSNR: {metrics.get('psnr', 0):.2f}, "
                            f"MUSIQ: {metrics.get('musiq', 0):.2f}"
                        )
                    except Exception as e:
                        import traceback

                        print(f"Error processing video {subdir}: {e}")
                        print(traceback.format_exc())
                        raise
                else:
                    if len(images) < self.input_num_frames:
                        raise ValueError(
                            f"{subdir} 只有 {len(images)} 帧，不足以取前 "
                            f"{self.input_num_frames} 帧"
                        )
                    frame_list = images[: self.input_num_frames]
                    try:
                        _, metrics = self.process_single_video(
                            frame_list=frame_list,
                            output_dir=out_subdir,
                            return_metrics=True,
                        )
                        for key in all_metrics:
                            if key in metrics:
                                all_metrics[key].append(metrics[key])
                        processed_count += 1
                        print(
                            f"Processed video: {subdir} "
                            f"(first {len(frame_list)} frames) "
                            f"-> {out_subdir} | "
                            f"PSNR: {metrics.get('psnr', 0):.2f}, "
                            f"MUSIQ: {metrics.get('musiq', 0):.2f}"
                        )
                    except Exception as e:
                        import traceback

                        print(f"Error processing video {subdir}: {e}")
                        print(traceback.format_exc())
                        raise

        if processed_count > 0:
            avg_metrics = {
                key: (sum(values) / len(values) if values else 0.0)
                for key, values in all_metrics.items()
            }
            print(f"\n=== Final Results (processed {processed_count} items) ===")
            print(f"Average PSNR: {avg_metrics['psnr']:.3f}")
            print(f"Average MUSIQ: {avg_metrics['musiq']:.2f}")

            avg_timing = {}
            if all_timings:
                timing_keys = [
                    k for k, v in all_timings[0].items() if isinstance(v, (int, float))
                ]
                for key in timing_keys:
                    avg_timing[key] = (
                        sum(float(t.get(key, 0.0)) for t in all_timings)
                        / len(all_timings)
                    )
                print(
                    "Average Timing: "
                    f"total={avg_timing.get('total', 0.0):.3f}s, "
                    f"pure_encode_dit_decode="
                    f"{avg_timing.get('pure_encode_dit_decode', 0.0):.3f}s, "
                    f"encode={avg_timing.get('encode', 0.0):.3f}s, "
                    f"dit={avg_timing.get('dit', 0.0):.3f}s, "
                    f"decode={avg_timing.get('decode', 0.0):.3f}s"
                )

            results = {
                "processed_count": processed_count,
                "vae_type": self.vae_type,
                "resolution": int(self.args.resolution),
                "num_frames": self.input_num_frames,
                "full_video": full_video,
                "clip_stride": stride_val if full_video else None,
                "input_dir": str(input_path),
                "test_mode": test_mode,
                "average_metrics": avg_metrics,
                "all_metrics": all_metrics,
                "average_timing": avg_timing,
                "all_timings": all_timings,
            }
            results_file = output_path / "test_results.json"
            with open(results_file, "w") as f:
                json.dump(results, f, indent=4)
            print(f"Results saved to {results_file}")
        else:
            print("No items were processed!")


def build_arg_parser(description):
    import argparse

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=str, required=True, help="训练或测试 YAML")
    parser.add_argument("--checkpoint", type=str, required=True, help="DiT checkpoint (.pt)")
    parser.add_argument(
        "--num_frames",
        type=int,
        default=None,
        help="测试帧数；默认读 config.train_num_frames。1=RealSR，>1=VideoLQ fullvideo 前 N 帧",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=None,
        help="测试分辨率；优先级高于 config.resolution（例如 256 训练可在 512 上测）",
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default=None,
        help="可选；默认按 num_frames 选择 RealSR 或 VideoLQ_centercrop_fullvideo",
    )
    parser.add_argument("--output_dir", type=str, required=True, help="结果输出目录")
    parser.add_argument(
        "--test_mode",
        type=str,
        choices=["middle", "all"],
        default="all",
        help="仅单帧图像目录有效；默认 all",
    )
    parser.add_argument("--max_images", type=int, default=None, help="最多处理多少条样本")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--cfg_scale", type=float, default=None)
    parser.add_argument(
        "--wcs",
        type=float,
        default=None,
        help="覆盖 weak_cond_strength（Wan2.1 消融常用）",
    )
    parser.add_argument(
        "--infer_steps",
        type=int,
        default=None,
        help="覆盖推理步数（默认读 config.infer_steps）",
    )
    parser.add_argument(
        "--dino_cond_mode",
        type=str,
        choices=list(DINO_COND_MODES),
        default=None,
        help=(
            "DINO 条件帧选择方式：train=与训练一致（第0帧起每4帧取1帧后平均，默认），"
            "first=只用第0帧，all_avg=每帧都算再平均"
        ),
    )
    parser.add_argument(
        "--flow_flat_layout",
        type=str,
        choices=list(FLOW_FLAT_LAYOUTS),
        default=None,
        help=(
            "flow token 排布，必须和训练一致；默认读 config，缺省为 permuted（正确排布）。"
            "2026-09-10 20:24 之前训练的 checkpoint 要用 wrong_permute"
        ),
    )
    parser.add_argument(
        "--full_video",
        action="store_true",
        default=False,
        help="全视频滑窗模式（全局噪声对齐 + 时间窗权重融合）",
    )
    parser.add_argument(
        "--clip_stride",
        type=int,
        default=None,
        help="滑窗步长（需配合 --full_video；默认 num_frames-3）",
    )
    parser.add_argument(
        "--upscale",
        type=int,
        default=4,
        help="上采样倍数，决定 CenterCrop 大小 = resolution/upscale（默认 4）",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        default=False,
        help="全分辨率模式（不做 CenterCrop，按 upscale 倍上采样后对齐到 16 的倍数）",
    )
    return parser


def main(vae_type, cli_args=None):
    parser = build_arg_parser(f"DiT offline test ({vae_type})")
    args = parser.parse_args(cli_args)

    cfg = load_config(args.config)
    num_frames = args.num_frames
    if num_frames is None:
        num_frames = int(cfg.get("train_num_frames", cfg.get("num_frames", 1)))
    resolution = args.resolution
    if resolution is None:
        resolution = int(cfg.get("resolution", 256))

    input_dir = args.input_dir or resolve_default_input_dir(num_frames)
    print(
        f"[test] vae_type={vae_type}, resolution={resolution}, num_frames={num_frames}, "
        f"input_dir={input_dir}, output_dir={args.output_dir}, "
        f"full_video={args.full_video}, clip_stride={args.clip_stride}"
    )

    tester = VideoSuperResolutionTester(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        vae_type=vae_type,
        device=args.device,
        cfg_scale=args.cfg_scale,
        num_frames=num_frames,
        resolution=resolution,
        wcs=args.wcs,
        dino_cond_mode=args.dino_cond_mode,
        flow_flat_layout=args.flow_flat_layout,
    )
    if args.infer_steps is not None:
        tester.args.infer_steps = args.infer_steps

    tester.test_directory(
        input_dir=input_dir,
        output_dir=args.output_dir,
        test_mode=args.test_mode,
        max_images=args.max_images,
        full_video=args.full_video,
        clip_stride=args.clip_stride,
        upscale=args.upscale,
        full_resolution=args.full,
    )


if __name__ == "__main__":
    raise SystemExit(
        "请使用入口脚本: test_wan_dit_bivae.py / test_wan_dit_causal.py / test_wan_dit_wan21vae.py"
    )
