"""Helpers shared by training (train_vsr_dit.py / train_vsr_dit_gan.py) and inference (test_vsr_dit.py):
DINOv2-B condition, FC VAE loading and latent normalization. Moved verbatim out of train_vsr_dit.py."""
import torch
import torch.nn as nn
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torchvision.transforms import Normalize

from models.wan_vsr_dit import chunk_attention_ranges
from vae.autoencoder_kl_wan_future_cache import AutoencoderWan


# ---------------------------------------------------------------------------
# DINOv2-B condition
# ---------------------------------------------------------------------------
def load_dinov2b(resolution, device):
    from timm.layers.pos_embed import resample_abs_pos_embed
    encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
    del encoder.head
    patch_resolution = 16 * (resolution // 256)
    encoder.pos_embed.data = resample_abs_pos_embed(encoder.pos_embed.data, [patch_resolution, patch_resolution])
    encoder.head = nn.Identity()
    return encoder.to(device).eval().requires_grad_(False)


def dino_condition_frame_indices(num_frames):
    """5 -> [0], 9 -> [0, 5], 13 -> [0, 5, 9], 21 -> [0, 5, 9, 13, 17]."""
    return [0] + list(range(5, num_frames, 4))


@torch.no_grad()
def dino_frame_features(frames, dino, layer, resolution):
    """frames: [B, 3, N, H, W] in [-1, 1] -> [B, N, L, 768]: block-`layer` patch tokens of every frame."""
    feats = []
    for i in range(frames.shape[2]):
        x = (frames[:, :, i] * 0.5 + 0.5)
        x = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)(x)
        x = torch.nn.functional.interpolate(x, 224 * (resolution // 256), mode='bicubic')
        x = dino.prepare_tokens_with_masks(x)
        for blk in dino.blocks[:layer + 1]:
            x = blk(x)
        feats.append(x[:, 1:])
    return torch.stack(feats, dim=1)


def dino_condition(lq_vid, dino, layer, resolution):
    """lq_vid: [B, 3, T, H, W] in [-1, 1] -> [B, L, 768]: frame features averaged over the cond frames."""
    idx = dino_condition_frame_indices(lq_vid.shape[2])
    return dino_frame_features(lq_vid[:, :, idx], dino, layer, resolution).mean(dim=1)


def latent_group_first_frame(latent_index):
    """FC VAE latent 0 starts at pixel frame 0; latent k>0 starts at 4k-3."""
    return 0 if latent_index == 0 else 4 * latent_index - 3


def dino_chunk_conditions(lq_vid, dino, layer, resolution, chunk_attn_sizes):
    """One DINO condition per query chunk, aligned with its self-attention K/V latent range."""
    assert chunk_attn_sizes is not None
    T = lq_vid.shape[2]
    assert T > 1 and (T - 1) % 4 == 0, T
    latent_frames = 1 + (T - 1) // 4
    frame_idx = [latent_group_first_frame(k) for k in range(latent_frames)]
    features = dino_frame_features(lq_vid[:, :, frame_idx], dino, layer, resolution)
    conditions = [features[:, lo:end].mean(dim=1)
                  for _, end, lo in chunk_attention_ranges(latent_frames, chunk_attn_sizes)]
    return torch.stack(conditions, dim=1)


def build_dino_condition(lq_vid, dino, layer, resolution, chunk_attn_sizes):
    if chunk_attn_sizes is None:
        return dino_condition(lq_vid, dino, layer, resolution)
    return dino_chunk_conditions(lq_vid, dino, layer, resolution, chunk_attn_sizes)


# ---------------------------------------------------------------------------
# VAE
# ---------------------------------------------------------------------------
def load_vae(path, device):
    vae = AutoencoderWan(base_dim=96, z_dim=16, dim_mult=[1, 2, 4, 4], num_res_blocks=2,
                         temperal_downsample=[False, True, True])
    vae.load_state_dict(torch.load(path, map_location='cpu', weights_only=False)['ema'], strict=True)
    return vae.to(device).eval().requires_grad_(False)


class LatentNorm:
    def __init__(self, mean, std, device):
        self.mean = torch.tensor(mean, dtype=torch.float32, device=device).view(1, -1, 1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32, device=device).view(1, -1, 1, 1, 1)

    def norm(self, z):
        return (z - self.mean) / self.std

    def denorm(self, z):
        return z * self.std + self.mean
