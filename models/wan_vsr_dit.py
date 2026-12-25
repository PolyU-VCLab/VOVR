# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
# Modified for VOVR. Upstream portions remain licensed under Apache-2.0.
"""Wan2.2 DiT backbone for latent video super-resolution.

Input  : cat([z_lq, z_t], dim=1)  [B, 2*z_dim, F, H, W]
Context: DINOv2 tokens of the LQ frames [B, N, dino_dim] (cross-attention)
Output : velocity [B, z_dim, F, H, W] (fp32)

Optional window-causal chunk self-attention (`chunk_attn_sizes=[first, chunk, window]`)
with a streaming KV cache, used by the one-step GAN student.
State-dict keys are identical to models/transformer_wan_22_opticalflow*.py (minus flow_proj).
"""
import math

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin

from .wan_attention import attention

__all__ = ['WanVSRModel', 'build_window_causal_chunk_ranges', 'chunk_attention_ranges',
           'window_causal_history_frames', 'parse_chunk_attn_sizes']


# ---------------------------------------------------------------------------
# Window-causal chunk attention (FastVR semantics).
#
# Latent frames are split into chunks: the first `first_chunk` latents, then
# every `chunk` latents. A query in a chunk sees its own chunk bidirectionally
# plus the `(window - 1) * chunk` latent frames right before the chunk start.
# ---------------------------------------------------------------------------
def build_window_causal_chunk_ranges(latent_frames, chunk_size, first_chunk_size=1):
    assert chunk_size > 0 and first_chunk_size > 0 and latent_frames > 0, \
        (latent_frames, chunk_size, first_chunk_size)
    first_end = min(first_chunk_size, latent_frames)
    ranges = [(0, first_end)]
    start = first_end
    while start < latent_frames:
        end = min(start + chunk_size, latent_frames)
        ranges.append((start, end))
        start = end
    return ranges


def window_causal_history_frames(chunk_size, window_size):
    return max(0, (int(window_size) - 1) * int(chunk_size))


def chunk_attention_ranges(latent_frames, sizes):
    """Global (query start, query end, key start) ranges in latent frames."""
    first, chunk, window = parse_chunk_attn_sizes(sizes)
    history = window_causal_history_frames(chunk, window)
    return [(start, end, max(0, start - history))
            for start, end in build_window_causal_chunk_ranges(latent_frames, chunk, first)]


def parse_chunk_attn_sizes(sizes):
    """None or [first_chunk, chunk, window] -> None or a tuple of 3 positive ints."""
    if sizes is None:
        return None
    sizes = tuple(int(s) for s in sizes)
    assert len(sizes) == 3 and min(sizes) > 0, \
        f"chunk_attn_sizes must be 3 positive ints [first, chunk, window], got {sizes}"
    return sizes


@torch.compile
def sinusoidal_embedding_1d(dim, position):
    assert dim % 2 == 0
    half = dim // 2
    position = position.type(torch.float64)
    sinusoid = torch.outer(
        position, torch.pow(10000, -torch.arange(half).to(position).div(half)))
    return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)


@torch.amp.autocast('cuda', enabled=False)
def rope_params(max_seq_len, dim, theta=10000):
    assert dim % 2 == 0
    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta, torch.arange(0, dim, 2).to(torch.float64).div(dim)))
    return torch.polar(torch.ones_like(freqs), freqs)


@torch.amp.autocast('cuda', enabled=False)
def rope_apply(x, grid_size, freqs, frame_offset=0):
    """x: [B, F*H*W, n, d]; one (F, H, W) for the whole batch."""
    b, s, n, c = x.size(0), x.size(1), x.size(2), x.size(3) // 2
    f, h, w = grid_size
    assert s == f * h * w, (s, grid_size)
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    freqs_i = torch.cat([
        freqs[0][frame_offset:frame_offset + f].view(f, 1, 1, -1).expand(f, h, w, -1),
        freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
    ], dim=-1).reshape(1, s, 1, -1)
    x = torch.view_as_complex(x.to(torch.float64).reshape(b, s, n, -1, 2))
    return torch.view_as_real(x * freqs_i).flatten(3).float()


class WanRMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return self._norm(x.float()).type_as(x) * self.weight

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


class WanLayerNorm(nn.LayerNorm):

    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, x):
        return super().forward(x.float()).type_as(x)


class WanSelfAttention(nn.Module):

    def __init__(self, dim, num_heads, qk_norm=True, eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(self, x, grid_size, freqs, chunk_attn=None, kv_cache=None):
        """
        chunk_attn: layout from WanVSRModel._build_chunk_attn; None -> full attention.
        kv_cache:   this layer's streaming cache {'k', 'v'} holding the RoPE'd keys/values
                    of the latent frames right before `chunk_attn['frame_offset']`.
        """
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
        q = self.norm_q(self.q(x)).view(b, s, n, d)
        k = self.norm_k(self.k(x)).view(b, s, n, d)
        v = self.v(x).view(b, s, n, d)

        if chunk_attn is None:
            x = attention(q=rope_apply(q, grid_size, freqs), k=rope_apply(k, grid_size, freqs), v=v)
        else:
            frame_offset = chunk_attn['frame_offset']
            ft = chunk_attn['frame_tokens']
            q = rope_apply(q, grid_size, freqs, frame_offset).type_as(v)
            k = rope_apply(k, grid_size, freqs, frame_offset).type_as(v)
            k_all, v_all = k, v
            if kv_cache is not None and 'k' in kv_cache:
                k_all = torch.cat([kv_cache['k'], k], dim=1)
                v_all = torch.cat([kv_cache['v'], v], dim=1)
            # global latent-frame index of the first key/value token in k_all
            kv_start = frame_offset - (k_all.size(1) - s) // ft

            outs = []
            for start, end, lo in chunk_attn['ranges']:
                assert lo >= kv_start, (
                    f"chunk [{start},{end}) needs history from frame {lo}, "
                    f"but the KV cache only reaches back to frame {kv_start}")
                outs.append(attention(
                    q=q[:, (start - frame_offset) * ft:(end - frame_offset) * ft],
                    k=k_all[:, (lo - kv_start) * ft:(end - kv_start) * ft],
                    v=v_all[:, (lo - kv_start) * ft:(end - kv_start) * ft]))
            x = torch.cat(outs, dim=1)

            if kv_cache is not None and chunk_attn['write_kv_cache']:
                keep = chunk_attn['history_tokens']
                if keep > 0:
                    kv_cache['k'] = k_all[:, -keep:].detach()
                    kv_cache['v'] = v_all[:, -keep:].detach()
                else:
                    kv_cache.pop('k', None)
                    kv_cache.pop('v', None)

        return self.o(x.flatten(2))


class WanCrossAttention(WanSelfAttention):

    def forward(self, x, context):
        b, n, d = x.size(0), self.num_heads, self.head_dim
        q = self.norm_q(self.q(x)).view(b, -1, n, d)
        k = self.norm_k(self.k(context)).view(b, -1, n, d)
        v = self.v(context).view(b, -1, n, d)
        return self.o(attention(q, k, v).flatten(2))


class WanAttentionBlock(nn.Module):

    def __init__(self, dim, ffn_dim, num_heads, qk_norm=True, cross_attn_norm=False, eps=1e-6):
        super().__init__()
        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = WanSelfAttention(dim, num_heads, qk_norm, eps)
        self.norm3 = WanLayerNorm(dim, eps, elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = WanCrossAttention(dim, num_heads, qk_norm, eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(self, x, e, grid_size, freqs, context, chunk_attn=None, kv_cache=None):
        """x: [B, L, C]; e: [B, L, 6, C] fp32."""
        assert e.dtype == torch.float32
        with torch.amp.autocast('cuda', dtype=torch.float32):
            e = (self.modulation.unsqueeze(0) + e).chunk(6, dim=2)

        y = self.self_attn(
            self.norm1(x).float() * (1 + e[1].squeeze(2)) + e[0].squeeze(2),
            grid_size, freqs, chunk_attn=chunk_attn, kv_cache=kv_cache)
        with torch.amp.autocast('cuda', dtype=torch.float32):
            x = x + y * e[2].squeeze(2)

        if chunk_attn is None:
            assert context.dim() == 3, context.shape
            x = x + self.cross_attn(self.norm3(x), context)
        else:
            assert context.dim() == 4 and context.shape[1] == len(chunk_attn['ranges']), \
                (context.shape, chunk_attn['ranges'])
            ft = chunk_attn['frame_tokens']
            offset = chunk_attn['frame_offset']
            norm_x = self.norm3(x)
            cross = []
            for i, (start, end, _) in enumerate(chunk_attn['ranges']):
                lo, hi = (start - offset) * ft, (end - offset) * ft
                cross.append(self.cross_attn(norm_x[:, lo:hi], context[:, i]))
            x = x + torch.cat(cross, dim=1)
        y = self.ffn(self.norm2(x).float() * (1 + e[4].squeeze(2)) + e[3].squeeze(2))
        with torch.amp.autocast('cuda', dtype=torch.float32):
            x = x + y * e[5].squeeze(2)
        return x


class Head(nn.Module):

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, math.prod(patch_size) * out_dim)
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        """x: [B, L, C]; e: [B, L, C] fp32."""
        assert e.dtype == torch.float32
        with torch.amp.autocast('cuda', dtype=torch.float32):
            e = (self.modulation.unsqueeze(0) + e.unsqueeze(2)).chunk(2, dim=2)
            x = self.head(self.norm(x) * (1 + e[1].squeeze(2)) + e[0].squeeze(2))
        return x


class MLPProj(nn.Module):

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, in_dim), nn.GELU(),
            nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim))

    def forward(self, image_embeds):
        return self.proj(image_embeds)


class WanVSRModel(ModelMixin, ConfigMixin):

    _no_split_modules = ['WanAttentionBlock']

    @register_to_config
    def __init__(self,
                 z_dim=16,
                 patch_size=(1, 2, 2),
                 dim=1536,
                 ffn_dim=8960,
                 freq_dim=256,
                 num_heads=12,
                 num_layers=30,
                 dino_dim=768,
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6,
                 chunk_attn_sizes=None):
        """
        chunk_attn_sizes: [first_chunk, chunk, window] in latent frames for window-causal
            chunk self-attention; None keeps full spatio-temporal attention.
        """
        super().__init__()
        self.patch_size = tuple(patch_size)
        self.dim = dim
        self.freq_dim = freq_dim
        self.out_dim = z_dim
        self.chunk_attn_sizes = parse_chunk_attn_sizes(chunk_attn_sizes)

        self.patch_embedding = nn.Conv3d(2 * z_dim, dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList([
            WanAttentionBlock(dim, ffn_dim, num_heads, qk_norm, cross_attn_norm, eps)
            for _ in range(num_layers)
        ])
        self.head = Head(dim, z_dim, self.patch_size, eps)
        self.img_emb = MLPProj(dino_dim, dim)

        # not a buffer: .to(dtype) must not cast the complex table
        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        self.freqs = torch.cat([
            rope_params(1024, d - 4 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
        ], dim=1)

        self.gradient_checkpointing = False
        self.gc_every_n = 1
        self.init_weights()

    def enable_gradient_checkpointing(self, every_n=1):
        """every_n=1: all blocks; every_n=k: checkpoint 1 out of every k blocks."""
        self.gradient_checkpointing = True
        self.gc_every_n = int(every_n)

    def forward(self, x, t, clip_fea, kv_cache=None, frame_offset=0, write_kv_cache=False):
        """
        x:        [B, 2*z_dim, F, H, W] = cat([z_lq, z_t], dim=1)
        t:        [B] flow time in [0, 1]
        clip_fea: [B, N, dino_dim] for full attention; [B, K, N, dino_dim] for K chunks
        kv_cache: streaming cache from new_kv_cache() (requires chunk_attn_sizes); x must then
                  hold whole chunks starting at latent frame `frame_offset`.
        Returns [B, z_dim, F, H, W] fp32.
        """
        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        x = self.patch_embedding(x)
        grid_size = tuple(x.shape[2:])
        x = x.flatten(2).transpose(1, 2)
        b, seq_len = x.shape[:2]

        assert t.shape == (b,), t.shape
        with torch.amp.autocast('cuda', dtype=torch.float32):
            e = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, t.unsqueeze(1).expand(b, seq_len).flatten())
                .unflatten(0, (b, seq_len)).float())
            e0 = self.time_projection(e).unflatten(2, (6, self.dim))
            assert e.dtype == torch.float32 and e0.dtype == torch.float32

        chunk_attn = self._build_chunk_attn(grid_size, frame_offset, write_kv_cache)
        if chunk_attn is None:
            assert clip_fea.dim() == 3, clip_fea.shape
        else:
            assert clip_fea.dim() == 4 and clip_fea.shape[1] == len(chunk_attn['ranges']), \
                (clip_fea.shape, chunk_attn['ranges'])
        context = self.img_emb(clip_fea)
        if kv_cache is not None:
            assert chunk_attn is not None, "kv_cache streaming requires chunk_attn_sizes"
            assert len(kv_cache) == len(self.blocks)

        for i, block in enumerate(self.blocks):
            layer_cache = kv_cache[i] if kv_cache is not None else None
            if self.gradient_checkpointing and self.training and i % self.gc_every_n == 0:
                x = torch_checkpoint(block, x, e0, grid_size, self.freqs, context, chunk_attn, layer_cache,
                                     use_reentrant=False)
            else:
                x = block(x, e0, grid_size, self.freqs, context, chunk_attn=chunk_attn, kv_cache=layer_cache)

        x = self.head(x, e)
        return self.unpatchify(x, grid_size).float()

    def new_kv_cache(self):
        """Empty streaming cache: one dict per block, filled by forward(write_kv_cache=True)."""
        return [dict() for _ in self.blocks]

    @torch.no_grad()
    def stream_gan_one_step(self, z_lq, z_t, gan_t, clip_fea):
        """One-step GAN inference chunk by chunk with a self-attn KV cache.
        Same math as one full forward; attention runs in bf16 (wan_attention), so outputs
        differ from the full forward at ~1e-4."""
        assert self.chunk_attn_sizes is not None, "streaming requires chunk_attn_sizes"
        first, chunk, _ = self.chunk_attn_sizes
        expected_chunks = len(build_window_causal_chunk_ranges(z_lq.shape[2], chunk, first))
        assert clip_fea.dim() == 4 and clip_fea.shape[1] == expected_chunks, clip_fea.shape
        kv_cache = self.new_kv_cache()
        t_vec = torch.full((z_lq.shape[0],), gan_t, device=z_lq.device, dtype=z_t.dtype)
        sr_chunks = []
        for i, (start, end) in enumerate(build_window_causal_chunk_ranges(z_lq.shape[2], chunk, first)):
            inp = torch.cat([z_lq[:, :, start:end], z_t[:, :, start:end]], dim=1)
            u = self(inp, t_vec, clip_fea[:, i:i + 1], kv_cache=kv_cache,
                     frame_offset=start, write_kv_cache=True)
            sr_chunks.append(z_t[:, :, start:end] - gan_t * u)
        return torch.cat(sr_chunks, dim=2)

    def _build_chunk_attn(self, grid_size, frame_offset, write_kv_cache):
        if self.chunk_attn_sizes is None:
            return None
        f, h, w = grid_size
        total = int(frame_offset) + f
        assert total <= self.freqs.size(0), \
            f"temporal RoPE table has {self.freqs.size(0)} positions, need {total}"

        _, chunk, window = self.chunk_attn_sizes
        history = window_causal_history_frames(chunk, window)
        ranges = []
        for start, end, lo in chunk_attention_ranges(total, self.chunk_attn_sizes):
            if end <= frame_offset:
                continue
            assert start >= frame_offset, (
                f"frame_offset={frame_offset} falls inside chunk [{start},{end}); "
                f"streaming calls must start on a chunk boundary")
            ranges.append((start, end, lo))
        return dict(
            ranges=ranges,
            frame_offset=int(frame_offset),
            frame_tokens=h * w,
            history_tokens=history * h * w,
            write_kv_cache=bool(write_kv_cache),
        )

    def unpatchify(self, x, grid_size):
        """[B, F*H*W, prod(patch)*C] -> [B, C, F*pf, H*ph, W*pw]"""
        c = self.out_dim
        f, h, w = grid_size
        x = x.view(x.size(0), f, h, w, *self.patch_size, c)
        x = torch.einsum('bfhwpqrc->bcfphqwr', x)
        return x.reshape(x.size(0), c, *[i * j for i, j in zip(grid_size, self.patch_size)])

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
        nn.init.zeros_(self.head.head.weight)
