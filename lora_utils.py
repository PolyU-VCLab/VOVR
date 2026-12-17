"""
LoRA utilities for WanModel GAN distillation.

Inject low-rank adapters into transformer block Linear layers while keeping
patch_embedding, head, img_emb, time_embedding, etc. as full-finetune modules.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class LoRALinear(nn.Module):
    """A LoRA-augmented Linear layer: y = W_orig @ x + (B @ A) @ x * (alpha/rank)."""

    def __init__(self, orig_linear: nn.Linear, rank: int, alpha: Optional[float] = None, dropout: float = 0.0):
        super().__init__()
        self.in_features = orig_linear.in_features
        self.out_features = orig_linear.out_features
        self.rank = rank
        self.alpha = alpha if alpha is not None else float(rank)
        self.scaling = self.alpha / self.rank

        self.weight = orig_linear.weight
        self.bias = orig_linear.bias

        self.lora_down = nn.Linear(self.in_features, rank, bias=False)
        self.lora_up = nn.Linear(rank, self.out_features, bias=False)
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        nn.init.kaiming_uniform_(self.lora_down.weight, a=5**0.5)
        nn.init.zeros_(self.lora_up.weight)

    def forward(self, x):
        base_out = F.linear(x, self.weight, self.bias)
        lora_out = self.lora_up(self.lora_down(self.lora_dropout(x))) * self.scaling
        return base_out + lora_out


def inject_lora_into_wanmodel(model, rank: int = 32, alpha: Optional[float] = None, dropout: float = 0.0):
    """
    Inject LoRA into all Linear layers within WanModel's transformer blocks.

    Target modules (per WanAttentionBlock):
      - self_attn.{q, k, v, o}
      - cross_attn.{q, k, v, o}
      - ffn.0, ffn.2

    Returns:
        int: number of injected LoRA layers
    """
    injected = 0
    for block in model.blocks:
        for attn_name in ['self_attn', 'cross_attn']:
            attn_module = getattr(block, attn_name)
            for proj_name in ['q', 'k', 'v', 'o']:
                orig_linear = getattr(attn_module, proj_name)
                if not isinstance(orig_linear, nn.Linear):
                    continue
                lora_linear = LoRALinear(orig_linear, rank, alpha, dropout)
                setattr(attn_module, proj_name, lora_linear)
                injected += 1

        ffn = block.ffn
        if isinstance(ffn[0], nn.Linear):
            block.ffn[0] = LoRALinear(ffn[0], rank, alpha, dropout)
            injected += 1
        if isinstance(ffn[2], nn.Linear):
            block.ffn[2] = LoRALinear(ffn[2], rank, alpha, dropout)
            injected += 1

    return injected


def setup_lora_training(model, tune_norm: bool = True, tune_modulation: bool = True):
    """
    Freeze the backbone and unfreeze only LoRA params + specified modules.

    Always unfrozen:
      - All LoRALinear.lora_down, lora_up parameters
      - patch_embedding, time_embedding, r_time_embedding, time_projection
      - head (WanHead)
      - img_emb (IPAdapterPlusProjectionLayer)
      - flow_proj (if exists)
      - Optionally: norm layers, modulation parameters
    """
    model.requires_grad_(False)

    always_full_finetune = [
        'patch_embedding', 'time_embedding', 'r_time_embedding',
        'time_projection', 'head', 'img_emb', 'flow_proj',
    ]
    for name in always_full_finetune:
        module = getattr(model, name, None)
        if module is not None:
            module.requires_grad_(True)

    for name, param in model.named_parameters():
        if 'lora_down' in name or 'lora_up' in name:
            param.requires_grad = True
        elif tune_norm and ('norm' in name and 'weight' in name):
            param.requires_grad = True
        elif tune_modulation and 'modulation' in name:
            param.requires_grad = True
