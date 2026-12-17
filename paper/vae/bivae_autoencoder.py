"""BiVAE (bidirectional decoder) autoencoder used by the paper model.
Extracted verbatim (lines 49-563) from train_wan_ae_9frame_512_webdataset_spatialvidhq_bivae_sft_arbilength_bidirdec_with3dgan_onlydec.py;
only the training-script imports were dropped."""
from typing import List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from diffusers.models.activations import get_activation
from .autoencoder_kl_wan_bivae_bidirdec import AvgDown3D, DupUp3D, WanCausalConv3d, WanBiConv3d, WanRMS_norm, WanUpsample, \
    WanResample, WanResidualBlock, WanAttentionBlock, WanMidBlock, \
        WanResidualDownBlock, WanResidualUpBlock, WanUpBlock, patchify, unpatchify

CACHE_T = 2


class WanEncoder3d(nn.Module):
    """修改版编码器 - 直接输出潜在表示，不输出分布参数"""
    r"""
    A 3D encoder module.

    Args:
        dim (int): The base number of channels in the first layer.
        z_dim (int): The dimensionality of the latent space.
        dim_mult (list of int): Multipliers for the number of channels in each block.
        num_res_blocks (int): Number of residual blocks in each block.
        attn_scales (list of float): Scales at which to apply attention mechanisms.
        temperal_downsample (list of bool): Whether to downsample temporally in each block.
        dropout (float): Dropout rate for the dropout layers.
        non_linearity (str): Type of non-linearity to use.
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        dim=128,
        z_dim=4,  # 注意：这里直接是潜在维度，不再乘以2
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temperal_downsample=[True, True, False],
        dropout=0.0,
        non_linearity: str = "silu",
        is_residual: bool = False,  # wan 2.2 vae use a residual downblock
    ):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_downsample = temperal_downsample
        self.nonlinearity = get_activation(non_linearity)

        # dimensions
        dims = [dim * u for u in [1] + dim_mult]
        scale = 1.0

        # init block
        self.conv_in = WanBiConv3d(in_channels, dims[0], 3, padding=1)

        # downsample blocks
        self.down_blocks = nn.ModuleList([])
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            # residual (+attention) blocks
            if is_residual:
                self.down_blocks.append(
                    WanResidualDownBlock(
                        in_dim,
                        out_dim,
                        dropout,
                        num_res_blocks,
                        temperal_downsample=temperal_downsample[i] if i != len(dim_mult) - 1 else False,
                        down_flag=i != len(dim_mult) - 1,
                    )
                )
            else:
                for _ in range(num_res_blocks):
                    self.down_blocks.append(WanResidualBlock(in_dim, out_dim, dropout))
                    if scale in attn_scales:
                        self.down_blocks.append(WanAttentionBlock(out_dim))
                    in_dim = out_dim

                # downsample block
                if i != len(dim_mult) - 1:
                    mode = "downsample3d" if temperal_downsample[i] else "downsample2d"
                    self.down_blocks.append(WanResample(out_dim, mode=mode))
                    scale /= 2.0

        # middle blocks
        self.mid_block = WanMidBlock(out_dim, dropout, non_linearity, num_layers=1)

        # output blocks
        self.norm_out = WanRMS_norm(out_dim, images=False)
        self.conv_out = WanBiConv3d(out_dim, z_dim, 3, padding=1)

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                # cache last frame of last two chunk
                cache_x = torch.cat([feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
            x = self.conv_in(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv_in(x)

        ## downsamples
        for layer in self.down_blocks:
            if feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        ## middle
        x = self.mid_block(x, feat_cache, feat_idx)

        ## head
        x = self.norm_out(x)
        x = self.nonlinearity(x)
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                # cache last frame of last two chunk
                cache_x = torch.cat([feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
            x = self.conv_out(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv_out(x)
        return x



class WanDecoder3d(nn.Module):
    """WanDecoder3d - 解码器"""
    r"""
    A 3D decoder module.

    Args:
        dim (int): The base number of channels in the first layer.
        z_dim (int): The dimensionality of the latent space.
        dim_mult (list of int): Multipliers for the number of channels in each block.
        num_res_blocks (int): Number of residual blocks in each block.
        attn_scales (list of float): Scales at which to apply attention mechanisms.
        temperal_upsample (list of bool): Whether to upsample temporally in each block.
        dropout (float): Dropout rate for the dropout layers.
        non_linearity (str): Type of non-linearity to use.
    """
    def __init__(
        self,
        dim=128,
        z_dim=4,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temperal_upsample=[False, True, True],
        dropout=0.0,
        non_linearity: str = "silu",
        out_channels: int = 3,
        is_residual: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_upsample = temperal_upsample

        self.nonlinearity = get_activation(non_linearity)

        # dimensions
        dims = [dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]

        # init block
        self.conv_in = WanBiConv3d(z_dim, dims[0], 3, padding=1)

        # middle blocks
        self.mid_block = WanMidBlock(dims[0], dropout, non_linearity, num_layers=1)

        # upsample blocks
        self.up_blocks = nn.ModuleList([])
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            # residual (+attention) blocks
            if i > 0 and not is_residual:
                # wan vae 2.1
                in_dim = in_dim // 2

            # determine if we need upsampling
            up_flag = i != len(dim_mult) - 1
            # determine upsampling mode, if not upsampling, set to None
            upsample_mode = None
            if up_flag and temperal_upsample[i]:
                upsample_mode = "upsample3d"
            elif up_flag:
                upsample_mode = "upsample2d"
            # Create and add the upsampling block
            if is_residual:
                up_block = WanResidualUpBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    num_res_blocks=num_res_blocks,
                    dropout=dropout,
                    temperal_upsample=temperal_upsample[i] if up_flag else False,
                    up_flag=up_flag,
                    non_linearity=non_linearity,
                )
            else:
                up_block = WanUpBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    num_res_blocks=num_res_blocks,
                    dropout=dropout,
                    upsample_mode=upsample_mode,
                    non_linearity=non_linearity,
                )
            self.up_blocks.append(up_block)

        # output blocks
        self.norm_out = WanRMS_norm(out_dim, images=False)
        self.conv_out = WanBiConv3d(out_dim, out_channels, 3, padding=1)

        self.gradient_checkpointing = False

    def forward(self, x, feat_cache=None, feat_idx=[0], first_chunk=False):
        ## conv1
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                # cache last frame of last two chunk
                cache_x = torch.cat([feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
            x = self.conv_in(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv_in(x)

        ## middle
        x = self.mid_block(x, feat_cache, feat_idx)

        ## upsamples
        for up_block in self.up_blocks:
            x = up_block(x, feat_cache, feat_idx, first_chunk=first_chunk)

        ## head
        x = self.norm_out(x)
        x = self.nonlinearity(x)
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()

            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                # cache last frame of last two chunk
                cache_x = torch.cat([feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
            x = self.conv_out(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv_out(x)
        return x


class AutoencoderWan(nn.Module):
    """修改版自编码器 - 移除VAE的概率采样部分"""

    r"""
    A VAE model with KL loss for encoding videos into latents and decoding latent representations into videos.
    Introduced in [Wan 2.1].

    This model inherits from [`ModelMixin`]. Check the superclass documentation for it's generic methods implemented
    for all models (such as downloading or saving).
    """
    
    def __init__(
        self,
        base_dim: int = 96,
        decoder_base_dim: Optional[int] = None,
        z_dim: int = 16,
        dim_mult: Tuple[int] = [1, 2, 4, 4],
        num_res_blocks: int = 2,
        attn_scales: List[float] = [],
        temperal_downsample: List[bool] = [False, True, True],
        dropout: float = 0.0,
        is_residual: bool = False,
        in_channels: int = 3,
        out_channels: int = 3,
        patch_size: Optional[int] = None,
        scale_factor_temporal: Optional[int] = 4,
        scale_factor_spatial: Optional[int] = 8,
    ) -> None:
        super().__init__()

        self.z_dim = z_dim
        self.temperal_downsample = temperal_downsample
        self.temperal_upsample = temperal_downsample[::-1]
        self.patch_size = patch_size

        if decoder_base_dim is None:
            decoder_base_dim = base_dim

        # 编码器：直接输出潜在表示
        self.encoder = WanEncoder3d(
            in_channels=in_channels,
            dim=base_dim,
            z_dim=z_dim,  # 关键修改：不再乘以2
            dim_mult=dim_mult,
            num_res_blocks=num_res_blocks,
            attn_scales=attn_scales,
            temperal_downsample=temperal_downsample,
            dropout=dropout,
            is_residual=is_residual,
        )
        
        # 移除量化卷积层
        # self.quant_conv = WanBiConv3d(z_dim * 2, z_dim * 2, 1)
        # self.post_quant_conv = WanBiConv3d(z_dim, z_dim, 1)

        self.decoder = WanDecoder3d(
            dim=decoder_base_dim,
            z_dim=z_dim,
            dim_mult=dim_mult,
            num_res_blocks=num_res_blocks,
            attn_scales=attn_scales,
            temperal_upsample=self.temperal_upsample,
            dropout=dropout,
            out_channels=out_channels,
            is_residual=is_residual,
        )

        self.spatial_compression_ratio = 2 ** len(self.temperal_downsample)

        # 保留tiling相关配置
        self.use_slicing = False
        self.use_tiling = False
        self.tile_sample_min_height = 256
        self.tile_sample_min_width = 256
        self.tile_sample_stride_height = 192
        self.tile_sample_stride_width = 192

        # Precompute and cache conv counts for encoder and decoder for clear_cache speedup
        self._cached_conv_counts = {
            "decoder": sum(isinstance(m, (WanCausalConv3d, WanBiConv3d)) for m in self.decoder.modules())
            if self.decoder is not None
            else 0,
            "encoder": sum(isinstance(m, (WanCausalConv3d, WanBiConv3d)) for m in self.encoder.modules())
            if self.encoder is not None
            else 0,
        }

    def clear_cache(self):
        """清除特征缓存"""
        # Use cached conv counts for decoder and encoder to avoid re-iterating modules each call
        self._conv_num = self._cached_conv_counts["decoder"]
        self._conv_idx = [0]
        self._feat_map = [None] * self._conv_num
        # cache encode
        self._enc_conv_num = self._cached_conv_counts["encoder"]
        self._enc_conv_idx = [0]
        self._enc_feat_map = [None] * self._enc_conv_num

    def _trim_cache_last_frame(self, feat_map):
        for i, v in enumerate(feat_map):
            if torch.is_tensor(v) and v.dim() == 5 and v.size(2) >= 2:
                feat_map[i] = v[:, :, :-1, :, :].contiguous()

    def _clone_feat_map_for_calc(self, feat_map):
        out = [None] * len(feat_map)
        for i, v in enumerate(feat_map):
            if v is None or isinstance(v, str):
                out[i] = v
            elif torch.is_tensor(v):
                out[i] = v.detach().clone()
            else:
                out[i] = v
        return out

    def _commit_feat_map_from_calc(self, feat_real, feat_calc, has_look: bool):
        new_real = [None] * len(feat_real)

        for i, v in enumerate(feat_calc):
            if v is None:
                new_real[i] = None
                continue
            if isinstance(v, str):
                new_real[i] = v
                continue

            if torch.is_tensor(v) and v.dim() == 5:
                T = v.size(2)

                if has_look and T % 2 == 0 and T >= 2:
                    split = T // 2
                    main_tail = v[:, :, max(0, split - CACHE_T):split, :, :].contiguous()
                else:
                    main_tail = v[:, :, -CACHE_T:, :, :].contiguous()

                if main_tail.size(2) < CACHE_T:
                    if torch.is_tensor(feat_real[i]) and feat_real[i].dim() == 5 and feat_real[i].size(2) >= 1:
                        pad1 = feat_real[i][:, :, -1:, :, :].to(main_tail.device, main_tail.dtype)
                    else:
                        pad1 = torch.zeros_like(main_tail[:, :, :1, :, :])
                    main_tail = torch.cat([pad1, main_tail], dim=2).contiguous()

                new_real[i] = main_tail.detach().contiguous()
            else:
                new_real[i] = v

        return new_real

    def encode(self, x: torch.Tensor):
        """编码：直接返回潜在表示（增加lookahead=1，保证chunk末帧看到下一chunk首帧）"""
        _, _, num_frame, height, width = x.shape

        if self.use_tiling and (width > self.tile_sample_min_width or height > self.tile_sample_min_height):
            return self.tiled_encode(x)

        self.clear_cache()
        if self.patch_size is not None:
            x = patchify(x, patch_size=self.patch_size)

        iter_ = 1 + (num_frame - 1) // 4

        outs = []
        for i in range(iter_):
            self._enc_conv_idx = [0]

            if i == 0:
                start = 0
                main_len = 1
            else:
                start = 1 + 4 * (i - 1)
                main_len = min(4, num_frame - start)

            end_main = start + main_len

            has_look = end_main < num_frame
            end_ext = end_main + (1 if has_look else 0)

            x_ext = x[:, :, start:end_ext, :, :]

            out_ext = self.encoder(x_ext, feat_cache=self._enc_feat_map, feat_idx=self._enc_conv_idx)

            outs.append(out_ext[:, :, :1, :, :])

            if has_look:
                self._trim_cache_last_frame(self._enc_feat_map)

        out = torch.cat(outs, dim=2)

        self.clear_cache()
        return out

    def decode(self, z: torch.Tensor, lookahead: int = 1):
        """
        lookahead=1: 每步输入(main + next)两个latent参与计算，但只保留main输出，并且cache只推进main。
        """
        _, _, num_frame, height, width = z.shape

        if self.use_tiling:
            return self.tiled_decode(z)

        self.clear_cache()

        feat_map_real = self._feat_map
        outs = []

        for i in range(num_frame):
            has_look = (lookahead > 0) and (i + 1 < num_frame)

            if has_look:
                z_ext = torch.cat([z[:, :, i:i+1, :, :], z[:, :, i+1:i+2, :, :]], dim=2)
            else:
                z_ext = z[:, :, i:i+1, :, :]

            feat_map_calc = self._clone_feat_map_for_calc(feat_map_real)

            conv_idx = [0]
            y_ext = self.decoder(
                z_ext,
                feat_cache=feat_map_calc,
                feat_idx=conv_idx,
                first_chunk=(i == 0),
            )

            if has_look:
                if i == 0:
                    y_main = y_ext[:, :, :1, :, :]
                else:
                    y_main = y_ext[:, :, :4, :, :]
            else:
                y_main = y_ext

            outs.append(y_main)

            feat_map_real = self._commit_feat_map_from_calc(
                feat_real=feat_map_real,
                feat_calc=feat_map_calc,
                has_look=has_look,
            )

        out = torch.cat(outs, dim=2)
        if self.patch_size is not None:
            out = unpatchify(out, patch_size=self.patch_size)

        out = torch.clamp(out, min=-1.0, max=1.0)
        self.clear_cache()
        return out

    def forward(self, sample: torch.Tensor):
        """AE前向传播：编码 -> 解码"""
        # 编码
        latent = self.encode(sample)
        # 解码
        # print("latent.shape: {}".format(latent.shape))
        reconstructed = self.decode(latent)
        return reconstructed

    # TODO: 需要修改tiled_encode和tiled_decode方法，移除量化卷积相关代码
    # [这里省略tiled方法的修改，但需要类似地移除quant_conv和post_quant_conv]
