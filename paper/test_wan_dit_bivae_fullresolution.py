#!/usr/bin/env python3
"""Full-resolution V2V inference using spatial tiles and overlap blending.

The existing test_wan_dit_bivae.py and test_wan_dit_core.py are intentionally
left unchanged. This entry point keeps their temporal-window semantics while
bounding GPU memory with an end-to-end pixel-space tile:

    pixel tile -> BiVAE encode -> DiT -> BiVAE decode -> pixel-space blend
"""

import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from accelerate.utils import set_seed
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

from component_profiler import install_v2v_component_profiler

from video_writer import Mp4TensorWriter as AsyncX265TensorWriter

from test_wan_dit_core import (
    VideoSuperResolutionTester,
    _frame_to_latent_idx_wanvae,
    _make_time_window_weights,
    _pad_len_for_wanvae,
    build_arg_parser,
    build_visual_condition_for_video,
    detect_directory_type,
    find_image_files,
    get_autocast_ctx,
    load_config,
    load_video,
    organize_images_by_subdirs,
    preprocess_raw_image,
    resolve_dino_cond_frame_indices,
)


ALIGNMENT = 16  # VAE spatial factor 8 * DiT patch size 2.
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
SEEDVR2_TILE_H = 720
SEEDVR2_TILE_W = 1280


def wavelet_blur(image, radius):
    kernel_vals = [
        [0.0625, 0.125, 0.0625],
        [0.125, 0.25, 0.125],
        [0.0625, 0.125, 0.0625],
    ]
    kernel = torch.tensor(kernel_vals, dtype=image.dtype, device=image.device)
    kernel = kernel[None, None].repeat(3, 1, 1, 1)
    image = F.pad(image, (radius, radius, radius, radius), mode="replicate")
    return F.conv2d(image, kernel, groups=3, dilation=radius)


def wavelet_reconstruction(content_feat, style_feat, levels=5):
    """Keep content high-freq, take style (LQ) low-freq. Tensors: [N,3,H,W] in [-1,1]."""
    content_high = torch.zeros_like(content_feat)
    image = content_feat
    for i in range(levels):
        low = wavelet_blur(image, 2**i)
        content_high = content_high + (image - low)
        image = low
    style_low = style_feat
    for i in range(levels):
        style_low = wavelet_blur(style_low, 2**i)
    return content_high + style_low


def apply_wavelet_colorfix(sr, lq):
    """sr/lq: [T,3,H,W] in [-1,1]."""
    return wavelet_reconstruction(sr, lq).clamp(-1.0, 1.0)


class MemoryFrame:
    """In-memory RGB uint8 frame so mp4 inputs never touch a PNG dump."""

    __slots__ = ("array", "name")

    def __init__(self, array, name):
        self.array = array
        self.name = name


def _is_video_file(path):
    return Path(path).is_file() and Path(path).suffix.lower() in VIDEO_SUFFIXES


def _frame_wh(frame):
    if isinstance(frame, MemoryFrame):
        height, width = frame.array.shape[:2]
        return width, height
    with Image.open(str(frame)) as image:
        return image.size


def _frame_name(frame):
    if isinstance(frame, MemoryFrame):
        return frame.name
    return Path(frame).name


def _frame_to_01_tensor(frame):
    if isinstance(frame, MemoryFrame):
        array = np.ascontiguousarray(frame.array)
        return torch.from_numpy(array).permute(2, 0, 1).float().div_(255.0)
    with Image.open(str(frame)) as image:
        return transforms.ToTensor()(image.convert("RGB"))


def decode_video_to_memory(video_path):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"无法打开视频：{video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = []
    index = 0
    try:
        while True:
            ok, frame_bgr = capture.read()
            if not ok:
                break
            frames.append(
                MemoryFrame(
                    cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB),
                    f"{index:08d}.png",
                )
            )
            index += 1
    finally:
        capture.release()
    if not frames:
        raise ValueError(f"空视频：{video_path}")
    return frames, (fps if fps > 1e-3 else 24.0)


def collect_fullresolution_jobs(input_path):
    """Yield (relative_id, source_or_None, png_frame_list_or_None)."""
    input_path = Path(input_path)
    if _is_video_file(input_path):
        yield input_path.stem, input_path, None
        return

    if not input_path.is_dir():
        raise ValueError(f"input_dir 不存在：{input_path}")

    video_files = sorted(
        path
        for path in input_path.iterdir()
        if _is_video_file(path) and not path.name.startswith(".")
    )
    if video_files:
        for video_path in video_files:
            yield video_path.stem, video_path, None
        return

    if detect_directory_type(input_path) != "videos":
        raise ValueError("该入口支持：单个视频、视频文件目录，或包含帧子目录的视频数据")
    subdirs = organize_images_by_subdirs(find_image_files(input_path))
    for subdir, frame_list in subdirs.items():
        yield str(subdir.relative_to(input_path)), None, frame_list


def _aligned_size(value, alignment=ALIGNMENT):
    return math.ceil(value / alignment) * alignment


def _make_starts(length, tile_size, overlap):
    if length <= tile_size:
        return [0]
    stride = tile_size - overlap
    starts = list(range(0, length - tile_size + 1, stride))
    last = length - tile_size
    if starts[-1] != last:
        starts.append(last)
    return sorted(set(starts))


def _cosine_ramp(length, rising, device="cpu"):
    if length <= 0:
        return torch.empty(0, device=device, dtype=torch.float32)
    phase = torch.linspace(0.0, math.pi, length + 2, device=device)[1:-1]
    ramp = 0.5 - 0.5 * torch.cos(phase)
    return ramp if rising else ramp.flip(0)


def _tile_weight(y_index, x_index, y_starts, x_starts, tile_h, tile_w):
    """Flat-center 2D cosine feather using the actual neighboring overlap."""
    wy = torch.ones(tile_h, dtype=torch.float32)
    wx = torch.ones(tile_w, dtype=torch.float32)

    if y_index > 0:
        top_overlap = y_starts[y_index - 1] + tile_h - y_starts[y_index]
        wy[:top_overlap] = torch.minimum(
            wy[:top_overlap], _cosine_ramp(top_overlap, rising=True)
        )
    if y_index + 1 < len(y_starts):
        bottom_overlap = y_starts[y_index] + tile_h - y_starts[y_index + 1]
        wy[-bottom_overlap:] = torch.minimum(
            wy[-bottom_overlap:], _cosine_ramp(bottom_overlap, rising=False)
        )
    if x_index > 0:
        left_overlap = x_starts[x_index - 1] + tile_w - x_starts[x_index]
        wx[:left_overlap] = torch.minimum(
            wx[:left_overlap], _cosine_ramp(left_overlap, rising=True)
        )
    if x_index + 1 < len(x_starts):
        right_overlap = x_starts[x_index] + tile_w - x_starts[x_index + 1]
        wx[-right_overlap:] = torch.minimum(
            wx[-right_overlap:], _cosine_ramp(right_overlap, rising=False)
        )
    return wy[:, None] * wx[None, :]


def _temporal_windows(total_frames, clip_len, stride):
    if total_frames <= clip_len:
        return [(0, total_frames)]
    starts = list(range(0, total_frames - clip_len + 1, stride))
    last = total_frames - clip_len
    if starts[-1] != last:
        starts.append(last)
    return [(start, clip_len) for start in sorted(set(starts))]


class FullResolutionTiledTester(VideoSuperResolutionTester):
    def __init__(
        self,
        *args,
        tile_size=512,
        tile_overlap=128,
        center_tile_only=False,
        global_dino=True,
        global_flow=True,
        tile_batch_size=1,
        vae_only=False,
        no_temporal_tile=False,
        colorfix=False,
        full_vae=False,
        tile_height=None,
        tile_width=None,
        **kwargs,
    ):
        super().__init__(*args, vae_only=vae_only, **kwargs)
        self.tile_size = int(tile_size)
        self.tile_height = int(tile_height) if tile_height else self.tile_size
        self.tile_width = int(tile_width) if tile_width else self.tile_size
        self.vae_only = bool(vae_only)
        self.no_temporal_tile = bool(no_temporal_tile)
        self.colorfix = bool(colorfix)
        self.full_vae = bool(full_vae)
        self.tile_overlap = int(tile_overlap)
        self.center_tile_only = bool(center_tile_only)
        self.global_dino = bool(global_dino)
        self.global_flow = bool(global_flow)
        self.tile_batch_size = max(1, int(tile_batch_size))
        self._active_writer = None

        for name, value in (
            ("tile_size", self.tile_size),
            ("tile_height", self.tile_height),
            ("tile_width", self.tile_width),
        ):
            if value <= 0 or value % ALIGNMENT:
                raise ValueError(f"{name} 必须是正数且能被 {ALIGNMENT} 整除")
        min_tile = min(self.tile_height, self.tile_width)
        if not 0 <= self.tile_overlap < min_tile:
            raise ValueError("tile_overlap 必须满足 0 <= overlap < min(tile_h, tile_w)")
        if self.tile_overlap % ALIGNMENT:
            raise ValueError(f"tile_overlap 必须能被 {ALIGNMENT} 整除")
        if (self.tile_height - self.tile_overlap) % ALIGNMENT:
            raise ValueError("tile height stride 必须能被 16 整除")
        if (self.tile_width - self.tile_overlap) % ALIGNMENT:
            raise ValueError("tile width stride 必须能被 16 整除")
        if self.use_optical_flow_warplr:
            raise NotImplementedError("空间切片首版暂不支持 optical_flow_mode=warplr")

    def _canvas_size(self, frame_path, upscale):
        if self.center_tile_only:
            return int(self.args.resolution), int(self.args.resolution)
        width, height = _frame_wh(frame_path)
        return _aligned_size(height * upscale), _aligned_size(width * upscale)

    def _load_full_frame(self, frame_path, out_h, out_w):
        frame = _frame_to_01_tensor(frame_path)
        frame = transforms.functional.resize(
            frame,
            [out_h, out_w],
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        )
        return frame.mul(2.0).sub(1.0)

    def _load_clip_canvas(self, frame_list, out_h, out_w, upscale):
        if self.center_tile_only:
            return load_video(
                frame_list,
                resolution=self.args.resolution,
                upscale=upscale,
                full_resolution=False,
            ).unsqueeze(0)

        frames = []
        for frame_path in frame_list:
            frames.append(self._load_full_frame(frame_path, out_h, out_w))
        return torch.stack(frames, dim=1).unsqueeze(0)

    def _global_dino_condition(self, clip_canvas):
        if not self.args.use_venc or self.venc is None:
            return None
        features = []
        for frame_index in resolve_dino_cond_frame_indices(
            clip_canvas.shape[2], self.args
        ):
            frame = (clip_canvas[:, :, frame_index].to(self.device) + 1.0) * 127.5
            frame = preprocess_raw_image(frame, self.args, enc_type=self.args.enc_type)
            feature_dict, normalized = self.venc.forward_with_features(frame)
            if getattr(self.args, "layer_dinov2b", -1) == -1:
                features.append(normalized)
            else:
                features.append(feature_dict[f"layer_{self.args.layer_dinov2b}"])
            del frame, feature_dict, normalized
        return torch.stack(features, dim=2).mean(dim=2)

    def _global_flow_fields(self, frame_list):
        """Estimate flow once at original LR; preserve fields for tile sampling."""
        if not self.use_optical_flow_flatten or self.flow_estimator is None:
            return None

        if torch.is_tensor(frame_list):
            lr_video = frame_list.to(self.device, non_blocking=True)
        else:
            frames = [_frame_to_01_tensor(frame_path) for frame_path in frame_list]
            lr_video = torch.stack(frames, dim=1).unsqueeze(0).to(self.device)
        lr_video = lr_video.mul(2.0).sub(1.0)

        batch, channels, num_frames, height, width = lr_video.shape
        chunk_size = int(getattr(self.args, "optical_flow_chunk_size", 4))
        num_chunks = (num_frames - 1) // chunk_size
        if num_frames != 1 + num_chunks * chunk_size:
            raise ValueError(
                f"光流要求 T=1+N*{chunk_size}，当前窗口帧数为 {num_frames}"
            )

        lr_255 = (lr_video + 1.0) * 127.5
        fields = []
        for chunk_index in range(num_chunks):
            start = 1 + chunk_index * chunk_size
            target_indices = list(range(start + 1, start + chunk_size))
            pair_count = len(target_indices)
            anchor = (
                lr_255[:, :, start]
                .unsqueeze(0)
                .expand(pair_count, -1, -1, -1, -1)
                .reshape(pair_count * batch, channels, height, width)
            )
            targets = torch.stack(
                [lr_255[:, :, index] for index in target_indices], dim=0
            ).reshape(pair_count * batch, channels, height, width)
            flow = self.flow_estimator.estimate_flow(targets, anchor)
            flow = flow.reshape(pair_count, batch, 2, height, width)
            fields.extend(flow[index] for index in range(pair_count))

        del lr_video, lr_255
        if not fields:
            return None
        return torch.stack(fields, dim=1)  # [B, N_flow, 2, H_lr, W_lr]

    def _flow_tokens_for_tile(self, fields, y0, x0, tile_h, tile_w, out_h, out_w):
        if fields is None:
            return None
        target_size = getattr(self.args, "optical_flow_flatten_size", None)
        if target_size is None:
            raise ValueError("整图切片要求配置 optical_flow_flatten_size")
        target_h, target_w = int(target_size[0]), int(target_size[1])

        batch, num_fields, _, lr_h, lr_w = fields.shape
        ys = (torch.arange(target_h, device=fields.device) + 0.5) / target_h
        xs = (torch.arange(target_w, device=fields.device) + 0.5) / target_w
        ys = (y0 + ys * tile_h) / out_h * 2.0 - 1.0
        xs = (x0 + xs * tile_w) / out_w * 2.0 - 1.0
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)

        packed = fields.reshape(batch, num_fields * 2, lr_h, lr_w)
        sampled = F.grid_sample(
            packed, grid, mode="bilinear", padding_mode="border", align_corners=False
        )
        sampled[:, 0::2] *= out_w / lr_w
        sampled[:, 1::2] *= out_h / lr_h
        sampled = sampled.reshape(batch, num_fields, 2, target_h, target_w)

        layout = self.args.flow_flat_layout
        if layout == "permuted":
            return sampled.permute(0, 1, 3, 4, 2).contiguous().reshape(batch, -1, 2)
        if layout == "wrong_permute":
            return sampled.reshape(batch, -1, 2).contiguous()
        raise ValueError(f"未知 flow_flat_layout: {layout}")

    def _sample_tile(self, tile_video, z0_tile, dino_condition, flow_tokens):
        if self.vae_only:
            return self._decode_ae(self._encode_ae(tile_video))[
                :, :, : tile_video.shape[2]
            ]
        z_lq = self._encode_ae(tile_video)
        z_lq = (z_lq - self.latents_mean) * self.latents_std
        if z_lq.shape != z0_tile.shape:
            raise RuntimeError(
                f"tile noise shape {tuple(z0_tile.shape)} != latent {tuple(z_lq.shape)}"
            )

        if self.distill_type == "gan":
            sr_latent = self._sample_gan_one_step(
                z_lq,
                venc_fea=dino_condition,
                flow_flat=flow_tokens,
                init_z=z0_tile,
            )
        elif self.distill_type in ("rcgm", "shortcut"):
            sr_latent = self.meanflow.sample_shortcut_fm_video(
                model=self.model,
                lq_video=z_lq,
                venc_fea=dino_condition,
                n_steps=getattr(self.args, "infer_steps", 1),
                schedule="linear",
                flow_flat=flow_tokens,
                init_z=z0_tile,
            )
        else:
            sr_latent = self.meanflow.sample_multistep_fm_video_fullvideo(
                model=self.model,
                lq_video=z_lq,
                venc_fea=dino_condition,
                n_steps=getattr(self.args, "infer_steps", 10),
                schedule="linear",
                init_z=z0_tile,
                flow_flat=flow_tokens,
            )

        sr_latent = sr_latent / self.latents_std + self.latents_mean
        return self._decode_ae(sr_latent)[:, :, : tile_video.shape[2]]

    def _save_frame(self, frame, source_path, output_dir):
        if self._active_writer is not None:
            self._active_writer.append_tensor(frame)
            return
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        image = transforms.ToPILImage()(frame.add(1.0).div(2.0).clamp(0.0, 1.0))
        image.save(output_dir / _frame_name(source_path))

    @torch.no_grad()
    def process_video_spatial_tiled(
        self,
        frame_list,
        output_dir,
        clip_len=21,
        stride=18,
        upscale=4,
    ):
        start_time = time.perf_counter()
        set_seed(self.seed)
        output_dir = Path(output_dir)
        original_frames = len(frame_list)
        if original_frames == 0:
            raise ValueError("输入视频为空")

        pad = _pad_len_for_wanvae(original_frames)
        padded_paths = list(frame_list) + [frame_list[-1]] * pad
        padded_frames = len(padded_paths)
        out_h, out_w = self._canvas_size(frame_list[0], upscale)

        tile_h, tile_w = min(self.tile_height, out_h), min(self.tile_width, out_w)
        y_starts = _make_starts(out_h, tile_h, self.tile_overlap)
        x_starts = _make_starts(out_w, tile_w, self.tile_overlap)
        for value in (*y_starts, *x_starts):
            if value % ALIGNMENT:
                raise ValueError(f"tile 起点 {value} 未按 {ALIGNMENT} 对齐")

        if self.no_temporal_tile:
            temporal_windows = [(0, padded_frames)]
        else:
            temporal_windows = _temporal_windows(padded_frames, clip_len, stride)
        if self.vae_only:
            z0_global = None
        else:
            latent_frames = 1 + (padded_frames - 1) // 4
            target_dtype = next(self.model.parameters()).dtype
            z0_global = torch.randn(
                (
                    1,
                    self.meanflow.channels_infer,
                    latent_frames,
                    out_h // 8,
                    out_w // 8,
                ),
                device=self.device,
                dtype=target_dtype,
            )

        tile_weights = {}
        spatial_weight_sum = torch.zeros(out_h, out_w, dtype=torch.float32)
        for yi, y0 in enumerate(y_starts):
            for xi, x0 in enumerate(x_starts):
                weight = _tile_weight(yi, xi, y_starts, x_starts, tile_h, tile_w)
                tile_weights[(y0, x0)] = weight
                spatial_weight_sum[y0 : y0 + tile_h, x0 : x0 + tile_w] += weight
        spatial_weight_sum.clamp_(min=1e-6)

        # Decode/resize the whole video once; overlapping windows used to redo this.
        full_canvas = self._load_clip_canvas(padded_paths, out_h, out_w, upscale)
        use_cuda = torch.cuda.is_available() and str(self.device).startswith("cuda")
        if use_cuda:
            full_canvas = full_canvas.pin_memory()
        if (not self.vae_only) and self.global_flow and not self.center_tile_only:
            full_lr = torch.stack(
                [_frame_to_01_tensor(frame) for frame in padded_paths],
                dim=1,
            ).unsqueeze(0)
            if use_cuda:
                full_lr = full_lr.pin_memory()
        else:
            full_lr = None

        pending_sum = {}
        pending_weight = {}
        overlap_t = max(0, clip_len - stride)
        tile_positions = [(y0, x0) for y0 in y_starts for x0 in x_starts]
        batch_size = int(getattr(self, "tile_batch_size", 1) or 1)

        collected = [None] * original_frames if self.colorfix else None

        def flush_before(frame_limit):
            ready = sorted(index for index in pending_sum if index < frame_limit)
            for frame_index in ready:
                if frame_index < original_frames:
                    frame = pending_sum[frame_index].div(pending_weight[frame_index])
                    if collected is not None:
                        collected[frame_index] = frame.cpu()
                    else:
                        self._save_frame(frame, frame_list[frame_index], output_dir)
                del pending_sum[frame_index], pending_weight[frame_index]

        for window_index, (frame_start, window_length) in enumerate(
            tqdm(temporal_windows, desc="Temporal windows")
        ):
            is_first = window_index == 0
            is_last = window_index + 1 == len(temporal_windows)
            temporal_weight = _make_time_window_weights(
                window_length, overlap_t, is_first, is_last, device="cpu"
            )

            clip_canvas = full_canvas[:, :, frame_start : frame_start + window_length]
            if (not self.vae_only) and self.global_dino and not self.center_tile_only:
                global_dino = self._global_dino_condition(clip_canvas)
            else:
                global_dino = None
            if (not self.vae_only) and full_lr is not None:
                global_flow = self._global_flow_fields(
                    full_lr[:, :, frame_start : frame_start + window_length]
                )
            else:
                global_flow = None

            window_sum = torch.zeros(
                window_length, 3, out_h, out_w, dtype=torch.float32
            )
            latent_t0 = _frame_to_latent_idx_wanvae(frame_start)
            latent_t1 = _frame_to_latent_idx_wanvae(
                frame_start + window_length - 1
            ) + 1

            for group_start in range(0, len(tile_positions), batch_size):
                positions = tile_positions[group_start : group_start + batch_size]
                tile_batch = torch.cat(
                    [
                        clip_canvas[:, :, :, y0 : y0 + tile_h, x0 : x0 + tile_w]
                        for y0, x0 in positions
                    ],
                    dim=0,
                ).to(self.device, non_blocking=True)
                with get_autocast_ctx("bf16", device="cuda"):
                    if self.vae_only:
                        sr_batch = self._sample_tile(tile_batch, None, None, None)
                        dino_condition = None
                        flow_tokens = None
                        z0_batch = None
                    else:
                        if global_dino is not None:
                            dino_condition = global_dino.expand(
                                len(positions), *global_dino.shape[1:]
                            )
                        elif self.args.use_venc and self.venc is not None:
                            dino_condition = torch.cat(
                                [
                                    build_visual_condition_for_video(
                                        (tile_batch[index : index + 1] + 1.0) * 127.5,
                                        self.args,
                                        self.venc,
                                    )
                                    for index in range(len(positions))
                                ],
                                dim=0,
                            )
                        else:
                            dino_condition = None

                        if global_flow is not None:
                            flow_tokens = torch.cat(
                                [
                                    self._flow_tokens_for_tile(
                                        global_flow,
                                        y0,
                                        x0,
                                        tile_h,
                                        tile_w,
                                        out_h,
                                        out_w,
                                    )
                                    for y0, x0 in positions
                                ],
                                dim=0,
                            )
                        else:
                            flow_tokens = self._compute_flow_flat_for_clip(tile_batch)

                        z0_batch = torch.cat(
                            [
                                z0_global[
                                    :,
                                    :,
                                    latent_t0:latent_t1,
                                    y0 // 8 : (y0 + tile_h) // 8,
                                    x0 // 8 : (x0 + tile_w) // 8,
                                ]
                                for y0, x0 in positions
                            ],
                            dim=0,
                        )
                        sr_batch = self._sample_tile(
                            tile_batch, z0_batch, dino_condition, flow_tokens
                        )

                sr_batch = sr_batch.float().permute(0, 2, 1, 3, 4).cpu()
                for index, (y0, x0) in enumerate(positions):
                    weight = tile_weights[(y0, x0)]
                    window_sum[
                        :, :, y0 : y0 + tile_h, x0 : x0 + tile_w
                    ] += sr_batch[index] * weight[None, None]
                del tile_batch, sr_batch, dino_condition, flow_tokens, z0_batch

            window_output = window_sum / spatial_weight_sum[None, None]
            for local_index in range(window_length):
                global_index = frame_start + local_index
                weight = float(temporal_weight[local_index])
                if global_index not in pending_sum:
                    pending_sum[global_index] = window_output[local_index].mul(weight)
                    pending_weight[global_index] = weight
                else:
                    pending_sum[global_index].add_(
                        window_output[local_index], alpha=weight
                    )
                    pending_weight[global_index] += weight

            next_start = (
                temporal_windows[window_index + 1][0]
                if not is_last
                else padded_frames
            )
            flush_before(next_start)
            del window_sum, window_output, global_dino, global_flow, clip_canvas

        flush_before(padded_frames + 1)
        if collected is not None:
            sr = torch.stack(collected, dim=0)
            lq = full_canvas[0, :, :original_frames].permute(1, 0, 2, 3).cpu()
            sr = apply_wavelet_colorfix(sr, lq)
            for frame_index in range(original_frames):
                self._save_frame(sr[frame_index], frame_list[frame_index], output_dir)
        elapsed = time.perf_counter() - start_time
        print(
            f"[TILED] frames={original_frames}, canvas={out_w}x{out_h}, "
            f"tiles={len(y_starts)}x{len(x_starts)}, tile={tile_w}x{tile_h}, "
            f"overlap={self.tile_overlap}, batch={batch_size}, "
            f"colorfix={self.colorfix}, elapsed={elapsed:.3f}s"
        )
        return {"elapsed": elapsed, "height": out_h, "width": out_w}

    def _latent_window_weights(self, pixel_weight, frame_start, window_length, t0, t1):
        weights = []
        for latent_index in range(t0, t1):
            if latent_index <= 0:
                frames = [0]
            else:
                begin = 1 + 4 * (latent_index - 1)
                frames = list(range(begin, begin + 4))
            values = []
            for frame_index in frames:
                local = frame_index - frame_start
                if 0 <= local < window_length:
                    values.append(float(pixel_weight[local]))
            weights.append(sum(values) / len(values) if values else 1.0)
        return torch.tensor(weights, dtype=torch.float32)

    def _dit_on_latent(self, z_lq, z0_tile, dino_condition, flow_tokens):
        z_lq = (z_lq - self.latents_mean) * self.latents_std
        if self.distill_type == "gan":
            sr_latent = self._sample_gan_one_step(
                z_lq,
                venc_fea=dino_condition,
                flow_flat=flow_tokens,
                init_z=z0_tile,
            )
        else:
            raise NotImplementedError("full_vae 目前只接 GAN one-step")
        return sr_latent / self.latents_std + self.latents_mean

    @torch.no_grad()
    def process_video_fullvae_dit_tiled(
        self,
        frame_list,
        output_dir,
        clip_len=21,
        stride=18,
        upscale=4,
    ):
        start_time = time.perf_counter()
        set_seed(self.seed)
        output_dir = Path(output_dir)
        original_frames = len(frame_list)
        if original_frames == 0:
            raise ValueError("输入视频为空")

        pad = _pad_len_for_wanvae(original_frames)
        padded_paths = list(frame_list) + [frame_list[-1]] * pad
        padded_frames = len(padded_paths)
        out_h, out_w = self._canvas_size(frame_list[0], upscale)
        tile_h, tile_w = min(self.tile_height, out_h), min(self.tile_width, out_w)
        y_starts = _make_starts(out_h, tile_h, self.tile_overlap)
        x_starts = _make_starts(out_w, tile_w, self.tile_overlap)
        temporal_windows = (
            [(0, padded_frames)]
            if self.no_temporal_tile
            else _temporal_windows(padded_frames, clip_len, stride)
        )
        latent_frames = 1 + (padded_frames - 1) // 4
        target_dtype = next(self.model.parameters()).dtype
        z0_global = torch.randn(
            (1, self.meanflow.channels_infer, latent_frames, out_h // 8, out_w // 8),
            device=self.device,
            dtype=target_dtype,
        )

        full_canvas = self._load_clip_canvas(padded_paths, out_h, out_w, upscale)
        use_cuda = torch.cuda.is_available() and str(self.device).startswith("cuda")
        if use_cuda:
            full_canvas = full_canvas.pin_memory()
        if self.global_flow and not self.center_tile_only:
            full_lr = torch.stack(
                [_frame_to_01_tensor(frame) for frame in padded_paths],
                dim=1,
            ).unsqueeze(0)
            if use_cuda:
                full_lr = full_lr.pin_memory()
        else:
            full_lr = None

        print(
            f"[FULL_VAE] encode canvas T={padded_frames} {out_w}x{out_h}, "
            f"DiT windows={len(temporal_windows)} clip={clip_len} stride={stride}, "
            f"spatial={len(y_starts)}x{len(x_starts)} tile={tile_w}x{tile_h}"
        )
        with get_autocast_ctx("bf16", device="cuda"):
            z_lq_full = self._encode_ae(
                full_canvas.to(self.device, non_blocking=True)
            )
        print(f"[FULL_VAE] z_lq {tuple(z_lq_full.shape)}")

        z_sr_sum = torch.zeros_like(z_lq_full, dtype=torch.float32)
        z_sr_weight = torch.zeros(
            latent_frames, out_h // 8, out_w // 8, device=self.device, dtype=torch.float32
        )
        overlap_t = max(0, clip_len - stride)
        tile_positions = [(y0, x0) for y0 in y_starts for x0 in x_starts]
        latent_tile_h, latent_tile_w = tile_h // 8, tile_w // 8

        for window_index, (frame_start, window_length) in enumerate(
            tqdm(temporal_windows, desc="DiT windows")
        ):
            is_first = window_index == 0
            is_last = window_index + 1 == len(temporal_windows)
            temporal_weight = _make_time_window_weights(
                window_length, overlap_t, is_first, is_last, device="cpu"
            )
            clip_canvas = full_canvas[:, :, frame_start : frame_start + window_length]
            global_dino = (
                self._global_dino_condition(clip_canvas)
                if self.global_dino and not self.center_tile_only
                else None
            )
            global_flow = (
                self._global_flow_fields(
                    full_lr[:, :, frame_start : frame_start + window_length]
                )
                if full_lr is not None
                else None
            )
            latent_t0 = _frame_to_latent_idx_wanvae(frame_start)
            latent_t1 = _frame_to_latent_idx_wanvae(frame_start + window_length - 1) + 1
            latent_tw = self._latent_window_weights(
                temporal_weight, frame_start, window_length, latent_t0, latent_t1
            ).to(self.device)

            for y0, x0 in tile_positions:
                ly0, lx0 = y0 // 8, x0 // 8
                z_lq = z_lq_full[
                    :, :, latent_t0:latent_t1, ly0 : ly0 + latent_tile_h, lx0 : lx0 + latent_tile_w
                ]
                z0 = z0_global[
                    :, :, latent_t0:latent_t1, ly0 : ly0 + latent_tile_h, lx0 : lx0 + latent_tile_w
                ]
                if global_dino is not None:
                    dino_condition = global_dino
                elif self.args.use_venc and self.venc is not None:
                    tile_video = clip_canvas[
                        :, :, :, y0 : y0 + tile_h, x0 : x0 + tile_w
                    ].to(self.device, non_blocking=True)
                    dino_condition = build_visual_condition_for_video(
                        (tile_video + 1.0) * 127.5, self.args, self.venc
                    )
                else:
                    dino_condition = None
                if global_flow is not None:
                    flow_tokens = self._flow_tokens_for_tile(
                        global_flow, y0, x0, tile_h, tile_w, out_h, out_w
                    )
                else:
                    flow_tokens = None
                with get_autocast_ctx("bf16", device="cuda"):
                    sr_latent = self._dit_on_latent(
                        z_lq, z0, dino_condition, flow_tokens
                    )
                weight = latent_tw[:, None, None]
                z_sr_sum[
                    :, :, latent_t0:latent_t1, ly0 : ly0 + latent_tile_h, lx0 : lx0 + latent_tile_w
                ] += sr_latent.float() * weight[None, None]
                z_sr_weight[
                    latent_t0:latent_t1, ly0 : ly0 + latent_tile_h, lx0 : lx0 + latent_tile_w
                ] += weight
                del z_lq, z0, sr_latent, dino_condition, flow_tokens
            del clip_canvas, global_dino, global_flow

        z_sr = z_sr_sum / z_sr_weight.clamp(min=1e-6)[None, None]
        print(f"[FULL_VAE] decode z_sr {tuple(z_sr.shape)}")
        with get_autocast_ctx("bf16", device="cuda"):
            sr_video = self._decode_ae(z_sr.to(target_dtype))
        sr_video = sr_video[:, :, :original_frames].float().cpu()
        sr = sr_video[0].permute(1, 0, 2, 3)
        if self.colorfix:
            lq = full_canvas[0, :, :original_frames].permute(1, 0, 2, 3).cpu()
            sr = apply_wavelet_colorfix(sr, lq)
        for frame_index in range(original_frames):
            self._save_frame(sr[frame_index], frame_list[frame_index], output_dir)
        elapsed = time.perf_counter() - start_time
        print(
            f"[FULL_VAE] frames={original_frames}, canvas={out_w}x{out_h}, "
            f"dit_clip={clip_len}, stride={stride}, tiles={len(y_starts)}x{len(x_starts)}, "
            f"tile={tile_w}x{tile_h}, colorfix={self.colorfix}, elapsed={elapsed:.3f}s"
        )
        return {"elapsed": elapsed, "height": out_h, "width": out_w}


def main(cli_args=None):
    parser = build_arg_parser("V2V BiVAE full-resolution spatial-tiled inference")
    parser.add_argument("--tile_size", type=int, default=512)
    parser.add_argument("--tile_overlap", type=int, default=128)
    parser.add_argument(
        "--center_tile_only",
        action="store_true",
        help="兼容性验证：只处理与原入口完全相同的中心 512x512",
    )
    parser.add_argument(
        "--no_global_dino",
        action="store_true",
        help="改为每个空间 tile 单独计算 DINO 条件",
    )
    parser.add_argument(
        "--no_global_flow",
        action="store_true",
        help="改为每个空间 tile 单独估计光流",
    )
    parser.add_argument(
        "--limit_input_frames",
        type=int,
        default=None,
        help="仅用于快速验证：限制每个输入序列实际处理的总帧数",
    )
    parser.add_argument(
        "--tile_batch_size",
        type=int,
        default=1,
        help="同一时间窗内并行的空间 tile 数；>1 更吃显存",
    )
    parser.add_argument(
        "--output_fps",
        type=float,
        default=None,
        help="覆盖输出 mp4 帧率；默认用输入视频 fps，PNG 序列则 24",
    )
    parser.add_argument(
        "--no_skip_existing",
        action="store_true",
        help="即使已有同名 mp4 也重新推理",
    )
    parser.add_argument(
        "--vae_only",
        action="store_true",
        help="只按当前空间/时间分块做 VAE encode/decode，不经过 DiT",
    )
    parser.add_argument(
        "--no_temporal_tile",
        action="store_true",
        help="整段一次送进 VAE，不做 21 帧时间滑窗",
    )
    parser.add_argument(
        "--colorfix",
        action="store_true",
        help="输出前对整段结果做 wavelet colorfix（对齐 LQ 低频）",
    )
    parser.add_argument(
        "--full_vae",
        action="store_true",
        help="整段一次 VAE encode/decode，只对 DiT 按时间/空间窗切",
    )
    parser.add_argument(
        "--dit_num_frames",
        type=int,
        default=None,
        help="DiT 时间窗长度；默认与 --num_frames / 训练 21 帧相同",
    )
    parser.add_argument(
        "--dit_clip_stride",
        type=int,
        default=None,
        help="DiT 时间窗步长；默认与 --clip_stride 相同",
    )
    parser.add_argument(
        "--tile_height",
        type=int,
        default=None,
        help="空间 tile 高；默认等于 --tile_size",
    )
    parser.add_argument(
        "--tile_width",
        type=int,
        default=None,
        help="空间 tile 宽；默认等于 --tile_size",
    )
    parser.add_argument(
        "--profile_components",
        action="store_true",
        help="记录 VAE encode/decode、DiT、DINO、光流的 CUDA 时间",
    )
    parser.add_argument(
        "--disable_optical_flow_runtime",
        action="store_true",
        help="保留原模型结构和权重，但推理时不计算或传入 optical-flow 条件",
    )
    parser.add_argument("--save_format", choices=["png", "mp4"], default="png",
                        help="png: one PNG per frame under <output_dir>/<video>/ (used for the paper metrics); "
                             "mp4: libx264 crf 18")
    args = parser.parse_args(cli_args)

    config = load_config(args.config)
    num_frames = args.num_frames or int(
        config.get("train_num_frames", config.get("num_frames", 1))
    )
    resolution = args.resolution or int(config.get("resolution", 512))
    input_dir = args.input_dir or (
        "/home/notebook/data/group/syj/VideoLQ_centercrop_fullvideo"
    )
    stride = args.clip_stride or max(1, num_frames - 3)
    dit_clip_len = args.dit_num_frames or num_frames
    dit_stride = args.dit_clip_stride or stride

    tester = FullResolutionTiledTester(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        vae_type="bivae",
        device=args.device,
        cfg_scale=args.cfg_scale,
        num_frames=num_frames,
        resolution=resolution,
        wcs=args.wcs,
        dino_cond_mode=args.dino_cond_mode,
        flow_flat_layout=args.flow_flat_layout,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
        center_tile_only=args.center_tile_only,
        global_dino=not args.no_global_dino,
        global_flow=not args.no_global_flow,
        tile_batch_size=args.tile_batch_size,
        vae_only=args.vae_only,
        no_temporal_tile=args.no_temporal_tile,
        colorfix=args.colorfix,
        full_vae=args.full_vae,
        tile_height=args.tile_height,
        tile_width=args.tile_width,
    )
    if args.infer_steps is not None:
        tester.args.infer_steps = args.infer_steps
    if args.disable_optical_flow_runtime:
        tester.flow_estimator = None
        tester.use_optical_flow_warplr = False
        tester.use_optical_flow_flatten = False
        print("===> Optical flow: disabled at runtime (model weights unchanged)")
    profiler = install_v2v_component_profiler(tester, args.profile_components)

    input_path = Path(input_dir)
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    results = []
    for index, (relative, source, png_frames) in enumerate(
        collect_fullresolution_jobs(input_path)
    ):
        if args.max_images is not None and index >= args.max_images:
            break
        output_mp4 = output_root / f"{relative}.mp4"
        done_marker = output_mp4 if args.save_format == "mp4" else output_root / relative / ".done"
        if (
            done_marker.exists()
            and (args.save_format == "png" or done_marker.stat().st_size > 0)
            and not args.no_skip_existing
        ):
            print(f"[{index + 1}] skip existing {output_mp4.name}")
            results.append({"video": str(relative), "skipped": True})
            continue

        if source is not None:
            frame_list, fps = decode_video_to_memory(source)
        else:
            frame_list, fps = list(png_frames), 24.0
        if args.output_fps is not None:
            fps = float(args.output_fps)

        if not args.full_video:
            if len(frame_list) < num_frames:
                raise ValueError(
                    f"{relative} 只有 {len(frame_list)} 帧，不足 num_frames={num_frames}"
                )
            frame_list = frame_list[:num_frames]
        if args.limit_input_frames is not None:
            if args.limit_input_frames <= 0:
                raise ValueError("limit_input_frames 必须大于 0")
            frame_list = frame_list[: args.limit_input_frames]
        print(
            f"[{index + 1}] {relative}: {len(frame_list)} frames -> {output_mp4.name}"
        )
        tester._active_writer = (
            AsyncX265TensorWriter(target_path=output_mp4, fps=fps, max_pending=8)
            if args.save_format == "mp4"
            else None
        )
        profiler.reset()
        if args.profile_components:
            torch.cuda.synchronize()
        profile_start = time.perf_counter()
        try:
            process = (
                tester.process_video_fullvae_dit_tiled
                if args.full_vae
                else tester.process_video_spatial_tiled
            )
            result = process(
                frame_list=frame_list,
                output_dir=output_root / relative,
                clip_len=dit_clip_len,
                stride=dit_stride,
                upscale=args.upscale,
            )
            if tester._active_writer is not None:
                tester._active_writer.close()
            else:
                (output_root / relative / ".done").touch()
            if args.profile_components:
                torch.cuda.synchronize()
                result["profiled_end_to_end_seconds"] = (
                    time.perf_counter() - profile_start
                )
                profile = profiler.summary(
                    frames=len(frame_list),
                    pixels_per_frame=result["height"] * result["width"],
                )
                result["profile"] = profile
                print(f"[PROFILE] {relative}: {json.dumps(profile, ensure_ascii=False)}")
            result["video"] = str(relative)
            result["output"] = str(output_mp4 if args.save_format == "mp4" else output_root / relative)
            results.append(result)
        except Exception:
            if tester._active_writer is not None:
                tester._active_writer.abort()
            raise
        finally:
            tester._active_writer = None

    with open(output_root / "test_results.json", "w") as file:
        json.dump(
            {
                "processed_count": len(results),
                "full_video": args.full_video,
                "center_tile_only": args.center_tile_only,
                "tile_size": args.tile_size,
                "tile_overlap": args.tile_overlap,
                "tile_batch_size": args.tile_batch_size,
                "vae_only": args.vae_only,
                "no_temporal_tile": args.no_temporal_tile,
                "colorfix": args.colorfix,
                "full_vae": args.full_vae,
                "dit_clip_len": dit_clip_len,
                "dit_clip_stride": dit_stride,
                "tile_height": args.tile_height,
                "tile_width": args.tile_width,
                "clip_len": num_frames,
                "clip_stride": stride,
                "profile_components": args.profile_components,
                "disable_optical_flow_runtime": args.disable_optical_flow_runtime,
                "videos": results,
            },
            file,
            indent=2,
        )


if __name__ == "__main__":
    main()
