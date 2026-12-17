"""Offline super-resolution with checkpoints of train_vsr_dit.py (flow matching) and train_vsr_dit_gan.py (one-step GAN).

    python test_vsr_dit.py --exp_args <EXP>/args.json --checkpoint <EXP>/checkpoints/<STEP>.pt \
        --input_type video --input test_video_fordit.txt --output_dir <OUT> [--scale 4] [--resolution -1] [--num_frames -1]

--input_type
  video : an .mp4 file, a directory of .mp4 files, or a .txt list of "<mp4 path> [scale]" lines
          -> <OUT>/<name>.mp4 (libx264 crf 18, yuv420p, source fps)
  frames: a directory; every shallowest sub-directory holding .png files is one video -> same layout under <OUT>
  images: a directory; every .png is an independent 1-frame input -> same relative path under <OUT>
Scale: --scale, else the per-line scale of a .txt list, else 4.
Resolution: --resolution R > 0 requests an R x R SR output and center-crops R/scale square pixels from the LQ input;
R must be divisible by the case's scale and the LQ crop must fit. R = -1 uses the whole LQ frame, then bilinear x scale.
Frames are padded to 4n+1 with the last frame and the canvas is reflect-padded to a multiple of 16; both paddings are
cropped from the output.
Spatial tiles: --tile_size / --tile_overlap are specified in SR pixels. The LQ encoder runs once on the full canvas.
DINO also runs once there, and each DiT tile crops that token grid. DiT outputs are cosine-feathered in latent space,
then the SR decoder runs on each latent tile and the pixels are cosine-feathered the same way. A full-frame FC decode
keeps about 70 GiB of streaming state once its lookahead fills (2560x1920, ~14 frames).
All tiles slice one global noise tensor. GAN checkpoints process each spatial tile temporal chunk by temporal chunk
with a self-attention KV cache; flow-matching checkpoints run each tile once per Euler step with CFG.
VAE: --encoder (default: the run's lq_encoder) / --decoder (default fc) each pick the full FC VAE (fc; args.ae_checkpoint) or the lightweight TAE-bi
(tae; --tae_checkpoint). TAE-bi takes / returns raw FC latents, so the DiT's latent mean / std are unchanged.
--decoder lrdec is the LR-conditioned TAE-bi decoder (--lrdec_checkpoint, tae_bi/train_lrdec.py): it also gets the
padded LQ canvas tile (the DiT's LQ condition, kept on CPU in fp16).
Per-case CUDA-synchronized wall-clock time of every component goes to <OUT>/test_results.json. No metrics.
Outputs are written on a background thread while the next case runs: `total` is the main-thread time (including
`write_wait`, the time spent waiting for the previous case's write), `write` is the background write time.
"""
import argparse
import io
import json
import math
import os
import re
import shutil
import tempfile
import time
from argparse import Namespace
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import islice
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from flow_matching_vsr import FlowMatchingVSR
from lora_utils import inject_lora_into_wanmodel
from models.wan_vsr_dit import WanVSRModel, build_window_causal_chunk_ranges, chunk_attention_ranges
from tae_bi.tae_bi import StreamingTAEBi, load_tae_bi
from tae_bi.tae_bi_lr import StreamingLRDecoder, load_lr_decoder
from vsr_common import (LatentNorm, dino_condition_frame_indices, dino_frame_features,
                        latent_group_first_frame, load_dinov2b, load_vae)

ALIGN = 16                           # VAE /8 x latent 2x2 RoPE pairs
VIDEO_SUFFIXES = ('.mp4', '.mov', '.mkv', '.avi')
PNG_WRITE_WORKERS = 8


class Timer:
    """CUDA-synchronized wall-clock seconds per component; a nested section is excluded from the enclosing one."""

    def __init__(self):
        self.seconds = defaultdict(float)
        self._stack = []

    @contextmanager
    def __call__(self, name):
        torch.cuda.synchronize()
        now = time.perf_counter()
        if self._stack:
            self.seconds[self._stack[-1][0]] += now - self._stack[-1][1]
        self._stack.append([name, now])
        try:
            yield
        finally:
            torch.cuda.synchronize()
            now = time.perf_counter()
            self.seconds[name] += now - self._stack.pop()[1]
            if self._stack:
                self._stack[-1][1] = now


class TAEBiCodec:
    """TAE-bi behind the FC VAE interface. Latents stay in raw FC units (TAE-bi normalises internally), so the DiT's
    LatentNorm is unchanged. Streaming: frames / latents are [B, C, 1, H, W], as FutureCacheVAE.*_stream."""

    def __init__(self, path, device):
        self.m = load_tae_bi(path).to(device).requires_grad_(False)

    def encode(self, video):
        return self.m.encode(video)

    def decode(self, latent):
        return self.m.decode(latent)

    def encode_stream(self, frames):
        s = StreamingTAEBi(self.m)
        for frame in frames:
            for z in s.encode(frame[:, :, 0]):
                yield z[:, :, None]
        for z in s.flush_encoder():
            yield z[:, :, None]

    def decode_stream(self, latents):
        s = StreamingTAEBi(self.m)
        for latent in latents:
            for frame in s.decode(latent[:, :, 0]):
                yield frame[:, :, None]
        for frame in s.flush_decoder():
            yield frame[:, :, None]


class LRDecCodec:
    """LR-conditioned TAE-bi decoder (tae_bi/tae_bi_lr.py), decode only. Needs the LQ the DiT was conditioned on,
    at SR size ([B, 3, T, H, W] in [-1, 1], the padded canvas tile), besides raw FC latents."""

    def __init__(self, path, device):
        self.m = load_lr_decoder(path).to(device).requires_grad_(False)

    def decode(self, latent, lq):
        return self.m(latent, lq)

    def decode_stream(self, latents, lq):
        s = StreamingLRDecoder(self.m, lambda i: lq[:, :, min(i, lq.shape[2] - 1)])
        for latent in latents:
            for frame in s.decode(latent[:, :, 0]):
                yield frame[:, :, None]
        for frame in s.flush():
            yield frame[:, :, None]


def codec_encode(codec, video, mode):
    """Encode a clip either in one call or one frame at a time."""
    if mode == 'full':
        return codec.encode(video)
    latents = [z for z in codec.encode_stream(
        (video[:, :, t:t + 1] for t in range(video.shape[2])))]
    return torch.cat(latents, dim=2)


def codec_decode(codec, latent, mode, lq=None):
    """Decode a latent either in one call or one latent at a time. lq: LQ condition (LRDecCodec only)."""
    extra = () if lq is None else (lq,)
    if mode == 'full':
        return codec.decode(latent, *extra)
    frames = [frame.detach().cpu() for frame in codec.decode_stream(
        (latent[:, :, t:t + 1] for t in range(latent.shape[2])), *extra)]
    return torch.cat(frames, dim=2)


# ---------------------------------------------------------------- cases: (name, reader, scale, writer)

def read_video(path, num_frames):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        frames = [f.to_ndarray(format='rgb24') for f in islice(container.decode(stream), num_frames)]
        return frames, stream.average_rate


def write_video(path, frames, fps):
    """Lossy H.264, same writer as self_collect_eval/bench_baselines.py. yuv420p needs even edges.

    ossfs returns EINVAL when the mp4 muxer seeks back to finish the file, so encode locally and copy.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames[0].shape[:2]
    fd, tmp_name = tempfile.mkstemp(suffix='.mp4')
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with av.open(str(tmp_path), 'w') as container:
            stream = container.add_stream('libx264', rate=fps)
            stream.height, stream.width = height, width
            stream.pix_fmt = 'yuv420p' if width % 2 == 0 and height % 2 == 0 else 'yuv444p'
            # Reproducible output: the same frames must give the same bytes. Without cpu-independent=1 libx264
            # produced 2-3 different bitstreams across runs for identical input; the RGB->YUV conversion is done
            # explicitly so the encoder never converts implicitly.
            stream.options = {'crf': '18', 'x264-params': 'cpu-independent=1'}
            for frame in frames:
                vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format='rgb24').reformat(format=stream.pix_fmt)
                container.mux(stream.encode(vf))
            container.mux(stream.encode())
        shutil.copyfile(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _write_png(path, frame):
    """Encode in memory, then one write(): ossfs is slow with the many small writes of a streaming encoder."""
    buffer = io.BytesIO()
    Image.fromarray(frame).save(buffer, format='PNG')
    with open(path, 'wb') as f:
        f.write(buffer.getvalue())


def write_pngs(paths, frames):
    for parent in {p.parent for p in paths}:
        parent.mkdir(parents=True, exist_ok=True)
    # PIL releases the GIL inside the zlib encoder, so the frames are encoded in parallel.
    with ThreadPoolExecutor(max_workers=PNG_WRITE_WORKERS) as pool:
        list(pool.map(_write_png, paths, frames))


def video_cases(src, out_dir, num_frames):
    if src.suffix == '.txt':
        entries = []
        for line in src.read_text().splitlines():
            parts = line.split()
            if not parts:
                continue
            scale = int(parts[-1].lstrip('x')) if len(parts) > 1 and re.fullmatch(r'x?\d+', parts[-1]) else None
            entries.append((Path(line.strip() if scale is None else line.rsplit(maxsplit=1)[0].strip()), scale))
    elif src.is_dir():
        entries = [(p, None) for p in sorted(src.iterdir()) if p.suffix.lower() in VIDEO_SUFFIXES]
    else:
        entries = [(src, None)]
    names = [p.stem for p, _ in entries]
    assert len(set(names)) == len(names), f"duplicate video names in {src}"
    cases = []
    for path, scale in entries:
        assert path.suffix.lower() in VIDEO_SUFFIXES and path.is_file(), f"not a video file: {path}"
        out = out_dir / f'{path.stem}.mp4'
        cases.append((path.stem, lambda p=path: read_video(p, num_frames), scale,
                      lambda frames, fps, o=out: write_video(o, frames, fps)))
    return cases


def frames_cases(src, out_dir, num_frames):
    dirs = sorted({p.parent for p in src.rglob('*.png')})
    dirs = [d for d in dirs if not any(a in dirs for a in d.parents)]
    cases = []
    for d in dirs:
        pngs = sorted(d.glob('*.png'))[:num_frames]
        outs = [out_dir / p.relative_to(src) for p in pngs]
        cases.append((str(d.relative_to(src)),
                      lambda ps=pngs: ([np.asarray(Image.open(p).convert('RGB')) for p in ps], None), None,
                      lambda frames, fps, os_=outs: write_pngs(os_, frames)))
    return cases


def images_cases(src, out_dir):
    return [(str(p.relative_to(src)), lambda p=p: ([np.asarray(Image.open(p).convert('RGB'))], None), None,
             lambda frames, fps, o=out_dir / p.relative_to(src): write_pngs([o], frames))
            for p in sorted(src.rglob('*.png'))]


# ---------------------------------------------------------------- tiles

def tile_starts(length, tile, overlap):
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, tile - overlap))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def cosine_ramp(n, rising):
    ramp = 0.5 - 0.5 * torch.cos(torch.linspace(0, math.pi, n + 2)[1:-1])
    return ramp if rising else ramp.flip(0)


def tile_weight(starts, i, size):
    """1-D flat-center cosine feather of tile i over its actual overlaps with the neighbours."""
    w = torch.ones(size)
    if i > 0:
        n = starts[i - 1] + size - starts[i]
        w[:n] = torch.minimum(w[:n], cosine_ramp(n, True))
    if i + 1 < len(starts):
        n = starts[i] + size - starts[i + 1]
        w[-n:] = torch.minimum(w[-n:], cosine_ramp(n, False))
    return w


# ---------------------------------------------------------------- super-resolution

class Runner:
    def __init__(self, args, opt, device):
        self.args, self.opt, self.device = args, opt, device
        self.is_gan = hasattr(args, 'lora_rank')
        model = WanVSRModel(z_dim=16, dim=args.dim, ffn_dim=args.ffn_dim, freq_dim=args.freq_dim,
                            num_heads=args.num_heads, num_layers=args.depth, chunk_attn_sizes=args.chunk_attn_sizes)
        if self.is_gan:
            inject_lora_into_wanmodel(model, rank=args.lora_rank)
        model.load_state_dict(torch.load(opt.checkpoint, map_location='cpu', weights_only=False)['ema'], strict=True)
        self.model = model.to(device).eval().requires_grad_(False)
        self.dino = load_dinov2b(args.resolution, device)
        codecs = {'fc': load_vae(args.ae_checkpoint, device) if 'fc' in (opt.encoder, opt.decoder) else None,
                  'tae': TAEBiCodec(opt.tae_checkpoint, device) if 'tae' in (opt.encoder, opt.decoder) else None,
                  'lrdec': LRDecCodec(opt.lrdec_checkpoint, device) if opt.decoder == 'lrdec' else None}
        self.enc_vae, self.dec_vae = codecs[opt.encoder], codecs[opt.decoder]
        self.lnorm = LatentNorm(args.latents_mean, args.latents_std, device)
        if self.is_gan:
            assert args.chunk_attn_sizes is not None, "streaming GAN inference needs chunk attention"
        else:
            self.fm = FlowMatchingVSR(cfg_ratio=args.cfg_ratio, weak_cond_strength=args.weak_cond_strength,
                                      cfg_scale=args.cfg_scale if opt.cfg_scale is None else opt.cfg_scale)

    @torch.no_grad()
    def run(self, frames, scale, timer, case_name):
        """frames: list of HxWx3 uint8 LQ frames -> (list of (H*scale)x(W*scale)x3 uint8 SR frames, info)."""
        opt, device = self.opt, self.device
        with timer('lq_prep'):
            if scale <= 0:
                raise ValueError(f"scale must be positive, got {scale}")
            h, w = frames[0].shape[:2]
            if opt.resolution > 0:
                if opt.resolution % scale:
                    raise ValueError(
                        f"--resolution {opt.resolution} must be divisible by scale {scale} for {case_name}")
                lr_resolution = opt.resolution // scale
                if lr_resolution > min(h, w):
                    raise ValueError(
                        f"{case_name}: --resolution {opt.resolution} at scale {scale} needs an "
                        f"{lr_resolution}x{lr_resolution} LQ crop, but input is {w}x{h}")
                y, x = (h - lr_resolution) // 2, (w - lr_resolution) // 2
                frames = [f[y:y + lr_resolution, x:x + lr_resolution] for f in frames]
                h = w = lr_resolution
            H, W = h * scale, w * scale
            Hp, Wp = math.ceil(H / ALIGN) * ALIGN, math.ceil(W / ALIGN) * ALIGN
            assert Hp - H < H and Wp - W < W, f"{W}x{H} is too small to reflect-pad to {Wp}x{Hp}"
            T = len(frames)
            T_pad = 1 + math.ceil((T - 1) / 4) * 4
            lq = torch.from_numpy(np.stack(frames)).to(device)                       # [T, h, w, 3] uint8

        def canvas_frame(t):
            """Padded SR-size LQ frame t (frames past T repeat the last one): [1, 3, Hp, Wp] in [-1, 1]."""
            x = lq[min(t, T - 1)].permute(2, 0, 1)[None].float() / 127.5 - 1
            x = F.interpolate(x, size=(H, W), mode='bilinear', align_corners=False)
            return F.pad(x, (0, Wp - W, 0, Hp - H), mode='reflect')

        num_latents = 1 + (T_pad - 1) // 4
        torch.manual_seed(opt.seed)
        noise = torch.randn(1, 16, num_latents, Hp // 8, Wp // 8, device=device)
        tile = opt.tile_size
        th, tw = min(tile, Hp), min(tile, Wp)
        ys, xs = tile_starts(Hp, th, opt.tile_overlap), tile_starts(Wp, tw, opt.tile_overlap)
        with timer('vae_encode'):
            clip = torch.stack([canvas_frame(t) for t in range(T_pad)], dim=2)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                z_lq = self.lnorm.norm(codec_encode(self.enc_vae, clip, opt.vae_mode)).float()
            # The LR-conditioned decoder sees exactly this canvas (the DiT's LQ condition); keep it on CPU in fp16.
            lq_canvas = clip[0].to(torch.float16).cpu() if opt.decoder == 'lrdec' else None
            # Decode only needs latents. This float32 canvas is ~5.5 GiB at 2560x1920 and is what
            # pushes the FC decoder's conv workspace over the card.
            del clip
        assert z_lq.shape[2:] == (num_latents, Hp // 8, Wp // 8), z_lq.shape
        # DiT and the SR decoder each see one spatial tile. Run DINO on that same tile: training gives every
        # resolution-sized sample a full DINO token grid, so extracting a few tokens from one downscaled
        # full-canvas grid would make the conditioning much coarser than it was during training.
        latent_ys, latent_xs = [v // 8 for v in ys], [v // 8 for v in xs]
        lth, ltw = th // 8, tw // 8
        z_sum = torch.zeros_like(z_lq, device='cpu')
        weight_sum = torch.zeros(Hp // 8, Wp // 8)
        tiles = [(yi, xi, y0, x0) for yi, y0 in enumerate(ys) for xi, x0 in enumerate(xs)]
        tile_count = len(tiles)
        for batch_start in range(0, tile_count, opt.dino_tile_batch_size):
            tile_batch = tiles[batch_start:batch_start + opt.dino_tile_batch_size]
            with timer('dino'):
                # Keep batched DINO conditions on CPU while DiT runs one tile at a time. This prevents the
                # DINO micro-batch and the much larger DiT/KV-cache allocation from contributing to one peak.
                cond_batch = self.dino_tile_batch_conds(
                    canvas_frame, T_pad, num_latents,
                    [(y0, x0, th, tw) for _, _, y0, x0 in tile_batch]).cpu()
            for batch_index, (yi, xi, y0, x0) in enumerate(tile_batch):
                tile_index = batch_start + batch_index + 1
                ly0, lx0 = y0 // 8, x0 // 8
                weight = (tile_weight(latent_ys, yi, lth)[:, None]
                          * tile_weight(latent_xs, xi, ltw)[None]).to(device)
                conds = cond_batch[batch_index:batch_index + 1].to(device)
                tile_lq = z_lq[..., ly0:ly0 + lth, lx0:lx0 + ltw]
                tile_noise = noise[..., ly0:ly0 + lth, lx0:lx0 + ltw]
                if self.is_gan:
                    z_tile = self.gan_latent_tile(tile_lq, tile_noise, conds, timer)
                else:
                    def progress(step, total_steps, tile_index=tile_index, tile_count=tile_count):
                        print(f"{case_name}: tile {tile_index}/{tile_count}, "
                              f"denoise step {step}/{total_steps}", flush=True)

                    with timer('dit'):
                        z_tile = self.fm.sample(
                            self.model, tile_lq, conds, self.opt.infer_steps or self.args.infer_steps,
                            tile_noise, progress_callback=progress)
                with timer('blend'):
                    z_sum[..., ly0:ly0 + lth, lx0:lx0 + ltw] += (z_tile * weight).cpu()
                    weight_sum[ly0:ly0 + lth, lx0:lx0 + ltw] += weight.cpu()
            del cond_batch
        with timer('blend'):
            z_sr = (z_sum / weight_sum[None, None, None]).to(device)
        # Tile views keep the latent and DINO storage alive, so drop them before the parents.
        # empty_cache only returns unused blocks; it does nothing while those tensors are referenced.
        del tile_lq, tile_noise, conds, z_tile, weight
        del z_lq, noise, z_sum, weight_sum
        torch.cuda.empty_cache()
        with timer('vae_decode'):
            # One FC decode tile at a time. The full latent stays small; only the active tile's
            # streaming state is on GPU. Pixels use the same cosine weights as the latent blend.
            z_denorm = self.lnorm.denorm(z_sr)
            sr_sum = None
            sr_w = torch.zeros(Hp, Wp)
            tile_count = len(ys) * len(xs)
            for yi, y0 in enumerate(ys):
                for xi, x0 in enumerate(xs):
                    ly0, lx0 = y0 // 8, x0 // 8
                    print(f"{case_name}: decode tile {yi * len(xs) + xi + 1}/{tile_count}", flush=True)
                    z_tile = z_denorm[:, :, :, ly0:ly0 + lth, lx0:lx0 + ltw].contiguous()
                    lq_tile = None if lq_canvas is None else \
                        lq_canvas[None, :, :, y0:y0 + th, x0:x0 + tw].to(device).float()
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        decoded = codec_decode(self.dec_vae, z_tile, opt.vae_mode, lq_tile)
                    decoded = decoded.float().cpu() if decoded.is_cuda else decoded.float()
                    assert decoded.shape[-2:] == (th, tw), decoded.shape
                    if sr_sum is None:
                        sr_sum = torch.zeros(1, 3, decoded.shape[2], Hp, Wp)
                    pixel_weight = tile_weight(ys, yi, th)[:, None] * tile_weight(xs, xi, tw)[None, :]
                    sr_sum[:, :, :, y0:y0 + th, x0:x0 + tw] += decoded * pixel_weight
                    sr_w[y0:y0 + th, x0:x0 + tw] += pixel_weight
                    del z_tile, decoded, lq_tile
                    torch.cuda.empty_cache()
            sr = sr_sum / sr_w
        with timer('blend'):
            out = sr[0, :, :T, :H, :W] * 0.5 + 0.5
            out = (out.clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 3, 0).numpy()
        return list(out), dict(lq_size=[w, h], sr_size=[W, H], frames=T, tiles=[len(ys), len(xs)], tile=[tw, th])

    def dino_tile_batch_conds(self, canvas_frame, T_pad, num_latents, tiles):
        """Build training-equivalent DINO conditions for a micro-batch of equally sized spatial tiles."""
        args = self.args
        assert num_latents == 1 + (T_pad - 1) // 4
        if args.chunk_attn_sizes is None:
            frame_indices = dino_condition_frame_indices(T_pad)
        else:
            frame_indices = [latent_group_first_frame(k) for k in range(num_latents)]

        # Resize the full LQ canvas only once per selected temporal frame, then crop every tile in the batch.
        # DINO still receives each crop as an independent sample, exactly as it does during training.
        features = []
        with torch.autocast('cuda', dtype=torch.bfloat16):
            for t in frame_indices:
                canvas = canvas_frame(t)
                batch = torch.cat([
                    canvas[..., y0:y0 + height, x0:x0 + width].contiguous()
                    for y0, x0, height, width in tiles
                ])
                features.append(
                    dino_frame_features(batch[:, :, None], self.dino, args.dino_layer, args.resolution)[:, 0])
                del canvas, batch
            features = torch.stack(features, dim=1)

            if args.chunk_attn_sizes is None:
                return features.mean(dim=1)
            conditions = [features[:, lo:end].mean(dim=1)
                          for _, end, lo in chunk_attention_ranges(num_latents, args.chunk_attn_sizes)]
            return torch.stack(conditions, dim=1)

    def gan_latent_tile(self, z_lq, noise, conds, timer):
        """Run one spatial latent tile chunk-by-chunk with the temporal KV cache."""
        args, model = self.args, self.model
        first, chunk, _ = args.chunk_attn_sizes
        z_t = noise * args.gan_noise_scale
        t_vec = torch.full((1,), args.gan_t, device=noise.device)
        kv_cache = model.new_kv_cache()
        outputs = []
        for k, (start, end) in enumerate(build_window_causal_chunk_ranges(noise.shape[2], chunk, first)):
            with timer('dit'):
                inp = torch.cat([z_lq[:, :, start:end], z_t[:, :, start:end]], dim=1)
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=getattr(self.opt, 'dit_dtype', 'bf16') == 'bf16'):
                    u = model(inp, t_vec, conds[:, k:k + 1], kv_cache=kv_cache,
                              frame_offset=start, write_kv_cache=True)
                outputs.append(z_t[:, :, start:end] - args.gan_t * u)
        return torch.cat(outputs, dim=2)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp_args', required=True, help='args.json written by the training run')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--input_type', required=True, choices=['video', 'frames', 'images'])
    parser.add_argument('--input', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--scale', type=int, default=None, help='overrides the per-line scale of a .txt list')
    parser.add_argument('--resolution', type=int, default=-1,
                        help='target square SR output; LQ crop is resolution / scale; -1 = upscale the whole input')
    parser.add_argument('--num_frames', type=int, default=-1, help='first N frames of each video; -1 = all')
    parser.add_argument('--tile_size', type=int, default=None, help='SR-space tile edge; default = training resolution')
    parser.add_argument('--tile_overlap', type=int, default=None, help='default = tile_size // 4')
    parser.add_argument('--dino_tile_batch_size', type=int, default=4,
                        help='number of spatial tiles per DINO micro-batch; lower this if DINO raises peak memory')
    parser.add_argument('--infer_steps', type=int, default=None, help='flow matching only; default = args.infer_steps')
    parser.add_argument('--cfg_scale', type=float, default=None, help='flow matching only; default = args.cfg_scale')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--encoder', choices=['fc', 'tae'], default=None,
                        help="LQ encoder: full FC VAE or TAE-bi; default = the run's lq_encoder (what the DiT was trained with)")
    parser.add_argument('--decoder', choices=['fc', 'tae', 'lrdec'], default='fc',
                        help="SR decoder: full FC VAE, TAE-bi, or the LR-conditioned TAE-bi decoder (--lrdec_checkpoint)")
    parser.add_argument('--vae_mode', choices=['full', 'stream'], default='full',
                        help='VAE encode/decode mode: one-shot full or frame/latent streaming')
    parser.add_argument('--tae_checkpoint', default=None,
                        help="TAE-bi checkpoint (its EMA weights are used); default = the run's tae_checkpoint")
    parser.add_argument('--lrdec_checkpoint', default=None,
                        help='tae_bi/train_lrdec.py checkpoint for --decoder lrdec (its EMA weights are used)')
    parser.add_argument('--dit_dtype', choices=['bf16', 'fp32'], default='bf16',
                        help='GAN DiT matmul precision: bf16 autocast, or plain fp32 (no TF32, ~3.4x slower on A800)')
    opt = parser.parse_args(argv)
    assert (opt.decoder == 'lrdec') == (opt.lrdec_checkpoint is not None), \
        "--decoder lrdec needs --lrdec_checkpoint (and --lrdec_checkpoint is only used by --decoder lrdec)"
    with open(opt.exp_args) as f:
        args = Namespace(**json.load(f))
    opt.encoder = opt.encoder or args.lq_encoder
    opt.tae_checkpoint = opt.tae_checkpoint or args.tae_checkpoint
    # The DiT does not extrapolate to a larger token grid than it was trained on (1f @256: sharp at 256, blurry at 512).
    opt.tile_size = opt.tile_size or args.resolution
    opt.tile_overlap = opt.tile_size // 4 if opt.tile_overlap is None else opt.tile_overlap
    assert opt.resolution == -1 or opt.resolution > 0
    assert opt.num_frames == -1 or opt.num_frames > 0
    assert opt.dino_tile_batch_size > 0
    assert opt.tile_size % ALIGN == 0 and opt.tile_overlap % ALIGN == 0 and 0 <= opt.tile_overlap < opt.tile_size

    runner = Runner(args, opt, torch.device('cuda'))
    assert not (runner.is_gan and opt.infer_steps is not None), "GAN checkpoints are one-step"
    assert not (runner.is_gan and opt.cfg_scale is not None), "GAN checkpoints do not use CFG"

    src, out_dir = Path(opt.input), Path(opt.output_dir)
    num_frames = None if opt.num_frames == -1 else opt.num_frames
    cases = {'video': lambda: video_cases(src, out_dir, num_frames),
             'frames': lambda: frames_cases(src, out_dir, num_frames),
             'images': lambda: images_cases(src, out_dir)}[opt.input_type]()
    assert cases, f"no {opt.input_type} inputs under {src}"
    mode = 'GAN one-step streaming' if runner.is_gan else 'flow matching, whole clip'
    mode += f", encoder={opt.encoder}, decoder={opt.decoder}, vae_mode={opt.vae_mode}"
    print(f"===> {mode}, {len(cases)} {opt.input_type} cases")

    def timed_write(write, sr, fps):
        start = time.perf_counter()
        write(sr, fps)
        return time.perf_counter() - start

    def finish_write(pending):
        result, future = pending
        result['seconds']['write'] = future.result()
        print(f"{result['name']}: written in {result['seconds']['write']:.1f}s (background)", flush=True)

    # Writing runs on a background thread while the next case is read and super-resolved. At most one case waits
    # to be written, which bounds the SR frames held in host memory.
    results, pending = [], None
    with ThreadPoolExecutor(max_workers=1) as writer:
        for name, read, line_scale, write in cases:
            scale = opt.scale or line_scale or 4
            timer = Timer()
            with timer('other'):
                with timer('read'):
                    frames, fps = read()
                sr, info = runner.run(frames, scale, timer, name)
                with timer('write_wait'):
                    if pending is not None:
                        finish_write(pending)
                        pending = None
                future = writer.submit(timed_write, write, sr, fps)
            del frames, sr
            seconds = dict(timer.seconds)
            seconds['total'] = sum(seconds.values())
            result = dict(name=name, scale=scale, **info, seconds=seconds)
            results.append(result)
            print(f"{name}: x{scale} {info['lq_size']} -> {info['sr_size']}, {info['frames']} frames, "
                  f"tiles {info['tiles']}, total {seconds['total']:.1f}s, "
                  + ' '.join(f'{k}={v:.1f}' for k, v in seconds.items() if k != 'total'), flush=True)
            pending = (result, future)
        if pending is not None:
            finish_write(pending)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / 'test_results.json', 'w') as f:
        json.dump(dict(mode=mode, opt=vars(opt), cases=results), f, indent=2)


if __name__ == '__main__':
    main()
