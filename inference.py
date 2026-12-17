#!/usr/bin/env python3
"""Unified video super-resolution inference.

    # released model (default)
    python inference.py --input <video | dir> --output_dir <dir> --scale 4

    # the model and protocol reported in the paper
    python inference.py --model paper --input <video | dir> --output_dir <dir> --scale 4

All paths inside configs are relative to this file's directory, so the repository can be moved freely.
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


# --------------------------------------------------------------------------------------------- paper
PAPER_CONFIG = 'paper/configs/paper_gan_4k.json'
PAPER_CHECKPOINT = 'weights/paper/dit_gan_4k_ema.pt'
PAPER_PATH_KEYS = ('ae_checkpoint', 'optical_flow_ckpt')


def _resolved_paper_config(config_path):
    """Write a copy of the paper config whose repo-relative paths are made absolute."""
    with open(config_path) as f:
        cfg = json.load(f)
    for key in PAPER_PATH_KEYS:
        cfg[key] = str(ROOT / cfg[key])
    cfg['optical_flow_kwargs']['unimatch_root'] = str(ROOT / cfg['optical_flow_kwargs']['unimatch_root'])
    fd, path = tempfile.mkstemp(suffix='.json', prefix='paper_cfg_')
    with os.fdopen(fd, 'w') as f:
        json.dump(cfg, f, indent=2)
    return path


def run_paper(opt):
    """Paper model (BiVAE latent DiT, one-step GAN, 4k steps) with the paper's test protocol:
    21-frame windows with stride 18, 1 step, seed from the config (42).
    - tiled      : full-resolution pixel-space tiles (512, overlap 128). Used for UDM10 / SPMCS (x4) and RealVSR (x1).
    - centercrop : 512 output center crop (input crop 512/scale). Used for VideoLQ (x4).
    """
    sys.path.insert(0, str(ROOT / 'paper'))
    config = _resolved_paper_config(ROOT / (opt.paper_config or PAPER_CONFIG))
    checkpoint = str(ROOT / PAPER_CHECKPOINT) if opt.checkpoint is None else opt.checkpoint
    common = ['--config', config, '--checkpoint', checkpoint, '--num_frames', '21', '--resolution', '512',
              '--infer_steps', '1', '--full_video', '--clip_stride', '18',
              '--input_dir', opt.input, '--output_dir', opt.output_dir, '--upscale', str(opt.scale)]
    try:
        if opt.paper_mode == 'tiled':
            import test_wan_dit_bivae_fullresolution as tiled
            tiled.main(common + ['--tile_size', '512', '--tile_overlap', '128', '--save_format', opt.save_format])
        else:
            assert opt.save_format == 'png', 'centercrop mode always writes PNG frames'
            import test_wan_dit_core as core
            core.main('bivae', common)
    finally:
        os.remove(config)


# ------------------------------------------------------------------------------------------- release
RELEASE_CONFIG = 'configs/release/dit_g02_2k.json'
RELEASE_CHECKPOINT = 'weights/release/dit_g02_2k_ema.pt'
RELEASE_LRDEC = 'weights/release/lrdec_4k_ema.pt'
RELEASE_PATH_KEYS = ('ae_checkpoint', 'tae_checkpoint')


def _resolved_release_config(config_path):
    with open(config_path) as f:
        cfg = json.load(f)
    for key in RELEASE_PATH_KEYS:
        cfg[key] = str(ROOT / cfg[key])
    fd, path = tempfile.mkstemp(suffix='.json', prefix='release_cfg_')
    with os.fdopen(fd, 'w') as f:
        json.dump(cfg, f, indent=2)
    return path


def _input_type(path):
    p = Path(path)
    if p.is_file():
        return 'video'
    if any(c.suffix.lower() in ('.mp4', '.mov', '.mkv', '.avi') for c in p.iterdir()):
        return 'video'
    return 'frames'


def run_release(opt):
    """Released model: FC-VAE latent DiT (one-step GAN, LoRA), TAE-bi LQ encoder, streaming VAE,
    LR-conditioned TAE-bi decoder (default) or the full FC decoder (--decoder fc)."""
    sys.path.insert(0, str(ROOT))
    import test_vsr_dit
    config = _resolved_release_config(ROOT / RELEASE_CONFIG)
    argv = ['--exp_args', config, '--checkpoint', opt.checkpoint or str(ROOT / RELEASE_CHECKPOINT),
            '--input_type', _input_type(opt.input), '--input', opt.input, '--output_dir', opt.output_dir,
            '--scale', str(opt.scale), '--decoder', opt.decoder, '--vae_mode', 'stream', '--seed', str(opt.seed)]
    if opt.decoder == 'lrdec':
        argv += ['--lrdec_checkpoint', str(ROOT / RELEASE_LRDEC)]
    try:
        test_vsr_dit.main(argv)
    finally:
        os.remove(config)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', choices=['release', 'paper'], default='release')
    parser.add_argument('--input', required=True, help='a video file, a dir of videos, or a dir of frame folders')
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--scale', type=int, default=4, help='upscaling factor (1 = restore without upscaling)')
    parser.add_argument('--checkpoint', default=None, help='override the default DiT weights')
    parser.add_argument('--save_format', choices=['png', 'mp4'], default='png')
    parser.add_argument('--decoder', choices=['lrdec', 'fc'], default='lrdec',
                        help='[release] lrdec = LR-conditioned TAE-bi decoder (fast); fc = full FC VAE decoder')
    parser.add_argument('--seed', type=int, default=0, help='[release] noise seed (the paper model uses its config seed)')
    parser.add_argument('--paper_mode', choices=['tiled', 'centercrop'], default='tiled',
                        help='[paper] tiled = full frame; centercrop = 512 center crop (VideoLQ protocol)')
    parser.add_argument('--paper_config', default=None, help=f'[paper] default: {PAPER_CONFIG}')
    opt = parser.parse_args()
    {'paper': run_paper, 'release': run_release}[opt.model](opt)


if __name__ == '__main__':
    main()
