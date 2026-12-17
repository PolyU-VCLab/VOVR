# V2V: one-step video super-resolution and restoration

V2V restores and upscales real-world videos with a one-step latent diffusion transformer. A low-quality (LQ) clip is
encoded into the latent space of a causal video VAE, a DiT distilled with GAN losses predicts the clean latent in a
single forward pass, and a decoder turns it back into frames. Temporal attention is window-causal, so long videos are
processed as a stream with a KV cache instead of in overlapping temporal windows.

This repository contains:

- **release model** (default): the model we recommend using.
- **paper model** (`--model paper`): the model and test protocol behind the paper's tables.

## Installation

Tested with Python 3.10, CUDA 12.1 and an 80 GB A800. Install a CUDA build of PyTorch, then the rest:

```bash
pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
pip install xformers==0.0.27.post2 av numpy pillow timm einops opencv-python pyyaml tqdm diffusers
# paper model only
pip install accelerate pyiqa
# weight download
pip install -U "huggingface_hub[cli]"
```

`xformers` is optional for inference; DINOv2 uses it when it is installed.

### Weights

The checkpoints are hosted on Hugging Face at [VCLab-PolyU/VOVR](https://huggingface.co/VCLab-PolyU/VOVR). Download
them into `weights/` from the repository root:

```bash
hf download VCLab-PolyU/VOVR --local-dir weights
```

All checkpoints are EMA weights only. Paths inside the configs are relative to the repository root, so the directory
can be moved freely.

| File | Used by | Role |
|---|---|---|
| `weights/release/dit_g02_2k_ema.pt` | release | one-step GAN DiT (base weights + rank-32 LoRA) |
| `weights/release/tae_bi_ema.pt` | release | TAE-bi, the lightweight LQ encoder |
| `weights/release/lrdec_4k_ema.pt` | release | LR-conditioned TAE-bi decoder (default decoder) |
| `weights/release/fcvae_ema.pt` | release | full Future Cache VAE decoder (`--decoder fc`) |
| `weights/paper/dit_gan_4k_ema.pt`, `weights/paper/bivae_100k_ema.pt` | paper | paper DiT and BiVAE |
| `weights/common/gmflow-*.pth` | paper | optical flow (UniMatch) |

## Inference

```bash
# 4x super-resolution of one video, a directory of videos, or a directory of frame folders
python inference.py --input input.mp4 --output_dir results/ --scale 4

# restoration without upscaling
python inference.py --input input.mp4 --output_dir results/ --scale 1

# full Future Cache VAE decoder instead of the fast LR-conditioned decoder
python inference.py --input input.mp4 --output_dir results/ --scale 4 --decoder fc
```

| Option | Default | Meaning |
|---|---|---|
| `--input` | required | a video file (`.mp4/.mov/.mkv/.avi`), a directory of videos, or a directory whose PNG sub-folders are frame sequences |
| `--output_dir` | required | output directory |
| `--scale` | 4 | upscaling factor; 1 restores at the input resolution |
| `--decoder` | `lrdec` | `lrdec` = LR-conditioned TAE-bi decoder (about 2x faster end to end); `fc` = full Future Cache VAE decoder |
| `--seed` | 0 | noise seed |
| `--checkpoint` | release DiT | override the DiT weights |

Video inputs are written as `<output_dir>/<name>.mp4` (H.264, CRF 18, source frame rate); frame folders are written
as PNGs with the same relative layout. `<output_dir>/test_results.json` records the options and the CUDA-synchronized
time of every component per video. The same input, seed and options give bit-identical frames and byte-identical
MP4 files.

### How a video is processed

- The whole LQ frame is upscaled bilinearly to the output size, reflect-padded to a multiple of 16, and encoded once
  by TAE-bi. Frames are padded to 4n+1 with the last frame; both paddings are removed from the output.
- The DiT runs on spatial tiles of 512x512 output pixels (its training resolution) with 128-pixel overlap. DINOv2
  features are computed per tile, and tiles are blended with cosine weights in latent space and again in pixel space.
- Inside each tile the DiT processes the latent sequence chunk by chunk with a temporal KV cache, so memory does not
  grow with video length.

`test_vsr_dit.py` exposes the lower-level options (tile size and overlap, number of frames, center-crop resolution,
streaming vs one-shot VAE, PNG image inputs). Run it with the resolved release config, for example:

```bash
python test_vsr_dit.py --exp_args configs/release/dit_g02_2k.json \
    --checkpoint weights/release/dit_g02_2k_ema.pt \
    --lrdec_checkpoint weights/release/lrdec_4k_ema.pt --decoder lrdec --vae_mode stream \
    --input_type video --input input.mp4 --output_dir results/ --scale 4 --tile_size 512 --tile_overlap 128
```

`configs/release/dit_g02_2k.json` stores `ae_checkpoint` and `tae_checkpoint` relative to the repository root, so run
this command from the root (`inference.py` resolves those paths itself and works from any directory).

### Speed and memory

Single A800-SXM4-80GB, inference time only (decoded RGB frames in, RGB frames out; model loading excluded), FC decoder
("Full") vs LR-conditioned decoder ("Fast"):

| Input | Output | Frames | Full FPS | Fast FPS | Peak memory (GiB) |
|---|---|---:|---:|---:|---:|
| 640x480, x4 | 2560x1920 | 100 | 0.54 | 1.16 | 17.7 / 17.3 |
| 512x1024, x1 | 512x1024 | 50 | 5.77 | 11.37 | 10.6 / 7.1 |

## Paper model

```bash
# UDM10 / SPMCS (x4) and RealVSR (x1): full-resolution 512 tiles with 128 overlap
python inference.py --model paper --paper_mode tiled --input <dir> --output_dir <dir> --scale 4

# VideoLQ (x4): 512 output center crop, PNG frames
python inference.py --model paper --paper_mode centercrop --input <dir> --output_dir <dir> --scale 4
```

The paper model uses a BiVAE latent space, 21-frame windows with stride 18 and the seed stored in its config (42).
`--save_format {png,mp4}` selects the output format in tiled mode.

## Release model

| Component | Details |
|---|---|
| Latent space | Future Cache VAE: 16 channels, 8x spatial and 4x temporal compression, causal with a short look-ahead |
| LQ encoder | TAE-bi, a small streaming encoder producing the same latents as the Future Cache VAE encoder |
| Condition | DINOv2-B block-8 patch tokens of the LQ frames, averaged per attention chunk |
| DiT | 30 layers, width 1536, 12 heads; window-causal chunk attention `[2, 2, 2]` latents |
| Distillation | one-step GAN on top of the 21-frame SFT model, LoRA rank 32; L1 + DISTS + DINOv3-ConvNeXt 2D GAN (0.2) + V-JEPA 2.1 3D GAN (1.0); 2000 steps, EMA |
| Decoders | `lrdec`: TAE-bi decoder with multi-scale LQ injection, trained on the outputs of this DiT; `fc`: full Future Cache VAE decoder |

## Repository layout

```
inference.py            unified entry point (release / paper)
test_vsr_dit.py         release inference backend (tiling, streaming, readers / writers, timing)
models/                 WanVSRModel DiT and attention
vae/                    Future Cache VAE
tae_bi/                 TAE-bi and the LR-conditioned decoder
vsr_common.py           DINOv2 condition, VAE loading, latent normalization
flow_matching_vsr.py    flow-matching sampler
lora_utils.py           LoRA injection
paper/                  paper model inference backend
configs/release/        release config
third_party/unimatch/   UniMatch source (optical flow for the paper model)
weights/                checkpoints
```
