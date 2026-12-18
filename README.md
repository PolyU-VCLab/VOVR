<div align="center">
<h1><img src="assets/vovr-header.svg" width="744" alt="VOVR: Effective Vision-Only Video Restoration"></h1>

[Yujing Sun](https://yjsunnn.github.io/)<sup>1,2, *</sup> | 
[Rongyuan Wu](https://scholar.google.com/citations?user=A-U8zE8AAAAJ&hl=zh-CN)<sup>1,2</sup> | 
[Lingchen Sun](https://scholar.google.com/citations?hl=zh-CN&tzom=-480&user=ZCDjTn8AAAAJ)<sup>1,2, *</sup> | 
[Shuaizheng Liu](https://scholar.google.com/citations?user=wzdCc-QAAAAJ&hl=en)<sup>1,2</sup> | 
[Zhengqiang Zhang](https://scholar.google.com.tw/citations?user=UX26wSMAAAAJ&hl=en)<sup>1,2</sup> | 
[Lei Zhang](https://www4.comp.polyu.edu.hk/~cslzhang)<sup>1,2</sup>

<sup>1</sup>The Hong Kong Polytechnic University, <sup>2</sup>OPPO Research Institute


</div>

<div>
    <h4 align="center">
        <a href="TBD_project" target='_blank'>
        <img src="https://img.shields.io/badge/💡-Project%20Page-gold">
        </a>
        <a href="TBD_arxiv" target='_blank'>
        <img src="https://img.shields.io/badge/arXiv-2312.06640-b31b1b.svg">
        </a>
        </a>
        </a>
        <a href="https://github.com/yjsunnn/Awesome-video-super-resolution-diffusion" target="_blank">
        <img src="https://img.shields.io/badge/GitHub-Awesome--VSR--Diffusion-181717.svg?logo=github&logoColor=white">
        </a>
        </a>
        <a href="TBD_huggingface" target="_blank">
        <img src="https://img.shields.io/badge/Colab%20Demo-F9AB00?style=flat&logo=googlecolab&logoColor=white">
        </a>
        <a href="https://github.com/yjsunnn/VOVR" target='_blank' style="text-decoration: none;"><img src="https://visitor-badge.laobi.icu/badge?page_id=yjsunnn/VOVR"></a>
    </h4>
</div>

<p align="center">

<img src="assets/visual_comparison_t2v_0504_3.svg" alt="Visual Results">
<img src="assets/visual_comparison_t2v_0504_2.svg" alt="Visual Results">

</p>

## ⏰ Update

- **2026.12.17**: The repo is released. The inference code and pretrained weights are available.

:star: If DLoRAL is helpful to your videos or projects, please help star this repo. Thanks! :hugs:

😊 You may also want to check our relevant works:

1. **DLoRAL (NIPS2025)** [Paper](https://arxiv.org/abs/2506.15591) | [Code](https://github.com/yjsunnn/DLoRAL)  

   One-Step Diffusion for Detail-Rich and Temporally Consistent Video Super-Resolution.

2. **VOSR (CVPR2026)** [Paper](https://arxiv.org/abs/2604.03225) | [Code](https://github.com/cswry/VOSR)  

   A Vision-Only Generative Model for Image Super-Resolution.

3. **Awesome Diffusion Models for Video Super-Resolution** [Repo](https://github.com/yjsunnn/Awesome-video-super-resolution-diffusion)

   A curated list of resources for Video Super-Resolution (VSR) using Diffusion Models.

## 👀 TODO
- [x] Release inference code and weights.
- [ ] Huggingface demo for convenient test.
- [ ] Release training code.


## 🌟 Overview Framework

<p align="center">

<img src="assets/pipeline.svg" alt="VOVR Framework">

</p>

**Architecture**: VOVR employs a **bidirectional video autoencoder** (AE) to capture both past and future temporal contexts. A restoration-oriented diffusion transformer (DiT) is conditioned on structural latents, semantic features from DINOv2, and motion cues from optical flow, all extracted from the low-quality (LQ) video.

**Training**: The DiT is trained from scratch on **purely visual data**, without relying on pretrained text-to-image or text-to-video diffusion backbones. 

**Inference**: Given an LQ video, VOVR performs **one-step** restoration guided entirely by visual conditions, recovering fine-grained details while maintaining temporal coherence and fidelity to the input, without requiring text prompts.


## 🔧 Dependencies and Installation

1. Clone repo
    ```bash
    git clone https://github.com/yjsunnn/VOVR.git
    cd VOVR
    ```

2. Install dependent packages
    ```bash
    conda create -n VOVR python=3.10 -y
    conda activate VOVR
    pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
    pip install xformers==0.0.27.post2 av numpy pillow timm einops opencv-python pyyaml tqdm diffusers
    # paper model only
    pip install accelerate pyiqa
    ```

3. Download the pretrained weights

   We recommend **VOVR-Fast** for your own videos. Run the following commands from the repository root to download the [weights](https://huggingface.co/VCLab-PolyU/VOVR/tree/main/release) for both decoders. To reproduce the paper, skip this step and go to [Paper reproduction](#paper-reproduction).

   ```bash
   pip install -U huggingface_hub
   hf download VCLab-PolyU/VOVR --include "release/*" --local-dir weights
   ```

## 🎬 Quick inference

**4× super-resolution** · Replace `input.mp4` with your video. VOVR-Fast saves the result to `results/input.mp4`.

```bash
python inference.py --input input.mp4 --output_dir results/ --scale 4
```

**Finer details** · Add `--decoder fc` to use the full decoder. It runs more slowly and uses the weights you already downloaded.

```bash
python inference.py --input input.mp4 --output_dir results_fc/ --scale 4 --decoder fc
```

**Original resolution** · Use `--scale 1` to restore a video without upscaling.

```bash
python inference.py --input input.mp4 --output_dir results_1x/ --scale 1
```

For batch processing, set `--input` to a directory of videos or a directory containing one PNG frame folder per video.

## Paper reproduction

<details>
<summary>Download the original checkpoints and run the benchmark protocols</summary>

Download the [paper checkpoints](https://huggingface.co/VCLab-PolyU/VOVR/tree/main/paper) and optical flow weights. The VOVR-Fast download is optional for these experiments.

```bash
pip install -U huggingface_hub
hf download VCLab-PolyU/VOVR --include "paper/*" "common/*" --local-dir weights
```

Replace each input path with your dataset directory. Run the command for the benchmark you want to evaluate.

```bash
# UDM10 and SPMCS (4×, tiled)
python inference.py --model paper --paper_mode tiled --input inputs/UDM10/ --output_dir results/UDM10/ --scale 4
python inference.py --model paper --paper_mode tiled --input inputs/SPMCS/ --output_dir results/SPMCS/ --scale 4

# RealVSR (original resolution, tiled)
python inference.py --model paper --paper_mode tiled --input inputs/RealVSR/ --output_dir results/RealVSR/ --scale 1

# VideoLQ (4×, 512 × 512 center crop)
python inference.py --model paper --paper_mode centercrop --input inputs/VideoLQ/ --output_dir results/VideoLQ/ --scale 4
```

</details>

## ⚙️ Training

Training code has yet to be released.

## 💬 Contact

For questions about VOVR, contact [Yujing Sun](mailto:yujingsun1999@gmail.com).

## 📖 Citation

If you use VOVR in your research, please cite our paper.

```bibtex
@misc{sun2026vovr,
  title  = {{VOVR}: Effective Vision-Only Video Restoration},
  author = {Sun, Yujing and Wu, Rongyuan and Sun, Lingchen and Liu, Shuaizheng and Zhang, Zhengqiang and Zhang, Lei},
  year   = {2026}
}
```
