<div align="center">
<h1><img src="assets/vovr-header.svg" width="744" alt="VOVR: Effective Vision-Only Video Restoration"></h1>

[Yujing Sun](https://yjsunnn.github.io/)<sup>1,2, *</sup> | 
[Rongyuan Wu](https://scholar.google.com/citations?user=A-U8zE8AAAAJ&hl=zh-CN)<sup>1,2, *</sup> | 
[Lingchen Sun](https://scholar.google.com/citations?hl=zh-CN&tzom=-480&user=ZCDjTn8AAAAJ)<sup>1,2</sup> | 
[Shuaizheng Liu](https://scholar.google.com/citations?user=wzdCc-QAAAAJ&hl=en)<sup>1,2</sup> | 
[Zhengqiang Zhang](https://scholar.google.com.tw/citations?user=UX26wSMAAAAJ&hl=en)<sup>1,2</sup> | 
[Lei Zhang](https://www4.comp.polyu.edu.hk/~cslzhang)<sup>1,2</sup>

<sup>1</sup>The Hong Kong Polytechnic University, <sup>2</sup>OPPO Research Institute

<sup>*</sup>Equal contribution.

</div>

<div>
    <h4 align="center">
        <a href="https://yjsunnn.github.io/VOVR-project/" target="_blank"><img src="https://img.shields.io/badge/💡-Project%20Page-gold"></a>
        <a href="https://huggingface.co/VCLab-PolyU/VOVR" target="_blank"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Model%20Weights-FFD21E" alt="Model Weights"></a>
        <a href="https://arxiv.org/abs/2612.37737" target="_blank"><img src="https://img.shields.io/badge/arXiv-2612.37737-b31b1b.svg"></a>
        <a href="https://github.com/yjsunnn/Awesome-video-super-resolution-diffusion" target="_blank"><img src="https://img.shields.io/badge/GitHub-Awesome--VSR--Diffusion-181717.svg?logo=github&logoColor=white"></a>
        <!-- <a href="TBD_huggingface" target="_blank"><img src="https://img.shields.io/badge/Colab%20Demo-F9AB00?style=flat&logo=googlecolab&logoColor=white"></a> -->
        <a href="https://github.com/PolyU-VCLab/VOVR" target="_blank"><img src="https://visitor-badge.laobi.icu/badge?page_id=PolyU-VCLab/VOVR"></a>
    </h4>
</div>

<p align="center">

<img src="assets/visual_comparison_t2v_0504_3.svg" alt="Visual Results">
<img src="assets/visual_comparison_t2v_0504_2.svg" alt="Visual Results">

</p>


## ⏰ Update

- **2026.12.17**: The repo is released. The inference code and pretrained weights are available.

:star: If VOVR is helpful to your videos or projects, please help star this repo. Thanks! :hugs:

😊 You may also want to check our relevant works:

1. **DLoRAL (NeurIPS 2025)** [Paper](https://arxiv.org/abs/2506.15591) | [Code](https://github.com/yjsunnn/DLoRAL)  

   One-Step Diffusion for Detail-Rich and Temporally Consistent Video Super-Resolution.

2. **VOSR (CVPR 2026)** [Paper](https://arxiv.org/abs/2604.03225) | [Code](https://github.com/cswry/VOSR)  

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

**Inference**: Given an LQ video, VOVR performs **one-step** restoration guided entirely by visual conditions.


## 🔧 Dependencies and Installation

1. Clone repo
    ```bash
    git clone https://github.com/PolyU-VCLab/VOVR.git
    cd VOVR
    ```

2. Install dependent packages
    ```bash
    conda create -n VOVR python=3.10 -y
    conda activate VOVR
    pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
    pip install xformers==0.0.27.post2 av numpy pillow timm einops opencv-python pyyaml tqdm diffusers
    pip install accelerate pyiqa
    ```

3. Download the pretrained weights

   We recommend **VOVR-Fast** for your own videos. Run the following commands from the repository root to download the [weights](https://huggingface.co/VCLab-PolyU/VOVR/tree/main/release). Specifically, it accelerates the encoder/decoder and omits the motion condition based on the paper version.

   ```bash
   pip install -U huggingface_hub
   hf download VCLab-PolyU/VOVR --include "release/*" --local-dir weights
   ```
   If you want to reproduce the results in paper, use
   ```bash
    pip install -U huggingface_hub
    hf download VCLab-PolyU/VOVR --include "paper/*" "common/*" --local-dir weights
    ```

## 🎬 Quick inference

**🚀 Fast super-resolution** · Use recommended **VOVR-Fast** to generate good VSR results efficiently.

```bash
python inference.py --input input.mp4 --output_dir results/ --scale 4
# For batch processing, set `--input` to a directory of videos or a directory containing one PNG frame folder per video.
```

**✨ Finer-detail super-resolution** · Simply add `--decoder fc` to enable a larger VAE decoder, at roughly half the inference speed.

```bash
python inference.py --input input.mp4 --output_dir results_fc/ --scale 4 --decoder fc
# For batch processing, set `--input` to a directory of videos or a directory containing one PNG frame folder per video.
```

If you want to reproduce the results in paper, you could use commands below:

```bash
# UDM10 and SPMCS (4×, tiled)
python inference.py --model paper --paper_mode tiled --input inputs/UDM10/ --output_dir results/UDM10/ --scale 4
python inference.py --model paper --paper_mode tiled --input inputs/SPMCS/ --output_dir results/SPMCS/ --scale 4

# RealVSR (original resolution, tiled)
python inference.py --model paper --paper_mode tiled --input inputs/RealVSR/ --output_dir results/RealVSR/ --scale 1

# VideoLQ (4×, 512 × 512 center crop)
python inference.py --model paper --paper_mode centercrop --input inputs/VideoLQ/ --output_dir results/VideoLQ/ --scale 4
```



## License

VOVR's original code and VOVR-authored model weights are released under the [MIT License](LICENSE). This includes redistribution of precision-converted copies of VOVR-authored weights, provided the copyright and license notices are retained. Third-party components and checkpoints remain subject to their original licenses; see [Third-party notices](THIRD_PARTY_NOTICES.md).


## 💬 Contact

If you have any problem (not only about VOVR, but also problems regarding to burst/video super-resolution), please feel free to contact me at yujingsun1999@gmail.com.

### Citations
If our code helps your research or work, please consider citing our paper.
The following are BibTeX references:

```
@misc{sun2026vovr,
      title={VOVR: Effective Vision-Only Video Restoration}, 
      author={Yujing Sun and Rongyuan Wu and Lingchen Sun and Shuaizheng Liu and Zhengqiang Zhang and Lei Zhang},
      year={2026},
      eprint={2612.37737},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.37737}, 
}
