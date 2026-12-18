<div align="center">
<h2>VOVR: Effective Vision-Only Video Restoration</h2>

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

<img src="assets/pipeline.svg" alt="DLoRAL Framework">

</p>

**Training**: A dynamic dual-stage training scheme alternates between optimizing temporal coherence (consistency stage) and refining high-frequency spatial details (enhancement stage) with smooth loss interpolation to ensure stability.

**Inference**: During inference, both C-LoRA and D-LoRA are merged into the frozen diffusion UNet, enabling one-step enhancement of low-quality inputs into high-quality outputs.


## 🔧 Dependencies and Installation

1. Clone repo
    ```bash
    git clone https://github.com/yjsunnn/DLoRAL.git
    cd DLoRAL
    ```

2. Install dependent packages
    ```bash
    conda create -n DLoRAL python=3.10 -y
    conda activate DLoRAL
    pip install -r requirements.txt
    # mim install mmedit and mmcv
    pip install openmim
    mim install mmcv-full
    pip install mmedit
    ```

3. Download Models 
#### Dependent Models
* [RAM](https://huggingface.co/spaces/xinyu1205/recognize-anything/blob/main/ram_swin_large_14m.pth) --> put into **/path/to/DLoRAL/preset/models/ram_swin_large_14m.pth**
* [DAPE](https://drive.google.com/file/d/1KIV6VewwO2eDC9g4Gcvgm-a0LDI7Lmwm/view?usp=drive_link) --> put into **/path/to/DLoRAL/preset/models/DAPE.pth**
* [Pretrained Weights](https://drive.google.com/file/d/1C2TLERta3a-PkoMpqQhHoM_S54pNEASO/view?usp=drive_link) --> put into **/path/to/DLoRAL/preset/models/checkpoints/model.pkl**
  - If your goal is to reproduce the results from the paper, we recommend using this version of the [weights](https://drive.google.com/file/d/1ycreq0wxmqVUaN3ORQXJfCtqDyD7RlUV/view?usp=drive_link) instead.


Each path can be modified according to its own requirements, and the corresponding changes should also be applied to the command line and the code.

## 🖼️ Quick Inference
For Real-World Video Super-Resolution:

```
python src/test_DLoRAL.py     \
--pretrained_model_path yujingsun/stable-diffusion-2-1-base     \
--ram_ft_path /path/to/DLoRAL/preset/models/DAPE.pth     \
--ram_path '/path/to/DLoRAL/preset/models/ram_swin_large_14m.pth'     \
--merge_and_unload_lora False     \
--process_size 512     \
--pretrained_model_name_or_path yujingsun/stable-diffusion-2-1-base     \
--vae_encoder_tiled_size 4096     \
--load_cfr     \
--pretrained_path /path/to/DLoRAL/preset/models/checkpoints/model.pkl     \
--stages 1     \
-i /path/to/input_videos/     \
-o /path/to/results
```

## ⚙️ Training
For Real-World Video Super-Resolution:

```
bash train_scripts.sh
```

Some key parameters and corresponding meaning:
Param | Description | Example Value
--- | --- | ---
`--quality_iter` | Number of steps for the initial switch from consistency to quality stage | `5000`
`--quality_iter_1_final` | Number of steps required to switch from the quality stage to the consistency stage | `13000`
`--quality_iter_2` | Relative number of steps after `quality_iter_1_final` to switch back to the quality stage (actual switch happens at `quality_iter_1_final + quality_iter_2`) | `5000`
`--lsdir_txt_path` | Dataset path for the first stage | `"/path/to/your/dataset"`
`--pexel_txt_path` | Dataset path for the second stage | `"/path/to/your/dataset"`



## 💬 Contact:
If you have any problem (not only about DLoRAL, but also problems regarding to burst/video super-resolution), please feel free to contact me at yujingsun1999@gmail.com

### Citations
If our code helps your research or work, please consider citing our paper.
The following are BibTeX references:

```
@misc{sun2025onestepdiffusiondetailrichtemporally,
      title={One-Step Diffusion for Detail-Rich and Temporally Consistent Video Super-Resolution}, 
      author={Yujing Sun and Lingchen Sun and Shuaizheng Liu and Rongyuan Wu and Zhengqiang Zhang and Lei Zhang},
      year={2025},
      eprint={2506.15591},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2506.15591}, 
}
