# Third-party notices

VOVR's original code and VOVR-authored model weights are released under the [MIT License](LICENSE). Third-party components retain their original licenses and copyright notices.

| Component | Upstream | Applicable license |
| --- | --- | --- |
| UniMatch (`third_party/unimatch/`) | [autonomousvision/unimatch](https://github.com/autonomousvision/unimatch) | [MIT](third_party/unimatch/LICENSE), Copyright (c) 2022 autonomousvision; retain the upstream in-file notices |
| Wan-based DiT and attention (`models/wan_vsr_dit.py`, `models/wan_attention.py`, `paper/models/transformer_wan_22_opticalflow_distill.py`, `paper/models/wan_attention.py`), and Wan-derived portions of the video AE | [Wan2.2](https://github.com/Wan-Video/Wan2.2), [Wan2.1](https://github.com/Wan-Video/Wan2.1) | [Apache License 2.0](licenses/Apache-2.0.txt); retain the Alibaba Wan Team copyright notices |
| Wan/Diffusers-derived VAE (`paper/vae/autoencoder_kl_wan_bivae_bidirdec.py` and derived portions of the other VAE files) | [Hugging Face Diffusers](https://github.com/huggingface/diffusers) | [Apache License 2.0](licenses/Apache-2.0.txt); retain the Wan Team and HuggingFace Team notices |
| TAEHV-derived portions of TAE-bi (`tae_bi/tae_bi.py`, `tae_bi/tae_bi_lr.py`) | [madebyollin/taehv](https://github.com/madebyollin/taehv) | [MIT](licenses/TAEHV-MIT.txt), Copyright (c) 2025 Ollin Boer Bohan |
| FastVR-inspired LQ conditioning in `tae_bi/tae_bi_lr.py` | [chenxx89/FastVR](https://github.com/chenxx89/FastVR) | [Apache License 2.0](licenses/Apache-2.0.txt) for any FastVR-derived code |
| DINOv2 (loaded from upstream at runtime) | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) | [Apache License 2.0](https://github.com/facebookresearch/dinov2/blob/main/LICENSE) |

The Wan and Diffusers source files have been modified for VOVR. Third-party dependencies, pretrained checkpoints (including the UniMatch flow checkpoint in the model repository's `common/` directory), and any third-party example media remain subject to their respective terms.

VOVR-authored checkpoints in the [Hugging Face model repository](https://huggingface.co/VCLab-PolyU/VOVR), including precision-converted copies, may be redistributed under MIT with the applicable copyright and license notices retained. This permission does not extend to third-party components or checkpoints beyond their original terms.
