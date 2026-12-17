# Third-party notices

The [project MIT license](LICENSE) applies to UG-MedFM's original contributions. The following upstream terms apply to the corresponding third-party material.

- UG-MedFM builds on SegVol, copyright 2023 BAAI-DCAI. The upstream MIT license applies to the SegVol portions and is reproduced in [licenses/SegVol-MIT.txt](licenses/SegVol-MIT.txt). [SegVol source](https://github.com/BAAI-DCAI/SegVol)
- `segment_anything_volumetric/` includes code from Segment Anything, copyright Meta Platforms, Inc. and affiliates, adapted for volumetric data through SegVol. The Apache License 2.0 is reproduced in [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt). [Segment Anything source](https://github.com/facebookresearch/segment-anything)
- `segment_anything_volumetric/modeling/image_encoder_swin.py` and `utils/monai_inferers_utils.py` include adapted MONAI code, copyright MONAI Consortium. The Apache License 2.0 is reproduced in [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt). [MONAI source](https://github.com/Project-MONAI/MONAI)
- `config/clip/` contains the CLIP configuration and tokenizer assets distributed with SegVol for `openai/clip-vit-base-patch32`. The upstream OpenAI CLIP MIT license is reproduced in [licenses/CLIP-MIT.txt](licenses/CLIP-MIT.txt). [OpenAI CLIP source](https://github.com/openai/CLIP) · [Model repository](https://huggingface.co/openai/clip-vit-base-patch32)
