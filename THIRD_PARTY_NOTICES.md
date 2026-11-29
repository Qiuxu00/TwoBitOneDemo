# Third-party notices

TwoBitOneDemo's original code is licensed under the repository's [MIT license](LICENSE). The source file and model materials identified below retain their upstream terms. Installing a dependency does not change the license of this project's original code.

## Included source: OpenVLA-OFT Transformers attention

`third_party/transformers-openvla-oft/custom_modeling_llama.py` is an unmodified copy of `src/transformers/models/llama/modeling_llama.py` from [moojink/transformers-openvla-oft](https://github.com/moojink/transformers-openvla-oft/blob/bc339d9ad707454c0c115970db43c260067c61ab/src/transformers/models/llama/modeling_llama.py), revision `bc339d9ad707454c0c115970db43c260067c61ab`.

- Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
- License: Apache License 2.0; the upstream license is preserved in [licenses/TRANSFORMERS_LICENSE.txt](licenses/TRANSFORMERS_LICENSE.txt).
- Git blob: `ae67714b06c6b60e9a5f6f6542534d2d05f11c36`.
- SHA256: `3aac24cec583a6ef5f60b6ec634a8bd3c8377784c5c63c8cc14cb6790554c52e`.
- Local changes: file location only. Its original copyright, license header, and attribution to GPT-NeoX and OPT are preserved. The file already contains the upstream OFT attention changes; TwoBitOneDemo does not claim those changes as its own.

The original upstream source identifies the model implementation as derived from EleutherAI's GPT-NeoX and this Transformers library's GPT-NeoX/OPT implementations. No root NOTICE file was present in the pinned fork.

## OpenVLA-OFT integration

The model loader and LIBERO integration use a separately installed [OpenVLA-OFT](https://github.com/moojink/openvla-oft) checkout at `e4287e94541f459edc4feabc4e181f537cd569a8`. At runtime, `src/w2a4_vla/models/oft.py` and `src/w2a4_vla/evaluation/episodes.py` read selected model, preprocessing, action-head, and episode definitions from that checkout; they record and verify source hashes. The official definitions are not statically copied into those adapter files. The training action path also transforms selected installed OFT functions to enable gradients.

OpenVLA-OFT copyright: Copyright (c) 2025 Moo Jin Kim, Chelsea Finn, Percy Liang. Its MIT text is retained in [licenses/OPENVLA_OFT_MIT.txt](licenses/OPENVLA_OFT_MIT.txt). OpenVLA's original MIT notice is retained in [licenses/OPENVLA_MIT.txt](licenses/OPENVLA_MIT.txt) for the model's upstream lineage; it is not a substitute for the model licenses below.

## Separately distributed model artifacts

The `oft-libero-1280` artifact contains quantized language projections, shared nonquantized tensors, and configuration/tokenizer/statistics files derived from [moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10](https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10/tree/638918f3d1c2e43a39a8a20772bdb8b91835e4b7), revision `638918f3d1c2e43a39a8a20772bdb8b91835e4b7`. The artifact's model card and manifest identify the recovery stages and actual included files. These model materials are not relicensed under TwoBitOneDemo's MIT code license.

The upstream configuration identifies these component families:

| Component | Upstream terms and attribution |
| --- | --- |
| Llama 2 7B language model and tokenizer | [Llama 2 Community License](licenses/LLAMA2_COMMUNITY_LICENSE.txt), [Acceptable Use Policy](licenses/LLAMA2_ACCEPTABLE_USE_POLICY.md), and [required attribution notice](licenses/LLAMA2_NOTICE.txt). Meta Platforms, Inc. |
| DINOv2 vision model, `vit_large_patch14_reg4_dinov2.lvd142m` | [Official model card](https://huggingface.co/timm/vit_large_patch14_reg4_dinov2.lvd142m), [DINOv2 project](https://github.com/facebookresearch/dinov2), and [Apache License 2.0](licenses/APACHE-2.0.txt). Meta's DINOv2 authors and the timm conversion authors. |
| SigLIP vision model, `vit_so400m_patch14_siglip_224` | [Official model card](https://huggingface.co/timm/ViT-SO400M-14-SigLIP), [Big Vision project](https://github.com/google-research/big_vision), and [Apache License 2.0](licenses/APACHE-2.0.txt). Google Research's SigLIP/Big Vision authors and the timm conversion authors. |

[OpenVLA's model licensing statement](https://github.com/openvla/openvla#pretrained-vlas) explicitly distinguishes MIT code from Llama 2-derived model weights. The exact Llama 2 license and use-policy copies here come from Meta's [llama_v2 branch](https://github.com/meta-llama/llama/tree/llama_v2). The notice required by that license is:

> Llama 2 is licensed under the LLAMA 2 Community License, Copyright (c) Meta Platforms, Inc. All Rights Reserved.

Include the applicable license texts and `LLAMA2_NOTICE.txt` with copies of the model artifact. The source Git repository contains model manifests and cards, not the multi-gigabyte model tensors. Refer to each artifact's manifest for what was actually distributed.

## External dependencies and research references

PyTorch, Transformers, timm, LIBERO, and downloaded datasets are installed or obtained separately and retain their own terms. Their full source trees are not vendored here. In addition to the one attention file documented above, this release does not bundle the FoldQuant, AWQ, GPTQ, OmniQuant, or StarVLA implementations. Method citations and repository-design references acknowledge research and documentation; they are not assertions that those codebases were copied.

The internal experimental sources selected for this release are listed in `provenance/training_source_manifest.json`. Local experimental directory names are not an upstream-license declaration. Any future third-party source copy must retain its original notices and be added to this inventory.

