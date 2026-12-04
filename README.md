<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/logo-dark.svg">
    <img src="docs/assets/brand/logo.svg" width="560" alt="TwoBitOneDemo">
  </picture>
</p>

<h3 align="center">A 7B robot policy in 5 GB of GPU memory, recovered from one demo per task.</h3>

<p align="center">
  <b>Two Bits per Weight, One Demo per Task: Data-Efficient W2A4 Quantization of VLA Models</b><br>
  Xuhong Qiu<sup>1</sup>, Zhuoyu Wu<sup>2</sup>, Qiawei Zheng<sup>3</sup>, Wenhui Ou<sup>3</sup><br>
  <sup>1</sup>Southeast University &emsp; <sup>2</sup>Monash University &emsp; <sup>3</sup>HKUST
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.41603"><img src="https://img.shields.io/badge/arXiv-2611.41603-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://github.com/Qiuxu00/TwoBitOneDemo/releases/tag/weights-320-v1"><img src="https://img.shields.io/badge/Weights-Release-4f46e5?style=flat-square&logo=github&logoColor=white" alt="Weights"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2ea44f?style=flat-square" alt="License"></a>
</p>

<p align="center">
  <img src="docs/assets/brand/cost.gif" width="90%" alt="Peak GPU memory of OpenVLA-OFT drops from 15.83 GB in BF16 to 4.99 GB with TwoBitOneDemo, which fits in an 8 GB GPU">
</p>

## News

- **[2026/11]** The paper is released on [arXiv](https://arxiv.org/abs/2611.41603).
- **[2026/11]** We release the training, export and inference code, and the `oft-libero-320` W2A4 checkpoint.

## Takeaway

> **A 7B vision-language-action policy can run with 2-bit weights and 4-bit activations, and you only need one
> demonstration per task to recover it.** TwoBitOneDemo cuts the model from 15.5 GB to 4.5 GB and peak GPU memory
> from 15.8 GB to 5.0 GB. It keeps 74.67% LIBERO success from 1 demo per task and 86.33% from 4, and all training
> runs on a single RTX 3090.

<p align="center">
  <img src="docs/assets/brand/highlights.svg" width="100%" alt="3.4x smaller model, 68% less peak GPU memory, 1 demo per task, 86% LIBERO success">
</p>

## Why quantize a VLA?

A robot carries its compute on board. In BF16, OpenVLA-OFT needs **15.8 GB** of GPU memory just to predict actions,
which is more than 8 GB and 12 GB GPUs offer. Quantizing weights to 2 bits and activations to 4 bits shrinks the
policy, but it also breaks control. Under W2A4, the strongest post-training baseline (GPTQ*) falls from 97.33% to
**36.50%** success, and AWQ and QVLA fail completely.

TwoBitOneDemo makes W2A4 practical while keeping every step cheap:

| | BF16 OpenVLA-OFT | TwoBitOneDemo (W2A4) | Saving |
|:--|:--:|:--:|:--:|
| Model on disk | 15.45 GB | **4.49 GB** | **3.4× smaller** |
| Peak GPU memory at inference | 15.83 GB | **4.99 GB** | **−68%** |
| Recovery data | full fine-tuning set | **1 demo per task** (320 obs.) | **0.12% of the data** |
| Training memory, Stage III | 24.74 GB with a BF16 teacher | **15.94 GB** with a W4A4 teacher | **−36%**, fits a 24 GB GPU |
| Training hardware | – | **1× RTX 3090, 13.9 h** | consumer GPU |

The frozen W4A4 teacher is both cheaper and better: it reaches 74.67% success, against 68.67% with a BF16 teacher.

## How it works

<p align="center">
  <img src="docs/assets/overview.png" width="100%" alt="TwoBitOneDemo overview">
</p>

1. **Groupwise clipping calibration.** This stage learns per-group clipping bounds against the teacher's block outputs.
2. **Quantization-aware low-rank compensation.** This stage learns low-rank and group-scale corrections *through*
   2-bit requantization.
3. **Global action supervision.** This stage refines all 32 language blocks jointly against the teacher's actions.

At export, the corrections fold into the W2 codes, so the deployed model has **no adapter branch**. A packed runtime
with fused CUDA kernels runs 3.3× faster than an unoptimized W2A4 path.

## Results

**Comparison under W2A4.** All methods quantize OpenVLA-OFT and are evaluated on 600 LIBERO episodes.

| Method | Precision | Avg. Success (%) |
|:--|:--:|:--:|
| OpenVLA-OFT | BF16 | 97.33 |
| AWQ | W2A4 | 0.00 |
| QVLA | W2A4 | 0.00 |
| RTN | W2A4 | 16.83 |
| OmniQuant | W2A4 | 19.83 |
| GPTQ* | W2A4 | 36.50 |
| **TwoBitOneDemo** | **W2A4** | **74.67** |

**Scaling with demonstrations.** All three recipes deploy the same W2A4 format.

| Recipe | Demos per task | Training obs. (Stage I / II / III) | Avg. Success (%) | Training time |
|:--|:--:|:--:|:--:|:--:|
| `oft-libero-320` | 1 | 320 / 320 / 320 | 74.67 | 13.9 h |
| `oft-libero-640` | 2 | 640 / 640 / 640 | 79.00 | 26.8 h |
| `oft-libero-1280` | 4 | 1280 / 320 / 320 | **86.33** | 40.0 h |

**Efficiency.** These figures are latency per eight-action chunk and peak allocated memory, measured on an RTX 3090.

| Implementation | Latency (ms) | Peak Memory (GB) |
|:--|:--:|:--:|
| BF16 | 201.57 | 15.83 |
| W2A4, separate LoRA branch | 738.25 | 15.61 |
| W2A4, LoRA merged | 418.38 | 4.90 |
| **W2A4, packed + CUDA kernels** | **225.37** | **4.99** |

<sub>GPTQ* is GPTQ adapted to 4-bit activations, and QVLA uses mixed weight precision. Per-suite results and
ablations are in the paper and in [docs/results.md](docs/results.md).</sub>

## Contents

1. [Installation](#1-installation)
2. [Models](#2-models)
3. [Data Preparation](#3-data-preparation)
4. [Training](#4-training)
5. [Evaluation](#5-evaluation)
6. [Inference](#6-inference)
7. [Citation](#citation)

## 1. Installation

Requirements: Linux with an NVIDIA GPU, Python 3.10, PyTorch 2.2.0 with CUDA 12.1, and Triton 2.2.0.

```bash
git clone https://github.com/Qiuxu00/TwoBitOneDemo.git
cd TwoBitOneDemo

conda create -n twobitonedemo python=3.10 -y
conda activate twobitonedemo
pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121
pip install -e ".[oft,dev]" triton==2.2.0

# upstream policy and simulator, pinned to the recorded revisions
git clone https://github.com/moojink/openvla-oft.git third_party/openvla-oft
git -C third_party/openvla-oft checkout e4287e94541f459edc4feabc4e181f537cd569a8
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/LIBERO
git -C third_party/LIBERO checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
pip install -e third_party/LIBERO -e ".[evaluation]"
```

For other PyTorch and CUDA versions, see [docs/install.md](docs/install.md).

## 2. Models

| Model | Demos per task | Avg. Success (%) | Download |
|:--|:--:|:--:|:--:|
| `oft-libero-320` | 1 | 74.67 | [Release](https://github.com/Qiuxu00/TwoBitOneDemo/releases/tag/weights-320-v1) · [Card](model_zoo/oft-libero-320.md) |
| `oft-libero-640` | 2 | 79.00 | [Release](https://github.com/Qiuxu00/TwoBitsOneDemo/releases/tag/weights-640-v1) · [Card](model_zoo/oft-libero-640.md) |
| `oft-libero-1280` | 4 | 86.33 | [Release](https://github.com/Qiuxu00/TwoBitsOneDemo/releases/tag/weights-1280-v1) · [Card](model_zoo/oft-libero-1280.md) |

All models are quantized from
[openvla-7b-oft-finetuned-libero-spatial-object-goal-10](https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10).
The 320 release is a 3.55 GB split archive with SHA256 checksums:

```bash
mkdir -p checkpoints/download-320 && cd checkpoints/download-320
gh release download weights-320-v1 -R Qiuxu00/TwoBitOneDemo \
    -p 'oft-libero-320.zip.part-*' -p 'oft-libero-320.SHA256SUMS' --skip-existing
cat oft-libero-320.zip.part-* > oft-libero-320.zip
sha256sum -c oft-libero-320.SHA256SUMS
python -m zipfile -e oft-libero-320.zip .. && cd ../..
```

<details>
<summary>Bundle layout</summary>

```
checkpoints/oft-libero-320/
├── artifact_manifest.json     # identity, file roles, byte counts, SHA256
├── blocks/00 ... 31/
│   ├── packed.pt              # seven W2A4 projections per block, corrections folded in
│   └── complete.json
├── shared_unquantized.pt      # vision encoder, embeddings, norms, action head, proprio projector
└── checkpoint/                # tokenizer, config, processor and task statistics
```

See [docs/checkpoints.md](docs/checkpoints.md) for the full format.

</details>

## 3. Data Preparation

Download the BF16 base model at its recorded revision:

```bash
python scripts/download_base_model.py --output artifacts/base_oft
```

Training uses eight observations from one trajectory of each of the 40 LIBERO tasks, 320 observations in total.
Checkpoints are selected on a disjoint set of 640 observations. Place the recorded `samples.npz` and its
`manifest.json` in `data/samples`, then build the assets:

```bash
python scripts/prepare_data.py \
    --samples-dir data/samples \
    --checkpoint artifacts/base_oft \
    --oft-repo third_party/openvla-oft \
    --custom-llama-path third_party/transformers-openvla-oft/custom_modeling_llama.py \
    --output-dir data/assets
```

If you do not have the recorded samples, add `--extract-rlds --libero-repo third_party/LIBERO` to extract them from
`openvla/modified_libero_rlds`. This requires TensorFlow and a large download.

## 4. Training

The full pipeline runs on one 24 GB GPU. Training `oft-libero-320` takes 13.9 hours on an RTX 3090.

| Step | `--stage` | Supervision |
|:--|:--:|:--|
| W4A4 teacher calibration | `teacher` | BF16 block outputs |
| Stage I: groupwise clipping calibration | `base` | Teacher block outputs |
| Stage II: quantization-aware low-rank compensation | `block` | Teacher block outputs |
| Stage III: global action supervision | `global` | Teacher action chunks |

```bash
# frozen W4A4 teacher, shared by all recipes
python scripts/train.py --stage teacher --assets data/assets/teacher_assets.json --output artifacts/w4a4_teacher

# Stage I and Stage II
python scripts/train.py --recipe main320 --stage base --assets data/assets/main320_assets.json \
    --teacher artifacts/w4a4_teacher --output outputs/main320/base
python scripts/train.py --recipe main320 --stage block --assets data/assets/main320_assets.json \
    --teacher artifacts/w4a4_teacher --base outputs/main320/base --output outputs/main320/block

# Stage III, after checking the full-model execution path
python scripts/train.py --recipe main320 --stage verify-global --assets data/assets/main320_assets.json \
    --teacher artifacts/w4a4_teacher --base outputs/main320/base --block-run outputs/main320/block \
    --output outputs/main320/global_verification
python scripts/train.py --recipe main320 --stage global --assets data/assets/main320_assets.json \
    --teacher artifacts/w4a4_teacher --base outputs/main320/base --block-run outputs/main320/block \
    --execution-verification outputs/main320/global_verification/summary.json \
    --output outputs/main320/global

# fold the corrections into W2 codes and build a verified bundle
python scripts/export_checkpoint.py --source outputs/main320/global --template checkpoints/oft-libero-320 \
    --model-id oft-libero-320 --output exports/oft-libero-320
```

For the 640 recipe, replace `main320` with `scale640`. To resume a run, repeat its command with the same output
directory. Hyperparameters for each stage are in [docs/reproduce.md](docs/reproduce.md).

## 5. Evaluation

```bash
export BUNDLE=checkpoints/oft-libero-320
python scripts/verify_checkpoint.py --manifest model_zoo/oft-libero-320.manifest.json --root $BUNDLE
python scripts/prepare_model.py --bundle $BUNDLE --oft-repo third_party/openvla-oft --fetch-oft \
    --output local/assets.json

# 600 episodes: 4 suites × 10 tasks × 15 initial states
export MUJOCO_GL=egl
python scripts/evaluate.py --assets local/assets.json --bundle $BUNDLE \
    --plan configs/evaluation_plan_600.json --output outputs/libero_eval
```

For the protocol and the latency benchmark (`scripts/benchmark.py`), see [docs/evaluation.md](docs/evaluation.md).

## 6. Inference

An observation is a JSON file with the front and wrist images, the instruction and the 8-dimensional robot state.
See [docs/evaluation.md](docs/evaluation.md#one-observation-to-an-action-chunk) for the format.

```bash
python scripts/infer.py --assets local/assets.json --bundle $BUNDLE \
    --observation observation.json --output outputs/actions.json
```

The output is a chunk of 8 actions with 7 values each.

## Acknowledgements

This project builds on [OpenVLA-OFT](https://github.com/moojink/openvla-oft) and
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO). We also thank the authors of
[AWQ](https://github.com/mit-han-lab/llm-awq), [QVLA](https://github.com/AutoLab-SAI-SJTU/QVLA) and
[ActQuant](https://github.com/arashakb/ActQuant) for releasing their code.

The code is released under the [MIT license](LICENSE). Third-party code and model weights keep their own terms; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@article{qiu2026twobitonedemo,
  title   = {Two Bits per Weight, One Demo per Task: Data-Efficient W2A4 Quantization of VLA Models},
  author  = {Qiu, Xuhong and Wu, Zhuoyu and Zheng, Qiawei and Ou, Wenhui},
  journal = {arXiv preprint arXiv:2611.41603},
  year    = {2026}
}
```
