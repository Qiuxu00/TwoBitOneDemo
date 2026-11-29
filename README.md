<div align="center">

# TwoBitOneDemo

### Two Bits per Weight, One Demo per Task

**Data-Efficient W2A4 Quantization of VLA Models**

[Method](#method) · [Checkpoints](#checkpoints) · [Quick start](#quick-start) · [Results](#results) · [Reproduce](#reproduce)

</div>

TwoBitOneDemo recovers a **vision-language-action (VLA) policy** after quantizing its language projections to **2-bit weights and 4-bit input activations (W2A4)**. A frozen W4A4 teacher guides three stages of recovery. The learned corrections are folded into the packed weights for inference.

| One demonstration per task | Expanded training | Compact inference |
|:---:|:---:|:---:|
| **74.67%** LIBERO success with 320 training observations | **86.33%** LIBERO success with the 1280/320/320 recipe | **4.993 GB** peak allocated VRAM on RTX 3090 |

<a href="docs/assets/overview.png">
  <img src="docs/assets/overview.png" width="100%" alt="Paper Figure 2. The W2A4 student is trained by group-wise base calibration, block-wise LoRA refinement, and global action refinement against a frozen W4A4 teacher.">
</a>

*Paper Fig. 2. The same observation feeds the student and teacher. Yellow marks trainable parameters, purple marks frozen modules, and dashed red arrows mark gradient flow.* [Vector figure](docs/assets/overview.svg) · [Editable draw.io source](docs/assets/source/overview.drawio)

## Method

| Stage | What is learned | Supervision |
|---|---|---|
| **I. Group-wise base calibration** | Clipping bounds for the current quantized block | Teacher block outputs |
| **II. Block-wise LoRA refinement** | Low-rank factors and group-scale corrections within weight requantization | Teacher block outputs |
| **III. Global action refinement** | Coordinated corrections across all 32 language blocks | Teacher continuous action chunks |

The main recipe uses eight observations from one demonstration per task across 40 LIBERO tasks. Checkpoint selection uses a separate 640-observation development set. In Fig. 2, **LoRA\*** denotes the low-rank factors and learned group-scale corrections inside requantization. Export folds both into the W2 codes and group metadata.

- **Recover control from limited data.** OpenVLA-OFT reaches 74.67% mean success with 320 observations, **38.17 percentage points above GPTQ\***. Removing global action refinement lowers success to 43.33%, showing why matching block outputs alone leaves part of the control error unresolved.
- **Reduce the training memory requirement.** The frozen W4A4 teacher reaches 74.67% versus 68.67% under BF16 supervision and lowers the estimated teacher-plus-student Stage III footprint from **24.74 GB to 15.94 GB**.
- **Spend additional training data on policy quality.** Doubling Stage I–III observations at the same rank and batch size raises mean success from **74.67% to 79.00%**. The larger 1280/320/320 recipe reaches **86.33%** with the same deployed W2A4 representation.

[Method and training ablations](docs/method.md)

## Checkpoints

| OpenVLA-OFT checkpoint | Stage I / II / III observations | LIBERO success | Weights | Model card |
|---|---:|---:|---|---|
| `oft-libero-320` | 320 / 320 / 320 | 74.67% (448/600) | [GitHub Release](https://github.com/Qiuxu00/TwoBitOneDemo/releases/tag/weights-320-v1) | [320](model_zoo/oft-libero-320.md) |
| `oft-libero-640` | 640 / 640 / 640 | 79.00% (474/600) | Local bundle prepared | [640](model_zoo/oft-libero-640.md) |
| `oft-libero-1280` | 1280 / 320 / 320 | 86.33% (518/600) | Local bundle prepared | [1280](model_zoo/oft-libero-1280.md) |

The 320 download requires repository access. The release includes a **3.55 GB** split archive, SHA256 checksums, and a model card. Each complete bundle contains the packed language weights, shared tensors, action head, and tokenizer and processor files. [Checkpoint guide](docs/checkpoints.md) · [Machine-readable catalog](model_zoo/catalog.json)

## Quick start

**1. Install the runtime.** The paper experiments used Linux, Python 3.10, CUDA 12.1, and PyTorch 2.2.0. Follow the [installation guide](docs/install.md) for the matching CUDA PyTorch and Triton versions.

~~~bash
git clone https://github.com/Qiuxu00/TwoBitOneDemo.git
cd TwoBitOneDemo
python -m pip install -e ".[oft]"
~~~

**2. Download and extract the 320 checkpoint.** Use the [release instructions](https://github.com/Qiuxu00/TwoBitOneDemo/releases/tag/weights-320-v1) or run the following on Linux with an authenticated GitHub CLI.

<details>
<summary>Download, combine, and verify the release files</summary>

~~~bash
mkdir -p checkpoints/download-320
(
  cd checkpoints/download-320
  gh release download weights-320-v1 -R Qiuxu00/TwoBitOneDemo \
    -p 'oft-libero-320.zip.part-*' -p 'oft-libero-320.SHA256SUMS' --skip-existing &&
  cat oft-libero-320.zip.part-* > oft-libero-320.zip &&
  sha256sum -c oft-libero-320.SHA256SUMS &&
  python -m zipfile -e oft-libero-320.zip ..
)
~~~

</details>

**3. Predict an action chunk.** The input JSON supplies the front and wrist images, a task instruction, and robot state. See the [observation format](docs/evaluation.md#one-observation-to-an-action-chunk) for an example and how to extract a real validation observation.

~~~bash
export BUNDLE="$PWD/checkpoints/oft-libero-320"
python scripts/verify_checkpoint.py \
  --manifest model_zoo/oft-libero-320.manifest.json --root "$BUNDLE"
python scripts/prepare_model.py --bundle "$BUNDLE" \
  --oft-repo third_party/openvla-oft --fetch-oft --output local/assets.json
python scripts/infer.py --assets local/assets.json --bundle "$BUNDLE" \
  --observation observation.json --output outputs/actions.json
~~~

`actions.json` contains **8 actions × 7 values**. For a simulator rollout or latency measurements, follow the [evaluation guide](docs/evaluation.md).

## Results

### Closed-loop control and data scaling

<a href="docs/assets/recovery.png">
  <img src="docs/assets/recovery.png" width="100%" alt="OpenVLA-OFT success across four LIBERO suites and average success. A second panel compares 320, 640, and 1280 training configurations and their training times.">
</a>

*Paper Figs. 1 and 8. Each LIBERO suite uses 150 episodes. GPTQ\* is GPTQ adapted to four-bit input activations. QVLA uses mixed weight precision. The radar plot's training-time axis runs from 0 h at the rim to 50 h at the center.*

| OpenVLA-OFT method | Spatial | Object | Goal | Long | Mean |
|---|---:|---:|---:|---:|---:|
| BF16 | 97.33 | 99.33 | 98.00 | 94.67 | 97.33 |
| GPTQ\* | 60.67 | 65.33 | 6.67 | 13.33 | 36.50 |
| **TwoBitOneDemo · 320** | **83.33** | **80.00** | **55.33** | **80.00** | **74.67** |

Values are success percentages. At fixed rank 32 and batch size 4, the 640 recipe improves mean success by **4.33 percentage points** over 320. The 1280 recipe also uses rank 8 and batch size 1, with the extra observations assigned to Stage I. [Full paper results and measurement definitions](docs/results.md)

### Storage and inference

<a href="docs/assets/runtime.png">
  <img src="docs/assets/runtime.png" width="100%" alt="Runtime ablation from paper Table V showing latency and peak allocated VRAM for BF16 and five W2A4 configurations on an RTX 3090.">
</a>

*Paper Table V. Latency is measured per eight-action prediction on an RTX 3090.*

- **3.441× full-model storage compression.** OpenVLA-OFT goes from 15.452 GB in BF16 to 4.491 GB in W2A4, including the untouched modules and metadata.
- **3.28× faster than the unoptimized W2A4 path.** Packing, buffer reuse, CUDA optimizations and folding the low-rank branch reduce latency from 738.25 ms to **225.37 ms**. The BF16 reference is 201.57 ms.
- **68.46% less peak allocated VRAM than BF16.** The complete optimized W2A4 path uses 4.993 GB versus 15.832 GB. The current runtime reconstructs BF16 operands for matrix multiplication.

The paper also evaluates a Qwen-based StarVLA policy. Its W2A4 configuration reaches **46.50%** mean success and **165.17 ms** latency, the lowest latency among the evaluated W2A4 implementations on that policy. The executable recipes and weights above are for OpenVLA-OFT. [StarVLA comparison and runtime ablation](docs/results.md)

## Reproduce

| Task | Entry point | Guide |
|---|---|---|
| Prepare the calibration and recovery observations | `scripts/prepare_data.py` | [Data preparation](docs/reproduce.md) |
| Recover a W2A4 policy in three stages | `scripts/train.py` | [320 and 640 training recipes](docs/reproduce.md) |
| Export the selected final checkpoint | `scripts/export_checkpoint.py` | [Export and verification](docs/checkpoints.md#export-a-newly-trained-model) |
| Run the 600-episode LIBERO protocol | `scripts/evaluate.py` | [Closed-loop evaluation](docs/evaluation.md#the-600-episode-paper-protocol) |
| Measure latency and memory | `scripts/benchmark.py` | [Runtime benchmark](docs/evaluation.md#runtime-benchmark) |
| Update an editable figure | `scripts/build_figures.py` | [Figure sources and export](docs/figures.md) |

~~~text
src/w2a4_vla/   Quantization, teacher/student training, model adapters, and runtime
scripts/        Download, prepare, train, export, infer, evaluate, and benchmark
configs/        Named training recipes and the paper's LIBERO episode plan
model_zoo/      Model cards and SHA256 file manifests
docs/           Usage guides, paper results, and editable figures
tests/          Quantization, export, artifact integrity, and runtime checks
~~~

Run the CPU tests with `python -m pytest tests -m "not cuda and not integration"` after installing the `dev` extras.

## Citation

~~~bibtex
@misc{twobitonedemo2026,
  title = {Two Bits per Weight, One Demo per Task: Data-Efficient W2A4 Quantization of VLA Models},
  year = {2026},
  note = {Submitted manuscript}
}
~~~

## Acknowledgments and license

This project builds on [OpenVLA-OFT](https://github.com/moojink/openvla-oft) and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO). The repository follows the usage and checkpoint organization of [ActQuant](https://github.com/arashakb/ActQuant), [AWQ](https://github.com/mit-han-lab/llm-awq), and [QVLA](https://github.com/AutoLab-SAI-SJTU/QVLA).

Original code uses the [MIT License](LICENSE). Third-party code, model weights, and upstream assets retain their respective terms. [Third-party notices](THIRD_PARTY_NOTICES.md)
