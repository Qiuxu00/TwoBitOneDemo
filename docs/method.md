# Method

The learning objective is a useful W2A4 **policy**, not just a small reconstruction error in isolated language layers. The pipeline first establishes a quantized base, then learns corrections inside weight requantization, and finally coordinates those corrections through the policy's continuous actions.

![Three-stage recovery and fused deployment](assets/overview.svg)

## Quantization scope

The OpenVLA-OFT recipe targets seven projections in each of the 32 language blocks: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`. Weights use two-bit codes and input activations use four-bit groupwise quantization, with group size 64 along the input dimension. Vision modules, embeddings, normalization, the action head, and other untargeted components retain their original precision.

W2 codes, scales, and zero points define the stored weights. The runtime reconstructs BF16 operands for matrix multiplication. A4 describes the quantized values entering each projection, not the storage type of every intermediate tensor.

## Three stages

| Stage | Trainable parameters | Supervision | What it contributes |
|---|---|---|---|
| I · Calibrate | Groupwise clipping bounds | Teacher block outputs | A stable W2 starting point |
| II · Compensate | Low-rank factors and group-scale corrections in the current block | Teacher block outputs | Repair quantization error locally |
| III · Align actions | Corrections across all language blocks | Continuous action chunks | Coordinate local repairs for closed-loop behavior |

The W4A4 teacher is frozen. Teacher and student receive the same observation, while each constructs its own intermediate inputs through its preceding blocks. During Stage III, action-head parameters remain frozen but gradients propagate through the student action head.

For each projection, the low-rank correction is placed **inside** weight requantization. The group-scale correction participates both in forming the discrete codes and in reconstructing their values. Export folds the resulting correction into W2 codes and group metadata; deployment does not execute an additional LoRA branch.

## What the ablations teach

- **Local reconstruction needs action alignment.** Removing Stage III lowers mean success from 74.67% to 43.33%; action supervision connects representation recovery to the final control output.
- **The stages have complementary roles.** Removing Stage I yields 68.83%; removing Stage II yields 58.33%. Joint clipping and compensation reaches 58.17% in the tested configuration.
- **The teacher affects recovery and training resources.** W4A4 supervision reaches 74.67% versus 68.67% with BF16 supervision. The estimated global-stage student-plus-teacher footprint is 15.94 GB versus 24.74 GB.

The two windowed ablations in the paper use up to two neighboring blocks; the main recipe uses one block at a time. They are recorded as separate configurations rather than silently replacing the main training procedure.

## Deployment

Packed storage and a reusable reconstruction workspace preserve the memory saving. Fused A4 quantization/dequantization reduces small-kernel overhead; Q/K/V and gate/up projections reuse their shared quantized inputs. CUDA graphs reduce vision-encoder launch overhead. These optimizations retain the BF16 matrix-multiplication execution path.

See [results](results.md) for separate task-success, storage, and runtime measurements.
