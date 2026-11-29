# Results and measurement definitions

These are the results reported in the submitted manuscript, **Two Bits per Weight, One Demo per Task: Data-Efficient W2A4 Quantization of VLA Models**. Repository tests validate implementation behavior; they do not rerun these experiments automatically.

## Small-data recovery

![Recovery and scaling](assets/recovery.svg)

| OpenVLA-OFT method | Spatial | Object | Goal | Long | Average |
|---|---:|---:|---:|---:|---:|
| BF16 | 97.33 | 99.33 | 98.00 | 94.67 | 97.33 |
| RTN | 26.00 | 28.67 | 6.67 | 6.00 | 16.83 |
| OmniQuant | 39.33 | 37.33 | 2.67 | 0.00 | 19.83 |
| GPTQ* | 60.67 | 65.33 | 6.67 | 13.33 | 36.50 |
| Ours · 320 observations | **83.33** | **80.00** | **55.33** | **80.00** | **74.67** |

Success rates are percentages. The main evaluation uses 150 episodes per suite, 600 overall. `GPTQ*` denotes our adaptation of GPTQ to four-bit input activations. The W2A4 baseline comparison is a common experimental setting, not a claim that each original method was designed for this exact precision or policy.

**Takeaway:** recovering the action mapping makes W2A4 substantially more effective than directly applying the evaluated post-training baselines. The 320-observation model improves mean success by 38.17 percentage points over GPTQ*.

## More training data, the same deployment format

| Configuration | Observations in I / II / III | Rank | Batch size | Average success | Training time (h) |
|---|---|---:|---:|---:|---:|
| 320 | 320 / 320 / 320 | 32 | 4 | 74.67% | 13.92 |
| 640 | 640 / 640 / 640 | 32 | 4 | 79.00% | 26.78 |
| 1280 | 1280 / 320 / 320 | 8 | 1 | 86.33% | 40.02 |

The first two configurations isolate data expansion at the same rank and batch size. The 1280 configuration also changes rank, batch size, and the allocation of observations across stages. Its exported representation remains W2A4.

**Takeaway:** one demonstration per task provides a useful low-cost starting point, and a larger recovery budget improves policy quality without adding an inference-time adapter.

## Runtime ablation

![Latency and memory](assets/runtime.svg)

| Weight | Runtime optimization | CUDA optimization | LoRA merged | Latency (ms) | Peak allocated memory (GB) |
|---|:---:|:---:|:---:|---:|---:|
| BF16 | — | — | — | 201.57 | 15.832 |
| W2A4 | No | No | No | 738.25 | 15.612 |
| W2A4 | No | No | Yes | 708.32 | 15.465 |
| W2A4 | Yes | No | Yes | 418.38 | 4.903 |
| W2A4 | Yes | Yes | No | 246.61 | 5.151 |
| W2A4 | Yes | Yes | Yes | **225.37** | **4.993** |

The runtime benchmark uses an RTX 3090, 40 fixed observations evaluated twice, and an eight-action prediction. Runtime optimization denotes packed storage and a reused BF16 reconstruction buffer; CUDA optimization denotes fused activation quantization, shared inputs, and vision CUDA graphs. The separate BF16 LoRA branch uses synthetic nonzero weights to measure execution overhead.

**Takeaway:** combining fusion and an appropriate runtime is 3.28× faster than the unoptimized separate-branch path, while using 68.46% less peak allocated memory than BF16. The final runtime is 23.80 ms slower than BF16 in this benchmark.

## Storage and the second policy

OpenVLA-OFT full-model storage is 4.491 GB versus 15.452 GB for BF16, or 3.441× compression. This includes untargeted modules and metadata; it is different from peak inference memory.

On the Qwen-based StarVLA policy, the W2A4 model reaches 46.50% mean success and 165.17 ms prediction latency. GPTQ* reaches 50.00% at 197.09 ms, while BF16 latency is 126.65 ms. The method provides the lowest latency among the evaluated W2A4 implementations on this policy; accuracy recovery remains a useful direction for extension.

All GB values use 10⁹ bytes. Table III and the runtime-ablation table use different measurement runs; their BF16 latency values should not be interchanged.
