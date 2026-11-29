# OpenVLA-OFT W2A4: 640/640/640 observations

Status: prepared locally. Public hosting URLs are pending.

This checkpoint is the selected final action-aligned model from the historical
`w2a4_single_640_b4_20261114` run. All three training stages used 640 observations;
development selection used a separate set of 640 observations. Training used a
frozen W4A4 teacher, rank 32, alpha 16 and batch size 4. Stages II and III trained
U/V/theta, and Stage III selected epoch 4 from epochs 0-5.

The archived LIBERO evaluation completed 600 unique episodes with 474 successes
(79.00%): spatial 129/150, object 135/150, goal 90/150 and long 120/150. The
episode identities and outcomes are in `evaluation.json`. SHA256 references
link the release to the original configuration, selected export and archived
evaluation records.

The bundle includes 32 packed blocks with 224 W2/A4 language projections, group
size 64, and all frozen shared tensors including the action head and proprioception
projector. U/V/theta are folded into the packed weights. Matrix multiplication
uses reconstructed BF16 operands, without a separate LoRA branch or native integer
GEMM. Policy output is an 8-by-7 action chunk.

Base model: `moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10`, revision `638918f3d1c2e43a39a8a20772bdb8b91835e4b7`. Runtime: OpenVLA-OFT revision
`e4287e94541f459edc4feabc4e181f537cd569a8`, with its pinned noncausal Llama source.
The unchanged shared weights, tokenizer, processor, configuration and statistics
were copied from the verified 1280 bundle; the 640 packed blocks retain their own
original completed-export hashes. All distributed payloads are covered by
`artifact_manifest.json` and `SHA256SUMS`.

Release verification checked every file checksum and all 224 quantized
projection records. The complete policy loaded on an RTX 4070 Laptop GPU
(8 GB) and predicted one real LIBERO spatial validation observation. The
matrix, packed eager, and prepared vision CUDA graph paths returned identical
8-by-7 action chunks (maximum absolute difference 0). The vision graph was
captured once and reused. This check used PyTorch 2.10.0+cu128, Transformers
4.40.1, TensorFlow 2.16.1 and timm 0.9.10. Detailed results are in
`structure_validation.json` and `runtime_validation.json`. The 79.00% accuracy
is from the archived 600-episode evaluation.

Use `scripts/verify_checkpoint.py` followed by `scripts/prepare_model.py` and
`scripts/infer.py` in the TwoBitOneDemo source release.

The `licenses/` directory supplies the applicable Llama 2, Apache 2.0 and upstream
MIT terms and notices. The project's MIT license covers its original code;
model materials retain their upstream terms.
