# OpenVLA-OFT W2A4: 1280/320/320 observations

Status: prepared locally. Hosting URLs will be added after publication.

This checkpoint is the historical final rank-8 model. Stage I used 1280 observations; Stage II and Stage III each used 320. Development validation used 640. The historical LIBERO evaluation completed 600 episodes with 518 successes (86.33%).

Training used a W4A4 teacher, rank 8, alpha 8 and LoRA batch size 1. Stage II learned U/V for blocks 0–12 and U/V/theta for blocks 13–31. Stage III learned U/V/theta throughout and selected epoch 2.

The bundle contains 32 packed blocks, shared nonquantized model tensors including the action head and proprioception projector, and the pinned upstream tokenizer/configuration/statistics. The compact loader reconstructs the policy directly from these files. All 224 language projections use W2 weights and A4 activation quantization with group size 64. Matrix multiplication uses BF16, with packed weights decoded into a reusable workspace. The output is an 8-by-7 action chunk.

Base model: `moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10`, revision `638918f3d1c2e43a39a8a20772bdb8b91835e4b7`. Runtime: OpenVLA-OFT revision `e4287e94541f459edc4feabc4e181f537cd569a8`, with its pinned noncausal Llama implementation.

Release verification checked SHA256 for every bundled file. GPU unit checks used an RTX 4070 Laptop GPU, PyTorch 2.10.0+cu128 and Triton 3.6.0: fused A4 and decoded W2 matched their reference tensors exactly; workspace cleanup, optimizer installation/removal and explicit vision graph preparation passed. The full compact policy also loaded on the 8 GB GPU and predicted one real LIBERO spatial validation observation. The matrix path, packed eager path and packed path with a prepared vision graph returned identical 8-by-7 action chunks (maximum difference 0). The prepared graph was captured once and reused. This run used Transformers 4.40.1, TensorFlow 2.16.1 and timm 0.9.10. Historical accuracy is reported from the archived 600-episode run.

To prepare inference, run `scripts/prepare_model.py` against this bundle; run `scripts/infer.py` with a real two-camera observation. Full loading and inference instructions are in the TwoBitOneDemo repository.

The `licenses/` directory supplies the applicable Llama 2, Apache 2.0 and upstream MIT terms and notices. The project's MIT code license applies to its own code; model materials retain their upstream terms.
