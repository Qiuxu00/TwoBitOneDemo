# OpenVLA-OFT W2A4: 320/320/320 observations

This bundle contains the selected epoch 5 action-aligned checkpoint from the
November 21, 2026 retraining run. It reuses the original Stage I base and uses
320 training observations per stage, 640 development observations, a frozen
W4A4 teacher, rank 32, alpha 16, and batch size 4. The SHA256 of every packed
block matches the original experiment's selected export.

Closed-loop LIBERO evaluation of this checkpoint reached **448/600 (74.67%)**:
spatial 125/150, object 120/150, goal 83/150, and long 120/150.
The episode records are in `evaluation.json`.

The compact bundle includes 32 packed blocks with 224 quantized projections,
the shared vision and language tensors, action head and proprioception
projector, and tokenizer and processor files. Low-rank compensation is folded
into the packed W2 weights. Activations use A4 quantization and matrix products
use BF16 operands. The policy returns an 8-by-7 action chunk.

Base model: `moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10` at revision `638918f3d1c2e43a39a8a20772bdb8b91835e4b7`.
See the bundled `licenses/` directory for the upstream model and dependency terms.

In the TwoBitOneDemo source distribution, run `scripts/verify_checkpoint.py`,
`scripts/prepare_model.py`, and `scripts/infer.py` to use the model.
