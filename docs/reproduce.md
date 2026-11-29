# Reproduce the training pipeline

The executable paper recipes are `main320` and `scale640`. They retain the training loops used by the corresponding runs, with portable package imports and explicit local paths. Start with the [installation instructions](install.md). Full training requires a CUDA GPU and the original BF16 model; preparing downloads and inspecting artifacts do not.

The selected 320, 640, and 1280 checkpoints are available as complete bundles. See the [checkpoint guide](checkpoints.md). The commands below train new checkpoints using the recorded recipes.

## 1. Prepare the upstream model and data

Run commands from the repository root. Keep the OFT checkout at its recorded revision:

```bash
git -C third_party/openvla-oft checkout e4287e94541f459edc4feabc4e181f537cd569a8
git -C third_party/LIBERO checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01

python scripts/download_base_model.py --output artifacts/base_oft
```

The downloader retrieves `moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10` at `638918f3d1c2e43a39a8a20772bdb8b91835e4b7`, verifies the available upstream hashes, and writes `download_manifest.json`. This is the original BF16 checkpoint, including the action head and proprioceptive projector. A generic Hugging Face snapshot without this manifest is not sufficient for the strict training loader.

The custom attention source is included at `third_party/transformers-openvla-oft/custom_modeling_llama.py`. It is the unmodified file from `moojink/transformers-openvla-oft` commit `bc339d9ad707454c0c115970db43c260067c61ab`, with SHA256 `3aac24cec583a6ef5f60b6ec634a8bd3c8377784c5c63c8cc14cb6790554c52e`. The loader verifies its identity and the explicit noncausal attention behavior. See [third-party notices](../THIRD_PARTY_NOTICES.md).

For the exact recorded data selection, place the original `samples.npz` and its unchanged `manifest.json` in `data/samples`. Then generate assets with local paths:

```bash
python scripts/prepare_data.py \
  --samples-dir data/samples \
  --checkpoint artifacts/base_oft \
  --oft-repo third_party/openvla-oft \
  --custom-llama-path third_party/transformers-openvla-oft/custom_modeling_llama.py \
  --output-dir data/assets
```

This verifies the sample payload hash, archive shapes, fixed dataset revision, per-task trajectory counts, and train/development disjointness. It writes:

- `data/assets/teacher_assets.json`: 320 teacher training observations and 640 development observations.
- `data/assets/main320_assets.json`: the same 320 training observations for all three student stages.
- `data/assets/scale640_assets.json`: the exact original 320 rows, followed by a second training trajectory per task; the same 640 development rows.

The original sample archive contains 1,280 candidate training observations and 640 development observations. The 320 recipe selects one trajectory per task, eight timestamps per trajectory, across four suites and ten tasks per suite. Thus 320 observations represent 40 training trajectories, not 320 independent demonstrations. The development set contains another 80 trajectories. The original ordering is preserved by the original selection helpers.

If the archived sample payload is unavailable, add `--extract-rlds --libero-repo third_party/LIBERO` to the preparation command. This uses the original extraction code with `openvla/modified_libero_rlds` revision `6ce6aaaaabdbe590b1eef5cd29c0d33f14a08551`, seed 7, six distinct trajectories per task, a four/two train/development split, and timestamps `round(j * (T - 1) / 7)`. Downloads are substantial and extraction requires TensorFlow. A fresh extraction is a new data artifact: compare its manifest/provenance with the archived selection before claiming exact paper-data replay. An unavailable source shard aborts the public extractor, because skipping it would silently change the selected trajectories.

Asset JSON files contain absolute local paths. Use the same prepared files throughout a run. Moving or regenerating them changes the recorded checksum and invalidates the original resume identity. Preparation refuses to overwrite a different existing assets file.

## 2. Calibrate the frozen W4A4 teacher

Skip this command when a verified complete teacher artifact from the same model is already available:

```bash
python scripts/train.py --stage teacher \
  --assets data/assets/teacher_assets.json \
  --output artifacts/w4a4_teacher
```

The teacher independently learns weight and activation clipping from BF16. It uses group size 64, no rotation, batch size 1, Adam with learning rate 0.001, initial clip ratio 0.99, and gradient norm limit 1. Blocks 1–2 and 31–32 use ten epochs; the other 28 use three. This gives 39,680 updates. The output is a `manifest.json` and 32 compact `blocks/XX/parameters.pt.gz` files that reconstruct the selected W4A4 teacher exactly. The teacher output must be a new empty directory.

All subsequent stages freeze this teacher. Its learned activation clipping and epoch schedule are specific to teacher calibration; they do not become the student's activation quantizer or training schedule.

## 3. Stage I: learn W2 clipping

```bash
python scripts/train.py --recipe main320 --stage base \
  --assets data/assets/main320_assets.json \
  --teacher artifacts/w4a4_teacher \
  --output outputs/main320/base
```

The immutable weight source is the original BF16 model. Only the current block's per-group clipping parameters train. The frozen W4A4 teacher provides block-output targets through its own prefix; the student receives its own already selected quantized prefix. The loss averages valid-position hidden-state MSE per observation, then across the batch. Padded positions are excluded.

Student stages I and II use true batches of four, seed 7, ten epochs in the first and last three blocks, and six in the middle 26. Stage I uses AdamW, learning rate 0.01, zero weight decay, and gradient norm limit 1. There are 17,280 updates. Development selection considers epoch zero, even epochs, and the final epoch of each block.

## 4. Stage II: learn compensation inside the quantizer

```bash
python scripts/train.py --recipe main320 --stage block \
  --assets data/assets/main320_assets.json \
  --teacher artifacts/w4a4_teacher \
  --base outputs/main320/base \
  --output outputs/main320/block
```

Each block learns rank-32 U/V with alpha 16 and per-group scale correction theta. U starts at zero, V uses the seeded initializer, and theta starts at zero. U/V use BF16 storage, theta and Adam moments use FP32; no persistent FP32 master parameter copy is introduced. Learning rates are 0.0001 for U/V and 0.001 for theta. The current block's joint gradient norm is limited to 1.

The Stage I reference codes, scales, and zero points remain fixed. The forward pass dequantizes that base, adds the low-rank weight correction, then requantizes it to W2 with the corrected scale. It is not an independently evaluated LoRA output branch. This stage also has 17,280 updates and the same development schedule as Stage I.

Keep `outputs/main320/block/blocks/XX/training.pt.gz`: it holds the selected U/V/theta tensors needed to start Stage III. The corresponding `packed.pt` is the deployable folded block, and cannot replace the selected training state for continuing optimization.

## 5. Verify the global execution path, then train Stage III

```bash
python scripts/train.py --recipe main320 --stage verify-global \
  --assets data/assets/main320_assets.json \
  --teacher artifacts/w4a4_teacher \
  --base outputs/main320/base \
  --block-run outputs/main320/block \
  --output outputs/main320/global_verification

python scripts/train.py --recipe main320 --stage global \
  --assets data/assets/main320_assets.json \
  --teacher artifacts/w4a4_teacher \
  --base outputs/main320/base \
  --block-run outputs/main320/block \
  --execution-verification outputs/main320/global_verification/summary.json \
  --output outputs/main320/global
```

The verification runs a real four-observation, full-model forward/backward comparison with and without nested weight-row recomputation. It checks the outputs, loss, and all 672 trainable gradients while reserving the actual FP32 optimizer moments. It performs no optimizer update. Stage III refuses to start if this report is missing, failed, or belongs to different data, base weights, block training state, teacher, rank, batch size, or execution mode. Do not create a placeholder success report.

Stage III starts from the selected Stage II U/V/theta state and jointly updates all 32 blocks for five epochs: 400 updates for the main320 recipe. The action head and final norm parameters stay frozen while gradients continue through them. Supervision is the teacher's unnormalized continuous 8-by-7 action output; demonstration action labels and a binarized gripper are not used in this loss. The official action-token slice starts at `NUM_PATCHES + NUM_PROMPT_TOKENS`. The selected checkpoint is the minimum development MSE among epochs 0–5.

The final output contains 32 `blocks/XX/packed.pt` files, their checksum-bearing `complete.json` markers, and a `summary.json`. Export absorbs U/V/theta into W2 codes and scales, with no separate LoRA branch. The historical format strings containing `nested` are retained for checkpoint compatibility; the records used by these recipes have `kind="single"` and no second W4 grid.

## 6. Resume and inspect

For student stages, rerun the same command with unchanged input files and the same output directory. Stages I and II save an epoch checkpoint while a block is unfinished, preserve the completed selected exports, and continue the unfinished portion. Stage III saves a resumable `training.pt.gz`. The implementation checks recorded configuration fields and artifact identities; source hashes also support auditing. Use unchanged code for a continuation: the original resume checks do not exhaustively compare every imported dependency. Changing paths, data, code, or optimizer settings requires a separate run.

Inspect each stage's `configuration.json`, `events.jsonl`, `progress.json`, per-block `epochs.json` and `report.json`, and final `summary.json`. The pipeline stops on failed numerical/export checks. A finished script is not by itself a completed 600-trial closed-loop evaluation; follow the separate evaluation commands in the main README.

## 7. The 640 and historical 1280 settings

For the 640 extension, reuse the same frozen teacher, replace every `--recipe main320` with `--recipe scale640`, replace the assets with `data/assets/scale640_assets.json`, and use a separate `outputs/scale640/` tree. Run base, block, verify-global, and global in the same order. Both block stages use 34,560 updates, and the five-epoch global stage uses 800. The first 320 training rows and all development rows remain unchanged. The November 14 implementation also records memory by training phase.

`configs/training/historical1280.json` is a historical protocol reference, not an executable equivalent of the main recipe. That run used 1,280 observations for the base, 320 for both LoRA and global training, rank 8, alpha 8, batch size 1, and a U/V-only period before theta was enabled. Its 86.33% final result must not be confused with the separate 87.83% no-LoRA base. Replacing a sample count in main320 cannot recreate that optimization history.

The JSON files under `configs/training/` document these fixed protocols. The CLI selects the corresponding preserved implementation by `--recipe`; these files are not unrestricted hyperparameter override files.

## Verification scope

`tests/test_quantization.py` checks packing, clipping gradients, fixed base references, U/V/theta gradients, exact folded export, gradient flow through a frozen head, and FP32 optimizer-state restoration. `tests/test_training_contracts.py` checks the 640 selection, unchanged development data, portable module imports, and metadata writes. The extraction audit in `provenance/training_extraction_validation.json` compares the training and quantization definitions against their research sources, with only import changes excluded.

These checks validate the release's code and small numerical contracts. Complete model training and LIBERO evaluation still require the pinned upstream files, the recorded data, sufficient GPU resources, and the full commands above.
