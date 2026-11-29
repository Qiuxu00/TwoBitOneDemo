# Checkpoints

## Available artifacts

| Model ID | Stage I / II / III observations | Rank / alpha / batch | Recorded LIBERO result | Artifact status |
|---|---|---|---|---|
| `oft-libero-320` | 320 / 320 / 320 | 32 / 16 / 4 | 448 / 600 (74.67%) | Available through the [private GitHub release](https://github.com/Qiuxu00/TwoBitOneDemo/releases/tag/weights-320-v1) |
| `oft-libero-640` | 640 / 640 / 640 | 32 / 16 / 4 | 474 / 600 (79.00%) | Complete local bundle; public hosting pending |
| `oft-libero-1280` | 1280 / 320 / 320 | 8 / 8 / 1 | 518 / 600 (86.33%) | Complete local bundle; public hosting pending |

Each bundle contains its selected final action-aligned checkpoint. The model cards for [320](../model_zoo/oft-libero-320.md), [640](../model_zoo/oft-libero-640.md), and [1280](../model_zoo/oft-libero-1280.md) document the training settings, base-model revision, and evaluation. The [catalog](../model_zoo/catalog.json) links the file manifests.

## Use the prepared local bundle

The example below uses `oft-libero-1280`. For 320 or 640, substitute the matching model ID in the bundle directory and manifest filename. Extract the archive next to the source checkout and set `BUNDLE` to the directory containing `artifact_manifest.json`. Instructions for downloading and joining the 320 archive are on the private GitHub release page.

```bash
export BUNDLE=/path/to/oft-libero-1280
python scripts/verify_checkpoint.py \
  --manifest model_zoo/oft-libero-1280.manifest.json --root "$BUNDLE"
python scripts/prepare_model.py \
  --bundle "$BUNDLE" --oft-repo third_party/openvla-oft \
  --fetch-oft --output local/assets.json
```

`prepare_model.py` verifies the model, obtains the pinned OFT source when requested, and writes absolute local paths into the generated assets file. It uses the bundled noncausal Llama implementation. Preparing inference does not require the original BF16 backbone shards or training observations.

To maintain a separate checkpoint cache, copy through the same checksum-verified download interface:

```bash
python scripts/download_weights.py \
  --manifest model_zoo/oft-libero-1280.manifest.json \
  --source-directory "$BUNDLE" --output checkpoints/oft-libero-1280
```

After public file URLs have been added to the manifest, the same command without `--source-directory` downloads the model over HTTPS. Existing valid files are reused; each new file is checked before it enters the cache.

## Bundle format

```text
oft-libero-1280/
  artifact_manifest.json       # identity, file roles, byte counts, SHA256
  blocks/00 ... 31/
    packed.pt                  # seven quantized projections per block
    complete.json              # export completion and byte identity
  shared_unquantized.pt         # vision, embeddings, norms, action head, proprio
  checkpoint/                  # tokenizer, config, processor and task statistics
  config.json                  # recorded training configuration
  MODEL_CARD.md                # model card
  licenses/                    # model-source terms and notices
```

There are 224 W2/A4 language projections with group size 64. Low-rank compensation is folded into the packed weights. The runtime reconstructs BF16 operands for matrix multiplication; the vision encoder and other shared components retain their original precision. Storage size and peak inference memory are separate measurements, documented in [results](results.md).

## Export a newly trained model

Use the selected Stage III output and the verified 1280 bundle as a template for the frozen components. Both recipes use the same pinned OFT base model; the shared vision encoder, embeddings, action head, and proprioceptive projector are unchanged by the student stages:

```bash
python scripts/export_checkpoint.py \
  --source outputs/main320/global \
  --template "$BUNDLE" \
  --model-id oft-libero-320 --output exports/oft-libero-320
python scripts/verify_checkpoint.py \
  --manifest exports/oft-libero-320/artifact_manifest.json \
  --root exports/oft-libero-320
```

The exporter requires all 32 completed blocks and an empty destination. Template export reuses the verified shared tensors, tokenizer/config files, download manifest, and model-source license files. The new bundle gets its own model identity and checksum manifest. Write a model card and attach the new run's configuration and evaluation result before distribution; the template's historical results are not copied. See the [release procedure](release.md). Model weights keep their source-model license terms; the repository's MIT license covers original code.
