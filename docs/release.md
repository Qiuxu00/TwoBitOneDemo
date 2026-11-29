# Maintainer release procedure

## Keep code and weights separate

Publish source code, configurations, tests, model cards, and small checksum manifests in `Qiuxu00/TwoBitOneDemo`. Publish the multi-gigabyte model files on a model host or release asset storage. Do not add training checkpoints, server credentials, datasets, or logs to Git history.

## Before publication

1. Run the CPU tests and applicable CUDA tests. Record the validation environment.
2. Export the selected final checkpoint and verify every manifest entry with SHA256.
3. Match the exported model to its training configuration and closed-loop evaluation record. A historical base checkpoint must not be labeled as the final policy.
4. Upload the actual weight files, then add their stable HTTPS URLs to the model manifest.
5. Run a fresh download into an empty cache and verify all files again.
6. Run a complete example prediction with the downloaded model, followed by the intended LIBERO evaluation.
7. Update the model-zoo table and model card only after the corresponding artifact is available.
8. Run `python scripts/check_release.py` and check README links and editable figure exports.

Complete selected checkpoints are prepared for 320, 640, and 1280. Each model has its own weight manifest, training configuration, and evaluation record.

After finalizing the model manifest and `SHA256SUMS`, build a checked weight archive with:

```bash
python scripts/package_weights.py --bundle exports/oft-libero-640 \
  --output release_assets/oft-libero-640.zip
```

The command verifies complete file coverage and hashes, then writes the archive, its SHA256, and an archive verification record.

## Versioning

Use source tags for code (`v0.1.0`, etc.) and immutable revisions for each model release. Updating model bytes requires a new checksum manifest and a new model revision. Keep artifact format changes separate from experimental recipe changes.

## Figure maintenance

Commit `.drawio` sources with their SVG/PNG exports. Edit sources directly and run `scripts/build_figures.py` to export them without modifying the sources. Numeric figures are tied to [the recorded result definitions](results.md), and their visual style follows the submitted manuscript.
