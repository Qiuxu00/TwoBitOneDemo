# Contributing

Keep changes small and make the affected behavior explicit. A quantization change should state its effect on codes, scales, zero points, activations, gradients, and exported inference. A runtime change should compare actions against the reference execution path before reporting timing.

## Development

1. Create a dedicated Python environment and install PyTorch.
2. Install `python -m pip install -e ".[oft,dev]"`.
3. Run `python -m pytest tests -m "not cuda and not integration"`.
4. For CUDA changes, run the relevant CUDA tests on a supported GPU and record the device, PyTorch, CUDA, and driver versions.

## Reproducibility requirements

- Preserve the named recipe's training observations, held-out observations, seed, rank, batch size, and teacher precision unless the change is an explicitly named new experiment.
- Add numerical parity tests for code packing, reconstruction, adapters, and export. Use nonzero corrections when testing fusion.
- Report a prediction chunk's full end-to-end latency separately from isolated CUDA kernel timing.
- Never replace a missing model with a different checkpoint under the same name. Export manifests must be regenerated after any byte-level weight change.
- Keep datasets and weights outside Git; publish portable manifests and link their storage location.

## Documentation and figures

Update source and rendered figures in the same change. Scientific diagrams live in `docs/assets/source/*.drawio`; see [the editing guide](docs/figures.md). All numerical graphics must match the results table and identify the configuration that produced each result.

Do not include access credentials, machine-specific paths, experiment-server control scripts, or copied third-party code without its original license and attribution.
