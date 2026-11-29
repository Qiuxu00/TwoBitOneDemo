# Editing and exporting figures

All repository diagrams and result graphics are editable **draw.io** documents and follow the submitted paper's visual style. The method figure reuses the paper's original draw.io source, including its observation thumbnail. Text, chart data, blocks, and connectors remain editable. The README uses white-background PNG exports to keep scientific labels legible in both GitHub themes. The SVG exports are available for vector editing and publication.

| Figure | Editable source | Vector export |
|---|---|---|
| Three-stage training, paper Fig. 2 | [overview.drawio](assets/source/overview.drawio) | [overview.svg](assets/overview.svg) |
| Recovery and data scaling | [recovery.drawio](assets/source/recovery.drawio) | [recovery.svg](assets/recovery.svg) |
| Runtime and memory | [runtime.drawio](assets/source/runtime.drawio) | [runtime.svg](assets/runtime.svg) |

Open a `.drawio` file in the desktop application or at <https://app.diagrams.net/>. Keep the paper's Times New Roman labels, thin black axes, line styles, and series colors. In the method figure, yellow means trainable, purple means frozen, black arrows show forward flow, red dashed arrows show gradients, green marks blockwise progress, and orange carries the shared observation. Update [results](results.md) whenever the experimental data changes.

Export the current editable sources using the actual draw.io application:

```bash
python scripts/build_figures.py --export --drawio /path/to/drawio
```

`build_figures.py` only exports existing sources and preserves manual edits. Add `--figure overview`, `--figure recovery`, or `--figure runtime` to export one figure. Commit both source and exported images together. `build_runtime_figure.py` can regenerate the runtime-ablation source from the six rows of Table V; run it only when intentionally rebuilding that layout. The scripts use Python's standard library, and draw.io performs rendering.
