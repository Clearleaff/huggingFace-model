# Technical specification — Food & Beverage Defect Detector

## Identification

- Model identity: `food_beverage_detection` (`1.0.0`)
- Task: bounding-box object detection (`detect`)
- Exporter: Ultralytics `8.4.215` (`Detect` head, `stride: 32`, `end2end: false`)
- Postprocessing converter: `yolo_v8` (per `artifacts/model-proc.json`)
- Artifact formats:
  - OpenVINO IR (`model.xml` + `model.bin`, FP32)
  - ONNX (`best.onnx`)
  - PyTorch checkpoint (`best.pt`)
- Conversion framework: PyTorch
- Conversion runtime recorded in IR: OpenVINO `2026.4.1-22982-e213a147257-releases/2026/4`
- Export timestamp in `metadata.yaml`: `2026-11-19T13:02:36.880473+00:00`

## Input contract (OpenVINO IR)

- Tensor name: `x.1`
- Shape: `1 × 3 × 640 × 640` (NCHW, fixed batch size `1`)
- Tensor element type: FP32
- Image channels: RGB (`reverse_input_channels: YES`)
- Resize: `fit_to_window_letterbox` preserving aspect ratio
- Padding: constant value `114`
- Scaling: divide pixel values by `255` (`range: [0.0, 1.0]`)

These values are recorded across `artifacts/model.xml` (`rt_info/model_info`),
`artifacts/metadata.yaml`, and `artifacts/model-proc.json`, and implemented in
`inference.py`.

## Output contract (OpenVINO IR)

- Output layer: `Result_4834`
- Shape: `1 × 9 × 8400`
- Tensor element type: FP32
- Channels: four `xywh` box channels (`cx, cy, width, height` in letterboxed
  640×640 space) concatenated with five sigmoided class probability channels
- Postprocessing: confidence threshold filtering, inverse letterbox transform,
  clipping to source-image bounds, and external class-aware NMS
- `model-proc.json` defaults: `confidence_threshold: 0.45`, `iou_threshold: 0.5`

Class output order:

- `0`: `label_missing`
- `1`: `label_defect`
- `2`: `low_fill`
- `3`: `cap_defect`
- `4`: `foreign_object`

The graph already applies `Sigmoid` to the five class channels before
concatenation; do not apply a second sigmoid during postprocessing. NMS is not
embedded inside the IR graph (`end2end: false`).

## Artifact integrity

| File | Size (bytes) | SHA-256 |
|---|---:|---|
| `best.onnx` | 103,634,873 | `7f8dcb3b641f794a03f75498fdb945fb333a94f9f66a8549d694210f5738cec3` |
| `best.pt` | 52,038,674 | `262c510d6a3e8b2f6e30457be0b5b1810e274c97b86b18c43158e18c827e006c` |
| `metadata.yaml` | 564 | `b21116f6f7ebb86b9be7277e7c9a9f38dd98f86b24af1cee1a7d48942fc3bb42` |
| `model-proc.json` | 497 | `d906f9b31f614aedc275a21c18ba7d01777536008f838102ff77c1e67d6ba24b` |
| `model.bin` | 103,471,668 | `595f731b2567fdc5a439f95bbf79e78e0ff01029885ba045b1217b33adc0a2dc` |
| `model.xml` | 299,025 | `a0f8266dcbefb5283628f4c7343000e7e3c5f74fb5b1bec5cec3185e965c9168` |
| `model_metadata.json` | 164 | `e3e977f95dc7d65369294c34aef930a07d3eb09396ea2cc41152f9bc4b815e5d` |

## Runtime dependencies

See `requirements.txt` for OpenVINO inference dependencies. CPU is the default
device in `inference.py`; GPU or AUTO execution requires validation on the
target environment. Running `evaluation/evaluate.py` additionally requires
`ultralytics`.

## Evaluation and remaining release gates

- `evaluation/dataset-audit.json` records `2,546` YOLO-annotated images
  (`2,172` train, `240` valid, `134` test; `5,235` total instances) with `0`
  structural annotation errors.
- `evaluation/test-metrics.json` records held-out `test` split metrics
  (`Precision: 0.9380`, `Recall: 0.8601`, `F1 Score: 0.8974`,
  `mAP50: 0.8945`, `mAP75: 0.7947`, `mAP50-95: 0.7160`) produced by
  `evaluation/evaluate.py` against `best.pt` (`imgsz=640`, `conf=0.001`).

The following gates remain open in `release-gates.json` before public release:

- Numerical parity check across `best.pt`, `best.onnx`, and OpenVINO IR
- Runtime smoke test via `inference.py` on representative packaging images
- Target hardware latency/throughput benchmarks
- Dataset image decoding, duplicate/leakage, and licensing/redistribution audit
- Final license selection (AGPL-3.0 vs Ultralytics enterprise), ownership
  approval, and public support/security contacts
