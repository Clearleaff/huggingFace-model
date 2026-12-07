# Release notes

## 1.0.0-rc2 — 2026-12-03

- Added source PyTorch checkpoint (`artifacts/best.pt`) and ONNX export
  (`artifacts/best.onnx`) alongside the OpenVINO IR package.
- Updated `CHECKSUMS.sha256` and `.gitattributes` to cover all seven artifact
  files and LFS-track `*.onnx` and `*.pt`.
- Added dataset audit (`evaluation/dataset-audit.json`), Ultralytics evaluator
  (`evaluation/evaluate.py`), and `test` split metrics
  (`evaluation/test-metrics.json`: `mAP50 0.8945`, `mAP50-95 0.7160` across 134
  test images / 280 instances).
- Updated `README.md`, `docs/TECHNICAL_SPEC.md`, and `release-gates.json`
  (`held_out_detection_metrics_reproduced: true`). Public visibility remains
  gated on OpenVINO/ONNX parity checks, runtime smoke test, hardware
  benchmarking, dataset rights, licensing approval, and support contacts.

## 1.0.0-private — 2026-12-03

- Initial private packaging of the OpenVINO IR artifacts (`model.xml`,
  `model.bin`, `metadata.yaml`, `model-proc.json`, `model_metadata.json`) for
  `food_beverage_detection` (`1.0.0`).
- Added standalone OpenVINO CLI inference (`inference.py`), `requirements.txt`,
  `CHECKSUMS.sha256`, `.gitattributes`, `LICENSE`, `THIRD_PARTY_NOTICES.md`,
  and `release-gates.json`.
