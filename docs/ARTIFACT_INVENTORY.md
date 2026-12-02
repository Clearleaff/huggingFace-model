# Artifact inventory

The metal-surface pilot has been inspected and packaged. The remaining sections
are still based on the initially supplied directory inventory and require the
same evidence-driven audit.

## Meta-surface
Legacy source path: `models/meta-surface/production/` (the verified model task
and identity are metal-surface defect detection).
- `metadata.yaml`
- `model.bin`
- `model.xml`
- `model_metadata.json`

Audit:
- [x] XML/BIN verified as a matched OpenVINO IR pair and loaded successfully.
- [x] Input verified as FP32 NCHW `1×3×640×640` with RGB, `/255`, and letterbox padding 114.
- [x] Output verified as FP32 `1×12×8400`, containing YOLOv8 `xywh` plus eight class scores.
- [x] Labels and original 23-class indices verified from model metadata and graph operations.
- [x] SHA-256 hashes recorded and checked.
- [x] CPU inference executed with OpenVINO 2026.4.1.
- [x] All 474 cleaned held-out test images evaluated for the eight exposed classes.
- [ ] Ownership, component-dataset terms, and final commercial licensing route approved.
- [ ] Source-checkpoint parity fixture and intended production hardware benchmark completed.

## PCB anomaly detection
Visible path: `models/pcb-anomaly-detection/`
- `aoi/`
- `deployment/yolo11/`
- `production/`
- `test/`

Folder contents were collapsed/not visible in the screenshot. Inspect all folders and identify:
- [ ] Production artifact(s)
- [ ] YOLO11 deployment weights/config and package version
- [ ] AOI data/sample files and redistribution rights
- [ ] Test results and evaluation reports
- [ ] Training-only assets to exclude from public release

Do not assume the production model is YOLO11 solely because a `deployment/yolo11/` folder exists.

## Plastic injection molding
Visible path: `models/plastic-injection-molding/production/`
- `active_model.onnx`
- `model-proc.json`
- `model.bin`
- `model.xml`

Audit:
- [ ] Confirm ONNX model input/output signatures.
- [ ] Confirm whether XML/BIN is an OpenVINO representation and whether it corresponds to ONNX.
- [ ] Identify the role and schema of `model-proc.json`.
- [ ] Confirm preprocessing/postprocessing equivalence across formats.

## Weld porosity
Visible path: `models/weld-porosity/production/`
- `config.json`
- `model-metadata.json`
- `model.bin`

Audit:
- [ ] Identify the binary format and framework.
- [ ] Inspect config and metadata schemas.
- [ ] Confirm input modality (for example, radiography, optical, or another imaging source) from actual documentation.
- [ ] Confirm output type, labels, thresholds, and runtime.

## Public packaging rule

Copy only verified production artifacts into each repository's `artifacts/` directory. Keep training data, internal test data, and AOI assets out unless explicitly cleared for public redistribution.
