# Technical specification — Metal Surface Defect Detector

## Identification

- Model identity: `metal_surface_obj_v0.01`
- Task: bounding-box object detection
- Model family: YOLOv8-family / DEFECT-YOLO
- Exporter: Ultralytics 8.2.87
- Artifact format: OpenVINO IR (`model.xml` + `model.bin`)
- Stored precision: FP16
- Conversion runtime recorded in IR: OpenVINO 2026.3.0
- Artifact creation timestamp: 2026-10-31T12:32:32.976358

## Input contract

- Tensor name: `x`
- Shape: `1 × 3 × 640 × 640` (NCHW, fixed batch and spatial size)
- Tensor element type: FP32
- Image channels: RGB
- Resize: fit-to-window letterbox preserving aspect ratio
- Padding: constant value 114 in 8-bit pixel space
- Scaling: divide pixel values by 255
- Crop: none

These values are stored in the OpenVINO IR `rt_info/model_info` section and
implemented by `inference.py` outside the graph.

## Output contract

- Tensor name: `filtered_8class_yolov8_output`
- Shape: `1 × 12 × 8400`
- Tensor element type: FP32
- Channels: four `xywh` values in letterboxed input coordinates followed by
  eight class confidence values
- Box convention: center x, center y, width, height
- Postprocessing: confidence filtering followed by class-aware NMS, then
  inverse letterbox transform and clipping to source-image boundaries
- IR-recorded IoU threshold: 0.70
- Example confidence threshold: 0.25 (not calibrated)

Class output order: Patches, Uneven, Blowhole, Break, Crack, Crescent_Gap,
Punching, Scratches. Their original 23-class indices are 2, 4, 5, 6, 7, 8,
16, and 21 respectively.

## Graph modification

The native detector head produces `1 × 27 × 8400` (four box channels plus 23
class channels). A final OpenVINO `Gather` operation named
`filter_to_8_defect_classes` selects 12 channels and exposes the eight-class
output. Artifact metadata states that this was done without retraining.

## Artifact integrity

| File | Size (bytes) | SHA-256 |
|---|---:|---|
| `metadata.yaml` | 642 | `c11df559f7b2ce42ab4ec34791db6ac40d536ea9720692869a04a0f4093f764e` |
| `model.bin` | 49,162,464 | `2d8ccbd5619a618450ef61a00378e37899d9426dd15d9c732c24c157c8be0650` |
| `model.xml` | 494,360 | `ef016350c5f002d6b3b53f060c76c6b55a0c5a49708de2e6ab6f0d58e84a591c` |
| `model_metadata.json` | 175 | `2f5446d7d6078347acdc8d8333e3afceac5fc97ba3c2d8c8819800616cf65214` |

## Runtime dependencies

See `requirements.txt`. OpenVINO 2026.x is selected to match the IR generation
year while allowing compatible patch releases. CPU is the conservative default;
GPU and AUTO must be validated on the target machine.

## Evaluation and operational gates

The bundled evaluator measured mAP@0.50 0.921410 and mAP@0.50:0.95 0.549382 on
the 474-image cleaned test split for the eight exposed classes (257 instances).
At confidence 0.25 and matching IoU 0.50, micro precision was 0.821678 and
micro recall was 0.914397. Methodology and per-class results are recorded in
`evaluation/test-metrics.json`.

OpenVINO 2026.4.1 on an Intel Core i5-1135G7 CPU averaged 147.7567 ms/image for
preprocessing, synchronous inference, and postprocessing, excluding model
compilation and image I/O. This development benchmark is not a production SLA.

A general-availability release still requires error analysis, site-specific
threshold selection, fixed parity fixtures, intended-hardware benchmarking,
ownership approval, dataset-terms review, and approved public support/security
contacts.
