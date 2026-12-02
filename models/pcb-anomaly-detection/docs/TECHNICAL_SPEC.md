# Technical specification

## Release selection

The package contains only `production/` version `pcb_vision_obj_v0.01`. A local
v0.02 test graph exposes six classes, while production exposes five. Mixing
files across those variants would silently corrupt label decoding, so test,
AOI, ONNX, and TensorRT artifacts are excluded.

## Runtime contract

- Format: OpenVINO IR (`model.xml` + `model.bin`)
- Weights: FP32
- Input: `x.1`, FP32, NCHW `[1, 3, 640, 640]`
- Color: BGR input images are converted to RGB
- Resize: aspect-ratio-preserving letterbox to 640 square
- Padding: 114
- Scaling: divide pixel values by 255
- Output: FP32 `[1, 9, 8400]`
- Rows after transpose: `[cx, cy, width, height, class_0 ... class_4]`
- Postprocessing: confidence filter, coordinate reversal, class-aware NMS
- Graph metadata IoU threshold: 0.70

The five class confidences are already sigmoid outputs. Do not apply another
sigmoid. The graph does not include NMS.

## Compatibility

Validated with Python 3.12, OpenVINO 2026.4.1, OpenCV 4.14, and NumPy 2.5.5 on
CPU. The IR records OpenVINO Runtime 2026.2.1 as its conversion runtime. Other
OpenVINO devices require their own compatibility and performance validation.

## Integrity

`CHECKSUMS.sha256` records exact hashes of all production source artifacts.
Validate it with:

```bash
sha256sum --check CHECKSUMS.sha256
```
