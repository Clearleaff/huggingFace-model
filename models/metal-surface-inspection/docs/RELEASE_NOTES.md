# Release notes

## 0.1.1-rc1 — 2026-11-23

- Corrected the repository slug from `meta-surface-inspection` to
  `metal-surface-inspection` to match the verified metal-surface model task and
  `metal_surface_obj_v0.01` identity.
- Model artifacts, checksums, inference behavior, and evaluation results are
  unchanged.

## 0.1.0-rc1 — 2026-11-23

- Packaged verified OpenVINO IR production artifacts.
- Documented the fixed input/output contract and eight-class mapping.
- Added standalone preprocessing, decoding, class-aware NMS, JSON output, and
  optional visualization.
- Added artifact checksums, dataset label audit, dependency bounds, license,
  and third-party notices.
- Reproduced eight-class held-out metrics on all 474 cleaned test images and
  included the evaluator plus machine-readable results.
- Marked target-hardware benchmarking, parity fixtures, rights approval, and
  public support contacts as remaining release gates.
