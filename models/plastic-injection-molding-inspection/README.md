---
tags:
  - industrial-ai
  - computer-vision
  - plastic-injection-molding
  - manufacturing
  - quality-inspection
  - klyff
---

# Klyff Inc. Plastic Injection-Molding Inspection

## Overview

Klyff Plastic Injection-Molding Inspection is an industrial computer-vision model from Klyff for **plastic injection-molding inspection**.

Visual quality inspection of injection-molded plastic parts. The actual defect classes, part types, image capture conditions, and task formulation must be confirmed.

> **Release status:** Documentation scaffold. Complete all `[TO CONFIRM]` fields and pass the public-release checklist before publishing production weights.

## Intended use

- Industrial inspection and quality-control workflows relevant to: Plastic injection-molding inspection.
- Evaluation by ML engineers, manufacturing engineering teams, and system integrators.
- Decision support for trained inspection personnel, subject to site-specific validation.

## Potential operational benefits

- Automated screening of molded-part imagery
- More consistent quality checks under validated imaging conditions
- Potential reduction in repetitive manual inspection

These are intended workflow benefits, not measured performance or guaranteed savings.

## Model details

| Field | Value |
|---|---|
| Model architecture | [TO CONFIRM] |
| Training framework and version | [TO CONFIRM] |
| Inference runtime and version | [TO CONFIRM] |
| Model task | [TO CONFIRM: classification / detection / segmentation / anomaly scoring / other] |
| Model version | [TO CONFIRM] |
| Input image dimensions | [TO CONFIRM] |
| Input channels and color order | [TO CONFIRM] |
| Normalization and resize policy | [TO CONFIRM] |
| Output schema and label map | [TO CONFIRM] |
| Threshold/postprocessing | [TO CONFIRM] |
| Hardware tested | [TO CONFIRM] |

## Artifact inventory

`active_model.onnx`, `model-proc.json`, `model.bin`, and `model.xml` are visible under `plastic-injection-molding/production/`.

**Required audit:** Inspect ONNX input/output signatures; determine whether XML/BIN is an OpenVINO conversion and whether it matches the ONNX model; document model-proc preprocessing/postprocessing; test output equivalence.

Only verified, approved production artifacts should be copied into `artifacts/`. Do not rename binary files unless the runtime/configuration has been tested with the new names.

## Evaluation

Evaluation results are reported to be available. Add the actual measured values and protocol below before publication.

| Metric | Result | Evaluation split / protocol |
|---|---|---|
| [TO CONFIRM] | [TO CONFIRM] | [TO CONFIRM] |
| [TO CONFIRM] | [TO CONFIRM] | [TO CONFIRM] |

Also document:
- Dataset provenance and permitted disclosure: [TO CONFIRM]
- Test-set size and class distribution: [TO CONFIRM]
- Evaluation code/version and date: [TO CONFIRM]
- Operating threshold and metric definition: [TO CONFIRM]
- Per-class or image-/pixel-level results, where applicable: [TO CONFIRM]

Do not substitute training/validation metrics for held-out test results. Do not report a single accuracy figure if it obscures class imbalance or the actual inspection task.

## Quick start

The framework and runtime have not yet been confirmed. See [`docs/TECHNICAL_SPEC.md`](docs/TECHNICAL_SPEC.md) and [`examples/inference_template.py`](examples/inference_template.py).

A copy-and-run inference command will be added after the model's runtime, input preprocessing, and output contract are verified. This repository intentionally does not guess a loader based on file extensions.

## Limitations and safe use

- Performance may vary with camera, optics, lighting, material/part variation, image quality, and production conditions.
- Validate on representative data from the target production line before operational use.
- Define an escalation path for uncertain, low-confidence, or out-of-distribution inputs.
- Do not use model output as the sole basis for safety-critical or regulatory acceptance decisions unless the system has been independently qualified for that purpose.
- Known failure modes: [TO CONFIRM].

## Dataset and training

- Training dataset(s): [TO CONFIRM]
- Data collection and annotation process: [TO CONFIRM]
- Training procedure and parameters: [TO CONFIRM]
- Data license/permissions: [TO CONFIRM]

Do not publish training images or datasets unless their rights and privacy status have been approved.

## License and terms

**License: pending legal approval.** Public visibility permits downloading the repository but does not grant rights to use, modify, or redistribute the model. Add the approved `LICENSE` or model-specific terms and matching Hub metadata before release.

## Maintainer

Klyff Inc. — [official website/contact to confirm]

## Citation

If using this model in research or technical reports, cite the repository and exact revision:
`KlyffInc/plastic-injection-molding-inspection` — revision `[commit hash]`, accessed `[date]`.
