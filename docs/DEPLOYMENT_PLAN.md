# Klyff Hugging Face Deployment Plan

## Objective

Publish four discoverable, technically documented public model repositories that support both developer evaluation/integration and commercial discovery for industrial inspection use cases.

## Repository naming

- `KlyffInc/metal-surface-inspection`
- `KlyffInc/pcb-anomaly-detection`
- `KlyffInc/plastic-injection-molding-inspection`
- `KlyffInc/weld-porosity-detection`

Use the verified `KlyffInc` Hugging Face organization. The public-facing company
name is Klyff Inc.

## Phase 0 — Ownership, security, and release policy

**Required before any public weight upload**
- Confirm organization ownership and authorized maintainers.
- Confirm IP ownership for weights, code, datasets, labels, and sample images.
- Decide a model license or custom commercial-use terms for each repository.
- Confirm no confidential customer data, production images, credentials, or proprietary paths are present.
- Define support contact, model version, release date, and vulnerability contact.

Public visibility is not the same as permission to use, modify, or redistribute a model. Do not treat an unspecified license as an open-source license.

## Phase 1 — Model inventory and technical audit

For each model, record:
- Architecture/model family and training framework/version.
- Exact artifact filenames, file formats, checksums, and intended runtime.
- Input modality, image dimensions, channels, color order, normalization, resize/crop strategy.
- Output schema: class IDs/names, boxes/masks/scores/anomaly maps, coordinate conventions.
- Confidence thresholds, NMS or other postprocessing, calibration details.
- Supported runtime and version, CPU/GPU/accelerator support, memory requirements.
- Dataset provenance, permitted disclosure, split strategy, sample counts, class distribution.
- Evaluation metrics, metric definitions, test split, operating threshold, and confidence intervals if available.
- Known failure modes, out-of-distribution conditions, and human review requirements.

Do not infer framework or task type from `.bin`, `.xml`, `.onnx`, or `.json` extensions alone.

## Phase 2 — Evaluation and evidence

The team reports that evaluation metrics are available. Transfer the actual results into each model's `evaluation/metrics-template.json` and README.

For every result, provide:
- Metric name and value with units/range.
- Dataset and split name.
- Number of images/parts and number of instances, as relevant.
- Class-wise results where relevant.
- Threshold and evaluation code/version.
- Whether results are image-level, object-level, pixel-level, or part-level.
- Date and environment used for evaluation.

Use task-appropriate metrics only. Examples:
- Object detection: mAP@0.5, mAP@0.5:0.95, precision, recall; include IoU and confidence thresholds.
- Image classification: accuracy, macro-F1, per-class precision/recall; include class balance.
- Anomaly detection: image-level and pixel-level AUROC/AUPRO or other actually used metrics; define them.
- Segmentation: mIoU, Dice/F1, precision/recall; define the averaging method.

These are candidate metric families, not assertions about the models' tasks. Publish only metrics actually computed.

## Phase 3 — Documentation and packaging

For each repo:
- Complete the model card `README.md`.
- Complete `docs/TECHNICAL_SPEC.md`.
- Add a model-specific, tested inference example after the framework and output contract are confirmed.
- Add evaluation results and methodology.
- Add model version, release notes, checksum manifest, and approved license/terms.
- Add representative sample inputs and outputs only if rights-cleared and non-sensitive.
- Add a concise limitations and intended-use statement.

Keep training data in a separate dataset repository only if its publication is approved. Otherwise describe the dataset without exposing it.

## Phase 4 — Repository creation and upload

- Create four separate repositories under `KlyffInc`, private-first and public only after release approval.
- Upload each repository's README, docs, examples, evaluation record, approved license, and production artifacts.
- Keep each model family independent so it can be versioned and discovered separately.
- Add a Klyff Hugging Face collection grouping the four repositories after creation.
- Tag releases consistently (for example `v1.0.0`) and record the Hub commit/revision used for each production deployment.

The included uploader is optional and uploads complete model folders. Run its dry-run first. Do not run it until all public-release gates are approved.

## Phase 5 — Validation and launch

- Clone/download each public repository from a clean machine.
- Verify artifact hashes and file completeness.
- Run documented inference with the exact supported runtime.
- Compare reproduced outputs to the approved reference test cases.
- Confirm README instructions work without internal paths or undocumented dependencies.
- Verify model card metadata, license/terms, tags, visibility, and contact links.
- Publish a technical announcement and commercial use-case pages linking to the corresponding Hub repositories.

## Ownership / RACI suggestion

| Workstream | Accountable owner |
|---|---|
| Model architecture and inference contract | ML/model engineering |
| Evaluation metrics and test protocol | ML/QA |
| Dataset and sample-image rights | Data owner/legal |
| License and commercial terms | Legal/business owner |
| Hub organization and release | Platform/DevOps |
| Use-case and benefit messaging | Product/marketing |

## Suggested release sequence

1. Complete technical audit for all four models in parallel.
2. Select one model (recommended: the one with the clearest validated inference path) as the pilot.
3. Publish pilot repo and validate end-to-end.
4. Apply the proven structure to the remaining three.
5. Group all four in a Klyff collection and publish the portfolio announcement.
