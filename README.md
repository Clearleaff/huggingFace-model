# Klyff Inc. Industrial AI — Hugging Face Deployment Package

This package prepares four industrial computer-vision model repositories for the Hugging Face organization `KlyffInc`.

## Repositories

| Hugging Face repository | Use case |
|---|---|
| `KlyffInc/metal-surface-inspection` | Metal-surface defect inspection |
| `KlyffInc/pcb-anomaly-detection` | PCB anomaly detection |
| `KlyffInc/plastic-injection-molding-inspection` | Plastic injection-molding inspection |
| `KlyffInc/weld-porosity-detection` | Weld porosity detection |

**Visibility target:** Public  
**Positioning:** Technical showcase and commercial discovery  
**Pilot status:** `metal-surface-inspection` is now packaged as a validated
OpenVINO release candidate with runnable inference and reproduced held-out
metrics. It is deployed privately at
`KlyffInc/metal-surface-inspection`, revision
`74ebd2ad2ab7b5044d0b015260adc3850a16d6c7`. The other three repositories
remain documentation scaffolds.

## Important release gates

This is a documentation and deployment scaffold, not a claim that the models have been validated or uploaded. Before publishing model weights publicly:

1. Confirm Klyff is the intended Hugging Face organization and that the account has organization write access.
2. Confirm the legal owner and the license/terms that apply to each model and its training data.
3. Populate every `[TO CONFIRM]` field in the model cards and technical specs.
4. Add the actual evaluation values, dataset split, test-set size, and metric definitions. Do not publish a metric without its evaluation protocol.
5. Verify model file formats, preprocessing, postprocessing, labels, thresholds, input dimensions, runtime versions, and hardware.
6. Run the inference and release checks on a clean environment.
7. Upload only the intended production artifacts. Do not upload training data, secrets, customer images, credentials, or internal paths.

A public Hugging Face repository makes files downloadable. Public visibility does **not** grant a license. The model cards intentionally do not declare an open-source license; obtain legal approval and add the appropriate license/terms before release.

## Package contents

- `models/*/README.md`: individual Hugging Face model cards.
- `models/*/docs/`: technical specification templates.
- `models/*/evaluation/metrics-template.json`: structured evaluation record template.
- `models/*/examples/inference_template.py`: inference integration scaffold; it deliberately does not guess the model runtime.
- `docs/DEPLOYMENT_PLAN.md`: staged release plan.
- `docs/RELEASE_CHECKLIST.md`: publication gate checklist.
- `scripts/create_and_upload.py`: optional uploader for prepared model folders.
- `scripts/requirements.txt`: uploader dependency.

## Upload workflow

1. Create and activate a virtual environment.
2. Install uploader dependencies: `python -m pip install -r scripts/requirements.txt`
3. Preview and validate the pilot package:
   `python scripts/create_and_upload.py --model metal-surface-inspection --org KlyffInc --dry-run`
4. Authenticate with a scoped Hugging Face write token using `hf auth login`,
   or provide `HF_TOKEN` only in the process environment.
5. Upload a private draft first:
   `python scripts/create_and_upload.py --model metal-surface-inspection --org KlyffInc`
6. Change to public only after every item in the model's
   `release-gates.json` is evidence-backed and set to `true`:
   `python scripts/create_and_upload.py --model metal-surface-inspection --org KlyffInc --public`

The uploader handles one model at a time, defaults to a private repository,
verifies artifact hashes, blocks unresolved placeholders and likely secrets,
and refuses a public upload while release gates are open.

## Source evidence and assumptions

The starting inventory was a screenshot of a directory tree, not the model files themselves. The visible paths indicate:
- Legacy source folder `meta-surface/production/` (model identity is metal
  surface): `metadata.yaml`, `model.bin`, `model.xml`, `model_metadata.json`
- `pcb-anomaly-detection/`: `aoi/`, `deployment/yolo11/`, `production/`, `test/` (contents not visible)
- `plastic-injection-molding/production/`: `active_model.onnx`, `model-proc.json`, `model.bin`, `model.xml`
- `weld-porosity/production/`: `config.json`, `model-metadata.json`, `model.bin`

File extensions alone do not prove the framework, task formulation, or model architecture. These are marked for confirmation.
# huggingFace-model
