# Public Release Checklist

A model is **not ready for public weight publication** until all mandatory items are checked.

## Identity and rights
- [x] `KlyffInc` Hugging Face organization and uploading maintainer confirmed.
- [ ] Model owner and distribution authority confirmed.
- [ ] Training dataset provenance and redistribution rights reviewed.
- [ ] Model license or custom terms approved and included.
- [ ] Third-party code/dependency licenses reviewed.
- [ ] Public contact/support route approved.

## Technical correctness
- [ ] Architecture and framework/version confirmed.
- [ ] Artifact format and runtime confirmed.
- [ ] Input shape, color order, normalization, and resize rules documented.
- [ ] Output schema, labels, thresholds, and postprocessing documented.
- [ ] Hardware and software requirements documented.
- [ ] Inference example tested in a clean environment.
- [ ] Model files and config pairing verified.
- [ ] Artifact hashes recorded.

## Evaluation
- [ ] Metrics are actual measured values, not estimates.
- [ ] Dataset name/provenance and split are described.
- [ ] Test sample count and class distribution included.
- [ ] Metric definitions, thresholds, and evaluation code/version included.
- [ ] Class-wise results and failure cases reviewed where relevant.
- [ ] Limitations and out-of-distribution risks documented.

## Security and privacy
- [ ] No secrets, tokens, passwords, or private keys.
- [ ] No customer-identifiable or confidential imagery.
- [ ] No internal filesystem paths or infrastructure details.
- [ ] No unapproved dataset or sample image.
- [ ] Dependencies reviewed and pinned where practical.

## Hugging Face
- [ ] README frontmatter validated.
- [ ] Tags and task metadata reflect the actual task.
- [ ] License metadata matches the approved license.
- [ ] Repository visibility set to Public intentionally.
- [ ] Files download and repository clones successfully.
- [ ] Collection created after all repos exist.
- [ ] Version/revision and release notes recorded.
