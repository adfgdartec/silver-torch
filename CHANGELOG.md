# Changelog

## 1.6.0 - 2027-01-01

- Categories now get one model input each. Before, they became 1, 2, 3, which
  told the model that one category was bigger than another. Use
  `encoding="index"` for the old behavior. Saved pipelines keep the encoding
  they were trained with.
- `NaN` counts as a missing value instead of stopping training.
- The data loader takes whole batches, which makes a pass over the data faster.
- Added `pipeline.input_width`. Use it to size a model.

## 1.5.1 - 2026-08-24

- Corrected sdist pruning to exclude build artifacts and repository metadata.

## 1.5.0 - 2026-08-24

- Packaging/trust cleanup: PyPI-safe links, Beta metadata, lean sdists, and contributor policy.

## 1.4.0 - 2026-08-23

- Coordinated release for the Silver experiment workbench and report comparison APIs.

## 1.3.0 - 2026-08-23

- Coordinated ecosystem release for validated, decision-ready experiment artifacts.

## 1.2.0 - 2026-08-23

- Added documented decision-ready layer evidence for architecture and optimization experiments.

## 1.1.0 - 2026-08-22

- Added `inspect_model()` with actual leaf-layer shapes, parameter counts,
  activation mean/variance/sparsity, and current gradient RMS.
- Added deterministic, accessible neural-network SVGs that run without a hosted
  dashboard and follow models across CPU, CUDA, and MPS devices.

## 1.0.0 - 2026-08-22

- Added `SilverTrainer` with deterministic classification/regression loops,
  automatic CPU/CUDA/MPS selection, gradient clipping, early stopping, best-state
  restoration, callbacks, evaluation, prediction, and atomic checkpoints.
- Added a strong inspectable tabular MLP builder and parameter accounting.
- Added serializable training results and metric histories that feed directly
  into `silver-diagnostics` and `silver-run`.
- Added PEP 561 markers, stable classifiers, and a declared 1.0 public API.

## 0.4.0 - 2026-08-22

- Added complete Apache license and project URL metadata to built distributions.
- Validated feed-forward width, sequence length, output size, and dropout before
  constructing transformer modules.
- Added explicit runtime errors for malformed or overlong transformer inputs.
- Rejected missing classification labels during fitting.
- Restored tuple-typed categorical state when loading persisted pipelines.
- Hardened CI and releases with supported-Python testing and tag/version checks.

## 0.3.0 - 2026-08-15

- Coordinated the package release with transformer, GPT-style, and GPU examples.

## 0.2.0 - 2026-08-15

- Added JSON persistence for fitted preprocessing pipelines so serving processes can
  restore training statistics without refitting.
- Added `fit_transform()`, feature-name metadata, and label-mapping accessors.
- Added declarative transformer/GPT-style model blueprints with causal language-model mode.

## 0.1.0

- Initial release of `silver-torch`.
