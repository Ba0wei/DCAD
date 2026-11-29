# DCAD

Control-Flow Anomaly Detection on Unseen Process Variants via Masked Diffusion

DCAD detects control-flow anomalies by predicting masked activities in process
traces. EM-DCAD adapts event masking to transition rarity. TN-DCAD adapts the
noise levels and training weights to trace alignment costs.

## Methods

- [Shared Transformer denoiser](methods/architecture.py)
- [DCAD and EM-DCAD training](methods/training.py)
- [TN-DCAD training](methods/trace_noising.py)
- [Shared anomaly scoring](methods/inference.py)

## Observed variant coverage

The evaluation varies the share of normal variants observed during training.
Each coverage level uses a prefix of the same discovery order, and the test
sets for each log share the same labeled anomalous traces.

- [Variant discovery and test-set consistency](evaluation/variant_coverage.py)
- [Experiment data and sources](data/variant_coverage/README.md)
