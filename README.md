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

- [Observed-to-unseen normal variant splits and fixed anomaly checks](evaluation/variant_coverage.py)
- [Experiment data](data/variant_coverage/README.md)

## Sources and terms

The BPI Challenge data are adapted from event logs published by Boudewijn van Dongen,
Eindhoven University of Technology, through 4TU.ResearchData.

| Log | Original dataset |
| --- | --- |
| [BPIC12](data/variant_coverage/BPIC12/) | [BPI Challenge 2012](https://doi.org/10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f) |
| [BPIC15_1](data/variant_coverage/BPIC15_1/) | [BPI Challenge 2015 Municipality 1](https://doi.org/10.4121/uuid:a0addfda-2044-4541-a450-fdcc9fe16d17) |
| [BPIC15_2](data/variant_coverage/BPIC15_2/) | [BPI Challenge 2015 Municipality 2](https://doi.org/10.4121/uuid:63a8435a-077d-4ece-97cd-2c76d394d99c) |
| [BPIC15_3](data/variant_coverage/BPIC15_3/) | [BPI Challenge 2015 Municipality 3](https://doi.org/10.4121/uuid:ed445cdd-27d5-4d77-a1f7-59fe7360cfbe) |
| [BPIC15_4](data/variant_coverage/BPIC15_4/) | [BPI Challenge 2015 Municipality 4](https://doi.org/10.4121/uuid:679b11cf-47cd-459e-a6de-9ca614e25985) |
| [BPIC15_5](data/variant_coverage/BPIC15_5/) | [BPI Challenge 2015 Municipality 5](https://doi.org/10.4121/uuid:b32c6fe5-f212-4286-9774-58dd53511cf8) |
| [BPIC17](data/variant_coverage/BPIC17/) | [BPI Challenge 2017](https://doi.org/10.4121/uuid:5f3067df-f10b-45da-b98b-86ae4c7a310b) |

The BPI Challenge data are distributed for non-commercial use under the
[4TU General Terms of Use](https://doi.org/10.4121/resource:terms_of_use).
Retain this source attribution in any subsequent redistribution.
