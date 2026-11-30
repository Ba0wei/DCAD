# DCAD: Control-Flow Anomaly Detection on Unseen Process Variants via Masked Diffusion

**Abstract**: Anomaly detection is an important task in business process management, helping ensure compliant and reliable process execution. Existing methods typically learn patterns of normal behavior from event logs and classify process executions that deviate from these patterns as anomalous. In practice, however,
event logs rarely capture all valid process variants. Consequently, existing methods may misclassify unseen but valid variants as anomalies. To address this
problem, we propose Masked Diffusion for Control-Flow Anomaly Detection (DCAD), a framework based on masked diffusion. By performing masked event recovery tasks across multiple noise levels, DCAD learns activity dependencies within normal control flows, thereby extending the boundary of normal behavior to accommodate valid but unseen variants. During detection, anomaly scores are derived from the difficulty of recovering masked events, enabling both
trace-level anomaly detection and event-level anomaly localization. We further introduce two strategies, event-level adaptive masking and trace-level
multi-view noising, to mitigate false alarms caused by locally rare transitions and global path deviations, respectively. Experiments on both real-life and synthetic event logs demonstrate that DCAD generally outperforms the compared baselines in trace-level and event-level anomaly detection. A case study further shows that the proposed framework can effectively detect anomalous behavior while avoiding false alarms on unseen but valid process variants.

## Methods

- [Shared Transformer denoiser](methods/architecture.py)
- [DCAD and EM-DCAD training](methods/training.py)
- [TN-DCAD training](methods/trace_noising.py)
- [Shared anomaly scoring](methods/inference.py)

## Different observed-to-unseen normal variant ratios

We evaluate the three DCAD methods at five observed-to-unseen normal variant
ratios with nested observed variant sets.

```math
\mathcal{V}_{20}^{O} \subseteq \mathcal{V}_{40}^{O} \subseteq \mathcal{V}_{60}^{O} \subseteq \mathcal{V}_{80}^{O} \subseteq \mathcal{V}_{90}^{O}
```

For each log, every test set combines all unseen normal traces with the same
fixed set of anomalous traces.

- [Experiment code](evaluation/variant_coverage.py)
- [Experiment data](data/variant_coverage/README.md)

## Source datasets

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
