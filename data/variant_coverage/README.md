# Observed variant coverage data

The data cover seven BPI Challenge event logs at five observed normal-variant
coverage levels of 20%, 40%, 60%, 80%, and 90%. The percentages refer to
distinct normal trace variants. This release contains the 35 splits used in
the reported evaluation.

Each log and coverage directory contains three compressed files.

- `train.csv.gz` contains normal traces from the observed variants.
- `unseen_normal.csv.gz` contains the held-out normal traces.
- `test.json.gz` contains the held-out normal traces and labeled anomalies.
  The five coverage levels for each log share the same anomalous traces.

[SHA-256 checksums](SHA256SUMS) cover the compressed files as distributed.

## Sources and terms

The data are adapted from event logs published by Boudewijn van Dongen,
Eindhoven University of Technology, through 4TU.ResearchData.

| Log | Original dataset |
| --- | --- |
| [BPIC12](BPIC12/) | [BPI Challenge 2012](https://doi.org/10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f) |
| [BPIC15_1](BPIC15_1/) | [BPI Challenge 2015 Municipality 1](https://doi.org/10.4121/uuid:a0addfda-2044-4541-a450-fdcc9fe16d17) |
| [BPIC15_2](BPIC15_2/) | [BPI Challenge 2015 Municipality 2](https://doi.org/10.4121/uuid:63a8435a-077d-4ece-97cd-2c76d394d99c) |
| [BPIC15_3](BPIC15_3/) | [BPI Challenge 2015 Municipality 3](https://doi.org/10.4121/uuid:ed445cdd-27d5-4d77-a1f7-59fe7360cfbe) |
| [BPIC15_4](BPIC15_4/) | [BPI Challenge 2015 Municipality 4](https://doi.org/10.4121/uuid:679b11cf-47cd-459e-a6de-9ca614e25985) |
| [BPIC15_5](BPIC15_5/) | [BPI Challenge 2015 Municipality 5](https://doi.org/10.4121/uuid:b32c6fe5-f212-4286-9774-58dd53511cf8) |
| [BPIC17](BPIC17/) | [BPI Challenge 2017](https://doi.org/10.4121/uuid:5f3067df-f10b-45da-b98b-86ae4c7a310b) |

The data are distributed for non-commercial use under the
[4TU General Terms of Use](https://doi.org/10.4121/resource:terms_of_use).
Retain this source attribution in any subsequent redistribution.
