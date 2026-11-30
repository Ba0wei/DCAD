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
