# Observed variant coverage

Each coverage level uses a prefix of the same variant order. The test sets share the same labeled anomalous traces.

## Greedy activity coverage and variant discovery

```python
    variants = list(log.variants)
    budgets = [round(ratio * len(variants)) for ratio in ratios]
    if any(budget < 1 or budget >= len(variants) for budget in budgets):
        raise ValueError("Rounded variant budgets must leave at least one variant in each partition.")
    rng = random.Random(seed)
    activities = {variant: set(variant) for variant in variants}
    uncovered = set().union(*activities.values())
    remaining = list(log.cases)
    rng.shuffle(remaining)
    cover = []
    while uncovered:
        # max returns the first maximum: the seeded order breaks ties reproducibly.
        chosen = max(remaining, key=lambda case: len(activities[case.sequence] & uncovered))
        cover.append(chosen)
        uncovered.difference_update(activities[chosen.sequence])
        remaining.remove(chosen)
```

```python
    cover_variants = {case.sequence for case in cover}
    if len(cover_variants) > min(budgets):
        raise ValueError(
            f"{log.path.stem}, seed={seed}: greedy activity cover needs {len(cover)} variants, "
            f"but the smallest budget is {min(budgets)}. No split written for this seed. "
            "This is a construction failure, not a proof that no smaller cover exists."
        )
    rng.shuffle(remaining)
    traces = cover + remaining
    return DiscoveryOrder(list(dict.fromkeys(case.sequence for case in traces)),
                          [case.case_id for case in cover], [case.case_id for case in traces])
```

## Nested variant sets and trace assignment

```python
    selections = {ratio: set(order[:round(ratio * len(order))]) for ratio in ratios}
```

```python
def split_cases(log: Log, observed: set[tuple[str, ...]]) -> tuple[list[Case], list[Case]]:
    return ([case for case in log.cases if case.sequence in observed],
            [case for case in log.cases if case.sequence not in observed])
```

## Shared anomalous traces

```python
    cases, provenance, originals = [], [], []
    for index, original in enumerate(payload[key]):
        if not is_trace_anomalous(extract_trace_label(original, hints)):
            continue
        label = original.get("attributes", {}).get("label")
        if not isinstance(label, dict) or label.get("anomaly") not in ANOMALY_TYPES:
            raise ValueError("Main experiment anomaly has an unsupported label schema/type.")
        case = copy.deepcopy(original)
        case["id"] = f"anomaly:{dataset}:main:{len(cases) + 1:06d}"
        cases.append(case)
```

```python
            factory = lambda r=record: chain(normal_cases_for_test(r), iter(cases))
```
