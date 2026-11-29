"""Observed variant splits and consistency checks for labeled test sets."""

from __future__ import annotations

if False:
    import hashlib
    import json
    import random
    from collections import Counter
    from dataclasses import dataclass
    from pathlib import Path

    PROTOCOL = "fixed_anomalies_v1"
    SELECTION = "entire_fixed_pool"
    MAIN_PROTOCOL = "fixed_main_anomalies_v1"
    MAIN_POOL_VERSION = "main_experiment_anomaly_pool_v1"
    MAIN_SELECTION = "all_main_experiment_anomalies"


    @dataclass
    class DiscoveryOrder:
        variants: list[tuple[str, ...]]
        startup_case_ids: list[str]
        trace_case_ids: list[str]


    @dataclass(frozen=True)
    class Case:
        case_id: str
        sequence: tuple[str, ...]
        row_count: int
        row_sha256: str


    @dataclass
    class Log:
        path: Path
        fieldnames: list[str]
        cases: list[Case]
        variants: dict[tuple[str, ...], list[str]]
        input_sha256: str


    def variant_order(log: Log, seed: int, ratios: list[float]) -> DiscoveryOrder:
        """Greedy startup traces, shuffled remaining traces, then variant discovery."""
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


    def split_cases(log: Log, observed: set[tuple[str, ...]]) -> tuple[list[Case], list[Case]]:
        return ([case for case in log.cases if case.sequence in observed],
                [case for case in log.cases if case.sequence not in observed])


    def canonical_hash(value) -> str:
        serialized = json.dumps(value, ensure_ascii=False, sort_keys=True,
                                separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


    def validate_mixed_anomalies(mixed_manifest: dict, mixed_payload: dict,
                                 pool_manifest: dict, pool_payload: dict) -> str:
        """Require the actual mixed-test suffix to equal the entire authoritative pool."""
        if pool_manifest.get("algorithm_version") not in {"anomaly_pool_v1", MAIN_POOL_VERSION}:
            raise ValueError("Unexpected fixed anomaly pool identity/version.")
        main = pool_manifest.get("algorithm_version") == MAIN_POOL_VERSION
        expected_protocol = MAIN_PROTOCOL if main else PROTOCOL
        expected_selection = MAIN_SELECTION if main else SELECTION
        if (mixed_manifest.get("protocol") != expected_protocol
                or mixed_manifest.get("anomaly_selection") != expected_selection):
            raise ValueError("Mixed test does not use the complete fixed anomaly pool protocol.")
        if main and mixed_manifest.get("main_source") != pool_manifest.get("main_source"):
            raise ValueError("Mixed test main experiment source differs from its fixed pool.")
        cases = pool_payload["cases"]
        n, k = mixed_manifest["normal_traces"], mixed_manifest["anomalous_traces"]
        if (not isinstance(n, int) or n < 1 or k != pool_manifest["capacity"]
                or k != len(cases) or mixed_manifest.get("pool_capacity") != k
                or mixed_manifest.get("total_traces") != n + k
                or len(mixed_payload["cases"]) != n + k):
            raise ValueError("Mixed test does not contain the complete fixed anomaly pool.")
        if mixed_manifest["dataset"] != pool_manifest["dataset"]:
            raise ValueError("Mixed test and fixed anomaly pool datasets differ.")
        if mixed_manifest["pool_sha256"] != pool_manifest["file"]["sha256"]:
            raise ValueError("Mixed test references a different fixed anomaly pool.")
        if mixed_payload["attributes"] != pool_payload["attributes"]:
            raise ValueError("Mixed test metadata differs from the fixed anomaly pool.")
        if mixed_manifest.get("anomaly_case_ids") != [case["id"] for case in cases]:
            raise ValueError("Mixed test anomaly case IDs/order differ from the fixed pool.")
        digest = canonical_hash(cases)
        if mixed_manifest.get("anomaly_sha256") != digest or mixed_payload["cases"][n:] != cases:
            raise ValueError("Mixed test anomaly content/labels/order differ from the fixed pool.")
        types = dict(Counter(case["attributes"]["label"]["anomaly"] for case in cases))
        if mixed_manifest.get("anomaly_types") != types:
            raise ValueError("Mixed test anomaly type counts differ from the fixed pool.")
        return digest
