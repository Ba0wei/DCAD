"""Trace-aware noising and loss weighting for TN-DCAD."""

from __future__ import annotations

if False:
    import random
    from collections import Counter
    from typing import Dict, Optional, Protocol, Sequence

    import torch

    from .training import IGNORE_INDEX, compute_mdlm_loss_weight

    TRACE_COST_LEVELS = ("low", "medium", "high")


    class TrainConfig(Protocol):
        """Configuration fields used to construct trace noising intervals."""

        low_start: str
        medium_start: str
        high_start: str
        t_min: float
        t_max: float


    def _trace_interval_start(mode: str, t_min: float) -> float:
        if mode == "zero":
            return 0.0
        if mode == "t_min":
            return float(t_min)
        raise ValueError(f"Unknown trace noising start mode: {mode!r}")


    def build_trace_noising_intervals(config: TrainConfig) -> dict[str, list[tuple[float, float]]]:
        low_start = _trace_interval_start(config.low_start, config.t_min)
        medium_start = _trace_interval_start(config.medium_start, config.t_min)
        high_start = _trace_interval_start(config.high_start, config.t_min)

        intervals = {
            "low": [(low_start, config.t_max)],
            "medium": [(medium_start, 0.5 * config.t_max), (0.5 * config.t_max, config.t_max)],
            "high": [
                (high_start, config.t_max / 3.0),
                (config.t_max / 3.0, 2.0 * config.t_max / 3.0),
                (2.0 * config.t_max / 3.0, config.t_max),
            ],
        }

        for level, level_intervals in intervals.items():
            for start, end in level_intervals:
                if not (0.0 <= start < end <= 1.0):
                    raise ValueError(
                        f"Invalid noising interval for {level}: ({start}, {end}). "
                        "Check t_min, t_max, and start-mode settings."
                    )
        return intervals


    def assign_cost_levels(
        target_case_ids: Sequence[str],
        cost_by_case: dict[str, float],
        low_quantile: float,
        high_quantile: float,
    ) -> tuple[list[str], dict[str, object]]:
        ranked_cases = [
            (case_id, cost_by_case[case_id], index)
            for index, case_id in enumerate(target_case_ids)
            if case_id in cost_by_case
        ]
        if not ranked_cases:
            raise ValueError("alignment_cost_path was provided, but none of the target case_ids had a cost.")

        ranked_cases.sort(key=lambda item: (item[1], item[2]))
        low_end = int(len(ranked_cases) * low_quantile)
        high_start = int(len(ranked_cases) * high_quantile)
        ranked_level_by_case: dict[str, str] = {}
        for rank, (case_id, _, _) in enumerate(ranked_cases):
            if rank < low_end:
                ranked_level_by_case[case_id] = "low"
            elif rank < high_start:
                ranked_level_by_case[case_id] = "medium"
            else:
                ranked_level_by_case[case_id] = "high"

        cost_levels = []
        missing_count = 0
        for case_id in target_case_ids:
            level = ranked_level_by_case.get(case_id)
            if level is None:
                cost_levels.append("low")
                missing_count += 1
            else:
                cost_levels.append(level)

        level_counts = dict(Counter(cost_levels))
        for level in TRACE_COST_LEVELS:
            level_counts.setdefault(level, 0)

        print(
            "Alignment cost levels: "
            f"low={level_counts['low']}, "
            f"medium={level_counts['medium']}, "
            f"high={level_counts['high']}, "
            f"missing_cost={missing_count}, "
            "threshold_source=target_cases_rank, "
            f"low_rank_fraction={low_quantile:.6f}, "
            f"high_rank_fraction={high_quantile:.6f}"
        )

        return cost_levels, {
            "alignment_cost_mode": "enabled_rank_percentile_levels",
            "alignment_cost_thresholds": {
                "low_rank_fraction": float(low_quantile),
                "high_rank_fraction": float(high_quantile),
            },
            "alignment_cost_threshold_source": "target_cases_rank",
            "alignment_cost_level_counts": level_counts,
            "alignment_cost_missing_count": missing_count,
        }


    def mask_sequence(
        token_ids: Sequence[int],
        mask_token_id: int,
        mask_ratio: float = 0.15,
        ignore_index: int = IGNORE_INDEX,
        rng: Optional[random.Random] = None,
    ) -> tuple[list[int], list[int], float]:
        rng = rng if rng is not None else random
        seq_len = len(token_ids)
        if seq_len == 0:
            return [], [], 0.0

        num_to_mask = max(1, int(round(seq_len * mask_ratio)))
        num_to_mask = min(num_to_mask, seq_len)
        actual_mask_ratio = num_to_mask / seq_len
        mask_positions = set(rng.sample(range(seq_len), k=num_to_mask))

        input_ids = []
        labels = []
        for index, token_id in enumerate(token_ids):
            if index in mask_positions:
                input_ids.append(mask_token_id)
                labels.append(int(token_id))
            else:
                input_ids.append(int(token_id))
                labels.append(ignore_index)

        return input_ids, labels, actual_mask_ratio


    def build_trace_aware_noising_collate_fn(
        pad_token_id: int,
        mask_token_id: int,
        trace_weight_beta: float,
        trace_noising_intervals: dict[str, list[tuple[float, float]]],
        max_len: Optional[int] = None,
        mask_seed: Optional[int] = None,
    ):
        rng_by_worker: dict[int, random.Random] = {}

        def get_rng() -> random.Random:
            if mask_seed is None:
                return random
            worker_info = torch.utils.data.get_worker_info()
            worker_id = worker_info.id if worker_info is not None else 0
            if worker_id not in rng_by_worker:
                rng_by_worker[worker_id] = random.Random(int(mask_seed) + worker_id)
            return rng_by_worker[worker_id]

        def collate_fn(batch: Sequence[dict[str, object]]) -> Dict[str, object]:
            masked_inputs = []
            masked_labels = []
            batch_mask_ratios = []
            batch_trace_weights = []
            rng = get_rng()

            for item in batch:
                seq = list(item["sequence"])
                if max_len is not None:
                    seq = seq[:max_len]

                cost_level = str(item["cost_level"])
                if cost_level not in trace_noising_intervals:
                    raise ValueError(f"Unknown cost level: {cost_level}")

                intervals = trace_noising_intervals[cost_level]
                views_per_trace = len(intervals)
                per_view_trace_weight = views_per_trace ** (trace_weight_beta - 1.0)

                for t_low, t_high in intervals:
                    sampled_mask_ratio = rng.uniform(t_low, t_high)
                    input_ids, labels, actual_mask_ratio = mask_sequence(
                        token_ids=seq,
                        mask_token_id=mask_token_id,
                        mask_ratio=sampled_mask_ratio,
                        ignore_index=IGNORE_INDEX,
                        rng=rng,
                    )

                    masked_inputs.append(input_ids)
                    masked_labels.append(labels)
                    batch_mask_ratios.append(actual_mask_ratio)
                    batch_trace_weights.append(per_view_trace_weight)

            batch_max_len = max(len(seq) for seq in masked_inputs)

            padded_inputs = []
            padded_labels = []
            attention_masks = []

            for input_ids, labels in zip(masked_inputs, masked_labels):
                pad_len = batch_max_len - len(input_ids)
                padded_inputs.append(input_ids + [pad_token_id] * pad_len)
                padded_labels.append(labels + [IGNORE_INDEX] * pad_len)
                attention_masks.append([1] * len(input_ids) + [0] * pad_len)

            return {
                "input_ids": torch.tensor(padded_inputs, dtype=torch.long),
                "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
                "labels": torch.tensor(padded_labels, dtype=torch.long),
                "mask_ratios": torch.tensor(batch_mask_ratios, dtype=torch.float32),
                "trace_weights": torch.tensor(batch_trace_weights, dtype=torch.float32),
            }

        return collate_fn
