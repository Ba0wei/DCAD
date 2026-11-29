# Training excerpts

## DCAD uniform masking

```python
        rng = rng if rng is not None else random
        seq_len = len(seq)
        num_to_mask = max(1, int(round(seq_len * mask_ratio)))
        num_to_mask = min(num_to_mask, seq_len)

        if self.adaptive_weight == 0.0:
            return rng.sample(range(seq_len), k=num_to_mask)

        probabilities = self._sampling_probabilities(seq, mask_ratio=mask_ratio)
        return self._weighted_sample_without_replacement(
            probabilities,
            num_to_mask,
            rng=rng,
        )
```

## EM-DCAD transition rarity and adaptive masking

```python
    def _edge_surprisal(self, source: int, target: int) -> float:
        alpha = self.smoothing_alpha
        denominator = self.out_counts[source] + alpha * len(self.target_context_tokens)
        probability = (self.edge_counts[(source, target)] + alpha) / denominator
        return -math.log(probability)

    def _position_scores(self, seq: Sequence[int]) -> list[float]:
        scores = []
        for index, token_id in enumerate(seq):
            left = START_CONTEXT if index == 0 else int(seq[index - 1])
            right = END_CONTEXT if index == len(seq) - 1 else int(seq[index + 1])
            score = 0.5 * (
                self._edge_surprisal(left, int(token_id))
                + self._edge_surprisal(int(token_id), right)
            )
            scores.append(score)
        return scores
```

```python
        ratio = (float(mask_ratio) - self.t_min) / max(self.t_max - self.t_min, 1e-8)
        ratio = min(max(ratio, 0.0), 1.0)
        effective_adaptive_weight = self.adaptive_weight * (
            ratio ** self.adaptive_schedule_gamma
        )
        effective_adaptive_weight = min(
            max(effective_adaptive_weight, 0.0),
            self.adaptive_weight,
        )

        scores = self._position_scores(seq)
        scaled_scores = [score / self.temperature for score in scores]
        max_score = max(scaled_scores)
        exp_scores = [math.exp(score - max_score) for score in scaled_scores]
        exp_total = sum(exp_scores)
        adaptive_probs = [score / exp_total for score in exp_scores]
        uniform_prob = 1.0 / len(seq)

        return [
            (1.0 - effective_adaptive_weight) * uniform_prob
            + effective_adaptive_weight * adaptive_prob
            for adaptive_prob in adaptive_probs
        ]
```

## Masked input and label construction

```python
            sampled_ratio = t_min + rng.random() * (t_max - t_min)
            selected = masker.sample_positions(seq, sampled_ratio, rng=rng)
            input_ids, labels, actual_mask_ratio = mask_sequence_at_indices(
                token_ids=seq,
                mask_token_id=mask_token_id,
                indices=selected,
                ignore_index=IGNORE_INDEX,
            )
```

```python
    selected = {int(index) for index in indices}
    actual_mask_ratio = len(selected) / seq_len
    input_ids = []
    labels = []

    for index, token_id in enumerate(token_ids):
        if index in selected:
            input_ids.append(mask_token_id)
            labels.append(int(token_id))
        else:
            input_ids.append(int(token_id))
            labels.append(ignore_index)
```

## Masked loss for DCAD and EM-DCAD

```python
def compute_mdlm_loss_weight(mask_ratios: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    mask_ratios = mask_ratios.clamp(min=eps, max=1.0 - eps)
    sigma = -torch.log1p(-mask_ratios)
    dsigma = 1.0 / (1.0 - mask_ratios)
    return dsigma / torch.expm1(sigma)
```

```python
            weights = compute_mdlm_loss_weight(mask_ratios).view(batch_size, 1)
            masked_ce = ce * valid_mask_float
            weighted_masked_ce = masked_ce * weights
            loss = weighted_masked_ce.sum() / valid_mask_float.sum().clamp_min(1.0)
```

## TN-DCAD alignment-cost ranks

```python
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
```

## TN-DCAD noise intervals, views, and loss weighting

```python
    intervals = {
        "low": [(low_start, config.t_max)],
        "medium": [(medium_start, 0.5 * config.t_max), (0.5 * config.t_max, config.t_max)],
        "high": [
            (high_start, config.t_max / 3.0),
            (config.t_max / 3.0, 2.0 * config.t_max / 3.0),
            (2.0 * config.t_max / 3.0, config.t_max),
        ],
    }
```

```python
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
```

```python
            weights = compute_mdlm_loss_weight(mask_ratios).view(batch_size, 1)
            trace_weights_view = trace_weights.view(batch_size, 1)
            masked_ce = ce * valid_mask_float
            weighted_masked_ce = masked_ce * weights * trace_weights_view
            weighted_valid_mask = valid_mask_float * trace_weights_view
            loss = weighted_masked_ce.sum() / weighted_valid_mask.sum().clamp_min(1.0)
```
