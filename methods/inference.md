# Inference excerpts

The three methods share the same event and trace scoring procedure under multiple sampled noise levels.

## Target and context masking

```python
        input_ids[row_indices, masked_positions] = mask_token_id
```

```python
            t_cont_values = [random.random() * t_max for _ in range(num_samples_t_cont)]
```

```python
            for t_index, mask_ratio in enumerate(t_cont_values):
                if real_event_count == 0:
                    num_to_mask = 0
                else:
                    num_to_mask = max(1, int(round(real_event_count * float(mask_ratio))))
                    num_to_mask = min(num_to_mask, real_event_count)
                extra_to_mask = max(0, num_to_mask - 1)
                actual_mask_ratio = float(num_to_mask) / real_event_count if real_event_count else 0.0
```

```python
                for sample_index in range(num_mask_samples):
                    eval_step_index = t_index * num_mask_samples + sample_index
                    for event_index, target_pos in enumerate(score_positions):
                        if extra_to_mask == 0:
                            continue
                        candidate_positions = [
                            position for position in real_event_positions if position != target_pos
                        ]
                        extra_positions = random.sample(candidate_positions, k=extra_to_mask)
                        expanded_row = eval_step_index * num_events + event_index
                        expanded_input_ids[expanded_row, extra_positions] = mask_token_id
```

## Mean event negative log-likelihood

```python
            masked_logits = logits[expanded_row_indices, expanded_positions, :]
            probabilities = torch.softmax(masked_logits, dim=-1)
            true_probabilities = probabilities.gather(1, expanded_targets.unsqueeze(1)).squeeze(1)
            true_probabilities = true_probabilities.view(total_eval_steps, num_events)
            scores = -torch.log(true_probabilities.clamp_min(eps)).mean(dim=0)
```

## Maximum event score per trace

```python
            if aggregation == "max":
                trace_scores[index] = float(np.max(row))
```
