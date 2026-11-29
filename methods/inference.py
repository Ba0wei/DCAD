"""Event and trace anomaly scores for the three DCAD methods."""

from __future__ import annotations

if False:
    import random

    import numpy as np
    import torch
    import torch.nn as nn


    @torch.no_grad()
    def compute_event_scores_for_trace(model: nn.Module, model_type: str, encoded_trace: list[int], true_ids: list[int], mask_token_id: int, device: torch.device, eps: float, num_mask_samples: int=5, num_samples_t_cont: int=5, t_max: float=0.5, mdm_inference_mode: str='multi_t', mdm_noise_condition: str='actual_mask_ratio', log_scoring: bool=False, start_token_id: int | None=None, end_token_id: int | None=None, random_token_ids: list[int] | None=None) -> np.ndarray:
        if len(encoded_trace) != len(true_ids):
            raise ValueError('encoded_trace and true_ids must have the same length.')
        if len(encoded_trace) == 0:
            return np.zeros((0,), dtype=np.float32)
        model_input_ids = list(encoded_trace)
        score_positions = list(range(len(encoded_trace)))
        if start_token_id is not None and end_token_id is not None:
            model_input_ids = [start_token_id] + model_input_ids + [end_token_id]
            score_positions = [position + 1 for position in score_positions]
        seq_len = len(model_input_ids)
        if seq_len > model.max_len:
            raise ValueError(f'Trace length {len(encoded_trace)} requires model input length {seq_len}, which exceeds model max_len {model.max_len}.')
        num_events = len(encoded_trace)
        input_ids = torch.tensor([model_input_ids] * num_events, dtype=torch.long, device=device)
        attention_mask = torch.ones((num_events, seq_len), dtype=torch.long, device=device)
        row_indices = torch.arange(num_events, device=device)
        masked_positions = torch.tensor(score_positions, dtype=torch.long, device=device)
        target_token_ids = torch.tensor(true_ids, dtype=torch.long, device=device)
        input_ids[row_indices, masked_positions] = mask_token_id
        if not 0.0 < t_max <= 1.0:
            raise ValueError(f't_max must be in the interval (0, 1]; got {t_max}.')
        if mdm_inference_mode not in {'multi_t', 'single_t'}:
            raise ValueError(f"mdm_inference_mode must be either 'multi_t' or 'single_t'; got {mdm_inference_mode!r}.")
        if mdm_noise_condition not in {'actual_mask_ratio', 'sampled_t', 'none'}:
            raise ValueError(f"mdm_noise_condition must be 'actual_mask_ratio', 'sampled_t', or 'none'; got {mdm_noise_condition!r}.")
        boundary_token_ids = {token_id for token_id in (start_token_id, end_token_id) if token_id is not None}
        real_event_positions = [position for position in score_positions if int(model_input_ids[position]) not in boundary_token_ids]
        real_event_count = len(real_event_positions)
        if mdm_inference_mode == 'multi_t':
            if num_mask_samples < 1:
                raise ValueError(f'num_mask_samples must be at least 1; got {num_mask_samples}.')
            if num_samples_t_cont < 1:
                raise ValueError(f'num_samples_t_cont must be at least 1; got {num_samples_t_cont}.')
            if log_scoring:
                print('MDM scoring mode: continuous_t_mean_nll')
                print(f'num_samples_t_cont: {num_samples_t_cont}')
                print(f't_max: {t_max}')
                print(f'num_mask_samples: {num_mask_samples}')
                print(f'Each target is fixed as [MASK]; non-target real positions are randomly masked from sampled t_cont; the model receives {mdm_noise_condition}.')
            t_cont_values = [random.random() * t_max for _ in range(num_samples_t_cont)]
            conditioning_values = []
            total_eval_steps = num_samples_t_cont * num_mask_samples
            expanded_input_ids = input_ids.repeat(total_eval_steps, 1)
            expanded_attention_mask = attention_mask.repeat(total_eval_steps, 1)
            expanded_positions = masked_positions.repeat(total_eval_steps)
            expanded_targets = target_token_ids.repeat(total_eval_steps)
            for (t_index, mask_ratio) in enumerate(t_cont_values):
                if real_event_count == 0:
                    num_to_mask = 0
                else:
                    num_to_mask = max(1, int(round(real_event_count * float(mask_ratio))))
                    num_to_mask = min(num_to_mask, real_event_count)
                extra_to_mask = max(0, num_to_mask - 1)
                actual_mask_ratio = float(num_to_mask) / real_event_count if real_event_count else 0.0
                conditioning_values.append(float(mask_ratio) if mdm_noise_condition == 'sampled_t' else 0.0 if mdm_noise_condition == 'none' else actual_mask_ratio)
                for sample_index in range(num_mask_samples):
                    eval_step_index = t_index * num_mask_samples + sample_index
                    for (event_index, target_pos) in enumerate(score_positions):
                        if extra_to_mask == 0:
                            continue
                        candidate_positions = [position for position in real_event_positions if position != target_pos]
                        extra_positions = random.sample(candidate_positions, k=extra_to_mask)
                        expanded_row = eval_step_index * num_events + event_index
                        expanded_input_ids[expanded_row, extra_positions] = mask_token_id
            mask_ratios = torch.tensor(conditioning_values, dtype=torch.float32, device=device).repeat_interleave(num_mask_samples).unsqueeze(1).expand(total_eval_steps, num_events).reshape(-1)
            expanded_row_indices = torch.arange(num_events * total_eval_steps, device=device)
            logits = model(input_ids=expanded_input_ids, attention_mask=expanded_attention_mask, mask_ratios=mask_ratios)
            masked_logits = logits[expanded_row_indices, expanded_positions, :]
            probabilities = torch.softmax(masked_logits, dim=-1)
            true_probabilities = probabilities.gather(1, expanded_targets.unsqueeze(1)).squeeze(1)
            true_probabilities = true_probabilities.view(total_eval_steps, num_events)
            scores = -torch.log(true_probabilities.clamp_min(eps)).mean(dim=0)
        else:
            if log_scoring:
                print('MDM scoring mode: single_t_random_mask_nll')
                print(f't_max: {t_max}')
                print(f'One continuous t is sampled per trace. Each target is fixed as [MASK]; non-target real positions are randomly masked once with sampled t_cont; the model receives {mdm_noise_condition}.')
            mask_ratio = random.random() * t_max
            expanded_input_ids = input_ids.clone()
            if real_event_count == 0:
                num_to_mask = 0
            else:
                num_to_mask = max(1, int(round(real_event_count * float(mask_ratio))))
                num_to_mask = min(num_to_mask, real_event_count)
            extra_to_mask = max(0, num_to_mask - 1)
            actual_mask_ratio = float(num_to_mask) / real_event_count if real_event_count else 0.0
            conditioning_value = float(mask_ratio) if mdm_noise_condition == 'sampled_t' else 0.0 if mdm_noise_condition == 'none' else actual_mask_ratio
            for (event_index, target_pos) in enumerate(score_positions):
                if extra_to_mask == 0:
                    continue
                candidate_positions = [position for position in real_event_positions if position != target_pos]
                extra_positions = random.sample(candidate_positions, k=extra_to_mask)
                expanded_input_ids[event_index, extra_positions] = mask_token_id
            mask_ratios = torch.full((num_events,), conditioning_value, dtype=torch.float32, device=device)
            logits = model(input_ids=expanded_input_ids, attention_mask=attention_mask, mask_ratios=mask_ratios)
            masked_logits = logits[row_indices, masked_positions, :]
            probabilities = torch.softmax(masked_logits, dim=-1)
            true_probabilities = probabilities.gather(1, target_token_ids.unsqueeze(1)).squeeze(1)
            scores = -torch.log(true_probabilities.clamp_min(eps))
        return scores.detach().cpu().numpy().astype(np.float32)


    def compute_trace_scores(
        event_score_rows: list[np.ndarray],
        aggregation: str = "max",
    ) -> np.ndarray:
        if aggregation not in {"max", "mean"}:
            raise ValueError(f"Unsupported trace score aggregation: {aggregation}")

        trace_scores = np.zeros((len(event_score_rows),), dtype=np.float32)
        for index, row in enumerate(event_score_rows):
            if row.size > 0:
                if aggregation == "max":
                    trace_scores[index] = float(np.max(row))
                else:
                    trace_scores[index] = float(np.mean(row))
        return trace_scores
