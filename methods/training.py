"""Uniform and transition-aware masking for DCAD and EM-DCAD."""

from __future__ import annotations

if False:
    import math
    import random
    from collections import Counter
    from typing import Dict, Optional, Sequence

    import torch

    IGNORE_INDEX = -100
    START_CONTEXT = -1
    END_CONTEXT = -2


    class TransitionRarityMasker:
        """Weighted position sampler based on local directly-follows rarity."""

        def __init__(
            self,
            sequences: Sequence[Sequence[int]],
            adaptive_weight: float,
            temperature: float,
            smoothing_alpha: float,
            t_min: float,
            t_max: float,
            adaptive_schedule_gamma: float,
        ):
            self.adaptive_weight = float(adaptive_weight)
            self.temperature = float(temperature)
            self.smoothing_alpha = float(smoothing_alpha)
            self.t_min = float(t_min)
            self.t_max = float(t_max)
            self.adaptive_schedule_gamma = float(adaptive_schedule_gamma)
            self.edge_counts: Counter[tuple[int, int]] = Counter()
            self.out_counts: Counter[int] = Counter()
            self.target_context_tokens = {END_CONTEXT}
            self._fit(sequences)

        def _fit(self, sequences: Sequence[Sequence[int]]) -> None:
            for seq in sequences:
                tokens = [START_CONTEXT] + [int(token_id) for token_id in seq] + [END_CONTEXT]
                self.target_context_tokens.update(int(token_id) for token_id in seq)
                for source, target in zip(tokens, tokens[1:]):
                    self.edge_counts[(source, target)] += 1
                    self.out_counts[source] += 1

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

        def _sampling_probabilities(self, seq: Sequence[int], mask_ratio: float) -> list[float]:
            if self.adaptive_weight == 0.0:
                return [1.0 / len(seq)] * len(seq)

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

        @staticmethod
        def _weighted_sample_without_replacement(
            probabilities: Sequence[float],
            k: int,
            rng: Optional[random.Random] = None,
        ) -> list[int]:
            rng = rng if rng is not None else random
            available_indices = list(range(len(probabilities)))
            available_weights = [float(value) for value in probabilities]
            selected_indices = []

            for _ in range(k):
                total_weight = sum(available_weights)
                threshold = rng.random() * total_weight
                cumulative = 0.0
                chosen_offset = len(available_indices) - 1
                for offset, weight in enumerate(available_weights):
                    cumulative += weight
                    if cumulative >= threshold:
                        chosen_offset = offset
                        break

                selected_indices.append(available_indices.pop(chosen_offset))
                available_weights.pop(chosen_offset)

            return selected_indices

        def sample_positions(
            self,
            seq: Sequence[int],
            mask_ratio: float,
            rng: Optional[random.Random] = None,
        ) -> list[int]:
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


    def mask_sequence_at_indices(
        token_ids: Sequence[int],
        mask_token_id: int,
        indices: Sequence[int],
        ignore_index: int = IGNORE_INDEX,
    ) -> tuple[list[int], list[int], float]:
        seq_len = len(token_ids)
        if seq_len == 0:
            return [], [], 0.0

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

        return input_ids, labels, actual_mask_ratio


    def compute_mdlm_loss_weight(mask_ratios: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        mask_ratios = mask_ratios.clamp(min=eps, max=1.0 - eps)
        sigma = -torch.log1p(-mask_ratios)
        dsigma = 1.0 / (1.0 - mask_ratios)
        return dsigma / torch.expm1(sigma)


    def build_adaptive_continuous_t_collate_fn(
        pad_token_id: int,
        mask_token_id: int,
        t_min: float,
        t_max: float,
        masker: TransitionRarityMasker,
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

        def collate_fn(batch: Sequence[Sequence[int]]) -> Dict[str, torch.Tensor]:
            masked_inputs = []
            masked_labels = []
            batch_mask_ratios = []
            rng = get_rng()

            for seq in batch:
                seq = list(seq)
                if max_len is not None:
                    seq = seq[:max_len]

                sampled_ratio = t_min + rng.random() * (t_max - t_min)
                selected = masker.sample_positions(seq, sampled_ratio, rng=rng)
                input_ids, labels, actual_mask_ratio = mask_sequence_at_indices(
                    token_ids=seq,
                    mask_token_id=mask_token_id,
                    indices=selected,
                    ignore_index=IGNORE_INDEX,
                )

                masked_inputs.append(input_ids)
                masked_labels.append(labels)
                batch_mask_ratios.append(actual_mask_ratio)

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
            }

        return collate_fn
