"""Collator for prediction tasks (classification and regression) with adversarial head."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from joint_improvement.utils.data.dataset import SequenceDataset

from .base import BaseCollatorWithPadding

if TYPE_CHECKING:
    from joint_improvement.tokenizers import SMILESTokenizer


class PredictionAdversarialCollator(BaseCollatorWithPadding):
    def __init__(
        self,
        tokenizer: SMILESTokenizer,
        task_token: str = "prediction_plus_adv",
        max_length: int = 128,
    ) -> None:
        super().__init__(
            tokenizer,
            task_token=task_token,
            max_length=max_length,
        )

    def _prepare_labels_and_targets(
        self,
        batch: list[dict[str, Any]],
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, torch.Tensor | None]]:

        # -------------------------
        # Main task targets
        # -------------------------
        targets = [item.get(SequenceDataset.TARGET_FIELD) for item in batch]

        targets_tensor = None

        if any(t is not None for t in targets):
            if not all(t is not None for t in targets):
                raise ValueError("Mixed main targets in batch.")

            target_dtype = torch.long if isinstance(targets[0], (int, bool)) else torch.float32

            targets_tensor = torch.tensor(
                np.array(targets),
                dtype=target_dtype,
            )

            if len(targets_tensor.shape) == 1:
                targets_tensor = targets_tensor.unsqueeze(1)

        # # -------------------------
        # # Environment targets
        # # -------------------------
        # env_targets = [
        #     item.get(SequenceDataset.ENV_FIELD)
        #     for item in batch
        # ]

        # env_targets_tensor = None

        # if any(t is not None for t in env_targets):

        #     if not all(t is not None for t in env_targets):
        #         raise ValueError(
        #             "Mixed adversarial targets in batch."
        #         )

        #     env_dtype = (
        #         torch.long
        #         if isinstance(env_targets[0], (int, bool))
        #         else torch.float32
        #     )

        #     env_targets_tensor = torch.tensor(
        #         np.array(env_targets),
        #         dtype=env_dtype,
        #     )

        #     if len(env_targets_tensor.shape) == 1:
        #         env_targets_tensor = env_targets_tensor.unsqueeze(1)

        adversarial_keys = [
            k for k in batch[0].keys() if k not in (SequenceDataset.SEQUENCE_FIELD, SequenceDataset.TARGET_FIELD)
        ]

        adv_targets_dict: dict[str, torch.Tensor | None] = {}
        for adv_key in adversarial_keys:
            adv_list = [item.get(adv_key) for item in batch]

            if all(v is None for v in adv_list):
                # All None – skip or store None
                adv_targets_dict[adv_key] = None
                continue

            # Mixed None and non‑None is an error
            if any(v is None for v in adv_list):
                raise ValueError(f"Mixed adversarial targets for key '{adv_key}' in batch.")

            dtype = torch.long if isinstance(adv_list[0], (int, bool)) else torch.float32
            tensor = torch.tensor(np.array(adv_list), dtype=dtype)
            if len(tensor.shape) == 1:
                tensor = tensor.unsqueeze(1)
            adv_targets_dict[adv_key] = tensor

        return None, targets_tensor, adv_targets_dict
