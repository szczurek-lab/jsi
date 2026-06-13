"""Input container for backbone models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
else:
    import torch


@dataclass
class ModelInput:
    """Input container for backbone models.

    Supports dictionary unpacking for compatibility with model forward calls:
        model(**model_input)  # Works!
    """

    input_ids: torch.Tensor
    task: str
    attention_mask: torch.Tensor | None = None
    labels: torch.Tensor | None = None
    targets: torch.Tensor | None = None

    adv_targets: dict[str, torch.Tensor] | None = None

    def keys(self) -> list[str]:
        """Return keys for dictionary unpacking compatibility."""
        keys = ["input_ids", "task"]
        if self.attention_mask is not None:
            keys.append("attention_mask")
        if self.labels is not None:
            keys.append("labels")
        if self.targets is not None:
            keys.append("targets")
        if self.adv_targets is not None:
            keys.append("adv_targets")
        return keys

    def __getitem__(self, key: str) -> torch.Tensor | str | None:
        """Support dictionary-style access for unpacking."""
        if key == "input_ids":
            return self.input_ids
        elif key == "task":
            return self.task
        elif key == "attention_mask":
            return self.attention_mask
        elif key == "labels":
            return self.labels
        elif key == "targets":
            return self.targets
        elif key == "adv_targets":
            return self.adv_targets
        else:
            raise KeyError(f"ModelInput has no key '{key}'")

    def __iter__(self):
        """Support iteration for dictionary unpacking."""
        return iter(self.keys())

    def __contains__(self, key: str) -> bool:
        """Support 'in' operator for dictionary compatibility."""
        return key in ["input_ids", "task", "attention_mask", "labels", "targets", "adv_targets"]

    def to_dict(
        self,
    ) -> dict[str, torch.Tensor | str | int | float | None]:
        """Convert to explicit dictionary."""
        result: dict[str, torch.Tensor | str | int | float | None] = {
            "input_ids": self.input_ids,
            "task": self.task,
        }

        if self.attention_mask is not None:
            result["attention_mask"] = self.attention_mask

        if self.labels is not None:
            result["labels"] = self.labels

        if self.targets is not None:
            result["targets"] = self.targets

        if self.adv_targets is not None:
            result["adv_targets"] = self.adv_targets

        return result

    def to(self, device: torch.device | str) -> ModelInput:
        """Move all tensors to device."""
        return ModelInput(
            input_ids=self.input_ids.to(device),
            task=self.task,
            attention_mask=(self.attention_mask.to(device) if self.attention_mask is not None else None),
            labels=(self.labels.to(device) if self.labels is not None else None),
            targets=(self.targets.to(device) if self.targets is not None else None),
            adv_targets=(
                {name: target.to(device) for name, target in self.adv_targets.items()}
                if self.adv_targets is not None
                else None
            ),
        )

    def __reduce_ex__(self, protocol):
        """Custom reducer for pickling."""
        return (
            _reconstruct_modelinput,
            (
                self.input_ids,
                self.task,
                self.attention_mask,
                self.labels,
                self.targets,
                self.adv_targets,
            ),
        )


def _reconstruct_modelinput(input_ids, task, attention_mask, labels, targets, adv_targets):
    """Reconstruct ModelInput from pickled state."""
    from joint_improvement.hyformer_adv_head.inputs import ModelInput

    return ModelInput(
        input_ids=input_ids,
        task=task,
        attention_mask=attention_mask,
        labels=labels,
        targets=targets,
        adv_targets=adv_targets,
    )


__all__ = ["ModelInput"]
