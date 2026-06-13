from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from torch.utils.data import Dataset

from joint_improvement.utils.config import BaseConfig

if TYPE_CHECKING:
    from collections.abc import Mapping


def _as_list(x):
    return x.tolist() if isinstance(x, np.ndarray) else list(x)


def _is_seq(x: Any) -> bool:
    return isinstance(x, Sequence) and not isinstance(x, (str, bytes))


@dataclass
class SequenceDatasetConfig(BaseConfig):
    """SequenceDataset configuration.

    Parameters
    ----------
    data_path : Path | str
        Path to the NPZ archive file.
    sequence_key : str
        Key name for the sequence data in the NPZ archive.
    target_key : str | None, optional
        Key name for the target data in the NPZ archive.
    transforms : Sequence[dict[str, Any]], optional
        Sequence of transform configuration dictionaries.
    target_transforms : Sequence[dict[str, Any]], optional
        Sequence of target transform configuration dictionaries.

    """

    data_path: Path | str
    sequence_key: str
    target_key: str | None = None

    # one entry per adversarial head
    adversarial_keys: Sequence[str] | None = None

    transforms: Sequence[dict[str, Any]] | None = None
    target_transforms: Sequence[dict[str, Any]] | None = None
    adversarial_transforms: dict[str, Sequence[dict[str, Any]]] | None = None


class SequenceDataset(Dataset):
    """Minimal PyTorch Dataset.

    Follows PyTorch conventions by exposing `transforms` and `target_transforms`
    applied on-the-fly during `__getitem__`.
    """

    SEQUENCE_FIELD: str = "sequence"
    TARGET_FIELD: str = "target"
    # the adversarial fields aren't specified, because their count may vary

    def __init__(
        self,
        sequences: Sequence[str],
        targets: Sequence[float | int] | None = None,
        adversarial_targets: Mapping[str, Sequence[float | int]] | None = None,
        # the transforms below aren't currently used
        transforms: Sequence[Callable[[str], str]] | None = None,
        target_transforms: Sequence[Callable[[float | int], float | int]] | None = None,
        adversarial_transforms: Mapping[str, Sequence[Callable[[float | int], float | int]]] | None = None,
    ) -> None:
        """Initialize SequenceDataset.

        Parameters
        ----------
        sequences : Sequence[str]
            Input sequences. Must have the same length as `targets`.
        targets : Sequence[float | int], optional
            Target values (labels for classification, continuous values for regression).
        transforms : Sequence[Callable[[str], str]], optional
            Optional sequence of transforms applied to each sequence during `__getitem__`.
            Transforms are applied in order and must return strings (e.g., for data augmentation).
            Tokenization is handled separately in collators, not in transforms.
        target_transforms : Sequence[Callable[[float | int], float | int]], optional
            Optional sequence of transforms applied to each target during `__getitem__`.
            Transforms are applied in order.

        Raises
        ------
        ValueError
            If `sequences` and `targets` have different lengths.

        """
        self._sequences = list(sequences)
        self._targets = list(targets) if targets is not None else None
        self._adversarial_targets: Mapping[str, list[Any]] = {
            name: list(values) for name, values in (adversarial_targets or {}).items()
        }

        n = len(self._sequences)

        if self._targets is not None and len(self._targets) != n:
            raise ValueError("`sequences` and `targets` must have the same length.")

        for name, vals in self._adversarial_targets.items():
            if len(vals) != n:
                raise ValueError(f"The targets of adversarial head '{name}' must match sequence length.")

        self.transforms = transforms
        self.target_transforms = target_transforms
        self.adversarial_transforms = adversarial_transforms or {}

    @property
    def sequences(self) -> list[str]:
        """Return the sequences.

        Returns
        -------
        list[str]
            Sequences.
        """
        return self._sequences

    @property
    def targets(self) -> list[float | int] | None:
        """Return the targets.

        Returns
        -------
        list[float | int] | None
            Targets, or None if no targets are loaded.
        """
        return self._targets

    @property
    def adversarial_targets(self) -> Mapping[str, list[float | int]] | None:
        """Return the environments.

        Returns
        -------
        list[float | int] | None
            Environments, or None if no environments are loaded.
        """
        return self._adversarial_targets

    def __len__(self) -> int:
        """Return the number of samples in the dataset.

        Returns
        -------
        int
            Number of samples.
        """
        return len(self._sequences)

    # def __getitem__(self, index: int): #-> dict[str, float | int | str, float | int | str]:
    #     """Get a single sample from the dataset.

    #     Parameters
    #     ----------
    #     index : int
    #         Index of the sample to retrieve (0-based).

    #     Returns
    #     -------
    #     dict[str, float | int | str]
    #         Dictionary containing:
    #         - `SEQUENCE_FIELD`: The sequence (possibly transformed)
    #         - `TARGET_FIELD`: The target (possibly transformed)

    #     """
    #     sequence = self._sequences[index]
    #     target: float | int | None = (
    #         self._targets[index] if self._targets is not None else None
    #     )
    #     env_target: float | int | None = (
    #         self._env_targets[index] if self._env_targets is not None else None
    #     )

    #     if self.transforms is not None:
    #         for transform in self.transforms:
    #             sequence = transform(sequence)

    #     if target is not None and self.target_transforms is not None:
    #         for target_transform in self.target_transforms:
    #             target = target_transform(target)

    #     if env_target is not None and self.environment_transforms is not None:
    #         for environment_transform in self.environment_transforms:
    #             env_target = environment_transform(env_target)

    #     if target is None:
    #         return {
    #             self.SEQUENCE_FIELD: sequence,
    #         }
    #     elif env_target is None:
    #         return {
    #             self.SEQUENCE_FIELD: sequence,
    #             self.TARGET_FIELD: target,
    #         }
    #     else:
    #         return {
    #             self.SEQUENCE_FIELD: sequence,
    #             self.TARGET_FIELD: target,
    #             self.ENV_FIELD: env_target
    #         }

    def __getitem__(self, index: int) -> Mapping[str, str | int | float]:
        sequence = self._sequences[index]

        if self.transforms is not None:
            for transform in self.transforms:
                sequence = transform(sequence)

        item: dict[str, Any] = {self.SEQUENCE_FIELD: sequence}

        if self._targets is not None:
            target = self._targets[index]
            if self.target_transforms is not None:
                for transform in self.target_transforms:
                    target = transform(target)
            item[self.TARGET_FIELD] = target

        for head_name, values in self._adversarial_targets.items():
            adv_target = values[index]
            head_transforms = self.adversarial_transforms.get(head_name)
            if head_transforms is not None:
                for transform in head_transforms:
                    adv_target = transform(adv_target)
            item[head_name] = adv_target

        return item

    # def append(
    #     self,
    #     sequences: Sequence[str],
    #     targets: Sequence[float | int | Sequence[float | int]] | None = None,
    #     env_targets: Sequence[float | int | Sequence[float | int]] | None = None
    # ) -> None:
    #     """Safely append sequences and targets to the dataset with shape and dtype validation.

    #     Parameters
    #     ----------
    #     sequences : Sequence[str]
    #         New sequences to append. Must be non-empty and contain only strings.
    #     targets : Sequence[float | int | Sequence[float | int]], optional
    #         New targets to append. Can be scalars or arrays (for multi-target regression).

    #     Examples
    #     --------
    #     >>> dataset = SequenceDataset(sequences=["ABC", "DEF"], targets=[1.0, 2.0])
    #     >>> dataset.append(sequences=["GHI"], targets=[3.0])
    #     >>> len(dataset)
    #     3

    #     >>> # Multi-target regression
    #     >>> dataset = SequenceDataset(
    #     ...     sequences=["ABC"],
    #     ...     targets=[[1.0, 2.0, 3.0]]
    #     ... )
    #     >>> dataset.append(sequences=["DEF"], targets=[[4.0, 5.0, 6.0]])
    #     """
    #     new_sequences = (
    #         sequences.tolist() if isinstance(sequences, np.ndarray) else list(sequences)
    #     )
    #     self._sequences.extend(new_sequences)

    #     if self._targets is not None and targets is not None:
    #         new_targets = (
    #             targets.tolist() if isinstance(targets, np.ndarray) else list(targets)
    #         )
    #         assert len(new_sequences) == len(
    #             new_targets
    #         ), "`sequences` and `targets` must have the same length."
    #         # Check if targets are sequences (multi-target case)
    #         if new_targets and isinstance(new_targets[0], Sequence):
    #             assert isinstance(
    #                 self._targets[0], Sequence
    #             ), "Cannot mix scalar and sequence targets."
    #             assert len(new_targets[0]) == len(
    #                 self._targets[0]
    #             ), "`targets` must have the same shape as the existing targets."
    #         self._targets.extend(new_targets)  # type: ignore[arg-type]

    #     if self._env_targets is not None and env_targets is not None:
    #         new_env_targets = (
    #             env_targets.tolist() if isinstance(env_targets, np.ndarray) else list(env_targets)
    #         )
    #         assert len(new_sequences) == len(
    #             new_env_targets
    #         ), "`sequences` and `targets` must have the same length."
    #         # Check if targets are sequences (multi-target case)
    #         if new_targets and isinstance(new_targets[0], Sequence):
    #             assert isinstance(
    #                 self._env_targetss[0], Sequence
    #             ), "Cannot mix scalar and sequence targets."
    #             assert len(new_env_targets[0]) == len(
    #                 self._env_targets[0]
    #             ), "`targets` must have the same shape as the existing targets."
    #         self._env_targets.extend(new_env_targets)  # type: ignore[arg-type]

    def append(
        self,
        sequences: Sequence[str],
        targets: Sequence[float | int | Sequence[float | int]] | None = None,
        adversarial_targets: Mapping[str, Sequence[float | int | Sequence[float | int]]] | None = None,
    ) -> None:
        new_sequences = _as_list(sequences)
        n_new = len(new_sequences)
        self._sequences.extend(new_sequences)

        # main targets
        if self._targets is not None:
            if targets is None:
                raise ValueError("This dataset was initialized with targets, but none were provided.")
            new_targets = _as_list(targets)
            if len(new_targets) != n_new:
                raise ValueError("`sequences` and `targets` must have the same length.")
            self._targets.extend(new_targets)  # type: ignore[arg-type]
        elif targets is not None:
            raise ValueError("This dataset was initialized without targets, but targets were provided.")

        # adversarial heads
        if self._adversarial_targets:
            if adversarial_targets is None:
                raise ValueError("This dataset was initialized with adversarial heads, but none were provided.")

            for head_name in self._adversarial_targets.keys():
                if head_name not in adversarial_targets:
                    raise ValueError(f"Missing adversarial head '{head_name}' in append().")

                new_head_values = _as_list(adversarial_targets[head_name])
                if len(new_head_values) != n_new:
                    raise ValueError(f"`sequences` and adversarial head '{head_name}' must have the same length.")

                old_value = self._adversarial_targets[head_name][0] if self._adversarial_targets[head_name] else None
                if new_head_values and old_value is not None:
                    if _is_seq(new_head_values[0]) != _is_seq(old_value):
                        raise ValueError(f"Cannot mix scalar and sequence targets for adversarial head '{head_name}'.")
                    if _is_seq(new_head_values[0]) and len(new_head_values[0]) != len(old_value):  # type: ignore[arg-type]
                        raise ValueError(f"Adversarial head '{head_name}' has incompatible target shape.")

                self._adversarial_targets[head_name].extend(new_head_values)  # type: ignore[arg-type]
        elif adversarial_targets is not None:
            raise ValueError("This dataset was initialized without adversarial heads.")

    # @classmethod
    # def from_config(
    #     cls,
    #     config: SequenceDatasetConfig,
    # ) -> SequenceDataset:
    #     """Create a SequenceDataset from a configuration.

    #     Parameters
    #     ----------
    #     config : SequenceDatasetConfig
    #         Configuration for the SequenceDataset.

    #     Returns
    #     -------
    #     SequenceDataset

    #     """
    #     from .data_io import load_npz_data
    #     from .target_transforms import create_target_transform

    #     data_path = Path(config.data_path)

    #     data = load_npz_data(
    #         data_path,
    #         sequence_key=config.sequence_key,
    #         target_key=config.target_key,
    #         env_key=config.env_key
    #     )

    #     sequences = data.get(config.sequence_key)
    #     targets = data.get(config.target_key) if config.target_key else None
    #     env_targets = data.get(config.env_key) if config.env_key else None

    #     transforms: list[Callable[[str], str]] | None = None
    #     if config.transforms:
    #         # TODO: Implement create_transform when transforms module is populated
    #         transforms = []

    #     target_transforms = None
    #     if config.target_transforms:
    #         target_transforms = [
    #             create_target_transform(transform_config)
    #             for transform_config in config.target_transforms
    #         ]

    #     environment_transforms = None
    #     if config.environment_transforms:
    #         environment_transforms = [
    #             create_target_transform(transform_config)
    #             for transform_config in config.environment_transforms
    #         ]

    #     return cls(
    #         sequences=sequences,
    #         targets=targets,
    #         env_targets=env_targets,
    #         transforms=transforms,
    #         target_transforms=target_transforms,
    #         environment_transforms=environment_transforms
    #     )

    # @classmethod
    # def from_config(
    #     cls,
    #     config: SequenceDatasetConfig,
    # ) -> SequenceDataset:
    #     """Create a SequenceDataset from a configuration. The function calls the __init__ with the parameters in the config file."""
    #     from .data_io import load_npz_data
    #     from .target_transforms import create_target_transform
    #     from .transforms import create_sequence_transform # if/when you add it

    #     data_path = Path(config.data_path)

    #     data = load_npz_data(
    #         data_path,
    #         sequence_key=config.sequence_key,
    #         target_key=config.target_key,
    #         adversarial_keys=config.adversarial_keys
    #     )

    #     sequences = data[config.sequence_key]
    #     targets = data[config.target_key] if config.target_key is not None else None

    #     adversarial_targets = None
    #     if config.adversarial_keys:
    #         adversarial_targets = {
    #             key: data[key]
    #             for key in config.adversarial_keys
    #         }

    #     transforms: list[Callable[[str], str]] | None = None
    #     if config.transforms:
    #         # transforms = []
    #         transforms = [create_sequence_transform(t) for t in config.transforms]

    #     target_transforms = None
    #     if config.target_transforms:
    #         target_transforms = [
    #             create_target_transform(transform_config)
    #             for transform_config in config.target_transforms
    #         ]

    #     adversarial_transforms = None
    #     if config.adversarial_transforms:
    #         adversarial_transforms = {
    #             head_name: [
    #                 create_target_transform(transform_config)
    #                 for transform_config in transform_configs
    #             ]
    #             for head_name, transform_configs in config.adversarial_transforms.items()
    #         }

    #     return cls(
    #         sequences=sequences,
    #         targets=targets,
    #         adversarial_targets=adversarial_targets,
    #         transforms=transforms,
    #         target_transforms=target_transforms,
    #         adversarial_transforms=adversarial_transforms,
    #     )

    @classmethod
    def from_config(
        cls,
        config: SequenceDatasetConfig,
        fit_stats: dict[str, Any] | None = None,
    ) -> SequenceDataset:
        """Create a SequenceDataset from a configuration."""
        from .data_io import load_npz_data
        from .target_transforms import create_target_transform
        from .transforms import create_sequence_transform

        data_path = Path(config.data_path)
        data = load_npz_data(
            data_path,
            sequence_key=config.sequence_key,
            target_key=config.target_key,
            adversarial_keys=config.adversarial_keys,
        )

        sequences = data[config.sequence_key]
        targets = data[config.target_key] if config.target_key is not None else None

        adversarial_targets = None
        if config.adversarial_keys:
            adversarial_targets = {key: data[key] for key in config.adversarial_keys}

        # Initialize internal state tracking structure
        computed_stats = fit_stats if fit_stats is not None else {"target": [], "adversarial": {}}

        # 1. Sequences
        transforms = None
        if config.transforms:
            transforms = [create_sequence_transform(t) for t in config.transforms]

        # 2. Main Targets (Iterate sequentially using state tracking arrays)
        target_transforms = None
        if config.target_transforms:
            target_transforms = []
            if not computed_stats["target"]:
                computed_stats["target"] = [{} for _ in config.target_transforms]

            for idx, transform_config in enumerate(config.target_transforms):
                tf = create_target_transform(transform_config, array=targets, state_dict=computed_stats["target"][idx])
                target_transforms.append(tf)

        # 3. Adversarial Heads
        adversarial_transforms = None
        if config.adversarial_transforms:
            adversarial_transforms = {}
            for head_name, transform_configs in config.adversarial_transforms.items():
                head_transforms = []
                if head_name not in computed_stats["adversarial"]:
                    computed_stats["adversarial"][head_name] = [{} for _ in transform_configs]

                for idx, transform_config in enumerate(transform_configs):
                    head_array = adversarial_targets.get(head_name) if adversarial_targets else None
                    tf = create_target_transform(
                        transform_config, array=head_array, state_dict=computed_stats["adversarial"][head_name][idx]
                    )
                    head_transforms.append(tf)
                adversarial_transforms[head_name] = head_transforms

        # Build Instance
        dataset = cls(
            sequences=sequences,
            targets=targets,
            adversarial_targets=adversarial_targets,
            transforms=transforms,
            target_transforms=target_transforms,
            adversarial_transforms=adversarial_transforms,
        )
        dataset.fit_stats = computed_stats
        return dataset
