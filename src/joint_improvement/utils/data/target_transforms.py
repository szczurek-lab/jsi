"""Target transformation utilities for sequence datasets.

This module provides target transformation functions and classes for
normalizing and scaling target values in chemistry ML datasets.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

ArrayLike = float | int | list[float] | tuple[float, ...] | np.ndarray


def _to_array(value: ArrayLike) -> np.ndarray:
    """Safely convert lists, tuples, or scalars to numpy arrays."""
    return np.asarray(value, dtype=np.float32)


def _finalize(value: np.ndarray) -> float | np.ndarray:
    """Return float for scalar results, ndarray otherwise."""
    if value.ndim == 0:
        return float(value)
    return value.astype(np.float32)


class IdentityTransform:
    """No-op target transform."""

    def __call__(self, value: ArrayLike) -> float | np.ndarray:
        return _finalize(_to_array(value))

    def inverse_transform(self, value: ArrayLike) -> float | np.ndarray:
        return _finalize(_to_array(value))

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> IdentityTransform:
        return cls()


class ZScoreScaler:
    """Z-score normalization (standardization) scaler for target values.

    Transforms targets using z-score normalization: (x - mean) / std.
    Supports both scalar values, lists, and numpy arrays.
    """

    def __init__(self, mean: ArrayLike, std: ArrayLike) -> None:
        self.mean = _to_array(mean)
        self.std = _to_array(std)

        if np.any(self.std == 0):
            raise ValueError("`std` must be non-zero.")

    def __call__(self, value: ArrayLike) -> float | np.ndarray:
        value_arr = _to_array(value)
        result = (value_arr - self.mean) / self.std
        return _finalize(result)

    def inverse_transform(self, value: ArrayLike) -> float | np.ndarray:
        value_arr = _to_array(value)
        result = value_arr * self.std + self.mean
        return _finalize(result)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> ZScoreScaler:
        return cls(mean=config["mean"], std=config["std"])


class MinMaxScaler:
    """Min-max scaling for targets.

    Maps values from [data_min, data_max] to feature_range.
    """

    def __init__(
        self,
        data_min: ArrayLike,
        data_max: ArrayLike,
        feature_range: tuple[float, float] = (0.0, 1.0),
    ) -> None:
        self.data_min = _to_array(data_min)
        self.data_max = _to_array(data_max)

        if np.any(self.data_max == self.data_min):
            raise ValueError("`data_max` must be different from `data_min`.")

        self.feature_range = feature_range
        self.out_min = float(feature_range[0])
        self.out_max = float(feature_range[1])

    def __call__(self, value: ArrayLike) -> float | np.ndarray:
        value_arr = _to_array(value)
        scale = (self.out_max - self.out_min) / (self.data_max - self.data_min)
        result = (value_arr - self.data_min) * scale + self.out_min
        return _finalize(result)

    def inverse_transform(self, value: ArrayLike) -> float | np.ndarray:
        value_arr = _to_array(value)
        scale = (self.data_max - self.data_min) / (self.out_max - self.out_min)
        result = (value_arr - self.out_min) * scale + self.data_min
        return _finalize(result)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> MinMaxScaler:
        feature_range = tuple(config.get("feature_range", (0.0, 1.0)))
        if len(feature_range) != 2:
            raise ValueError("`feature_range` must be a tuple/list of length 2.")
        return cls(
            data_min=config["data_min"],
            data_max=config["data_max"],
            feature_range=(float(feature_range[0]), float(feature_range[1])),
        )


class Log1pScaler:
    """Log1p transform for non-negative targets.

    Applies y = log1p(x), inverse is expm1(y).
    Good for skewed positive targets like counts, rates, or concentrations after clipping.
    """

    def __init__(self, clip_min: float = 0.0) -> None:
        self.clip_min = float(clip_min)

    def __call__(self, value: ArrayLike) -> float | np.ndarray:
        value_arr = _to_array(value)
        value_arr = np.maximum(value_arr, self.clip_min)
        result = np.log1p(value_arr)
        return _finalize(result)

    def inverse_transform(self, value: ArrayLike) -> float | np.ndarray:
        value_arr = _to_array(value)
        result = np.expm1(value_arr)
        return _finalize(result)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Log1pScaler:
        return cls(clip_min=float(config.get("clip_min", 0.0)))


class LogScaler:
    """Log transform for strictly positive targets.

    Applies y = log(x + eps), inverse is exp(y) - eps.
    Useful for highly right-skewed positive quantities.
    """

    def __init__(self, epsilon: float = 1e-8) -> None:
        self.epsilon = float(epsilon)

    def __call__(self, value: ArrayLike) -> float | np.ndarray:
        value_arr = _to_array(value)
        if np.any(value_arr + self.epsilon <= 0):
            raise ValueError("Log transform requires strictly positive values.")
        result = np.log(value_arr + self.epsilon)
        return _finalize(result)

    def inverse_transform(self, value: ArrayLike) -> float | np.ndarray:
        value_arr = _to_array(value)
        result = np.exp(value_arr) - self.epsilon
        return _finalize(result)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> LogScaler:
        return cls(epsilon=float(config.get("epsilon", 1e-8)))


class RobustScaler:
    """Robust scaling using median and IQR.

    Applies y = (x - median) / iqr.
    Useful when targets contain strong outliers.
    """

    def __init__(self, median: ArrayLike, iqr: ArrayLike) -> None:
        self.median = _to_array(median)
        self.iqr = _to_array(iqr)

        if np.any(self.iqr == 0):
            raise ValueError("`iqr` must be non-zero.")

    def __call__(self, value: ArrayLike) -> float | np.ndarray:
        value_arr = _to_array(value)
        result = (value_arr - self.median) / self.iqr
        return _finalize(result)

    def inverse_transform(self, value: ArrayLike) -> float | np.ndarray:
        value_arr = _to_array(value)
        result = value_arr * self.iqr + self.median
        return _finalize(result)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> RobustScaler:
        return cls(median=config["median"], iqr=config["iqr"])


def create_target_transform(
    config: dict[str, Any],
    array: ArrayLike | None = None,
    state_dict: dict[str, Any] | None = None,
) -> Callable[[ArrayLike], float | np.ndarray]:
    """Create target transform from configuration dictionary.

    Automatically computes scaling parameters if they are missing from the
    config, using either the provided data array (for fitting) or a state_dict
    (for reusing pre-computed training metrics).
    """
    transform_type = config.get("type")
    if transform_type is None:
        raise ValueError("Transform config must contain a 'type' field.")

    # Create a deep copy to avoid mutating the immutable base configurations
    cfg = copy.deepcopy(config)
    state_dict = state_dict if state_dict is not None else {}

    # ENSURE LIST COMPATIBILITY: Safely cast to NumPy array to prevent .ndim errors
    if array is not None:
        array = np.asarray(array)

    if transform_type == "identity":
        return IdentityTransform.from_config(cfg)

    if transform_type == "zscore":
        if "mean" not in cfg or "std" not in cfg:
            if "mean" in state_dict and "std" in state_dict:
                cfg["mean"] = state_dict["mean"]
                cfg["std"] = state_dict["std"]
            elif array is not None:
                state_dict["mean"] = float(np.mean(array)) if array.ndim <= 1 else np.mean(array, axis=0).tolist()
                state_dict["std"] = (
                    float(np.std(array)) or 1.0 if array.ndim <= 1 else (np.std(array, axis=0) + 1e-8).tolist()
                )
                cfg["mean"], cfg["std"] = state_dict["mean"], state_dict["std"]
            else:
                raise ValueError("For 'zscore', 'mean' and 'std' must be provided or computed from an array.")
        return ZScoreScaler.from_config(cfg)

    if transform_type == "minmax":
        if "data_min" not in cfg or "data_max" not in cfg:
            if "data_min" in state_dict and "data_max" in state_dict:
                cfg["data_min"] = state_dict["data_min"]
                cfg["data_max"] = state_dict["data_max"]
            elif array is not None:
                state_dict["data_min"] = float(np.min(array)) if array.ndim <= 1 else np.min(array, axis=0).tolist()
                state_dict["data_max"] = float(np.max(array)) if array.ndim <= 1 else np.max(array, axis=0).tolist()
                cfg["data_min"], cfg["data_max"] = state_dict["data_min"], state_dict["data_max"]
            else:
                raise ValueError("For 'minmax', 'data_min' and 'data_max' must be provided or computed from an array.")
        return MinMaxScaler.from_config(cfg)

    if transform_type == "robust":
        if "median" not in cfg or "iqr" not in cfg:
            if "median" in state_dict and "iqr" in state_dict:
                cfg["median"] = state_dict["median"]
                cfg["iqr"] = state_dict["iqr"]
            elif array is not None:
                q75, q25 = np.percentile(array, [75, 25], axis=0)
                state_dict["median"] = float(np.median(array)) if array.ndim <= 1 else np.median(array, axis=0).tolist()
                state_dict["iqr"] = float(q75 - q25) or 1.0 if array.ndim <= 1 else (q75 - q25 + 1e-8).tolist()
                cfg["median"], cfg["iqr"] = state_dict["median"], state_dict["iqr"]
            else:
                raise ValueError("For 'robust', 'median' and 'iqr' must be provided or computed from an array.")
        return RobustScaler.from_config(cfg)

    if transform_type == "log1p":
        return Log1pScaler.from_config(cfg)

    if transform_type == "log":
        return LogScaler.from_config(cfg)

    raise ValueError(
        f"Unknown transform type '{transform_type}'. "
        "Supported types: 'identity', 'zscore', 'minmax', 'log1p', 'log', 'robust'."
    )
