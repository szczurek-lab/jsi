"""Logging setup for the online optimization script.

The model is reloaded and fine-tuned after every batch of new hits, and every reload or training run prints the
same library messages. ``configure_logging`` keeps the log to a few lines per iteration by hiding those.
"""

from __future__ import annotations

import ast
import sys
import warnings
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from loguru import Record

_LOG_FORMAT = "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <7}</level> | {message}"

# (logger name, message prefix) pairs that are hidden from the log.
_QUIET_MESSAGES = (
    ("jsi.utils.reproducibility", "Deterministic mode enabled"),
    ("jsi.utils.reproducibility", "PYTHONHASHSEED is set to"),
    ("jsi.utils.reproducibility", "Random seed set to"),
    ("jsi.trainers.multitask", "Step "),
    ("jsi.trainers.device_optimizations", "Training with dtype"),
    ("jsi.hyformer.pretrained", "Loaded weights from"),
    ("experiments.helpers", "Saved "),
    ("experiments.helpers", "Loaded model weights from checkpoint"),
    ("experiments.helpers", "Model parameters"),
)


def _only_prediction_head_keys_missing(name: str, message: str) -> bool:
    """Whether this is the expected "Missing keys" warning: the checkpoint has no prediction head."""
    prefix = "Missing keys (not loaded): "
    if name != "jsi.hyformer.pretrained" or not message.startswith(prefix):
        return False
    try:
        keys = ast.literal_eval(message[len(prefix) :])
    except (ValueError, SyntaxError):
        return False
    return bool(keys) and all(str(key).startswith("heads.prediction.") for key in keys)


def _drop_noisy_logs(record: Record) -> bool:
    """Loguru filter: return False for the repeated library messages listed above."""
    name, message = record["name"], record["message"]
    if any(name == quiet_name and message.startswith(prefix) for quiet_name, prefix in _QUIET_MESSAGES):
        return False
    return not _only_prediction_head_keys_missing(name, message)


def configure_logging() -> None:
    """Log INFO and above to stderr in a short format, hiding repeated library messages and torch warnings."""
    warnings.filterwarnings("ignore", message=".*Deterministic behavior was enabled.*")
    warnings.filterwarnings("ignore", message=".*Memory Efficient attention defaults.*")
    logger.remove()
    logger.add(sys.stderr, level="INFO", format=_LOG_FORMAT, filter=_drop_noisy_logs)
