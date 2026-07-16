# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# To view a copy of this license, visit http://www.apache.org/licenses/LICENSE-2.0
#
# No warranties are given. The work is provided "AS IS", without warranty of any kind, express or implied.
#
# SPDX-License-Identifier: Apache-2.0
"""Safe wrapper around ``torch.load``.

``torch.load`` deserializes checkpoints with Python's ``pickle`` module, which
can execute arbitrary code while loading a crafted file. Downloading model
weights (e.g. from the Hugging Face Hub or a shared drive) and loading them with
``weights_only=False`` therefore constitutes a remote-code-execution risk.

This helper loads checkpoints with ``weights_only=True`` by default (the safe
path that only reconstructs tensors and plain containers). If a checkpoint
legitimately needs the full unpickler, set the environment variable
``LONGLIVE_ALLOW_UNSAFE_LOAD=1`` to opt in explicitly, and only do so for files
you trust.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import torch

logger = logging.getLogger(__name__)

_UNSAFE_ENV_VAR = "LONGLIVE_ALLOW_UNSAFE_LOAD"


def _unsafe_load_allowed() -> bool:
    return os.environ.get(_UNSAFE_ENV_VAR, "").strip().lower() in {"1", "true", "yes", "on"}


def safe_torch_load(path: str, **kwargs: Any) -> Any:
    """Load a checkpoint, preferring the safe ``weights_only=True`` path.

    Any explicit ``weights_only`` in ``kwargs`` is honoured. Otherwise the load
    is attempted with ``weights_only=True`` first; if that fails because the
    checkpoint contains non-tensor objects, we only fall back to the unsafe
    unpickler when ``LONGLIVE_ALLOW_UNSAFE_LOAD`` is set, and raise an
    actionable error otherwise.
    """
    if "weights_only" in kwargs:
        try:
            return torch.load(path, **kwargs)
        except TypeError:
            kwargs.pop("weights_only", None)
            return torch.load(path, **kwargs)

    try:
        return torch.load(path, weights_only=True, **kwargs)
    except TypeError:
        # Older torch without the weights_only kwarg.
        return torch.load(path, **kwargs)
    except Exception as exc:  # noqa: BLE001 - re-raised below unless opted in
        if _unsafe_load_allowed():
            logger.warning(
                "Loading %s with weights_only=False because %s is set. "
                "Only do this for checkpoints you trust; pickle can execute "
                "arbitrary code.",
                path,
                _UNSAFE_ENV_VAR,
            )
            return torch.load(path, weights_only=False, **kwargs)
        raise RuntimeError(
            f"Failed to safely load '{path}' with weights_only=True ({exc}). "
            f"If you trust this checkpoint, set {_UNSAFE_ENV_VAR}=1 to allow the "
            "unsafe pickle-based loader."
        ) from exc
