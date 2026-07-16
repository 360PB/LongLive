# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# To view a copy of this license, visit http://www.apache.org/licenses/LICENSE-2.0
#
# No warranties are given. The work is provided "AS IS", without warranty of any kind, express or implied.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for the offline latent-decoding scripts.

These utilities are used by both ``scripts/decode_vae_latents.py`` and
``scripts/decode_lightvae_latents.py`` so the two entrypoints stay in sync.
"""

import os
from typing import Tuple

import torch
import torch.distributed as dist
from torchvision.io import write_video

from utils.distributed import enable_tf32


def init_distributed() -> Tuple[int, int, int]:
    """Initialize the process group when launched via ``torchrun``.

    Returns ``(rank, world_size, local_rank)``. When not launched under
    ``torchrun`` (no ``RANK``/``WORLD_SIZE`` env vars) this is a no-op that
    returns the single-process defaults ``(0, 1, 0)``.
    """
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return rank, world_size, local_rank
    return 0, 1, 0


def configure_decode_backends() -> None:
    """Enable TF32 matmul/cudnn paths and disable autograd for decoding."""
    enable_tf32()
    torch.set_grad_enabled(False)


def load_latent_tensor(pt_path: str) -> torch.Tensor:
    """Load a latent tensor from a ``.pt`` file.

    Accepts either a bare tensor or a dict whose first value is a tensor.
    Falls back to a non-``weights_only`` load on older torch versions.
    """
    try:
        data = torch.load(pt_path, map_location="cpu", weights_only=True)
    except TypeError:
        data = torch.load(pt_path, map_location="cpu")

    if isinstance(data, torch.Tensor):
        return data
    if isinstance(data, dict):
        latent = next(iter(data.values()))
        if isinstance(latent, torch.Tensor):
            return latent
        raise TypeError(f"First dict value is not a tensor: {type(latent)}")
    raise TypeError(f"Unsupported latent file payload type: {type(data)}")


def decode_latent_to_video(
    vae, latent: torch.Tensor, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Decode a latent to a pixel video in the ``[0, 1]`` range.

    Args:
        vae: VAE wrapper exposing ``decode_to_pixel(latent)``.
        latent: shape ``(batch, T, C, H, W)`` or ``(T, C, H, W)``.
        device, dtype: device and dtype for computation.

    Returns:
        video: shape ``(batch, T, C, H, W)``, range ``[0, 1]``.
    """
    if latent.dim() == 4:
        latent = latent.unsqueeze(0)
    latent = latent.to(device=device, dtype=dtype)
    video = vae.decode_to_pixel(latent)
    video = (video * 0.5 + 0.5).clamp(0, 1)
    return video


def latent_path_to_video_name(pt_path: str) -> str:
    """Map a latent file path to an output video basename.

    ``latents_rank00_idx000000.pt`` -> ``video_rank00_idx000000``; any other
    stem ``foo`` -> ``video_foo``.
    """
    basename = os.path.splitext(os.path.basename(pt_path))[0]
    if basename.startswith("latents_"):
        return basename.replace("latents_", "video_", 1)
    return f"video_{basename}"


def write_pixel_video(video: torch.Tensor, out_path: str, fps: int) -> None:
    """Write a decoded pixel video (range ``[0, 1]``) to ``out_path`` as mp4.

    ``video`` has shape ``(batch, T, C, H, W)``; the first batch element is
    written after converting to ``uint8`` and ``(T, H, W, C)`` layout.
    """
    video_frames = video[0].cpu()
    video_uint8 = (video_frames * 255.0).clamp(0, 255).to(torch.uint8)
    video_uint8 = video_uint8.permute(0, 2, 3, 1)  # (T, C, H, W) -> (T, H, W, C)
    write_video(out_path, video_uint8, fps=fps)
