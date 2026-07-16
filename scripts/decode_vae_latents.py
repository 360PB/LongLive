# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# To view a copy of this license, visit http://www.apache.org/licenses/LICENSE-2.0
#
# No warranties are given. The work is provided "AS IS", without warranty of any kind, express or implied.
#
# SPDX-License-Identifier: Apache-2.0

"""
Decode saved latent files (.pt) to pixel video and write .mp4 using the specified VAE.

Supports multi-GPU via torchrun:
    torchrun --nproc_per_node=8 scripts/decode_vae_latents.py --input_dir /path/to/latents
Single-GPU also works:
    python scripts/decode_vae_latents.py --input_dir /path/to/latents

Uses the Wan2.2-TI2V-5B VAE.
"""
import sys
import os
import argparse
import glob

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.distributed as dist
from tqdm import tqdm

from utils.latent_decoding import (
    configure_decode_backends,
    decode_latent_to_video,
    init_distributed,
    latent_path_to_video_name,
    load_latent_tensor,
    write_pixel_video,
)


def get_vae():
    """Return the Wan2.2-TI2V-5B VAE wrapper."""
    from utils.wan_5b_wrapper import WanVAEWrapper
    return WanVAEWrapper()


def main():
    parser = argparse.ArgumentParser(description="Decode saved latents to video.")
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Directory containing .pt latent files (e.g. latents_rank00_idx000000.pt).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory to save decoded .mp4 videos. Default: input_dir/decoded_videos",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=24,
        help="FPS for output video (default: 16).",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="latents_*.pt",
        help="Glob pattern for latent files (default: latents_*.pt).",
    )
    args = parser.parse_args()

    rank, world_size, local_rank = init_distributed()
    is_main = (rank == 0)

    output_dir = args.output_dir or os.path.join(args.input_dir, "decoded_videos")
    if is_main:
        os.makedirs(output_dir, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    configure_decode_backends()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16

    vae = get_vae()
    vae = vae.to(device=device, dtype=dtype).eval()

    search_path = os.path.join(args.input_dir, args.pattern)
    pt_files = sorted(glob.glob(search_path))
    if not pt_files:
        if is_main:
            print(f"No files matching '{search_path}' found. Exiting.")
        return

    # Shard files across ranks
    pt_files_local = pt_files[rank::world_size]
    if is_main:
        print(f"Found {len(pt_files)} latent file(s), {world_size} GPU(s), ~{len(pt_files_local)} per GPU.")

    pbar = tqdm(pt_files_local, desc=f"[Rank {rank}] Decoding", disable=(not is_main))
    for pt_path in pbar:
        video_name = latent_path_to_video_name(pt_path)
        out_path = os.path.join(output_dir, f"{video_name}.mp4")

        try:
            latent = load_latent_tensor(pt_path)
        except Exception as e:
            print(f"[Rank {rank}] Failed to load {pt_path}: {e}")
            continue

        video = decode_latent_to_video(vae, latent, device, dtype)
        write_pixel_video(video, out_path, fps=args.fps)

    if world_size > 1:
        dist.barrier()
    if is_main:
        print(f"Done. Decoded {len(pt_files)} latent(s) to {output_dir}")
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
