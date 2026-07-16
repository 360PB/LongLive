import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from utils.latent_decoding import (
    decode_latent_to_video,
    latent_path_to_video_name,
    load_latent_tensor,
    write_pixel_video,
)


class _FakeVAE:
    """Minimal VAE stub that echoes the latent as pixels."""

    def decode_to_pixel(self, latent: torch.Tensor) -> torch.Tensor:
        return latent


class LatentPathToVideoNameTest(unittest.TestCase):
    def test_latents_prefix_is_rewritten_to_video(self):
        self.assertEqual(
            latent_path_to_video_name("/tmp/latents_rank00_idx000000.pt"),
            "video_rank00_idx000000",
        )

    def test_only_first_latents_occurrence_is_rewritten(self):
        self.assertEqual(
            latent_path_to_video_name("latents_latents_1.pt"),
            "video_latents_1",
        )

    def test_other_stems_are_prefixed(self):
        self.assertEqual(latent_path_to_video_name("/a/b/foo.pt"), "video_foo")


class LoadLatentTensorTest(unittest.TestCase):
    def _save(self, obj, tmp) -> str:
        path = str(Path(tmp) / "latent.pt")
        torch.save(obj, path)
        return path

    def test_loads_bare_tensor(self):
        with tempfile.TemporaryDirectory() as tmp:
            tensor = torch.randn(2, 3)
            loaded = load_latent_tensor(self._save(tensor, tmp))
            self.assertTrue(torch.equal(loaded, tensor))

    def test_loads_first_dict_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            tensor = torch.randn(2, 3)
            loaded = load_latent_tensor(self._save({"latent": tensor}, tmp))
            self.assertTrue(torch.equal(loaded, tensor))

    def test_rejects_non_tensor_dict_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(TypeError):
                load_latent_tensor(self._save({"latent": "not a tensor"}, tmp))

    def test_rejects_unsupported_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(TypeError):
                load_latent_tensor(self._save([1, 2, 3], tmp))


class DecodeLatentToVideoTest(unittest.TestCase):
    def test_adds_batch_dim_and_rescales_to_unit_range(self):
        latent = torch.full((4, 3, 8, 8), 1.0)  # (T, C, H, W)
        video = decode_latent_to_video(
            _FakeVAE(), latent, torch.device("cpu"), torch.float32
        )
        self.assertEqual(video.shape, (1, 4, 3, 8, 8))
        # (x * 0.5 + 0.5) maps 1.0 -> 1.0, and values stay clamped to [0, 1].
        self.assertTrue(torch.all(video >= 0) and torch.all(video <= 1))
        self.assertTrue(torch.allclose(video, torch.ones_like(video)))

    def test_keeps_existing_batch_dim(self):
        latent = torch.zeros(1, 2, 3, 8, 8)
        video = decode_latent_to_video(
            _FakeVAE(), latent, torch.device("cpu"), torch.float32
        )
        self.assertEqual(video.shape, (1, 2, 3, 8, 8))
        self.assertTrue(torch.allclose(video, torch.full_like(video, 0.5)))


class WritePixelVideoTest(unittest.TestCase):
    def test_converts_to_uint8_thwc_before_writing(self):
        video = torch.ones(1, 4, 3, 8, 8)  # (batch, T, C, H, W) in [0, 1]
        with mock.patch("utils.latent_decoding.write_video") as write_video:
            write_pixel_video(video, "/tmp/out.mp4", fps=24)

        self.assertEqual(write_video.call_count, 1)
        args, kwargs = write_video.call_args
        self.assertEqual(args[0], "/tmp/out.mp4")
        frames = args[1]
        self.assertEqual(frames.dtype, torch.uint8)
        self.assertEqual(frames.shape, (4, 8, 8, 3))  # (T, H, W, C)
        self.assertEqual(int(frames.max()), 255)
        self.assertEqual(kwargs["fps"], 24)


if __name__ == "__main__":
    unittest.main()
