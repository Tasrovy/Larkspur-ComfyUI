import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import comfy.nested_tensor
from comfy_extras.nodes_minimax_h3 import video_latent_t
import torch

try:
    from .helpers import load_extension_module, make_sample_bundle
except ImportError:
    from helpers import load_extension_module, make_sample_bundle


pkg = load_extension_module()
bridge_nodes = pkg.bridge
h3 = pkg.minimax_h3
checkpoints = h3.checkpoints
context_lock = h3.context_lock
ops = h3.ops
first_pass = h3.first_pass
second_pass = h3.second_pass


class _DummyVideoVAE:
    def encode(self, pixels):
        steps = video_latent_t(int(pixels.shape[0]))
        return torch.full((1, 4, steps, pixels.shape[1] // 8, pixels.shape[2] // 8), 7.0)

    def spacial_compression_encode(self):
        return 8


class _DummyAudioVAE:
    audio_sample_rate = 32000

    def encode(self, waveform):
        steps = max(1, round((waveform.shape[1] / 32000.0) * 40))
        return torch.full((1, 8, steps), 3.0)


class _DummyModel:
    def __init__(self):
        self.model = types.SimpleNamespace()
        self.patches = {}

    def model_size(self):
        return 123456


class _DummySampler:
    pass


class MiniMaxH3PipelineTests(unittest.TestCase):
    def test_context_prefix_lock_full_and_audio_only(self):
        video_latent = torch.zeros((1, 4, 7, 8, 8))
        audio_latent = torch.zeros((1, 8, 120))
        latent = {"samples": comfy.nested_tensor.NestedTensor((video_latent, audio_latent))}
        prev_images = torch.ones((24, 64, 64, 3))
        prev_audio = {"waveform": torch.ones((1, 2, 32000)), "sample_rate": 32000}

        locked_full = context_lock._lock_context_prefix(
            latent,
            prev_images,
            prev_audio,
            None,
            _DummyVideoVAE(),
            _DummyAudioVAE(),
            locked_frames=5,
            width=64,
            height=64,
            lock_video=True,
        )
        v_out, a_out = locked_full["samples"].unbind()
        v_mask, a_mask = locked_full["noise_mask"].unbind()
        expected_steps = video_latent_t(5)
        self.assertTrue(torch.all(v_out[:, :, :expected_steps] == 7.0))
        self.assertTrue(torch.all(v_mask[:, :, :expected_steps] == 0.0))
        self.assertTrue(torch.all(v_mask[:, :, expected_steps:] == 1.0))
        self.assertTrue(torch.all(a_mask[..., :8] == 0.0))

        locked_audio = context_lock._lock_context_prefix(
            latent,
            prev_images,
            prev_audio,
            None,
            _DummyVideoVAE(),
            _DummyAudioVAE(),
            locked_frames=5,
            width=64,
            height=64,
            lock_video=False,
        )
        v_out2, _ = locked_audio["samples"].unbind()
        v_mask2, a_mask2 = locked_audio["noise_mask"].unbind()
        self.assertTrue(torch.all(v_out2 == 0.0))
        self.assertTrue(torch.all(v_mask2 == 1.0))
        self.assertTrue(torch.all(a_mask2[..., :8] == 0.0))

    def test_trim_join_and_resize_ops(self):
        sr = 32000
        # 107 generated frames, 5 locked, 96 visible
        imgs = torch.linspace(0, 1, 107).view(107, 1, 1, 1).expand(107, 32, 32, 3).clone()
        aud = {"waveform": torch.zeros((1, 2, round((107 / 24) * sr))), "sample_rate": sr}
        trimmed_imgs, trimmed_aud = ops.LarkspurH3SegmentTrim.execute(
            imgs, aud, context_frames=5, duration_seconds=4.0, generated_frames=107, visible_frames=96
        ).result
        self.assertEqual(trimmed_imgs.shape[0], 96)
        self.assertEqual(trimmed_aud["waveform"].shape[-1], round((96 / 24) * sr))

        joined_imgs, joined_aud = ops.LarkspurH3SegmentJoin.execute(
            trimmed_imgs, trimmed_aud, trimmed_imgs, trimmed_aud
        ).result
        self.assertEqual(joined_imgs.shape[0], 192)
        self.assertEqual(joined_aud["waveform"].shape[-1], round((192 / 24) * sr))

        resized = ops.LarkspurH3SecondPassResize.execute(trimmed_imgs[:2], 0.25, "16:9")[0]
        self.assertEqual(resized.shape[1] % 32, 0)
        self.assertEqual(resized.shape[2] % 32, 0)

    def test_first_pass_and_second_pass_graph_expansion_and_cache_keys(self):
        bundle = make_sample_bundle("minimax-h3", "assets/missing.png")
        job = bridge_nodes.LarkspurJobLoader.execute(job_json=json.dumps(bundle), strict_assets=False)[0]
        h3_job = bridge_nodes.LarkspurMiniMaxH3Adapter.execute(job)[0]

        model = _DummyModel()
        sampler = _DummySampler()

        with tempfile.TemporaryDirectory() as tmp_out:
            with patch("folder_paths.get_output_directory", return_value=tmp_out):
                cache_files = checkpoints.segment_cache_files(h3_job, model, sampler, cache_version=0)
                self.assertEqual(len(cache_files), 2)
                self.assertTrue(cache_files[0].startswith("segment_001_"))
                self.assertTrue(cache_files[1].startswith("segment_002_"))

                # Graph expansion for first pass
                first_out = first_pass.LarkspurH3MultiSegmentGenerate.execute(
                    model=model,
                    clip="dummy_clip",
                    video_vae="dummy_vvae",
                    audio_vae="dummy_avae",
                    sampler=sampler,
                    h3_job=h3_job,
                    cache_mode="重新生成全部片段",
                )
                graph = first_out.expand
                class_types = {node["class_type"] for node in graph.values()}
                self.assertIn("LarkspurH3SegmentConditioning", class_types)
                self.assertIn("LarkspurH3SegmentSampler", class_types)
                self.assertIn("LarkspurH3SegmentCheckpoint", class_types)
                self.assertIn("LarkspurH3SegmentTrim", class_types)
                self.assertIn("LarkspurH3SegmentJoin", class_types)
                self.assertIn("LarkspurH3SecondPassEntryPack", class_types)

                # Graph expansion for multi-segment pixel second pass
                entry1 = pkg.core.SecondPassEntryData(
                    segment_index=0,
                    conditioning="cond1",
                    latent="lat1",
                    video="vid1",
                    start_time=0.0,
                    end_time=4.0,
                    context_frames=0,
                    generation_frames=107,
                    visible_frames=96,
                    visible_duration=4.0,
                    cache_file=cache_files[0],
                    context_mode="off",
                )
                entry2 = pkg.core.SecondPassEntryData(
                    segment_index=1,
                    conditioning="cond2",
                    latent="lat2",
                    video="vid2",
                    start_time=4.0,
                    end_time=8.0,
                    context_frames=5,
                    generation_frames=107,
                    visible_frames=96,
                    visible_duration=4.0,
                    cache_file=cache_files[1],
                    context_mode="full",
                )
                batch = pkg.core.SecondPassBatchData((entry1, entry2))
                sp_out = second_pass.LarkspurH3MultiSegmentSecondPass.execute(
                    model=model,
                    video_vae="dummy_vvae",
                    audio_vae="dummy_avae",
                    sampler=sampler,
                    second_pass_batch=batch,
                    cache_mode="重新生成全部片段",
                )
                sp_types = {node["class_type"] for node in sp_out.expand.values()}
                self.assertIn("LarkspurH3SecondPassResize", sp_types)
                self.assertIn("LarkspurH3SecondPassLock", sp_types)
                self.assertIn("LarkspurH3SegmentSampler", sp_types)
                self.assertIn("LarkspurH3SegmentJoin", sp_types)

                # Cache checkpoint save/load latent round-trip
                latent_path = checkpoints._latent_path(cache_files[0])
                latent_path.parent.mkdir(parents=True, exist_ok=True)
                sample_latent = {
                    "samples": comfy.nested_tensor.NestedTensor((torch.ones((1, 4, 2, 4, 4)), torch.ones((1, 8, 16))))
                }
                checkpoints._save_latent(latent_path, sample_latent)
                loaded_latent = checkpoints._load_latent(latent_path)
                v_loaded, a_loaded = loaded_latent["samples"].unbind()
                self.assertEqual(tuple(v_loaded.shape), (1, 4, 2, 4, 4))
                self.assertEqual(tuple(a_loaded.shape), (1, 8, 16))


if __name__ == "__main__":
    unittest.main()
