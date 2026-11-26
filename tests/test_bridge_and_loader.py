import asyncio
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

try:
    from .helpers import load_extension_module, make_sample_bundle
except ImportError:
    from helpers import load_extension_module, make_sample_bundle


pkg = load_extension_module()
bridge_nodes = pkg.bridge


class BridgeAndLoaderTests(unittest.TestCase):
    def test_extension_registers_20_unique_larkspur_nodes(self):
        ext = asyncio.run(pkg.comfy_entrypoint())
        nodes = asyncio.run(ext.get_node_list())
        ids = [n.define_schema().node_id for n in nodes]
        self.assertEqual(len(ids), 20)
        self.assertEqual(len(set(ids)), 20)
        self.assertTrue(all(node_id.startswith("Larkspur") for node_id in ids))
        self.assertEqual(pkg.WEB_DIRECTORY, "./web")

    def test_loader_extractor_preview_and_h3_adapter_with_disk_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_path = root / "assets" / "lin.png"
            img_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (64, 48), color=(90, 120, 210)).save(img_path)

            bundle = make_sample_bundle("minimax-h3", "assets/lin.png")
            job_file = root / "rain.minimax-h3.larkjob.json"
            job_file.write_text(json.dumps(bundle), encoding="utf-8")

            loaded = bridge_nodes.LarkspurJobLoader.execute(job_file_path=str(job_file))
            job, target_id, summary, seg_count, width, height, fps = loaded.result
            self.assertEqual(target_id, "minimax-h3")
            self.assertEqual(seg_count, 2)
            self.assertEqual((width, height, fps), (1344, 768, 24))
            self.assertIn("Rain Overpass Test", summary)
            self.assertIsNotNone(job.segments[0].references[0].image)
            self.assertEqual(tuple(job.segments[0].references[0].image.shape), (1, 48, 64, 3))

            # Generic segment extractor works seamlessly (1-based segment_number)
            extracted = bridge_nodes.LarkspurSegmentExtractor.execute(job, segment_number=2)
            prompt, ew, eh, length, vis, efps, ref_imgs, meta_json = extracted.result
            self.assertIn("Lin steps forward", prompt)
            self.assertEqual((ew, eh, length, vis, efps), (1344, 768, 107, 96, 24))
            self.assertEqual(len(ref_imgs), 1)
            meta = json.loads(meta_json)
            self.assertEqual(meta["locked_frames"], 5)

            # Job preview produces readable text + labeled reference images
            preview = bridge_nodes.LarkspurJobPreview.execute(job)
            preview_text, labeled_imgs = preview.result
            self.assertIn("片段 1/2", preview_text)
            self.assertIn("片段 2/2", preview_text)
            self.assertEqual(len(labeled_imgs), 1)

            # MiniMax H3 adapter maps hints & honors overrides
            h3_job = bridge_nodes.LarkspurMiniMaxH3Adapter.execute(
                job, seed_override=999, steps_override=12, denoise_override=0.85
            )[0]
            self.assertEqual(h3_job.seed, 999)
            self.assertEqual(h3_job.steps, 12)
            self.assertAlmostEqual(h3_job.denoise, 0.85)
            self.assertEqual(len(h3_job.segments), 2)

    def test_generic_target_rejected_by_h3_adapter_and_strict_assets_toggle(self):
        bundle = make_sample_bundle("generic-cinematic", "assets/missing.png")
        with self.assertRaises(FileNotFoundError):
            bridge_nodes.LarkspurJobLoader.execute(job_json=json.dumps(bundle), strict_assets=True)

        job = bridge_nodes.LarkspurJobLoader.execute(job_json=json.dumps(bundle), strict_assets=False)[0]
        self.assertEqual(job.target_id, "generic-cinematic")
        extracted = bridge_nodes.LarkspurSegmentExtractor.execute(job, segment_number=1)
        self.assertIn("Lin turns slowly", extracted[0])

        with self.assertRaises(ValueError):
            bridge_nodes.LarkspurMiniMaxH3Adapter.execute(job)

    def test_rejects_directory_traversal_asset_paths(self):
        bundle = make_sample_bundle("minimax-h3", "../../etc/passwd")
        with self.assertRaises(ValueError):
            bridge_nodes.LarkspurJobLoader.execute(job_json=json.dumps(bundle), strict_assets=False)


if __name__ == "__main__":
    unittest.main()
