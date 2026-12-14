"""Run: python -B -m unittest discover -s '<this directory>' -p 'test_graz_heatmaps.py'."""
import sys
sys.dont_write_bytecode = True
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np

from plot_graz_heatmaps import choose_records, content_values, resolve_checkpoint, restore_map


class HeatmapTests(unittest.TestCase):
    def test_selection_counts_images_not_boxes_and_sorts(self):
        records = [{"image_id": f"{i:04d}", "boxes": [
            {"class": "fracture"}, {"class": "fracture"},
            *([{ "class": "bonelesion"}] if i < 2 else [])]}
            for i in reversed(range(103))]
        unique, groups, available = choose_records(records, ["fracture", "bonelesion"], 100)
        self.assertEqual(len(unique), 100)
        self.assertEqual(groups["fracture"], [f"{i:04d}" for i in range(100)])
        self.assertEqual(groups["bonelesion"], ["0000", "0001"])
        self.assertEqual(available["fracture"], 103)

    def test_rare_class_and_overlap_do_not_drop_images(self):
        records = [{"image_id": "a", "boxes": [{"class": "fracture"}]},
                   {"image_id": "b", "boxes": [{"class": "fracture"}, {"class": "foreignbody"}]},
                   {"image_id": "c", "boxes": [{"class": "foreignbody"}]}]
        unique, groups, _ = choose_records(records, ["fracture", "foreignbody"], 1)
        self.assertEqual([r["image_id"] for r in unique], ["a", "b"])
        self.assertEqual(groups["foreignbody"], ["b"])

    def test_inverse_letterbox_odd_padding(self):
        # Width=3 padded to 8: left=2, right=3. No extra interpolation at this resolution.
        geo = {"square_size": 8, "padding": {"top": 0, "left": 2},
               "original_height": 8, "original_width": 3}
        square = np.arange(64, dtype=np.float32).reshape(8, 8)
        np.testing.assert_array_equal(restore_map(square, geo), square[:, 2:5])
        np.testing.assert_array_equal(content_values(square, geo), square[:, 2:5].ravel())

    def test_inverse_resize_constant_and_landscape_shape(self):
        geo = {"square_size": 9, "padding": {"top": 2, "left": 0},
               "original_height": 4, "original_width": 9}
        restored = restore_map(np.ones((4, 4), dtype=np.float32) * 0.7, geo)
        self.assertEqual(restored.shape, (4, 9))
        np.testing.assert_allclose(restored, 0.7, atol=1e-6)

    def test_padding_hotspot_excluded_from_color_statistics(self):
        geo = {"square_size": 8, "padding": {"top": 0, "left": 2},
               "original_height": 8, "original_width": 4}
        square = np.ones((8, 8), dtype=np.float32)
        square[:, :2] = square[:, 6:] = 99
        self.assertEqual(float(content_values(square, geo).max()), 1.0)

    def test_resolve_checkpoint_prefers_checkpoint_epoch_over_stale_ranking(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            ckpt = run_dir / "checkpoint_epoch.pth"
            ckpt.write_bytes(b"stub")
            (run_dir / "checkpoint_ranking.json").write_text(
                '[{"rank": 1, "checkpoint": "checkpoint_epoch_048.pth"}]',
                encoding="utf-8",
            )
            resolved = resolve_checkpoint(SimpleNamespace(checkpoint=None, run_dir=run_dir))
            self.assertEqual(resolved, ckpt.resolve())


if __name__ == "__main__":
    unittest.main()
