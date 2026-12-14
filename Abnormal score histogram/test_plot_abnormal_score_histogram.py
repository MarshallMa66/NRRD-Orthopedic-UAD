from __future__ import annotations

import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


MODULE_PATH = Path(__file__).with_name("plot_abnormal_score_histogram.py")
SPEC = importlib.util.spec_from_file_location("abnormal_score_histogram", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
histogram = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = histogram
SPEC.loader.exec_module(histogram)


class AbnormalScoreHistogramTests(unittest.TestCase):
    def _write_scores(self, path: Path) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["image_id", "body_part", "label", "anomaly_score"]
            )
            writer.writeheader()
            for index, score in enumerate((0.05, 0.10, 0.15, 0.20)):
                writer.writerow(
                    {
                        "image_id": f"n{index}",
                        "body_part": "wrist",
                        "label": 0,
                        "anomaly_score": score,
                    }
                )
            for index, score in enumerate((0.65, 0.75, 0.85, 0.95)):
                writer.writerow(
                    {
                        "image_id": f"a{index}",
                        "body_part": "wrist",
                        "label": 1,
                        "anomaly_score": score,
                    }
                )

    def test_minmax_constant_input_is_finite(self) -> None:
        values, transform = histogram.normalize_scores(np.ones(4), "minmax")
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue(transform["constant_input"])
        np.testing.assert_array_equal(values, np.zeros(4))

    def test_cli_writes_figure_and_reproducibility_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "image_scores.csv"
            output = root / "figures"
            self._write_scores(source)

            result = histogram.main(
                [
                    "--scores-csv",
                    str(source),
                    "--output-dir",
                    str(output),
                    "--formats",
                    "png",
                    "--bootstrap",
                    "20",
                    "--bins",
                    "10",
                ]
            )

            self.assertEqual(result, 0)
            self.assertTrue((output / "anomaly_score_histogram.png").is_file())
            self.assertTrue((output / "anomaly_score_histogram_scores.csv").is_file())
            summary_path = output / "anomaly_score_histogram_summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["level"], "image")
            self.assertEqual(summary["normal_raw"]["count"], 4)
            self.assertEqual(summary["abnormal_raw"]["count"], 4)
            self.assertAlmostEqual(summary["auroc"], 1.0)
            self.assertGreater(summary["cohens_d"], 0.0)


if __name__ == "__main__":
    unittest.main()
