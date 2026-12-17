"""Part 5 integration checks on one test day and a small exact-lag fixture."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from demo import main
from part4_data import load_data
from part4_model import VARIANTS
from test_part4_data import source_frame


class DemoTests(unittest.TestCase):
    def test_partial_read_preserves_history_before_start_and_excludes_end(self):
        raw = source_frame([
            (1, "2026-06-24 00:00", 19, True),
            (1, "2026-06-30 00:00", 20, True),
            (1, "2026-06-30 23:00", 21, True),
            (1, "2026-07-01 00:00", 22, True),
            (1, "2026-07-02 00:00", 23, True),
        ])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "joined.parquet"
            raw.to_parquet(path, index=False)
            window = load_data(path, start=pd.Timestamp("2026-07-01"), end=pd.Timestamp("2026-07-02"))
            expected = load_data(path).iloc[[3]].reset_index(drop=True)
            pd.testing.assert_frame_equal(window, expected)

    def test_default_day_uses_four_saved_models_and_builds_standalone_viewer(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            output = Path(folder)
            main(["--output", folder])
            scores = pd.read_csv(output / "metrics.csv").set_index("model")
            self.assertEqual(list(scores.index), list(VARIANTS))
            self.assertTrue(scores.rows.eq(11814).all())
            self.assertAlmostEqual(scores.loc["ann_time_site_history", "mae"], 43.245155, places=3)
            rows = pd.read_csv(output / "predictions.csv")
            self.assertEqual(len(rows), 11814)
            self.assertEqual(rows.measurementpoint.nunique(), 663)
            self.assertFalse(rows.duplicated(["measurementpoint", "timestamp_local"]).any())
            self.assertEqual(rows.count_lag_168h.iloc[0], 122)
            for name in VARIANTS:
                error = (rows[f"prediction_{name}"] - rows.vehicle_count).abs()
                self.assertAlmostEqual(error.mean(), scores.loc[name, "mae"], places=4)
            html = (output / "demo.html").read_text(encoding="utf-8")
            payload = json.loads(html.split('id="data">')[1].split('</script>')[0])
            self.assertEqual(payload["date"], "2026-07-01")
            self.assertEqual(sum(len(s["values"]) for s in payload["sites"]), len(rows))
            self.assertEqual(payload["sites"][0]["id"], 1)
            self.assertAlmostEqual(payload["sites"][0]["values"][8][4], 1015.24, places=2)

    def test_reject_out_of_range_dates_conflicting_modes_and_used_output(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stderr(io.StringIO()):
            evidence = Path(folder) / "metrics.csv"
            evidence.write_text("original", encoding="utf-8")
            for args in [["--date", "2026-06-30"], ["--date", "2026-10-01"],
                         ["--reproduce", "--holdout"], ["--output", folder]]:
                with self.subTest(args=args), self.assertRaises(SystemExit) as exc:
                    main(args)
                self.assertEqual(exc.exception.code, 2)
            self.assertEqual(evidence.read_text(encoding="utf-8"), "original")


if __name__ == "__main__":
    unittest.main()
