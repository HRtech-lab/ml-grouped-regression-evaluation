import csv
import tempfile
import unittest
from pathlib import Path

from grouped_regression.analysis import COLUMNS, Group, compare, read_groups, summarise
from grouped_regression.cli import main


class AnalysisTests(unittest.TestCase):
    def test_group_and_row_weighting_can_reverse_the_result(self):
        small, large = Group("1"), Group("2")
        small.add(0, 4, 0)
        for _ in range(9):
            large.add(0, 0, 2)
        result = summarise([small, large])
        self.assertEqual(result["row_mae"], (0.4, 1.8))
        self.assertEqual(result["group_mae"], (2.0, 1.0))
        self.assertAlmostEqual(result["group_rmse"][0], 8**0.5)

    def test_bootstrap_resamples_the_two_models_together(self):
        groups = {"first": Group("1"), "second": Group("2")}
        groups["first"].add(0, 2, 2)
        groups["second"].add(0, 20, 20)
        report = compare(groups, 200, 7351, 0.95)
        self.assertEqual(report, compare(groups, 200, 7351, 0.95))
        for metric in report["metrics"].values():
            self.assertEqual(metric["delta_candidate_minus_baseline"], 0)
            self.assertEqual(metric["percentile_interval"], [0, 0])

    def test_reject_invalid_input(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "test.csv"
            first = ("1", "A", "1", 1, 2, 3)
            for second, reason in (
                (("2", "A", "2", 5, 4, 3), "occurs in folds"),
                (("1", "B", "2", 5, 4, 3), "duplicate sample"),
                (("2", "B", "2", "NaN", 4, 3), "must be finite"),
                (("2", "B", "2", 5, 4), "different number"),
            ):
                with self.subTest(reason=reason):
                    with path.open("w", newline="") as stream:
                        csv.writer(stream).writerows((COLUMNS, first, second))
                    with self.assertRaisesRegex(ValueError, reason):
                        read_groups(path)

    def test_cli_writes_complete_report_and_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "test.csv"
            out = Path(temporary) / "result"
            with path.open("w", newline="") as stream:
                csv.writer(stream).writerows(
                    (COLUMNS, ("1", "A", "1", 1, 2, 3), ("2", "B", "2", 5, 4, 3))
                )
            self.assertEqual(main([str(path), "--draws", "100", "--output", str(out)]), 0)
            self.assertEqual(
                {p.name for p in out.iterdir()}, {"report.md", "groups.tsv", "summary.json"}
            )
            with self.assertRaises(SystemExit):
                main([str(path), "--output", str(out)])
