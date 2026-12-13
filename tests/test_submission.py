"""Regression checks for the historical submission artifacts."""

import importlib.util
import lzma
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
PIT = PROCESSED / "task2_point_in_time"


class SubmissionDataTests(unittest.TestCase):
    def test_cleaning_accepts_compressed_submission_source(self):
        path = ROOT / "src" / "data_cleaning.py"
        spec = importlib.util.spec_from_file_location("submission_data_cleaning", path)
        cleaning = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cleaning)
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            raw = directory / "NIFTY50_all.csv"
            compressed = directory / "NIFTY50_all.csv.xz"
            compressed.write_bytes(lzma.compress(b"Date,Symbol,Close\n2021-01-04,TEST,100\n"))
            with patch.object(cleaning, "RAW_DATA_PATH", raw), \
                 patch.object(cleaning, "COMPRESSED_RAW_DATA_PATH", compressed), \
                 patch.object(cleaning, "PROCESSED_DIR", directory), \
                 patch.object(cleaning, "OUTPUT_PATH", directory / "cleaned.csv"):
                result = cleaning.clean_dataset()
                self.assertEqual(result["Symbol"].tolist(), ["TEST"])
                self.assertTrue((directory / "cleaned.csv").is_file())

    def test_portfolio_metrics_match_daily_returns(self):
        daily = pd.read_csv(PIT / "portfolio_benchmark_comparison_daily.csv", parse_dates=["Date"])
        metrics = pd.read_csv(PIT / "portfolio_final_performance_metrics.csv").set_index("Series")
        self.assertFalse(daily["Date"].duplicated().any())
        self.assertTrue(daily["Date"].is_monotonic_increasing)
        for series, column in [
            ("Portfolio_Net_25bps", "Net_Return_25bps"),
            ("NIFTY50_PR", "PR_Return"),
            ("NIFTY50_TRI", "TRI_Return"),
        ]:
            total = (1 + daily[column]).prod() - 1
            self.assertAlmostEqual(total, metrics.loc[series, "Total_Return"], places=10)

    def test_portfolio_formation_has_ten_equal_weight_holdings(self):
        selections = pd.read_csv(PIT / "annual_stock_selections.csv")
        for _, formation in selections.groupby("Formation_Year"):
            self.assertEqual(len(formation), 10)
            self.assertEqual(formation["Company"].nunique(), 10)
            self.assertAlmostEqual(formation["Initial_Weight"].sum(), 1)

    def test_event_labels_stay_inside_chronological_split(self):
        path = PROCESSED / "modeling_dataset_v2.csv"
        self.assertTrue(path.exists(), "Prepare the modeling dataset using the README commands.")
        data = pd.read_csv(path, usecols=["Date", "Target_Date", "Split"], parse_dates=["Date", "Target_Date"])
        self.assertTrue((data["Target_Date"] > data["Date"]).all())
        boundaries = {
            "Train": ("2000-01-03", "2014-11-24"),
            "Validation": ("2014-11-25", "2018-02-07"),
            "Test": ("2018-02-08", "2021-04-30"),
        }
        self.assertEqual(set(data["Split"]), set(boundaries))
        for split, (start, end) in boundaries.items():
            rows = data.loc[data["Split"].eq(split)]
            self.assertFalse(rows.empty)
            self.assertTrue((rows["Date"] >= pd.Timestamp(start)).all())
            self.assertTrue((rows["Target_Date"] <= pd.Timestamp(end)).all())

    def test_volatility_predictions_use_next_21_observed_returns(self):
        predictions = pd.read_csv(
            PROCESSED / "volatility_forecast_test_predictions.csv",
            parse_dates=["Date", "Target_Date"],
        )
        prices = pd.read_csv(
            PROCESSED / "nifty50_features_v2.csv",
            usecols=["Date", "Symbol", "Daily_Return"],
            parse_dates=["Date"],
        )
        for _, prediction in predictions.iloc[[0, len(predictions) // 2, -1]].iterrows():
            stock = prices.loc[prices["Symbol"].eq(prediction["Symbol"])].sort_values("Date")
            future = stock.loc[stock["Date"] > prediction["Date"]].head(21)
            self.assertEqual(len(future), 21)
            self.assertEqual(future["Date"].iloc[-1], prediction["Target_Date"])
            actual = future["Daily_Return"].std(ddof=1) * np.sqrt(252)
            self.assertAlmostEqual(actual, prediction["Observed_Future_Realized_Volatility_21D_Annualized"], places=10)
        self.assertTrue((predictions["Target_Date"] <= pd.Timestamp("2021-04-30")).all())


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "dashboard" / "research_dashboard.py"
        spec = importlib.util.spec_from_file_location("research_dashboard", path)
        cls.dashboard = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.dashboard)

    def test_dashboard_and_layout_load(self):
        client = self.dashboard.app.server.test_client()
        index = client.get("/")
        self.assertEqual(index.status_code, 200)
        self.assertIn(b"research_dashboard.css", index.data)
        self.assertNotIn(b"/assets/style.css", index.data)
        self.assertEqual(client.get("/_dash-layout").status_code, 200)
        self.assertEqual(client.get("/_dash-dependencies").status_code, 200)

    def test_stock_comparison_starts_on_a_common_date(self):
        cards, growth, _, forecast = self.dashboard.update_stock_view("RELIANCE", 10)
        self.assertEqual(len(cards), 4)
        self.assertGreaterEqual(len(growth.data), 2)
        first_dates = {pd.Timestamp(trace.x[0]) for trace in growth.data}
        self.assertEqual(len(first_dates), 1)
        self.assertEqual(len(forecast.data), 2)

    def test_unknown_symbol_has_empty_state(self):
        cards, growth, _, _ = self.dashboard.update_stock_view("NOT_A_SYMBOL", 1)
        self.assertEqual(cards, [])
        self.assertIn("No observations", growth.layout.annotations[0].text)


if __name__ == "__main__":
    unittest.main()
