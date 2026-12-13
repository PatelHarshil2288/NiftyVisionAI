"""Prepare missing local price data and launch the historical research dashboard."""

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
REQUIRED = [
    PROCESSED / "corporate_action_events.csv",
    PROCESSED / "task2_point_in_time" / "portfolio_final_performance_metrics.csv",
    PROCESSED / "task2_point_in_time" / "portfolio_benchmark_comparison_daily.csv",
    PROCESSED / "task2_point_in_time" / "nifty50_benchmark_data.csv",
    PROCESSED / "task2_point_in_time" / "annual_stock_selections.csv",
    PROCESSED / "volatility_forecast_test_metrics.csv",
    PROCESSED / "volatility_indicator_permutation_importance.csv",
    PROCESSED / "volatility_indicator_test_associations.csv",
    PROCESSED / "volatility_forecast_test_predictions.csv",
    PROCESSED / "final_test_comparison_niftyvision_env_v2.csv",
]


def run_script(relative_path):
    print(f"\nRunning {relative_path}", flush=True)
    subprocess.run([sys.executable, str(ROOT / relative_path)], cwd=ROOT, check=True)


def main():
    missing = [path for path in REQUIRED if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "The submission data is incomplete. Missing files:\n"
            + "\n".join(str(path) for path in missing)
            + "\nUse a complete project checkout or see README.md for regeneration."
        )

    if not (PROCESSED / "nifty50_features_v2.csv").is_file():
        if not (PROCESSED / "nifty50_adjusted_prices.csv").is_file():
            if not (PROCESSED / "nifty50_cleaned.csv").is_file():
                run_script(Path("src") / "data_cleaning.py")
            run_script(Path("src") / "adjust_prices_for_corporate_actions.py")
        run_script(Path("src") / "feature_engineering_v2.py")

    print("\nDashboard: http://127.0.0.1:8052  (press Ctrl+C to stop)", flush=True)
    run_script(Path("dashboard") / "research_dashboard.py")


if __name__ == "__main__":
    main()
