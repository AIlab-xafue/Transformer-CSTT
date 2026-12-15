"""Evaluate and verify the frozen quarterly XGBoost model."""

from verify_quarterly_paper_results import run_one_cli


if __name__ == "__main__":
    run_one_cli("xgboost")
