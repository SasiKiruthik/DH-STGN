"""Materialize and verify the approved RSTGCN retrospective feature release."""

import argparse
import logging
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_preparation.feature_engineering import build_features
from src.data_preparation.feature_reporting import write_reports


def run_tests():
    arguments = ["-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    process = subprocess.run([sys.executable, *arguments], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    output = (process.stdout + process.stderr).strip()
    print(output, flush=True)
    process.check_returncode()
    return {"command": "python " + " ".join(arguments), "exit_code": process.returncode, "output": output}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = build_features(ROOT, run_tests)
    write_reports(ROOT, result)
    stats = result["statistics"]
    print(f"Task 3 verified two builds. {stats['station_grid_rows']:,} station-hour features and "
          f"{stats['train_visit_candidates_eligible']:,} eligible train visit candidates.")
    print("Published data/preprocessed/rstgcn_v1 and reports/data_audit/feature_engineering_report.{md,json}.")


if __name__ == "__main__":
    main()
