"""Build and validate the local RSTGCN production artifacts."""

import argparse
import logging
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_preparation.preprocessing import preprocess
from src.data_preparation.preprocessing_reporting import publish_reports


def run_tests():
    command = ["-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    result = subprocess.run([sys.executable, *command], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    output = (result.stdout + result.stderr).strip()
    print(output, flush=True)
    result.check_returncode()
    return {"command": "python " + " ".join(command), "exit_code": result.returncode, "output": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-tests", action="store_true", help="Run the retained and preprocessing tests before publication.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    tests = run_tests() if args.run_tests else None
    manifest, status = preprocess(ROOT)
    publish_reports(ROOT, manifest, status, tests)
    logging.info("Wrote reports/data_audit/preprocessing_report.md and preprocessing_report.json")


if __name__ == "__main__":
    main()
