"""Build the fixture sample into a scratch folder once per test run: bronze, dbt build, then train."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "loans_sample.csv.gz"


@pytest.fixture(scope="session")
def built(tmp_path_factory):
    data = tmp_path_factory.mktemp("data")
    env = {**os.environ, "CREDIT_DATA_DIR": str(data), "DBT_SEND_ANONYMOUS_USAGE_STATS": "false"}
    run = lambda *cmd, cwd=ROOT: subprocess.run(cmd, cwd=cwd, env=env, check=True, capture_output=True, text=True)  # noqa: E731
    run(sys.executable, "-m", "pipeline.ingest", "--src", str(FIXTURE))
    run("dbt", "build", "--profiles-dir", ".", "--full-refresh", "--quiet", cwd=ROOT / "dbt")
    return data
