import os
import pandas as pd
from dask_pipeline import run_dask_pipeline
from orchestrator import Orchestrator

SIZE_THRESHOLD_MB = 10

def run_pipeline(input_csv, output_csv, domain=None):
    size_mb = os.path.getsize(input_csv) / (1024 * 1024)

    if size_mb >= SIZE_THRESHOLD_MB:
        return run_dask_pipeline(input_csv, output_csv, domain)

    df = pd.read_csv(input_csv)
    orch = Orchestrator(df, domain)
    result = orch.run()
    result["df"].to_csv(output_csv, index=False)
    return output_csv, result["reports"]
