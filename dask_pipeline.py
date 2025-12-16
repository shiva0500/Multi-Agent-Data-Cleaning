# dask_pipeline.py
import pandas as pd
import dask.dataframe as dd
from orchestrator import Orchestrator

def run_pipeline(input_csv, size_threshold_mb=10, partition_size_mb=64):
    """
    Unified pipeline runner for both small (Pandas) and large (Dask) CSVs.
    Returns:
        cleaned_df: pd.DataFrame after full AI multi-agent cleaning
        report: dict with imputation, quality, domain, logs
    """
    orchestrator = Orchestrator(
        size_threshold_mb=size_threshold_mb,
        partition_size_mb=partition_size_mb
    )
    result = orchestrator.run(input_csv)
    cleaned_df = orchestrator.ctx["df"]
    return cleaned_df, result
