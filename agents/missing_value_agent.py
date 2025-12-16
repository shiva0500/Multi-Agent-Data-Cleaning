# agents/missing_value_agent.py
import pandas as pd
import numpy as np
from .base_agent import BaseAgent
from utils.normalizers import parse_numeric_series, parse_dates, canonical_str

class MissingValueAgent(BaseAgent):
    def __init__(self, rag, shared_context):
        super().__init__("MissingValueAgent", rag, shared_context)

    def act(self):
        df = self.ctx["df"]
        col_types = self.ctx["col_types"]
        n = len(df)
        summary = {}

        for col, ctype in col_types.items():
            missing = df[col].isna().sum()
            pct = missing / max(1, n) * 100

            # Skip if no missing values but still check negatives
            if missing == 0:
                summary[col] = {"missing_or_negative": 0, "imputed_with": None}

            # Query RAG for imputation strategy
            query = f"Best imputation for {ctype} column with {pct:.1f}% missing"
            rules = self.reason(query, rule_type="missing", top_k=2)
            strategy = rules[0] if rules else ""

            if ctype == "numeric":
                df[col] = parse_numeric_series(df[col])

                # ---------- Handle negative numeric values ----------
                if any(k in col.lower() for k in ["salary", "price", "amount", "cost"]):
                    df[col] = df[col].apply(lambda x: x if pd.isna(x) or x >= 0 else np.nan)

                # ---------- Impute missing / corrected negatives ----------
                valid_vals = df[col].dropna()
                skew = valid_vals.skew() if len(valid_vals) > 0 else 0
                if "median" in strategy or abs(skew) > 1:
                    fill = valid_vals.median() if len(valid_vals) > 0 else 0
                    df[col] = df[col].fillna(fill)
                    summary[col] = {"missing_or_negative": int(df[col].isna().sum()), "imputed_with": float(fill), "strategy":"median"}
                else:
                    fill = valid_vals.mean() if len(valid_vals) > 0 else 0
                    df[col] = df[col].fillna(fill)
                    summary[col] = {"missing_or_negative": int(df[col].isna().sum()), "imputed_with": float(fill), "strategy":"mean"}

            elif ctype == "date":
                df[col] = parse_dates(df[col])
                df[col] = df[col].fillna(method='ffill').fillna(method='bfill')
                summary[col] = {"missing_or_negative": int(df[col].isna().sum()), "imputed_with": "ffill/bfill"}

            else:
                df[col] = canonical_str(df[col])
                mode = df[col].mode(dropna=True)
                if len(mode) > 0:
                    df[col] = df[col].fillna(mode.iloc[0])
                    summary[col] = {"missing_or_negative": int(df[col].isna().sum()), "imputed_with": str(mode.iloc[0])}
                else:
                    df[col] = df[col].fillna("unknown")
                    summary[col] = {"missing_or_negative": int(df[col].isna().sum()), "imputed_with": "unknown"}

            self._log(f"Imputed {col}: {summary[col]}")

        self.ctx["df"] = df
        self.ctx["imputation_summary"] = summary
        return summary
