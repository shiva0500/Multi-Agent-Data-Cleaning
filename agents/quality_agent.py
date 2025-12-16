# agents/quality_agent.py
import pandas as pd
import numpy as np
import re
from .base_agent import BaseAgent

_email_re = re.compile(r"(^[^@\s]+@[^@\s]+\.[^@\s]+$)")

class QualityAgent(BaseAgent):
    def __init__(self, rag, shared_context):
        super().__init__("QualityAgent", rag, shared_context)

    def act(self):
        df = self.ctx["df"]
        col_types = self.ctx["col_types"]
        issues = []
        metrics = {}

        for col, ctype in col_types.items():
            ser = df[col]

            if ctype == "numeric":
                ser_num = pd.to_numeric(ser, errors='coerce')
                neg_count = int((ser_num < 0).sum())
                inf_count = int(ser_num.isin([np.inf, -np.inf]).sum())
                if neg_count > 0:
                    issues.append(f"{neg_count} negative values in {col}")
                metrics[col] = {"negatives": neg_count, "infinite": inf_count}

            elif ctype == "date":
                ser_date = pd.to_datetime(ser, errors='coerce')
                future_count = int((ser_date > pd.Timestamp.now()).sum())
                null_count = int(ser_date.isna().sum())
                if future_count > 0:
                    issues.append(f"{future_count} future dates in {col}")
                metrics[col] = {"future_dates": future_count, "nulls": null_count}

            elif ctype == "email":
                ser_email = ser.fillna('').astype(str)
                invalid_count = int((~ser_email.map(lambda x: bool(_email_re.match(x.strip()))) & (ser_email!='')).sum())
                if invalid_count > 0:
                    issues.append(f"{invalid_count} invalid emails in {col}")
                metrics[col] = {"invalid": invalid_count}

            else:  # text / categorical
                null_count = int(ser.isna().sum())
                metrics[col] = {"nulls": null_count}

        # Overall completeness %
        completeness = round(df.notna().mean().mean() * 100, 2)

        # Quality score: penalize per issue, combine with completeness
        penalty = min(100, len(issues) * 3)
        quality_score = max(0, 100 - penalty - (100 - completeness)/2)

        report = {
            "issues": issues,
            "metrics": metrics,
            "completeness_pct": completeness,
            "quality_score": round(quality_score, 2)
        }

        self.ctx["quality_report"] = report
        self._log(f"Quality report: {report}")
        return report
