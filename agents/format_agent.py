# agents/format_agent.py
from .base_agent import BaseAgent
from utils.normalizers import normalize_phone, parse_numeric_series, parse_dates, normalize_department, canonical_str

class FormatStandardisationAgent(BaseAgent):
    def __init__(self, rag, shared_context):
        super().__init__("FormatAgent", rag, shared_context)

    def act(self):
        df = self.ctx["df"]
        col_types = self.ctx["col_types"]
        applied = {}

        # ---------- PHONE ---------- #
        phone_cols = [
            c for c, t in col_types.items()
            if 'phone' in c.lower() or (t == 'text' and df[c].astype(str).str.contains(r'\+?\d', regex=True).any())
        ]
        for c in phone_cols:
            df[c] = normalize_phone(df[c])
            applied[c] = "phone_normalized"
            self._log(f"Standardized phone column: {c}")

        # ---------- CURRENCY / NUMERIC ---------- #
        currency_cols = [
            c for c in df.columns
            if any(k in c.lower() for k in ['salary', 'price', 'amount', 'cost'])
        ]
        for c in currency_cols:
            df[c] = parse_numeric_series(df[c])
            applied[c] = "currency_numeric"
            self._log(f"Standardized currency column: {c}")

        # ---------- DATE ---------- #
        date_cols = [c for c, t in col_types.items() if t == 'date' or 'date' in c.lower()]
        for c in date_cols:
            df[c] = parse_dates(df[c])
            applied[c] = "date_normalized"
            self._log(f"Normalized date column: {c}")

        # ---------- DEPARTMENT / CATEGORICAL ---------- #
        dept_cols = [c for c in df.columns if c.lower() in ('department','dept')]
        for c in dept_cols:
            df[c] = normalize_department(df[c])
            applied[c] = "department_normalized"
            self._log(f"Normalized department column: {c}")

        # ---------- OTHER TEXT ---------- #
        text_cols = [
            c for c, t in col_types.items() if t == 'text' and c not in phone_cols + dept_cols
        ]
        for c in text_cols:
            df[c] = canonical_str(df[c])
            applied[c] = "text_canonical"
            self._log(f"Canonicalized text column: {c}")

        # Save changes back to context
        self.ctx["df"] = df
        self.ctx["format_applied"] = applied
        return applied
