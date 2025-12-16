# agents/column_type_detector.py
import pandas as pd
import numpy as np

class ColumnTypeDetector:
    def __init__(self, df):
        self.df = df
        self.col_types = {}

    def detect_types(self, sample_size=1000):
        n = len(self.df)
        sample = self.df if n <= sample_size else self.df.sample(sample_size, random_state=42)
        for col in self.df.columns:
            ser = sample[col].dropna().astype(str)
            num_like = ser.str.match(r'^[\s\-\$£€\d,\.kKmM]+$').sum()
            uniq_ratio = sample[col].nunique() / max(1, len(sample))
            if pd.api.types.is_datetime64_any_dtype(self.df[col]):
                self.col_types[col] = 'date'
            elif num_like >= max(1, int(0.6 * max(1, len(ser)))):
                self.col_types[col] = 'numeric'
            elif uniq_ratio < 0.05:
                self.col_types[col] = 'categorical'
            elif ser.str.contains('@').sum() > max(1, 0.1 * len(ser)):
                self.col_types[col] = 'email'
            else:
                self.col_types[col] = 'text'
        return self.col_types
