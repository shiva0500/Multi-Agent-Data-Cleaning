# utils/normalizers.py
import re
import numpy as np
import pandas as pd
from dateutil import parser

def canonical_str(s:pd.Series) -> pd.Series:
    s = s.fillna("").astype(str)
    s = s.str.strip().str.replace(r'\s+',' ', regex=True).str.lower()
    s = s.replace('', pd.NA)
    return s

def parse_numeric_series(s:pd.Series) -> pd.Series:
    s2 = s.fillna('').astype(str)
    s2 = s2.str.replace(r'[^\d\.\-kKmM]', '', regex=True)
    def conv(x):
        x = x.strip()
        if x=='' or x.lower() in ['na','n/a','none','nan']:
            return np.nan
        try:
            if x.lower().endswith('k'):
                return float(x[:-1]) * 1_000
            if x.lower().endswith('m'):
                return float(x[:-1]) * 1_000_000
            return float(x)
        except:
            return np.nan
    return s2.map(conv).astype('float64')

_email_re = re.compile(r"(^[^@\s]+@[^@\s]+\.[^@\s]+$)")
def fix_email(s:pd.Series) -> pd.Series:
    s2 = s.fillna('').astype(str).str.strip()
    s2 = s2.str.replace(r'\s+','', regex=True).str.replace(r'@@+','@',regex=True)
    def _fix(e):
        if e=='' or e.lower() in ['nan','none','n/a']:
            return pd.NA
        if _email_re.match(e):
            return e.lower()
        if '@' not in e and re.match(r'^[\w\.\-]+$', e):
            return (e + "@example.com").lower()
        return pd.NA
    return s2.map(_fix)

def parse_dates(s:pd.Series) -> pd.Series:
    def _p(x):
        try:
            if x is None or str(x).strip()=='' or str(x).lower() in ['nan','none','n/a','unknown']:
                return pd.NaT
            return pd.to_datetime(x, dayfirst=False, errors='coerce')
        except:
            try:
                return parser.parse(x, fuzzy=True)
            except:
                return pd.NaT
    return s.map(_p)

def normalize_phone(s:pd.Series) -> pd.Series:
    s2 = s.fillna('').astype(str).str.strip()
    s2 = s2.str.replace(r'[^\d\+]', '', regex=True)
    s2 = s2.replace('', pd.NA)
    return s2

def normalize_department(s:pd.Series) -> pd.Series:
    s2 = canonical_str(s)
    s2 = s2.fillna('')
    s2 = s2.str.replace(r'(^hr$|human resources|human-resources)', 'hr', regex=True)
    s2 = s2.str.replace(r'finan?ce|fnance|finance', 'finance', regex=True)
    s2 = s2.str.replace(r'it|information technology', 'it', regex=True)
    s2 = s2.replace('', pd.NA)
    return s2
