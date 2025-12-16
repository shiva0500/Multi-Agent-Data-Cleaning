# rag_rules.py
RULES = [
    # core rules
    ("For numeric columns with missing values, use median if skewed else mean", "missing", "core"),
    ("For text columns with missing values, use mode or 'unknown'", "missing", "core"),
    ("For date columns with missing values, use forward-fill/backward-fill", "missing", "core"),
    ("Remove exact duplicates and merge near duplicates if similarity > 90%", "duplicate", "core"),
    ("Keep the most complete entry when merging duplicates", "duplicate", "core"),
    ("Age cannot be negative", "validation", "core"),
    ("Salary cannot be negative", "validation", "core"),
    ("Dates cannot be in the future", "validation", "core"),
    ("Standardize phone numbers to E.164 where possible", "format", "core"),
    ("Standardize currency to ISO 4217 code and numeric amount", "format", "core"),
    ("Normalize dates to ISO 8601 (YYYY-MM-DD)", "format", "core"),

    # finance
    ("For salary/cost columns, remove currency symbols, convert to numeric, and map to local currency column", "format", "finance"),
    ("For transaction amounts: treat negative values as refunds and keep, but flag if unexpectedly large", "validation", "finance"),
    ("When merging financial duplicates, prefer the record with latest reconciliation date", "duplicate", "finance"),
    ("For missing financial numeric values, use median by department/country if available", "missing", "finance"),

    # healthcare
    ("For patient age, if missing and date-of-birth present, compute from DOB", "missing", "healthcare"),
    ("Do not impute clinical measurement values without domain rules — flag for manual review", "validation", "healthcare"),
    ("Anonymize or mask PII (emails, phone) unless permitted", "format", "healthcare"),
    ("For missing categorical diagnosis codes, set to 'UNKNOWN' and flag for manual review", "missing", "healthcare"),

    # ecommerce
    ("For price fields, remove currency symbols, convert to numeric, and create PriceCurrency + PriceAmount columns", "format", "ecommerce"),
    ("For product titles, strip HTML, decode entities and normalize whitespace", "format", "ecommerce"),
    ("If SKU duplicates exist, keep product with more complete metadata and latest update timestamp", "duplicate", "ecommerce"),
    ("For missing stock count, impute 0 only if 'discontinued' flag is present else flag for inventory check", "missing", "ecommerce"),
]
