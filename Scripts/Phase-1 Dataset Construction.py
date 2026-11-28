"""
Phase 1 - Combine the four hospital files into one dataset.
Author: Mirza Muhammad Hasan Ali
"""

import pandas as pd

from common import DATA_DIR, RAW_FILE, COLUMNS

FILES = {
    'Cleveland': 'processed.cleveland.data',
    'Hungary': 'processed.hungarian.data',
    'Switzerland': 'processed.switzerland.data',
    'VA_Long_Beach': 'processed.va.data',
}

frames = []
for hospital, filename in FILES.items():
    # The raw files have no header and use '?' for missing values
    df = pd.read_csv(DATA_DIR / filename, names=COLUMNS, na_values='?')
    df['hospital'] = hospital  # kept for analysis, never used as a model input
    frames.append(df)
    print(f"Loaded {hospital}: {len(df)} patients")

heart_df = pd.concat(frames, ignore_index=True)

print(f"\nTotal patients: {len(heart_df)}")
print(f"Missing values per column:\n{heart_df.isna().sum()}")

heart_df.to_csv(RAW_FILE, index=False)
print(f"\nSaved: {RAW_FILE.name}")