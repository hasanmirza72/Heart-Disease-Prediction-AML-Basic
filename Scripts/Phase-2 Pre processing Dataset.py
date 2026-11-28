"""
Phase 2 - Binary target and cleaning of impossible zero values.
Author: Mirza Muhammad Hasan Ali

Missing values are NOT filled here. Filling them on the full dataset would
leak test-set information, so imputation happens inside the model pipeline
(see common.py), fitted on training data only.
"""

import numpy as np
import pandas as pd

from common import RAW_FILE, CLEANED_FILE, FEATURES

df = pd.read_csv(RAW_FILE)

# 0 = no disease, 1 = any disease grade (1-4)
df['target'] = (df['target'] > 0).astype(int)

# Cholesterol or resting blood pressure of 0 is physically impossible: these are
# placeholders for "not measured". Left as 0, they act as a hidden hospital marker.
for col in ['chol', 'trestbps']:
    zeros = df[col] == 0
    print(f"{col} = 0 in {zeros.sum()} records: {df.loc[zeros, 'hospital'].value_counts().to_dict()}")
    df.loc[zeros, col] = np.nan

print(f"\nMissing values per feature:\n{df[FEATURES].isna().sum()}")
print(f"\nMissing values per hospital (%):\n"
      f"{df.groupby('hospital')[FEATURES].apply(lambda g: g.isna().mean() * 100).round(0)}")
print(f"\nPatients per hospital and target:\n{pd.crosstab(df['hospital'], df['target'])}")

df.to_csv(CLEANED_FILE, index=False)
print(f"\nSaved: {CLEANED_FILE.name}")P