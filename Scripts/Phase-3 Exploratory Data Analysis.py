"""
Phase 3 - Exploratory data analysis.
Author: Mirza Muhammad Hasan Ali
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from common import RAW_FILE, CLEANED_FILE, VISUALS_DIR

df = pd.read_csv(CLEANED_FILE)
raw = pd.read_csv(RAW_FILE)
raw['target'] = (raw['target'] > 0).astype(int)

sns.set_theme(style="whitegrid")

# 1. Class balance
plt.figure(figsize=(8, 6))
ax = sns.countplot(x='target', data=df, hue='target', palette='viridis', legend=False)
ax.bar_label(ax.containers[0])
ax.bar_label(ax.containers[1])
plt.title('Distribution of Heart Disease Presence', fontsize=15)
plt.xlabel('Diagnosis (0 = Healthy, 1 = Disease)')
plt.ylabel('Patient count')
plt.savefig(VISUALS_DIR / 'eda_class_distribution.png')

# 2. Correlations (pairwise, ignoring missing values)
plt.figure(figsize=(14, 10))
sns.heatmap(df.drop(columns=['hospital']).corr(), annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('Feature Correlation Heatmap', fontsize=16)
plt.savefig(VISUALS_DIR / 'eda_correlation_heatmap.png')

# 3. Age, and cholesterol BEFORE cleaning, to show the artificial spike at 0 mg/dl
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
sns.kdeplot(data=df, x='age', hue='target', fill=True, ax=axes[0], palette='magma')
axes[0].set_title('Age by Diagnosis', fontsize=14)
sns.kdeplot(data=raw, x='chol', hue='target', fill=True, ax=axes[1], palette='magma')
axes[1].set_title('Cholesterol (mg/dl) by Diagnosis - raw data', fontsize=14)
plt.savefig(VISUALS_DIR / 'eda_clinical_distributions.png')

# 4. Disease prevalence per hospital
plt.figure(figsize=(10, 6))
sns.countplot(x='hospital', hue='target', data=df, palette='Set2')
plt.title('Disease Prevalence Across Hospitals', fontsize=15)
plt.xlabel('Hospital')
plt.ylabel('Patient count')
plt.legend(title='Target', labels=['Healthy', 'Diseased'])
plt.savefig(VISUALS_DIR / 'eda_hospital_comparison.png')

print(f"EDA charts saved to {VISUALS_DIR.name}/")