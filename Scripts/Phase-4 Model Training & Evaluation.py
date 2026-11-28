"""
Phase 4 - Baseline models with default settings.
Author: Mirza Muhammad Hasan Ali
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, recall_score, f1_score, matthews_corrcoef

from common import load_and_split, make_pipeline, RANDOM_STATE, VISUALS_DIR, RESULTS_DIR

X_train, X_test, y_train, y_test, _, _ = load_and_split()

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "K-Nearest Neighbors": KNeighborsClassifier(),
    "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE),
    "SVM": SVC(random_state=RANDOM_STATE),
}

results = []
for name, model in models.items():
    pipe = make_pipeline(model)
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
        "MCC": matthews_corrcoef(y_test, y_pred),
    })

performance = pd.DataFrame(results)
performance.to_csv(RESULTS_DIR / 'baseline_results.csv', index=False)

plt.figure(figsize=(14, 8))
sns.barplot(data=performance.melt(id_vars="Model", var_name="Metric", value_name="Score"),
            x="Model", y="Score", hue="Metric", palette="viridis")
plt.title("Baseline Models (default settings)", fontsize=16)
plt.ylim(0, 1)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig(VISUALS_DIR / 'clinical_model_comparison.png')

print(performance.sort_values("MCC", ascending=False).round(3).to_string(index=False))