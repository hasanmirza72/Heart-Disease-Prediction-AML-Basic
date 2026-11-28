"""
Phase 6 - Final evaluation of the tuned models on the test set.
Author: Mirza Muhammad Hasan Ali
"""

import json

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance
from sklearn.metrics import (confusion_matrix, accuracy_score, recall_score,
                             f1_score, matthews_corrcoef, make_scorer)

from common import (load_and_split, make_pipeline, FEATURES, RANDOM_STATE,
                    VISUALS_DIR, RESULTS_DIR)

X_train, X_test, y_train, y_test, _, hosp_test = load_and_split()

# Settings found in Phase 5
with open(RESULTS_DIR / 'best_params.json') as f:
    best_params = json.load(f)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "K-Nearest Neighbors": KNeighborsClassifier(),
    "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE),
    "SVM": SVC(random_state=RANDOM_STATE),
}

results, per_site, cms, pipelines = [], [], {}, {}
for name, model in models.items():
    pipe = make_pipeline(model).set_params(**best_params[name])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    pipelines[name] = pipe

    cms[name] = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cms[name].ravel()
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
        "MCC": matthews_corrcoef(y_test, y_pred),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    })

    # Does performance hold up at every hospital, or only on average?
    for site in sorted(hosp_test.unique()):
        m = (hosp_test == site).to_numpy()
        per_site.append({
            "Model": name, "Hospital": site, "n": int(m.sum()),
            "Accuracy": accuracy_score(y_test[m], y_pred[m]),
            "Recall": recall_score(y_test[m], y_pred[m], zero_division=float('nan')),
        })

performance = pd.DataFrame(results)
by_site = pd.DataFrame(per_site)
performance.to_csv(RESULTS_DIR / 'final_results.csv', index=False)
by_site.to_csv(RESULTS_DIR / 'final_results_by_hospital.csv', index=False)

# Chart 1: metrics
metrics = performance[["Model", "Accuracy", "Recall", "F1-Score", "MCC"]]
plt.figure(figsize=(14, 8))
sns.barplot(data=metrics.melt(id_vars="Model", var_name="Metric", value_name="Score"),
            x="Model", y="Score", hue="Metric", palette="viridis")
plt.title("Tuned Models: Test-Set Performance", fontsize=16)
plt.ylim(0, 1)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig(VISUALS_DIR / 'final_performance_comparison.png')

# Chart 2: confusion matrices
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()
for ax, (name, cm) in zip(axes, cms.items()):
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax,
                xticklabels=['Healthy', 'Diseased'], yticklabels=['Healthy', 'Diseased'])
    ax.set(title=name, xlabel='Predicted', ylabel='Actual')
axes[5].axis('off')
plt.suptitle('Confusion Matrices on the Test Set', fontsize=18)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig(VISUALS_DIR / 'final_confusion_matrix_portfolio.png')

# Chart 3: Random Forest feature importance.
# Impurity-based importance favours continuous features, so permutation
# importance on the test set is shown next to it as a check.
rf_pipe = pipelines["Random Forest"]
impurity = pd.DataFrame({'Feature': FEATURES,
                         'Importance': rf_pipe.named_steps['model'].feature_importances_})
perm = permutation_importance(rf_pipe, X_test, y_test, scoring=make_scorer(matthews_corrcoef),
                              n_repeats=20, random_state=RANDOM_STATE, n_jobs=-1)
permutation = pd.DataFrame({'Feature': FEATURES, 'MCC drop': perm.importances_mean})

fig, axes = plt.subplots(1, 2, figsize=(18, 8))
for ax, data, col, title in [(axes[0], impurity, 'Importance', 'Impurity-based (training)'),
                             (axes[1], permutation, 'MCC drop', 'Permutation (test set)')]:
    data = data.sort_values(col, ascending=False)
    sns.barplot(data=data, x=col, y='Feature', hue='Feature', palette='magma', legend=False, ax=ax)
    ax.set_title(title, fontsize=14)
plt.suptitle('Random Forest Feature Importance', fontsize=16)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig(VISUALS_DIR / 'final_feature_importance.png')

print(f"Test set: {len(y_test)} patients ({int(y_test.sum())} diseased)\n")
print(performance.sort_values("MCC", ascending=False).round(3).to_string(index=False))
print("\nPer hospital:")
print(by_site.round(3).to_string(index=False))
print("\nFeature importance:")
print(impurity.merge(permutation).sort_values('Importance', ascending=False).round(3).to_string(index=False))