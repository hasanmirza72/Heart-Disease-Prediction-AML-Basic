"""
Phase 5 - Hyperparameter tuning with stratified 5-fold cross-validation.
Author: Mirza Muhammad Hasan Ali

Only the training set is used here. The test set is used once, in Phase 6.
"""

import json

import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import make_scorer, matthews_corrcoef

from common import load_and_split, make_pipeline, RANDOM_STATE, RESULTS_DIR

X_train, _, y_train, _, _, _ = load_and_split()

# 'model__' refers to the model step inside the pipeline
grids = {
    "Logistic Regression": (LogisticRegression(max_iter=1000), {
        'model__C': [0.1, 1, 10, 100],          # smaller C = stronger regularisation
        'model__solver': ['liblinear', 'lbfgs'],
    }),
    "K-Nearest Neighbors": (KNeighborsClassifier(), {
        'model__n_neighbors': [3, 5, 11, 19],
        'model__weights': ['uniform', 'distance'],
        'model__metric': ['euclidean', 'manhattan'],
    }),
    "Decision Tree": (DecisionTreeClassifier(random_state=RANDOM_STATE), {
        'model__criterion': ['gini', 'entropy'],
        'model__max_depth': [None, 5, 10, 20],   # limits overfitting
        'model__min_samples_split': [2, 5, 10],
    }),
    "Random Forest": (RandomForestClassifier(random_state=RANDOM_STATE), {
        'model__n_estimators': [100, 300],
        'model__max_depth': [None, 10, 20],
        'model__criterion': ['gini', 'entropy'],
    }),
    "SVM": (SVC(random_state=RANDOM_STATE), {
        'model__C': [0.1, 1, 10],                # smaller C = softer margin
        'model__kernel': ['rbf', 'poly'],
        'model__gamma': ['scale', 'auto'],
    }),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scoring = {'f1': 'f1', 'recall': 'recall', 'accuracy': 'accuracy',
           'mcc': make_scorer(matthews_corrcoef)}

rows, best_params = [], {}
for name, (model, params) in grids.items():
    print(f"Tuning {name}...")
    # The whole pipeline is tuned, so imputation and scaling are refitted in every fold
    search = GridSearchCV(make_pipeline(model), params, cv=cv,
                          scoring=scoring, refit='f1', n_jobs=-1)
    search.fit(X_train, y_train)

    i, res = search.best_index_, search.cv_results_
    rows.append({
        "Model": name,
        "CV Accuracy": res['mean_test_accuracy'][i],
        "CV Recall": res['mean_test_recall'][i],
        "CV F1": res['mean_test_f1'][i],
        "CV MCC": res['mean_test_mcc'][i],
    })
    best_params[name] = search.best_params_

cv_results = pd.DataFrame(rows)
cv_results.to_csv(RESULTS_DIR / 'cv_results.csv', index=False)
with open(RESULTS_DIR / 'best_params.json', 'w') as f:
    json.dump(best_params, f, indent=2)

print("\nCross-validation results (mean of 5 folds):")
print(cv_results.sort_values("CV MCC", ascending=False).round(3).to_string(index=False))
print("\nBest parameters:")
for name, p in best_params.items():
    print(f"- {name}: {p}")