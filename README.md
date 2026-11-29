<h1 align="center">🫀 Predictive Modeling for Multi-Hospital Cardiac Diagnostics</h1>

<p align="center">
  <i>Predicting coronary artery disease from four hospitals' records, with a leak-free pipeline<br/>and an evaluation that goes beyond accuracy.</i>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/scikit--learn-Pipeline-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn"/>
  <img src="https://img.shields.io/badge/pandas-Data-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas"/>
  <img src="https://img.shields.io/badge/Domain-Bioinformatics-27ae60?style=for-the-badge" alt="Bioinformatics"/>
</p>

<p align="center">
  <b>Author:</b> Mirza Muhammad Hasan Ali &nbsp;·&nbsp; <b>University of Bologna</b><br/>
  <b>Course:</b> Applied Machine Learning (Basic) &nbsp;·&nbsp; <b>Instructors:</b> Prof. Daniele Bonacorsi &amp; Luca Clissa
</p>

---

## 📌 At a Glance

| | |
| --- | --- |
| 🏥 **Data** | 920 patients from 4 hospitals (UCI Heart Disease dataset) |
| 🧩 **Main challenges** | Missing values in about two-thirds of patients, impossible zero values, very different disease rates per hospital |
| 🔒 **Pipeline** | Imputation and scaling inside one scikit-learn `Pipeline`, fitted on training data only |
| 🏆 **Best overall balance** | **Random Forest**: MCC **0.669** on the held-out test set |
| 🩺 **Best for screening** | **SVM**: recall **90.2%** (misses 10 of 102 diseased patients) |
| 🔍 **Key insight** | Cholesterol looks important in the Random Forest's built-in ranking, but a permutation test shows it adds almost nothing |

---

## 🧭 Contents

1. [Getting Started](#-1-getting-started)
2. [Workflow Overview](#%EF%B8%8F-2-workflow-overview)
3. [Project Layout](#%EF%B8%8F-3-project-layout)
4. [Abstract](#-4-abstract)
5. [Dataset & Exploratory Analysis](#-5-dataset--exploratory-analysis)
6. [Preprocessing: A Leak-Free Pipeline](#%EF%B8%8F-6-preprocessing-a-leak-free-pipeline)
7. [Models & Tuned Hyperparameters](#-7-models--tuned-hyperparameters)
8. [Results](#-8-results)
9. [Feature Importance](#-9-feature-importance)
10. [Limitations](#%EF%B8%8F-10-limitations)
11. [Conclusion & Next Step](#-11-conclusion--next-step)
12. [Metric Definitions](#-12-metric-definitions)

---

## 🚀 1. Getting Started

```bash
git clone https://github.com/hasanmirza72/Heart-Disease-Prediction-AML-Basic.git
cd Heart-Disease-Prediction-AML-Basic
pip install -r requirements.txt
```

**📥 Data:** download the dataset from the [UCI Heart Disease Repository](https://archive.ics.uci.edu/dataset/45/heart+disease) and place these four files in the project folder:

`processed.cleveland.data` · `processed.hungarian.data` · `processed.switzerland.data` · `processed.va.data`

**▶️ Run the phases in order:**

```bash
python "Phase-1 Dataset Construction.py"
python "Phase-2 Pre processing Dataset.py"
python "Phase-3 Exploratory Data Analysis.py"
python "Phase-4 Model Training & Evaluation.py"
python "Phase-5 Global Optimization & Robustness Validation.py"
python "Phase-6 Presentation & Clinical Audit.py"
```

> [!NOTE]
> `common.py` is not run directly. It holds the file paths, the train/test split and the preprocessing pipeline shared by all phases, so every phase uses exactly the same ones.

---

## 🗺️ 2. Workflow Overview

```mermaid
flowchart LR
    A["🏥 Phase 1<br/>Combine 4 hospitals"] --> B["🧹 Phase 2<br/>Binary target +<br/>clean impossible zeros"]
    B --> C["📊 Phase 3<br/>Exploratory analysis"]
    B --> D["✂️ Stratified<br/>80/20 split"]
    D --> E["🧪 Phase 4<br/>Baseline models"]
    D --> F["🎛️ Phase 5<br/>Tuning with<br/>5-fold CV"]
    F --> G["🏁 Phase 6<br/>Final test-set<br/>evaluation"]
```

---

## 🏗️ 3. Project Layout

```text
Heart-Disease-Prediction-AML-Basic/
├── README.md
├── requirements.txt
├── Scripts/                                      # Folder for all Python code
│   ├── common.py                                 # Shared paths, split and preprocessing pipeline
│   ├── phase_1_dataset_construction.py           # Combines the four hospital files
│   ├── phase_2_preprocessing_dataset.py          # Binary target, cleans impossible zero values
│   ├── phase_3_exploratory_data_analysis.py      # Exploratory charts
│   ├── phase_4_model_training_evaluation.py      # Baseline models (default settings)
│   ├── phase_5_global_optimization.py            # Tuning with 5-fold cross-validation
│   └── phase_6_presentation_clinical_audit.py    # Final test-set evaluation
├── Data/                                         # Folder for all datasets
│   │   └── processed.*.data                      # (downloaded separately)
│   │   └── heart_disease_raw.csv                 # Phase 1 output: combined hospitals
│       └── heart_disease_cleaned.csv             # Phase 2 output: binary target, missing values handled
├── Visuals/                                                # all charts
├── Results/                                                # result tables and best_params.json
└── Report/                                                 # project report (PDF)
```

---

## 📝 4. Abstract

This project compares five classifiers (**Logistic Regression, K-Nearest Neighbors, Decision Tree, Random Forest** and an **RBF-kernel Support Vector Machine**) on 920 patients from four hospitals. All preprocessing (imputation and scaling) is fitted inside a scikit-learn `Pipeline` on training data only, so the test set never influences training and the diagnosis is never used to fill in missing values. Hyperparameters are tuned with stratified 5-fold cross-validation, and a held-out test set (20%) is used once for the final evaluation.

On the test set, the tuned **Random Forest** reaches the best MCC (**0.669**), and the **SVM** reaches the highest recall (**90.2%**, missing 10 of 102 diseased patients). In cross-validation the top four models are within 0.02 MCC of each other, so no single model is clearly best overall. The SVM's high recall, however, is consistent across both evaluations.

---

## 📊 5. Dataset & Exploratory Analysis

### 🏥 Four hospitals, four very different patient groups

| Hospital | Patients | Healthy | Diseased | Disease rate |
| --- | ---: | ---: | ---: | ---: |
| 🇺🇸 Cleveland Clinic Foundation (USA) | 303 | 164 | 139 | 45.9% |
| 🇭🇺 Hungarian Institute of Cardiology (Budapest) | 294 | 188 | 106 | 36.1% |
| 🇨🇭 University Hospitals Zurich and Basel (Switzerland) | 123 | 8 | 115 | **93.5%** |
| 🇺🇸 VA Medical Center (Long Beach, USA) | 200 | 51 | 149 | **74.5%** |
| **Total** | **920** | **411 (44.7%)** | **509 (55.3%)** | **55.3%** |

13 input features plus the diagnosis. Overall the classes are reasonably balanced, but individual hospitals are not.

![Figure 1 - Class distribution](Visuals/eda_class_distribution.png)
> **Figure 1.** Distribution of the binary diagnosis across all 920 patients.

> [!IMPORTANT]
> **Hospital ≠ input.** Switzerland and VA Long Beach are dominated by diseased patients. A model given the hospital name could simply learn "Switzerland → disease", so the hospital is **never used as a model input**.

![Figure 2 - Disease prevalence per hospital](Visuals/eda_hospital_comparison.png)
> **Figure 2.** Healthy and diseased patients per hospital.

### 🚩 An impossible value hiding in the data

The raw cholesterol distribution has a large spike at **0 mg/dl**. These zeros come only from Switzerland and VA Long Beach and mean "not measured".

> [!WARNING]
> **A hidden shortcut.** Because those two hospitals have mostly diseased patients, leaving the zeros in would let a model learn *"cholesterol = 0 → disease"*, a recording pattern rather than biology. The zeros are therefore converted to missing values (see Section 6).

![Figure 3 - Age and cholesterol distributions](Visuals/eda_clinical_distributions.png)
> **Figure 3.** Age (left) and raw cholesterol before cleaning (right) by diagnosis. The spike at 0 mg/dl is a recording artifact.

### 🔗 Correlations

Chest pain type (`cp`) and exercise-induced angina (`exang`) have the strongest positive correlation with disease; maximum heart rate (`thalach`) has the strongest negative one.

![Figure 4 - Correlation heatmap](Visuals/eda_correlation_heatmap.png)
> **Figure 4.** Pearson correlations between the 13 features and the diagnosis (computed on the cleaned data, ignoring missing values).

---

## ⚙️ 6. Preprocessing: A Leak-Free Pipeline

### 🎯 Target
The original severity grade (0–4) is converted to a binary target: **0 = no disease**, **1 = any grade of disease**.

### 🧹 Impossible values
Cholesterol = 0 mg/dl and resting blood pressure = 0 mmHg are converted to missing values, so they are imputed like other missing data.

### 🔒 Order of operations

```text
clean zeros → stratified 80/20 split → [ impute → scale → model ] fitted on training data only
                                        └────── one scikit-learn Pipeline ──────┘
```

```mermaid
flowchart LR
    subgraph TRAIN["Training data (736 patients)"]
        direction LR
        T1["KNN imputer<br/>(k = 5, no diagnosis)"] --> T2["Standard scaler"] --> T3["Model"]
    end
    subgraph TEST["Test data (184 patients)"]
        direction LR
        S1["Same fitted imputer"] --> S2["Same fitted scaler"] --> S3["Predictions"]
    end
    TRAIN -- "fitted steps reused,<br/>never refitted" --> TEST
```

| Step | What happens |
| --- | --- |
| ✂️ **Stratified split** | 736 training and 184 test patients, with the same disease ratio in both. |
| 🧩 **Imputation (KNN, k = 5)** | About two-thirds of patients have at least one missing value, mainly in `ca`, `thal`, `slope` and `fbs`, so dropping incomplete rows is not an option. Each missing value is filled with the average of the 5 most similar *training* patients. Similarity is measured on standardised features (otherwise cholesterol would dominate the distance), and the diagnosis is not used. Imputed categorical values are rounded to the nearest valid category. |
| 📏 **Scaling** | Features are standardised, $z = (x - \mu) / \sigma$, using the training data's mean and standard deviation. |
| 🔁 **Inside cross-validation** | The whole pipeline is refitted on each fold's training part, so the validation fold never influences imputation or scaling. |

> [!TIP]
> **Why this order matters.** Two common shortcuts are avoided deliberately. Imputing missing values on the full dataset *before* splitting would let test patients influence the training data. Including the diagnosis in the imputer's similarity calculation would fill missing values from patients with the same diagnosis, leaking the answer into the features. Both would make the scores look better than the model really is.

---

## 🧠 7. Models & Tuned Hyperparameters

Hyperparameters were selected by **stratified 5-fold cross-validation** on the training set, optimising the F1-score of the disease class.

| Model | Selected settings |
| --- | --- |
| 📈 Logistic Regression | C = 0.1 (strong L2 regularisation), solver = liblinear |
| 👥 K-Nearest Neighbors | k = 11, distance-weighted votes, Euclidean distance |
| 🌳 Decision Tree | Gini criterion, max depth = 5, min samples per split = 5 |
| 🌲 Random Forest | 300 trees, entropy criterion, max depth = 10 |
| ✳️ SVM | RBF kernel, C = 0.1 (soft margin), gamma = scale |

---

## 📈 8. Results

### 🔁 Cross-validation (training data, mean of 5 folds)

| Model | Accuracy | Recall | F1 | MCC |
| --- | ---: | ---: | ---: | ---: |
| 👥 K-Nearest Neighbors | 82.2% | 86.2% | 0.843 | **0.642** |
| 📈 Logistic Regression | 81.4% | 83.0% | 0.832 | 0.626 |
| 🌲 Random Forest | 81.3% | 85.2% | 0.834 | 0.624 |
| ✳️ SVM | 81.3% | **89.2%** | 0.842 | 0.623 |
| 🌳 Decision Tree | 76.5% | 80.1% | 0.790 | 0.529 |

### 🏁 Final test set (184 patients: 102 diseased, 82 healthy)

| Model | Accuracy | Recall | F1 | MCC | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 🌲 Random Forest | 83.7% | 88.2% | 0.857 | **0.669** | 64 | 18 | 12 | 90 |
| 📈 Logistic Regression | 82.1% | 86.3% | 0.842 | 0.636 | 63 | 19 | 14 | 88 |
| 👥 K-Nearest Neighbors | 81.0% | 87.3% | 0.836 | 0.614 | 60 | 22 | 13 | 89 |
| ✳️ SVM | 80.4% | **90.2%** | 0.836 | 0.606 | 56 | 26 | **10** | 92 |
| 🌳 Decision Tree | 79.3% | 87.3% | 0.824 | 0.581 | 57 | 25 | 13 | 89 |

![Figure 5 - Baseline models](Visuals/clinical_model_comparison.png)
> **Figure 5.** Baseline models with default settings on the test set.

![Figure 6 - Tuned models](Visuals/final_performance_comparison.png)
> **Figure 6.** Tuned models on the test set.

![Figure 7 - Confusion matrices](Visuals/final_confusion_matrix_portfolio.png)
> **Figure 7.** Confusion matrices of the five tuned models on the test set.

### 🧭 Which model for which goal?

| Goal | Model | Why |
| --- | --- | --- |
| ⚖️ Best overall balance | 🌲 Random Forest | Best test MCC (0.669): 12 missed patients, 18 false alarms |
| 🩺 Screening, where a missed patient is the costliest error | ✳️ SVM | Highest recall in both cross-validation (89.2%) and the test set (90.2%); fewest misses (10), at the cost of the most false alarms (26) |
| 🪶 Simple baseline | 📈 Logistic Regression | MCC 0.636, almost as good as the more complex models |

### 🔎 Reading the results

* **The top models are close.** In cross-validation, KNN, Logistic Regression, Random Forest and SVM are within 0.02 MCC of each other, and their order changes on the test set. With 184 test patients, differences of a few hundredths in MCC are within normal random variation. Only the Decision Tree is clearly weaker.
* **All models lean towards predicting disease.** Every model makes more false alarms than misses (e.g. Random Forest 18 vs 12).

> [!NOTE]
> **Per-hospital results.** `Results/final_results_by_hospital.csv` breaks the test results down by hospital. VA Long Beach has the lowest accuracy for every model (73–78%). Switzerland's numbers should be read with care: almost all of its patients are diseased, so a model that always predicts "disease" would already score about 96% there. Each hospital has only 28–64 test patients, so these per-site numbers are rough.

---

## 🩺 9. Feature Importance

Two methods are compared for the Random Forest:

* **Impurity-based importance** is computed during training. It is known to overrate continuous features with many distinct values.
* **Permutation importance** measures how much the test-set MCC drops when one feature's values are shuffled.

| Feature | Impurity-based | Permutation (MCC drop) |
| --- | ---: | ---: |
| 💢 Chest pain type (`cp`) | 0.115 | **0.133** |
| 📉 ST depression (`oldpeak`) | 0.097 | **0.110** |
| 🫀 Thallium stress test (`thal`) | 0.093 | 0.059 |
| 🏃 Exercise angina (`exang`) | 0.066 | 0.056 |
| 💓 Max heart rate (`thalach`) | **0.122** | 0.048 |
| 🩻 Major vessels (`ca`) | 0.111 | 0.015 |
| 🎂 Age | 0.106 | 0.015 |
| 🧈 Cholesterol (`chol`) | 0.098 | 0.005 |

![Figure 8 - Feature importance](Visuals/final_feature_importance.png)
> **Figure 8.** Random Forest feature importance: impurity-based (left) and permutation on the test set (right).

* By the more reliable permutation test, the strongest predictors are **chest pain type** and **ST depression**, followed by `thal`, exercise-induced angina and maximum heart rate. These are all established clinical indicators of ischaemia.
* **`ca`** drops sharply, which fits the fact that about two-thirds of its values had to be imputed.

> [!IMPORTANT]
> **Cholesterol is not what it seems.** It looks important in the impurity-based ranking (0.098) but contributes almost nothing in the permutation test (0.005). Its apparent importance is mostly a bias of the impurity method.

---

## ⚠️ 10. Limitations

| | Limitation |
| --- | --- |
| 🏥 | **Missing values depend on the hospital.** `ca` and `thal` were rarely recorded outside Cleveland, so even correct imputation can leave a hospital signal in the data. |
| 🔢 | **Small test set.** 184 patients give only a rough estimate; model rankings should not be over-interpreted. |
| 🏷️ | **Categorical features are used as numbers.** `cp`, `thal`, `restecg` and `slope` are treated as ordered numeric codes rather than one-hot encoded. |
| 🌍 | **No external validation.** All test patients come from the same four hospitals as the training data. |

---

## 🏆 11. Conclusion & Next Step

The project turns a messy, multi-site clinical dataset into a leak-free modelling pipeline. **Random Forest** gives the best overall balance on the test set, the **SVM** is the best choice when missing a diseased patient must be avoided, and a regularised **Logistic Regression** comes close to both. The most useful predictors are chest pain type and ST depression, while cholesterol, despite appearing important in the Random Forest's built-in ranking, adds little.

> [!TIP]
> **Next step: leave-one-hospital-out validation.** Train on three hospitals and test on the fourth, to see how well the models generalise to a hospital they have never seen.

---

## 📐 12. Metric Definitions

<details>
<summary><b>Click to expand the formulas</b></summary>

<br/>

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN} \qquad \text{Recall} = \frac{TP}{TP + FN} \qquad F_1 = \frac{2\,TP}{2\,TP + FP + FN}$$

$$\text{MCC} = \frac{TP \times TN - FP \times FN}{\sqrt{(TP + FP)(TP + FN)(TN + FP)(TN + FN)}}$$

| Term | Meaning |
| --- | --- |
| ✅ **TP** | Diseased patients correctly identified |
| ✅ **TN** | Healthy patients correctly identified |
| ⚠️ **FP** | Healthy patients wrongly flagged as diseased (false alarm) |
| 🚨 **FN** | Diseased patients missed, the most critical error in screening |

</details>

---

<p align="center"><sub>Coursework for <b>Applied Machine Learning (Basic)</b>, Master's in Bioinformatics, University of Bologna.</sub></p>
