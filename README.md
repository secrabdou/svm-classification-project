# 🧬 Breast Cancer Classification using Support Vector Machines (SVM)

Predicting whether a tumor is **Malignant** or **Benign** using Scikit-Learn's Support Vector Classifier (`SVC`) trained on the UCI Breast Cancer Wisconsin (Diagnostic) Dataset.

---

## 📌 Project Overview
* **Objective:** Build an end-to-end Machine Learning pipeline to accurately classify cell nuclei features.
* **Dataset:** [Breast Cancer Wisconsin Dataset (Kaggle)](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data) (30 numerical features, 569 samples).
* **Model:** Support Vector Classifier with RBF Kernel (`SVC`).
* **Test Accuracy:** **97.37%** 🚀

---

## 🛠️ Key Pipeline Steps

1. **Data Preprocessing & Cleaning:**
   * Removed non-predictive identifiers (`id`, `Unnamed: 32`).
   * Mapped binary target variable: `Malignant (M) -> 1` and `Benign (B) -> 0`.
2. **Feature Scaling:**
   * Standardized features using `StandardScaler` to prevent larger scale features (e.g., `area_mean`) from dominating smaller scale measurements.
3. **Hyperparameter Tuning:**
   * Utilized `GridSearchCV` with 5-fold cross-validation across multiple combinations of parameters ($C$, $\gamma$, kernel).
   * **Optimal Parameters Found:** `kernel='rbf'`, `C=1`, `gamma='scale'`.

---

## 📊 Model Evaluation

### Confusion Matrix
![Confusion Matrix](confusion_matrix.png)

### Performance Breakdown
| Metric | Benign (0) | Malignant (1) | Overall |
| :--- | :---: | :---: | :---: |
| **Precision** | 0.97 | 0.98 | 0.97 |
| **Recall** | 0.99 | 0.95 | 0.97 |
| **F1-Score** | 0.98 | 0.96 | 0.97 |

---

## ⚙️ How to Run

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/your-username/svm-breast-cancer.git](https://github.com/your-username/svm-breast-cancer.git)
   cd svm-breast-cancer
