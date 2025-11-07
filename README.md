# Income Classification using the UCI Adult Census Dataset

## 📘 Project Overview
This project aims to predict whether an adult’s annual income exceeds **$50K** using demographic and employment-related features from the **UCI Adult (Census Income)** dataset.  
Through an end-to-end machine learning workflow — including **data preprocessing, feature engineering, model building, hyperparameter tuning, and evaluation** — we identify the most influential socio-economic factors affecting income levels.

---

## 📊 Dataset Description
**Source:** [UCI Machine Learning Repository — Adult Dataset](https://archive.ics.uci.edu/ml/datasets/adult)

- **Rows:** 32,561  
- **Columns:** 15 (14 features + 1 target)
- **Target Variable:** `income` → (`<=50K`, `>50K`)

### Features:
- **Demographic:** age, sex, race, marital-status, relationship, native-country  
- **Education & Work:** education, education-num, occupation, workclass  
- **Financial:** capital-gain, capital-loss, hours-per-week  

---

## 🧹 Data Preprocessing
- **Handled Missing Values:** Mode imputation for `workclass`, `occupation`, and `native-country`.  
- **Outlier Treatment:** Applied IQR-based capping for continuous variables (`capital-gain`, `capital-loss`, `hours-per-week`).  
- **Encoding:**
  - Ordinal encoding for `education` (based on qualification level).
  - One-hot encoding for nominal categorical features.
- **Rare Category Handling:** Grouped low-frequency countries (<100 occurrences) under `"Other"`.  
- **Feature Scaling:** Applied standard scaling for numerical columns.

---

## 🔍 Exploratory Data Analysis (EDA)
- Individuals with **higher education**, **longer working hours**, and **capital gains** are more likely to earn `>50K`.  
- **Marital status** and **relationship** show the strongest associations with income — particularly `Married-civ-spouse`.  
- **Correlation analysis** shows moderate relationships between income-related numerical variables (`capital-gain`, `education-num`, `hours-per-week`).

---

## ⚙️ Model Development
The task was framed as a **binary classification problem**.

### Models Implemented:
1. Logistic Regression  
2. Decision Tree  
3. Random Forest  
4. Gradient Boosting  
5. XGBoost  
6. Support Vector Machine (SVM)

### Validation Approach:
- **Stratified K-Fold Cross-Validation (k=5)** for balanced evaluation.  
- **RandomizedSearchCV** for hyperparameter optimization (to improve efficiency and avoid long training times).

---

## 🎯 Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score |
|:------|:----------:|:-----------:|:---------:|:---------:|
| XGBoost | 0.8756 | 0.7845 | 0.6665 | 0.7207 |
| Gradient Boosting | 0.8736 | 0.7757 | 0.6684 | 0.7181 |
| Random Forest | 0.8690 | 0.7795 | 0.6358 | 0.7004 |
| Decision Tree | 0.8589 | 0.8019 | 0.5497 | 0.6523 |
| Logistic Regression | 0.8531 | 0.7400 | 0.6008 | 0.6631 |
| SVM | 0.7593 | 0.0000 | 0.0000 | 0.0000 |

**XGBoost** achieved the **highest accuracy and F1-score**, demonstrating the strongest generalization performance after fine-tuning.

---

## 📈 Model Evaluation & Insights

### Confusion Matrix — XGBoost (Tuned)
![Confusion Matrix](images/confusion_matrix.png)
- The model correctly classifies most samples for both income groups.  
- Slightly higher misclassification in the `>50K` class, likely due to dataset imbalance.  

### ROC–AUC Curve — XGBoost (Tuned)
![ROC curve](images/roc_curve.png)
- **AUC ≈ 0.93**, showing excellent discrimination between income classes.  
- The curve rises steeply toward the top-left corner, confirming high sensitivity and specificity.

### Feature Importance — XGBoost
![feature importance](images/feat_imp.png)

Top predictors influencing income:
1. Marital-status (especially Married-civ-spouse)  
2. Education-num  
3. Capital-gain  
4. Hours-per-week  
5. Occupation  

These features highlight the socio-economic and behavioral factors that most impact income level.

---

## 🧩 Key Takeaways
- **Ensemble methods** (XGBoost, Gradient Boosting, Random Forest) outperform individual models, capturing non-linear relationships effectively.  
- **Cross-validation** ensures more robust and reliable model evaluation.  
- **Hyperparameter tuning** significantly improved accuracy and generalization.  
- Feature importance results aligned well with human intuition — reinforcing model interpretability.  

---

## 🧠 Conclusion
This project demonstrates a complete **supervised machine learning pipeline** — from raw census data to a fine-tuned, interpretable model.  
The final **XGBoost classifier** achieved:
- **Accuracy:** ~88%  
- **AUC:** ~0.93  

Overall, this analysis showcases how **education, marital status, work hours, and capital gains** play crucial roles in determining income levels.
