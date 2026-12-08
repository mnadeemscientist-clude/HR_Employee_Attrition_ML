# HR Employee Attrition — Machine Learning Model Comparison & Optimization

<p align="center">
  <b>A supervised machine learning project for predicting employee attrition and identifying factors associated with employee turnover.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/ML-Classification-0A7EA4" alt="Machine Learning">
  <img src="https://img.shields.io/badge/Scikit--learn-Models-orange?logo=scikitlearn" alt="Scikit-learn">
  <img src="https://img.shields.io/badge/Status-Completed-success" alt="Status">
</p>

## 1. Project Overview

Employee attrition is an important HR challenge. This project uses historical employee data to build and compare supervised machine learning classification models that predict whether an employee has left the organization.

The notebook follows a complete workflow: data understanding, preprocessing, model training, evaluation, cross-validation, hyperparameter tuning, feature importance, and final model comparison.

**Main objective:** identify a strong classification model for the target variable `left` and explore which employee-related features contribute most to the model's predictions.

## 2. Dataset Information

- **Dataset:** HR Analytics (`HR_comma_sep.csv`)
- **Source:** [Kaggle — HR Analytics Dataset](https://www.kaggle.com/datasets/giripujar/hr-analytics)
- **Original size:** 14,999 rows and 10 columns
- **After duplicate removal:** 11,991 rows
- **Target column:** `left`
  - `0` = Employee stayed
  - `1` = Employee left

### Features

| Feature | Description |
|---|---|
| `satisfaction_level` | Employee satisfaction level |
| `last_evaluation` | Last performance evaluation score |
| `number_project` | Number of projects |
| `average_montly_hours` | Average monthly working hours |
| `time_spend_company` | Years spent at the company |
| `Work_accident` | Whether the employee experienced a work accident |
| `promotion_last_5years` | Whether the employee was promoted in the last five years |
| `Department` | Employee department |
| `salary` | Salary category |

The target column is `left`. The original dataset contains 10 columns in total: nine input features and one target.

## 3. Project Workflow

The notebook is organized into the following stages:

1. **Data Understanding** — load the dataset, inspect columns, identify features and target.
2. **Data Preprocessing** — check missing values and duplicates, encode categorical variables, and scale features.
3. **Train-Test Split** — use an 80/20 stratified split with `random_state=42`.
4. **Model Building** — train and compare classification algorithms.
5. **KNN Distance Metrics** — compare Euclidean, Manhattan, and Minkowski distances.
6. **Ensemble Learning** — evaluate Random Forest, Gradient Boosting, and AdaBoost.
7. **Model Evaluation** — compare accuracy, precision, recall, F1-score, and confusion matrix.
8. **Cross Validation** — apply stratified 5-fold cross-validation to selected models.
9. **Hyperparameter Tuning** — optimize Random Forest using `GridSearchCV`.
10. **Feature Selection & Final Comparison** — inspect feature importance and test a top-five-feature model.
11. **Conclusion & HR Recommendations** — summarize model findings and possible retention actions.

## 4. Machine Learning Models

The notebook evaluates these seven classifiers:

- Logistic Regression
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- Gaussian Naive Bayes
- Gradient Boosting

AdaBoost is also evaluated in the ensemble-learning section. KNN is additionally tested with three distance metrics: Euclidean, Manhattan, and Minkowski.

## 5. Data Preprocessing

The notebook performs the following preprocessing steps:

- Checked the dataset for missing values. No missing values were reported.
- Detected and removed **3,008 duplicate rows**, leaving **11,991 rows**.
- Encoded salary categories using ordinal mapping: low = 0, medium = 1, high = 2.
- Applied one-hot encoding to the `Department` column.
- Used `StandardScaler` for scaled-feature models.
- Split the data into 80% training and 20% testing sets using stratification.
- Fitted the scaler on the training data before transforming the test data to help prevent data leakage.

After encoding, the dataset contained 18 columns: 17 input features and the target.

## 6. Model Performance

The following results are taken from the notebook's test-set evaluation output.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| **Random Forest** | **98.58%** | **98.92%** | 92.46% | **95.58%** |
| Gradient Boosting | 98.00% | 94.87% | 92.96% | 93.91% |
| Decision Tree | 96.79% | 88.49% | 92.71% | 90.55% |
| SVM | 95.96% | 87.34% | 88.44% | 87.89% |
| KNN | 95.12% | 82.60% | 89.45% | 85.89% |
| Gaussian Naive Bayes | 84.20% | 51.73% | 71.36% | 59.98% |
| Logistic Regression | 83.41% | 50.00% | 19.10% | 27.64% |

**Best baseline model:** Random Forest achieved the highest test accuracy (98.58%) and F1-score (0.9558) among the compared models.

> Note: Accuracy alone does not tell the full story. Precision, recall, and F1-score are also important, particularly because the target classes are not evenly distributed.

## 7. Cross-Validation

Stratified 5-fold cross-validation was applied to selected models.

| Model | Mean CV Accuracy | Standard Deviation |
|---|---:|---:|
| Random Forest | **98.37%** | 0.0018 |
| Gradient Boosting | 98.13% | 0.0027 |
| SVM | 95.44% | 0.0040 |
| KNN | 94.89% | 0.0049 |
| Logistic Regression | 83.04% | 0.0028 |

Random Forest achieved the highest mean cross-validation accuracy among the models shown in this comparison.

## 8. Hyperparameter Tuning

`GridSearchCV` with 3-fold cross-validation was used to tune the Random Forest classifier.

**Best parameters reported by the notebook:**

```python
{
    "max_depth": 15,
    "min_samples_split": 2,
    "n_estimators": 200
}
```

| Model Version | Test Accuracy |
|---|---:|
| Baseline Random Forest | 98.58% |
| Tuned Random Forest | 98.58% |

The tuned model retained the same test accuracy as the baseline model in this run.

## 9. Feature Importance

The top five features identified by the tuned Random Forest were:

| Feature | Importance |
|---|---:|
| `satisfaction_level` | 0.3399 |
| `number_project` | 0.1800 |
| `time_spend_company` | 0.1674 |
| `average_montly_hours` | 0.1509 |
| `last_evaluation` | 0.1278 |

The notebook also trained a Random Forest using only these five features.

| Feature Set | Test Accuracy |
|---|---:|
| All features | 98.58% |
| Top five features | 98.58% |

In this experiment, the top-five-feature model matched the accuracy obtained with all features. Feature importance indicates how the trained model used the variables; it does not prove that a feature causes an employee to leave.

## 10. Key Findings & HR Recommendations

### Key findings

- Random Forest was the strongest model in the notebook's reported test results.
- Employee satisfaction was the highest-ranked feature by Random Forest importance.
- Project count, company tenure, monthly working hours, and last evaluation were also among the top five features.
- The tuned Random Forest achieved the same test accuracy as the baseline model.

### Possible HR actions

- Monitor employee satisfaction through regular feedback and check-ins.
- Review workload and project allocation to identify possible overwork.
- Consider employee tenure and performance patterns when planning retention initiatives.
- Review promotion opportunities and employee development pathways.

These are practical recommendations suggested by the project findings, not causal conclusions established by the model.

## 11. Technologies & Libraries

- **Python** — programming language
- **Pandas** — data loading and manipulation
- **NumPy** — numerical operations
- **Matplotlib** — visualizations
- **Seaborn** — statistical plots and confusion matrix visualization
- **Scikit-learn** — preprocessing, classification, model evaluation, cross-validation, and hyperparameter tuning
- **Jupyter Notebook / Google Colab** — interactive development environment

## 12. How to Run the Project

### Step 1 — Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
cd YOUR-REPOSITORY
```

Replace the example repository URL with your actual GitHub repository URL.

### Step 2 — Install the required libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### Step 3 — Download the dataset

Download `HR_comma_sep.csv` from the [Kaggle dataset page](https://www.kaggle.com/datasets/giripujar/hr-analytics) and place it in the project folder (or update the notebook's dataset path).

### Step 4 — Open the notebook

```bash
jupyter notebook
```

Open `HR_Employee_Attrition_Model_compparison.ipynb` and run the cells in order.

**Important:** Update the CSV path in the notebook to match the location on your computer. The uploaded notebook currently contains a local Windows file path, which will not work on another computer without being changed.

## 13. Repository Structure

A recommended repository structure is:

```text
HR-Employee-Attrition/
│
├── README.md
├── HR_Employee_Attrition_Model_compparison.ipynb
├── HR_comma_sep.csv
└── requirements.txt
```

If you do not want to publish the dataset file, you can leave it out of the repository and provide the Kaggle download link instead.

## 14. Conclusion

This project demonstrates an end-to-end employee attrition classification workflow, from data preprocessing to model comparison and optimization. Among the evaluated models, Random Forest achieved the best reported test performance with **98.58% accuracy** and a **0.9558 F1-score**. The tuned model maintained the same test accuracy, while the top five selected features also achieved 98.58% accuracy in the notebook's experiment.

The results show how machine learning can support HR analysis by identifying employee groups and patterns that may deserve further attention. Predictions should be used as decision-support information and not as the sole basis for employment decisions.

---

## Author

**Muhammad Nadeem**  
BS Statistics with Data Science  
Focus: Data Science, Machine Learning & Predictive Modeling

- **Portfolio:** [nadeem.devsil.com](https://nadeem.devsil.com)
- **GitHub:** [mnadeemscientist-clude](https://github.com/mnadeemscientist-clude)
- **Kaggle:** [mrdemii](https://www.kaggle.com/mrdemii)
- **LinkedIn:** [muhammad-nadeem-046692424](https://www.linkedin.com/in/muhammad-nadeem-046692424/)

---

*Thank you for taking the time to review this project.*