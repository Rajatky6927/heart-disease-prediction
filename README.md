# ❤️ Heart Disease Prediction Using Machine Learning

## 📌 Project Overview

This project uses Machine Learning to predict the presence and severity of heart disease using the UCI Heart Disease Dataset.

It implements and compares 22 different Machine Learning algorithms to identify effective models for heart disease classification.

The project supports:
- **Binary Classification:** Heart Disease / No Heart Disease.
- **Multiclass Classification:** Disease severity levels from 0 to 4.

## 🎯 Objectives

- Analyze patient medical data.
- Perform data preprocessing and exploratory data analysis.
- Train multiple Machine Learning classification models.
- Compare model performance.
- Predict heart disease presence and severity.
- Identify the best-performing models.

## 📊 Dataset Information

**Dataset:** UCI Heart Disease Dataset

- Records: 920
- Columns: 16
- Target Variable: `num`
- Features include:
  - Age
  - Sex
  - Chest Pain Type
  - Resting Blood Pressure
  - Cholesterol
  - Fasting Blood Sugar
  - Resting ECG
  - Maximum Heart Rate
  - Exercise-Induced Angina
  - ST Depression

**Target Classes:**
- 0 – No Heart Disease
- 1 – Disease Level 1
- 2 – Disease Level 2
- 3 – Disease Level 3
- 4 – Disease Level 4

For binary classification, classes 1–4 are combined into Disease Present (1).

## 🤖 Machine Learning Algorithms

This project compares 22 algorithms:

1. Dummy Classifier
2. Logistic Regression
3. Ridge Classifier
4. SGD Classifier
5. Perceptron
6. K-Nearest Neighbors (KNN)
7. Gaussian Naive Bayes
8. Linear SVM
9. RBF SVM
10. Decision Tree
11. Random Forest
12. Extra Trees
13. Bagging Classifier
14. AdaBoost
15. Gradient Boosting
16. HistGradientBoosting
17. Linear Discriminant Analysis
18. Nearest Centroid
19. XGBoost
20. LightGBM
21. CatBoost
22. RandomizedSearchCV Tuned Random Forest

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- XGBoost
- LightGBM
- CatBoost
- Jupyter Notebook
- Joblib

## ⚙️ Project Workflow

1. Data Collection
2. Data Exploration
3. Exploratory Data Analysis (EDA)
4. Data Preprocessing
5. Feature Engineering
6. Train-Test Splitting
7. Model Training
8. Model Evaluation
9. Model Comparison
10. Final Prediction Pipeline

## 📁 Project Structure

```text
Heart-Disease-Prediction/
│
├── data/
│   ├── heart_disease_uci.csv
│   └── processed/
│
├── notebooks/
│   ├── day1_data_exploration_IMPROVED.ipynb
│   ├── day2_eda_IMPROVED.ipynb
│   ├── day3_feature_engineering.ipynb
│   ├── day4_model_training.ipynb
│   ├── day5_evaluation.ipynb
│   └── day6_final_pipeline_IMPROVED.ipynb
│
├── outputs/
│   ├── models/
│   ├── reports/
│   └── visualizations/
│
├── scripts/
│   ├── main.py
│   └── utils.py
│
├── requirements.txt
├── environment.yml
├── README.md
└── ASMICORE_SUBMISSION_REPORT.md
```

## 🚀 Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/Rajatky6927/Heart-Disease-Prediction.git
```

### Step 2: Open Project Folder

```bash
cd Heart-Disease-Prediction
```

### Step 3: Create Conda Environment

```bash
conda env create -f environment.yml
```

### Step 4: Activate Environment

```bash
conda activate ml_1
```

### Step 5: Run the Project

```bash
python scripts/main.py
```

This runs both binary and multiclass prediction pipelines.

Alternatively, open the Jupyter notebooks and execute them in order from Day 1 to Day 6.

## 📈 Model Performance

The best-performing models reported by this project are:

| Classification | Best Model | F1 Score | ROC-AUC |
|---|---|---:|---:|
| Multiclass | HistGradientBoosting | 0.6096 | 0.8293 |
| Binary | Gaussian Naive Bayes | 0.8694 | 0.9174 |

Model selection is based on weighted F1 score on the held-out test set.

## 📊 Project Outputs

- Heart disease prediction results.
- Model comparison tables.
- Accuracy and performance evaluation.
- Confusion matrices and visualizations.
- Saved trained machine learning models.
- Binary and multiclass prediction pipelines.

## 🌐 Live Demo

**Coming Soon**

The project can be extended with a Streamlit web interface for interactive heart disease prediction.

## 👨‍💻 Author

**Rajat Yadav**

GitHub Profile: https://github.com/rajatky6927

Project Repository: https://github.com/Rajatky6927/Heart-Disease-Prediction

## ⚠️ Disclaimer

This project is developed for educational and research purposes only. Predictions should not be considered medical diagnoses or a substitute for professional medical advice.

## ⭐ Acknowledgement

Dataset: UCI Machine Learning Repository – Heart Disease Dataset.

Original project inspiration and implementation: https://github.com/azrafinam/ml_heart_disease_dataset_uci

