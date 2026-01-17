# 📊 Telco Customer Churn Prediction

<div align="center">

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-green?logo=xgboost&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-blue?logo=pandas&logoColor=white)

**A comprehensive machine learning solution for predicting customer churn in the telecommunications industry**

</div>

---

## 📌 Project Overview

Customer churn is a critical business challenge in the telecommunications industry. This project develops a **predictive machine learning pipeline** that identifies customers at high risk of leaving, enabling targeted retention strategies. By leveraging **Logistic Regression**, **XGBoost**, and **Random Forest** classifiers with class-balanced techniques, the model achieves robust predictions even on imbalanced datasets.

### 🎯 Key Objectives

- **Data Preprocessing**: Clean, transform, and engineer features from raw customer data
- **Exploratory Analysis**: Uncover meaningful patterns and drivers of customer churn
- **Model Development**: Build and compare multiple classification models
- **Business Insights**: Generate actionable insights for customer retention

---

## 📁 Project Structure

```
Telco_Customer_Churn/
├── data/
│   ├── Telco-Customer-Churn.csv           # Raw dataset (7,043 customers)
│   └── Telco-Customer-Churn-Preprocessed.csv  # Processed dataset
├── notebooks/
│   └── exploratory_analysis.ipynb         # Comprehensive EDA notebook
├── src/
│   ├── preprocessing_pipeline.py          # Data preprocessing module
│   └── modeling.py                        # Model training and evaluation
├── visualizations/
│   ├── LogisticRegression_feature_importance.png
│   ├── RandomForestClassifier_feature_importance.png
│   └── XGBClassifier_feature_importance.png
└── README.md
```

---

## 📈 Dataset Description

The dataset contains **7,043 customer records** with **20 features** covering:

| Feature Category | Features |
|-----------------|----------|
| **Demographics** | Gender, Senior Citizen, Partner, Dependents |
| **Services** | Phone Service, Multiple Lines, Internet Service, Online Security, Online Backup, Device Protection, Tech Support, Streaming TV, Streaming Movies |
| **Account** | Tenure, Contract Type, Payment Method, Paperless Billing, Monthly Charges, Total Charges |
| **Target** | Churn (Binary: Yes/No) |

### Class Distribution

- **Non-Churned (0)**: ~73.5%
- **Churned (1)**: ~26.5%

> ⚠️ **Class Imbalance**: The dataset exhibits class imbalance, addressed through class-weighted models and `scale_pos_weight` in XGBoost.

---

## 🔧 Data Preprocessing Pipeline

The preprocessing pipeline (`src/preprocessing_pipeline.py`) performs:

### 1. Data Loading & Cleaning

```python
def load_and_clean_data(path: Path, filename: str) -> pd.DataFrame:
    """
    Loads the Telco Customer Churn dataset, cleans it, and performs feature engineering.
    """
```

- Removes duplicate records and customer ID column
- Converts `SeniorCitizen` from binary (0/1) to categorical (Yes/No)
- Handles missing values in `TotalCharges` (space-separated strings)
- Binary encodes the target variable `Churn`

### 2. Feature Engineering

```python
# Customer tenure cohorts for segmentation analysis
data['Cohort'] = pd.cut(data['tenure'], bins=[0, 12, 24, 36, 48, 60, 72], 
                        labels=['0-12', '12-24', '24-36', '36-48', '48-60', '60-72'])

# Service density metric (number of active services)
service_cols = ['MultipleLines', 'OnlineSecurity', 'OnlineBackup', 'TechSupport', 
                'StreamingTV', 'StreamingMovies']
data['ServiceDensity'] = (data[service_cols] == 'Yes').sum(axis=1)
```

### 3. Categorical Encoding

```python
def encode_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Performs one-hot encoding on categorical features using sklearn's OneHotEncoder.
    """
```

---

## 🔬 Exploratory Data Analysis

The EDA notebook (`notebooks/exploratory_analysis.ipynb`) covers:

### 1. Missing Data Analysis

- Only **11 missing values** found in `TotalCharges` (0.16%)
- Missing values correspond to new customers with **tenure = 0**
- Strategy: Handle appropriately during preprocessing

### 2. Target Variable Distribution

- Confirmed **class imbalance** (~27% churn rate)
- Prioritized minority class detection in model selection

### 3. Key Feature Insights

| Feature | Observation |
|---------|-------------|
| **Tenure** | Lower tenure strongly correlates with higher churn risk |
| **Contract Type** | Month-to-month contracts show highest churn rates |
| **Internet Service** | Fiber optic customers churn more than DSL |
| **Payment Method** | Electronic check users have elevated churn risk |
| **Monthly Charges** | Higher charges correlate with increased churn |

---

## 🤖 Machine Learning Models

The modeling module (`src/modeling.py`) implements a `TelcoChurnModeler` class:

### Models Implemented

| Model | Configuration | Class Balancing |
|-------|---------------|-----------------|
| **Logistic Regression** | L1 penalty, C=1.0, liblinear solver | `class_weight='balanced'` |
| **XGBoost Classifier** | 3000 estimators, lr=0.01, max_depth=1 | `scale_pos_weight=ratio` |
| **Random Forest** | 3000 estimators, max_depth=12 | `class_weight='balanced'` |

### Pipeline Steps

```python
class TelcoChurnModeler:
    def split_data(self) -> tuple:
        """Splits data into train/test sets with StandardScaler normalization."""
        
    def train_models(self) -> dict:
        """Trains all models with class imbalance handling."""
        
    def evaluate_models(self) -> None:
        """Prints classification reports for all trained models."""
        
    def plot_feature_importance(self, model_name: str, model_type: str, top_n: int = 20):
        """Visualizes feature importances for tree/linear models."""
```

### Data Split

- **Train**: 80%
- **Test**: 20%
- **Random State**: 42 (reproducibility)

---

## 📊 Feature Importance Visualizations

The project generates feature importance visualizations for model interpretability:

<table>
  <tr>
    <td><strong>Logistic Regression</strong></td>
    <td><strong>Random Forest</strong></td>
    <td><strong>XGBoost</strong></td>
  </tr>
  <tr>
    <td>Coefficient values show linear feature impact</td>
    <td>Tree-based relative importance scores</td>
    <td>Gradient boosting feature importance</td>
  </tr>
</table>

> 📁 Visualizations saved in `visualizations/` directory

---

## 🚀 Getting Started

### Prerequisites

```bash
Python >= 3.8
```

# Clone the repository

```
git clone <https://github.com/rekroOoO/Telco_Customer_Churn_Predictor.git>

cd Telco_Customer_Churn_Predictor
```

# Install dependencies

```python
pip install numpy pandas matplotlib seaborn scikit-learn xgboost
```

### Usage

```python
# Run the complete pipeline
python src/modeling.py

# This will:
# 1. Load and preprocess the data
# 2. Train all three models
# 3. Evaluate and print classification reports
# 4. Generate feature importance visualizations
```

---

## 🛠️ Technologies Used

| Category | Technologies |
|----------|-------------|
| **Language** | Python 3.x |
| **Data Processing** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Machine Learning** | Scikit-learn, XGBoost |
| **Analysis** | Jupyter Notebook |

---

## 📋 Key Learnings

1. **Class Imbalance Handling**: Implemented class-weighted loss functions and `scale_pos_weight` for XGBoost to address the 3:1 imbalance ratio

2. **Feature Engineering**: Created meaningful derived features like `ServiceDensity` and `Cohort` to enhance predictive power

3. **Model Comparison**: Evaluated multiple algorithms to understand trade-offs between interpretability (Logistic Regression) and performance (XGBoost/RandomForest)

4. **Pipeline Architecture**: Designed modular, reusable code with clear separation between preprocessing and modeling

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the [issues page](issues).

---

## 👤 Author

**Oleh Honcharenko**

- GitHub: [@rekroOoO](https://github.com/rekroOoO)
- LinkedIn: [Oleh Honcharenko](https://www.linkedin.com/in/oleh-honcharenko-1a921b2b3/)

---

<div align="center">

⭐ **Star this repository if you find it helpful!** ⭐

</div>
