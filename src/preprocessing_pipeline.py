import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import OneHotEncoder


BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / 'data'
FILE_NAME = 'Telco-Customer-Churn.csv'

def load_and_clean_data(path: Path, filename: str) -> pd.DataFrame:
    """
    Loads the Telco Customer Churn dataset, cleans it, and performs feature engineering.

    Args:
        path (Path): The directory path where the data file is located.
        filename (str): The name of the CSV file to load.

    Returns:
        pd.DataFrame: The cleaned and processed DataFrame.
    """
    print(f'Loading data from {path}/{filename}')
    data = pd.read_csv(f'{path}/{filename}', low_memory=False)

    # Check for duplicates while unique customerID is still present
    print(f'Number of duplicates: {data.duplicated().sum()}')

    data = data.drop(columns=['customerID'])
    
    # Map target feature to binary value and SeniorCitizen to categorical for consistency
    data['SeniorCitizen'] = data['SeniorCitizen'].map({0: 'No', 1: 'Yes'})
    data['Churn'] = data['Churn'].map({'No': 0, 'Yes': 1})

    data['Cohort'] = pd.cut(data['tenure'], bins=[0, 12, 24, 36, 48, 60, 72], labels=['0-12', '12-24', '24-36', '36-48', '48-60', '60-72'])
    
    service_cols = ['MultipleLines', 'OnlineSecurity', 'OnlineBackup', 'TechSupport', 'StreamingTV', 'StreamingMovies']
    data['ServiceDensity'] = (data[service_cols] == 'Yes').sum(axis=1)

    # Values in TotalCharges are space-separated strings for missing values
    missing_idx = data[data['TotalCharges'] == ' '].index

    # Missing values in TotalCharges are for customers who have not yet payed for their first month
    data.loc[missing_idx, 'TotalCharges'] = 0

    data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')

    print(f'Data Shape: {data.shape[0]} rows and {data.shape[1]} columns')
    print(f'Number of missing values: {data.isnull().sum().sum()}')

    return data

def encode_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Performs one-hot encoding on categorical features.

    Args:
        data (pd.DataFrame): The DataFrame containing features to encode.

    Returns:
        pd.DataFrame: The DataFrame with categorical features one-hot encoded.
    """
    df = data.copy()

    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    encoder = OneHotEncoder(sparse_output=False)
    
    ohe_df = pd.DataFrame(encoder.fit_transform(df[cat_cols]), columns=encoder.get_feature_names_out(cat_cols))

    df = df.drop(cat_cols, axis=1)
    df = pd.concat([df, ohe_df], axis=1)

    return df


def main():
    """
    Main execution pipeline for loading, cleaning, and encoding the data.
    """
    data = load_and_clean_data(DATA_DIR, FILE_NAME)

    data = encode_features(data)

    data.to_csv(DATA_DIR / 'Telco-Customer-Churn-Preprocessed.csv', index=False)

    return data

if __name__ == '__main__':
    data_preprocessed = main()
    print(data_preprocessed.head(10))


    
