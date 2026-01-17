import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report

from preprocessing_pipeline import main as run_pipeline


BASE_DIR = Path(__file__).parent.parent
VIS_DIR = BASE_DIR / 'visualizations'
VIS_DIR.mkdir(parents=True, exist_ok=True)

class TelcoChurnModeler:
    """
    A class to handle data splitting, model training, evaluation, and visualization 
    for the Telco Customer Churn prediction project.
    """
    def __init__(self, data: pd.DataFrame) -> None:
        """
        Initializes the modeler with preprocessed data.

        Args:
            data (pd.DataFrame): The preprocessed DataFrame.
        """
        self.data = data
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.results = {}

    def split_data(self) -> tuple:
        """
        Splits the data into training and testing sets, and performs feature scaling.

        Returns:
            tuple: (X_train, X_test, y_train, y_test) scaled feature matrices and labels.
        """
        X = self.data.drop(columns=['Churn'])
        y = self.data['Churn']
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        scaler = StandardScaler()
        self.X_train = scaler.fit_transform(self.X_train)
        self.X_test = scaler.transform(self.X_test)

        return self.X_train, self.X_test, self.y_train, self.y_test

    def train_models(self) -> dict:
        """
        Trains Logistic Regression, XGBoost, and Random Forest models on the training data.
        Uses class weights to handle potential class imbalance.

        Returns:
            dict: A dictionary containing the trained models classification reports.
        """
        print(f'Training models...')
        # Calculate ratio of negative to positive samples for scale_pos_weight
        ratio = float(np.sum(self.y_train == 0) / np.sum(self.y_train == 1))

        self.models['LogisticRegression'] = LogisticRegression(C=1.0, penalty='l1', solver='liblinear',
                                                                class_weight='balanced', max_iter=1000,
                                                                random_state=42)

        self.models['XGBClassifier'] = XGBClassifier(n_estimators=3000, learning_rate=0.01, max_depth=1,
                                                        gamma=0, scale_pos_weight=ratio, random_state=42,
                                                        n_jobs=-1)
        self.models['RandomForestClassifier'] = RandomForestClassifier(n_estimators=3000, max_depth=12,
                                                                        class_weight='balanced', random_state=42,
                                                                        n_jobs=-1)
        for model in self.models:
            print(f'Training {model}...')
            self.models[model].fit(self.X_train, self.y_train)
            self.results[model] = classification_report(self.y_test, self.models[model].predict(self.X_test))
        
        return self.results

    def evaluate_models(self) -> None:
        """
        Prints the classification reports for all trained models.
        """
        print(f'Evaluating models...')
        for model in self.models:
            print(f'Model: {model}')
            print(self.results[model])

    def plot_feature_importance(self, model_name: str, model_type: str, top_n: int = 20) -> None:
        """
        Visualizes feature importance for both Tree models (RF, XGB) and a Linear model (Logistic Regression).

        Args:
            model_name (str): The name of the model in the self.models dictionary.
            model_type (str): Either 'tree' (for RF/XGB) or 'linear' (for Logistic Regression).
            top_n (int): Number of top features to display. Defaults to 20.
        """
        plt.figure(figsize=(12, 8))

        X = self.data.drop(columns=['Churn'])
        feature_names = X.columns

        if model_type == 'tree':
            importances = self.models[model_name].feature_importances_

            title = f'Top {top_n} Feature Importances for {model_name}'
            x_label = 'Relative Importance Score'
            y_label = 'Feature'

            df_imp = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
            df_imp = df_imp.sort_values(by='Importance', ascending=False).head(top_n)

            sns.barplot(x='Importance', y='Feature', data=df_imp, palette='viridis', hue='Feature', legend=False)
        
        elif model_type == 'linear':
            importances = self.models[model_name].coef_[0]

            title = f'Top {top_n} Feature Importances for {model_name}'
            x_label = 'Coefficient Value'
            y_label = 'Feature'

            df_imp = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
            df_imp = df_imp.sort_values(by='Importance', ascending=False).head(top_n)

            sns.barplot(x='Importance', y='Feature', data=df_imp, palette='viridis', hue='Feature', legend=False)

        plt.title(title, fontsize=16, fontweight='bold')
        plt.xlabel(x_label, fontsize=12)
        plt.ylabel(y_label, fontsize=12)
        plt.grid(axis='x', linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.savefig(VIS_DIR / f'{model_name}_feature_importance.png')

        
if __name__ == '__main__':

    data_preprocessed = run_pipeline()

    modeler = TelcoChurnModeler(data=data_preprocessed)

    modeler.split_data()

    modeler.train_models()
    
    modeler.evaluate_models()

    modeler.plot_feature_importance('RandomForestClassifier', 'tree')
    modeler.plot_feature_importance('XGBClassifier', 'tree')
    modeler.plot_feature_importance('LogisticRegression', 'linear')