# Disease Prediction System
# A machine learning application for predicting diseases based on patient data

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

class DiseasePredictionSystem:
    def __init__(self, dataset_path):
        self.dataset_path = dataset_path
        self.data = None
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.models = {}

    def load_data(self):
        """Load dataset from CSV file"""
        try:
            self.data = pd.read_csv(self.dataset_path)
            print("Dataset loaded successfully!")
            print(f"Shape: {self.data.shape}")
            return True
        except Exception as e:
            print(f"Error loading dataset: {e}")
            return False

    def preprocess_data(self):
        """Handle missing values, outliers, and scaling"""
        # Check for missing values
        print("Missing values before preprocessing:")
        print(self.data.isnull().sum())

        # Fill missing values with median for numerical columns
        numerical_cols = self.data.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            if self.data[col].isnull().sum() > 0:
                self.data[col].fillna(self.data[col].median(), inplace=True)

        # Remove outliers using IQR method for key features
        def remove_outliers(df, column):
            Q1 = df[column].quantile(0.25)
            Q3 = df[column].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            return df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]

        # Apply outlier removal to numerical features (adjust as needed)
        key_features = ['Glucose', 'BloodPressure', 'BMI', 'Age']  # Adjust based on your dataset
        for feature in key_features:
            if feature in self.data.columns:
                self.data = remove_outliers(self.data, feature)

        print(f"Shape after outlier removal: {self.data.shape}")

        # Encode categorical variables if any
        categorical_cols = self.data.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            self.data = pd.get_dummies(self.data, columns=categorical_cols, drop_first=True)

        # Separate features and target
        # Assuming the last column is the target (Outcome)
        self.X = self.data.iloc[:, :-1]
        self.y = self.data.iloc[:, -1]

        # Scale the features
        self.X = pd.DataFrame(self.scaler.fit_transform(self.X), columns=self.X.columns)

        print("Data preprocessing completed!")

    def exploratory_data_analysis(self):
        """Perform EDA and create visualizations"""
        print("\n=== EXPLORATORY DATA ANALYSIS ===")

        # Dataset info
        print("Dataset Info:")
        print(self.data.info())

        # Summary statistics
        print("\nSummary Statistics:")
        print(self.data.describe())

        # Class distribution
        plt.figure(figsize=(8, 6))
        sns.countplot(x=self.y.name, data=self.data)
        plt.title('Class Distribution')
        plt.savefig('docs/class_distribution.png')
        plt.close()

        # Correlation heatmap
        plt.figure(figsize=(12, 8))
        correlation_matrix = self.data.corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f')
        plt.title('Correlation Heatmap')
        plt.savefig('docs/correlation_heatmap.png')
        plt.close()

        # Histograms for key features
        key_features = ['Glucose', 'BloodPressure', 'BMI', 'Age']
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        for i, feature in enumerate(key_features):
            if feature in self.data.columns:
                ax = axes[i//2, i%2]
                sns.histplot(self.data[feature], kde=True, ax=ax)
                ax.set_title(f'Distribution of {feature}')
        plt.tight_layout()
        plt.savefig('docs/feature_distributions.png')
        plt.close()

        # Boxplots for outlier detection
        plt.figure(figsize=(12, 6))
        self.data[key_features].boxplot()
        plt.title('Boxplots for Key Features')
        plt.savefig('docs/boxplots.png')
        plt.close()

        # Scatter plot for feature relationships
        if 'BMI' in self.data.columns and 'Glucose' in self.data.columns:
            plt.figure(figsize=(8, 6))
            sns.scatterplot(x='BMI', y='Glucose', hue=self.y.name, data=self.data)
            plt.title('BMI vs Glucose')
            plt.savefig('docs/bmi_glucose_scatter.png')
            plt.close()

    def train_models(self):
        """Train machine learning models"""
        print("\n=== MODEL TRAINING ===")

        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42, stratify=self.y
        )

        # Logistic Regression
        lr_model = LogisticRegression(random_state=42)
        lr_model.fit(self.X_train, self.y_train)
        self.models['Logistic Regression'] = lr_model

        # Decision Tree
        dt_model = DecisionTreeClassifier(random_state=42)
        dt_model.fit(self.X_train, self.y_train)
        self.models['Decision Tree'] = dt_model

        print("Models trained successfully!")

    def evaluate_models(self):
        """Evaluate model performance"""
        print("\n=== MODEL EVALUATION ===")

        for name, model in self.models.items():
            print(f"\n{name} Results:")
            y_pred = model.predict(self.X_test)

            # Accuracy
            accuracy = accuracy_score(self.y_test, y_pred)
            print(f"Accuracy: {accuracy:.4f}")

            # Confusion Matrix
            cm = confusion_matrix(self.y_test, y_pred)
            print("Confusion Matrix:")
            print(cm)

            # Classification Report
            print("Classification Report:")
            print(classification_report(self.y_test, y_pred))

    def predict_disease(self, input_features):
        """Make prediction for new patient data"""
        # Convert input to DataFrame
        input_df = pd.DataFrame([input_features])

        # Scale the input
        input_scaled = self.scaler.transform(input_df)

        # Get predictions from all models
        predictions = {}
        for name, model in self.models.items():
            pred = model.predict(input_scaled)[0]
            pred_proba = model.predict_proba(input_scaled)[0][1]  # Probability of positive class
            predictions[name] = {'prediction': pred, 'probability': pred_proba}

        return predictions

def main():
    # Initialize the system
    # Note: You'll need to download the diabetes dataset from Kaggle
    # For now, we'll assume it's in the data folder
    dps = DiseasePredictionSystem('data/diabetes.csv')

    # Load and preprocess data
    if dps.load_data():
        dps.preprocess_data()

        # Perform EDA
        dps.exploratory_data_analysis()

        # Train models
        dps.train_models()

        # Evaluate models
        dps.evaluate_models()

        # Example prediction
        sample_input = {
            'Pregnancies': 2,
            'Glucose': 120,
            'BloodPressure': 70,
            'SkinThickness': 25,
            'Insulin': 80,
            'BMI': 25.0,
            'DiabetesPedigreeFunction': 0.5,
            'Age': 30
        }

        predictions = dps.predict_disease(sample_input)
        print("\n=== SAMPLE PREDICTION ===")
        for model_name, result in predictions.items():
            print(f"{model_name}: {'Diabetic' if result['prediction'] == 1 else 'Not Diabetic'} "
                  f"(Probability: {result['probability']:.4f})")

if __name__ == "__main__":
    main()