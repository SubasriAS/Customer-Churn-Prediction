# src/preprocess.py - Data Preprocessing Module

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os

def preprocess_data(data_path, test_size=0.2, random_state=42):
    """
    Preprocess customer data for ML model
    
    Steps:
    1. Load data
    2. Handle missing values
    3. Encode categorical variables
    4. Scale numeric features
    5. Split train/test
    """
    
    print(f"📂 Loading data from: {data_path}")
    df = pd.read_csv(data_path)
    
    print(f"📊 Dataset shape: {df.shape}")
    print(f"📋 Columns: {list(df.columns)}")
    
    # Step 1: Handle Missing Values
    print("\n🧹 Step 1: Handling missing values...")
    
    # Fill numeric columns with median
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)
    
    # Fill categorical columns with mode
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].mode()[0], inplace=True)
    
    print(f"✅ Missing values handled")
    
    # Step 2: Encode Categorical Variables
    print("\n🔤 Step 2: Encoding categorical variables...")
    
    # Drop CustomerID (not useful for prediction)
    if 'CustomerID' in df.columns:
        df = df.drop('CustomerID', axis=1)
    
    # Binary encoding
    binary_mappings = {
        'Gender': {'Male': 1, 'Female': 0},
        'OnlineSecurity': {'Yes': 1, 'No': 0},
        'TechSupport': {'Yes': 1, 'No': 0}
    }
    
    for col, mapping in binary_mappings.items():
        if col in df.columns:
            df[col] = df[col].map(mapping)
    
    # One-hot encoding for multi-category features
    categorical_features = ['ContractType', 'PaymentMethod', 'InternetService']
    
    for col in categorical_features:
        if col in df.columns:
            df = pd.get_dummies(df, columns=[col], prefix=col, drop_first=True)
    
    print(f"✅ Categorical encoding completed")
    print(f"📊 Final feature count: {len(df.columns) - 1}")  # -1 for Churn column
    
    # Step 3: Separate features and target
    print("\n🎯 Step 3: Separating features and target...")
    
    if 'Churn' not in df.columns:
        raise ValueError("❌ 'Churn' column not found in dataset!")
    
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    
    print(f"✅ Features shape: {X.shape}")
    print(f"✅ Target shape: {y.shape}")
    print(f"📊 Churn distribution: {y.value_counts().to_dict()}")
    
    # Step 4: Scale Numeric Features
    print("\n📏 Step 4: Scaling numeric features...")
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Save scaler for later use
    os.makedirs('models', exist_ok=True)
    joblib.dump(scaler, 'models/scaler.pkl')
    
    print(f"✅ Features scaled and scaler saved")
    
    # Step 5: Train-Test Split
    print("\n✂️ Step 5: Splitting data...")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, 
        test_size=test_size, 
        random_state=random_state,
        stratify=y  # Maintain class distribution
    )
    
    print(f"✅ Train samples: {len(X_train)}")
    print(f"✅ Test samples: {len(X_test)}")
    print(f"📊 Train churn rate: {y_train.mean()*100:.2f}%")
    print(f"📊 Test churn rate: {y_test.mean()*100:.2f}%")
    
    # Save feature names for later use
    feature_names = list(X.columns)
    joblib.dump(feature_names, 'models/feature_names.pkl')
    
    return X_train, X_test, y_train, y_test

def preprocess_single_input(input_data):
    """
    Preprocess single customer input for prediction
    Used by Streamlit app
    """
    
    # Load saved scaler and feature names
    scaler = joblib.load(os.path.join(os.getcwd(), 'models', 'scaler.pkl'))
    feature_names = joblib.load(os.path.join(os.getcwd(), 'models', 'feature_names.pkl'))
    
    # Convert input to DataFrame
    df = pd.DataFrame([input_data])
    
    # Apply same encoding
    binary_mappings = {
        'Gender': {'Male': 1, 'Female': 0},
        'OnlineSecurity': {'Yes': 1, 'No': 0},
        'TechSupport': {'Yes': 1, 'No': 0}
    }
    
    for col, mapping in binary_mappings.items():
        if col in df.columns:
            df[col] = df[col].map(mapping)
    
    # One-hot encoding
    categorical_features = ['ContractType', 'PaymentMethod', 'InternetService']
    
    for col in categorical_features:
        if col in df.columns:
            df = pd.get_dummies(df, columns=[col], prefix=col, drop_first=True)
    
    # Ensure all expected features are present
    for feature in feature_names:
        if feature not in df.columns:
            df[feature] = 0
    
    # Reorder columns to match training data
    df = df[feature_names]
    
    # Scale
    scaled_data = scaler.transform(df)
    
    return scaled_data

# Test function
if __name__ == "__main__":
    X_train, X_test, y_train, y_test = preprocess_data("data/customer_data.csv")
    print("\n✅ Preprocessing test completed!")