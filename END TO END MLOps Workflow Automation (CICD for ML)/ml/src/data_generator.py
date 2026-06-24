# src/data_generator.py - Automatic Customer Data Generator

import pandas as pd
import numpy as np
from datetime import datetime
import os

def generate_customer_data(num_samples=1000, filename="data/customer_data.csv"):
    """
    Generates realistic customer churn dataset
    
    Features:
    - CustomerID
    - Age
    - Gender
    - Tenure (months with company)
    - MonthlyCharges
    - TotalCharges
    - ContractType
    - PaymentMethod
    - InternetService
    - OnlineSecurity
    - TechSupport
    - Churn (target)
    """
    
    print(f"🎲 Generating {num_samples} customer records...")
    
    np.random.seed(42)
    
    # Generate features
    data = {
        'CustomerID': [f'CUST{str(i).zfill(6)}' for i in range(1, num_samples + 1)],
        
        'Age': np.random.randint(18, 70, num_samples),
        
        'Gender': np.random.choice(['Male', 'Female'], num_samples),
        
        'Tenure': np.random.randint(1, 72, num_samples),  # 1-72 months
        
        'MonthlyCharges': np.round(np.random.uniform(20, 120, num_samples), 2),
        
        'ContractType': np.random.choice(
            ['Month-to-Month', 'One Year', 'Two Year'], 
            num_samples, 
            p=[0.5, 0.3, 0.2]
        ),
        
        'PaymentMethod': np.random.choice(
            ['Credit Card', 'Bank Transfer', 'Electronic Check', 'Mailed Check'],
            num_samples,
            p=[0.3, 0.25, 0.25, 0.2]
        ),
        
        'InternetService': np.random.choice(['DSL', 'Fiber Optic', 'No'], num_samples),
        
        'OnlineSecurity': np.random.choice(['Yes', 'No'], num_samples),
        
        'TechSupport': np.random.choice(['Yes', 'No'], num_samples),
    }
    
    # Calculate Total Charges
    data['TotalCharges'] = np.round(
        data['MonthlyCharges'] * data['Tenure'] + np.random.uniform(-50, 50, num_samples),
        2
    )
    
    # Generate Churn (realistic logic)
    churn_probability = []
    
    for i in range(num_samples):
        prob = 0.15  # Base probability
        
        # Higher churn for Month-to-Month contracts
        if data['ContractType'][i] == 'Month-to-Month':
            prob += 0.25
        
        # Higher churn for Electronic Check payments
        if data['PaymentMethod'][i] == 'Electronic Check':
            prob += 0.15
        
        # Lower churn for longer tenure
        if data['Tenure'][i] > 24:
            prob -= 0.20
        
        # Higher churn if no online security
        if data['OnlineSecurity'][i] == 'No':
            prob += 0.10
        
        # Higher churn if no tech support
        if data['TechSupport'][i] == 'No':
            prob += 0.08
        
        churn_probability.append(min(max(prob, 0), 1))  # Keep between 0-1
    
    data['Churn'] = np.random.binomial(1, churn_probability)
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Ensure data directory exists
    os.makedirs('data', exist_ok=True)
    
    # Save to CSV
    df.to_csv(filename, index=False)
    
    print(f"✅ Dataset saved: {filename}")
    print(f"📊 Total Samples: {num_samples}")
    print(f"🔴 Churned: {df['Churn'].sum()} ({df['Churn'].mean()*100:.2f}%)")
    print(f"🟢 Retained: {num_samples - df['Churn'].sum()} ({(1-df['Churn'].mean())*100:.2f}%)")
    
    return df

def generate_new_version_data(version_num, num_samples=500):
    """
    Generate new version of customer data for retraining
    """
    filename = f"data/customer_data_v{version_num}.csv"
    print(f"\n📦 Generating new data version: v{version_num}")
    return generate_customer_data(num_samples, filename)

# Test function
if __name__ == "__main__":
    generate_customer_data(num_samples=1000)