# src/train.py - Model Training Module

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import joblib
import os
from datetime import datetime

def get_next_version():
    """
    Get next model version number
    """
    models_dir = 'models'
    
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
        return 1
    
    # Find existing model versions
    existing_models = [f for f in os.listdir(models_dir) if f.startswith('model_v') and f.endswith('.pkl')]
    
    if not existing_models:
        return 1
    
    # Extract version numbers
    versions = []
    for model_file in existing_models:
        try:
            version = int(model_file.replace('model_v', '').replace('.pkl', ''))
            versions.append(version)
        except:
            continue
    
    return max(versions) + 1 if versions else 1

def train_model(X_train, y_train, model_type='RandomForest'):
    """
    Train ML model for churn prediction
    
    Args:
        X_train: Training features
        y_train: Training labels
        model_type: 'RandomForest' or 'LogisticRegression'
    
    Returns:
        trained_model: Trained model object
        version: Model version number
    """
    
    print(f"\n🤖 Training {model_type} model...")
    print(f"📊 Training samples: {len(X_train)}")
    print(f"📊 Churn rate: {y_train.mean()*100:.2f}%")
    
    # Select model
    if model_type == 'RandomForest':
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
    elif model_type == 'LogisticRegression':
        model = LogisticRegression(
            max_iter=1000,
            random_state=42,
            solver='lbfgs'
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Train model
    print(f"⏳ Training in progress...")
    model.fit(X_train, y_train)
    print(f"✅ Training completed!")
    
    # Get version number
    version = get_next_version()
    
    # Save model with version
    model_filename = f'models/model_v{version}.pkl'
    joblib.dump(model, model_filename)
    
    print(f"💾 Model saved: {model_filename}")
    
    # Save training metadata
    metadata = {
        'version': version,
        'model_type': model_type,
        'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'training_samples': len(X_train),
        'churn_rate': float(y_train.mean())
    }
    
    metadata_filename = f'models/model_v{version}_metadata.pkl'
    joblib.dump(metadata, metadata_filename)
    
    print(f"📋 Metadata saved: {metadata_filename}")
    
    return model, version

def train_multiple_models(X_train, y_train):
    """
    Train multiple models and compare
    """
    
    print("\n🔬 Training multiple models for comparison...")
    
    models = {}
    
    # Train Random Forest
    print("\n" + "="*50)
    rf_model, rf_version = train_model(X_train, y_train, 'RandomForest')
    models['RandomForest'] = {'model': rf_model, 'version': rf_version}
    
    # Train Logistic Regression
    print("\n" + "="*50)
    lr_model, lr_version = train_model(X_train, y_train, 'LogisticRegression')
    models['LogisticRegression'] = {'model': lr_model, 'version': lr_version}
    
    print("\n✅ All models trained successfully!")
    
    return models

def save_as_best_model(model, version):
    """
    Save model as the best/production model
    """
    
    best_model_path = 'models/best_model.pkl'
    joblib.dump(model, best_model_path)
    
    # Also save which version is best
    best_version_info = {
        'version': version,
        'updated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    joblib.dump(best_version_info, 'models/best_model_info.pkl')
    
    print(f"⭐ Model v{version} saved as best_model.pkl")

# Test function
if __name__ == "__main__":
    from preprocess import preprocess_data
    
    # Preprocess data
    X_train, X_test, y_train, y_test = preprocess_data("data/customer_data.csv")
    
    # Train model
    model, version = train_model(X_train, y_train, 'RandomForest')
    
    # Save as best
    save_as_best_model(model, version)
    
    print("\n✅ Training test completed!")