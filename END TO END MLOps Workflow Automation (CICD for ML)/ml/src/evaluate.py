# src/evaluate.py - Model Evaluation Module

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
import joblib
import os
import json
from datetime import datetime

def evaluate_model(model, X_test, y_test, version):
    """
    Evaluate model performance
    
    Returns:
        metrics: Dictionary containing all evaluation metrics
    """
    
    print(f"\n📊 Evaluating Model v{version}...")
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Store metrics
    metrics = {
        'version': version,
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'confusion_matrix': cm.tolist(),
        'test_samples': len(y_test),
        'evaluated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    # Display metrics
    print(f"\n{'='*50}")
    print(f"📈 MODEL EVALUATION RESULTS - Version {version}")
    print(f"{'='*50}")
    print(f"✅ Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"✅ Precision: {precision:.4f} ({precision*100:.2f}%)")
    print(f"✅ Recall:    {recall:.4f} ({recall*100:.2f}%)")
    print(f"✅ F1-Score:  {f1:.4f} ({f1*100:.2f}%)")
    print(f"\n📊 Confusion Matrix:")
    print(f"    Predicted: No  | Yes")
    print(f"Actual No:  {cm[0][0]:4d}  | {cm[0][1]:4d}")
    print(f"Actual Yes: {cm[1][0]:4d}  | {cm[1][1]:4d}")
    print(f"{'='*50}\n")
    
    # Save metrics
    metrics_filename = f'models/model_v{version}_metrics.json'
    with open(metrics_filename, 'w') as f:
        json.dump(metrics, f, indent=4)
    
    print(f"💾 Metrics saved: {metrics_filename}")
    
    # Detailed classification report
    print("\n📋 Detailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Not Churned', 'Churned']))
    
    return metrics

def compare_with_best_model(current_metrics):
    """
    Compare current model with best saved model
    
    Returns:
        is_better: True if current model is better
        best_metrics: Metrics of best model (if exists)
    """
    
    print("\n🔍 Comparing with best model...")
    
    best_model_info_path = 'models/best_model_info.pkl'
    
    # Check if best model exists
    if not os.path.exists(best_model_info_path):
        print("⚠️  No previous best model found")
        print("✅ Current model will be set as best!")
        return True, None
    
    # Load best model info
    best_info = joblib.load(best_model_info_path)
    best_version = best_info['version']
    
    # Load best model metrics
    best_metrics_path = f'models/model_v{best_version}_metrics.json'
    
    if not os.path.exists(best_metrics_path):
        print("⚠️  Best model metrics not found")
        return True, None
    
    with open(best_metrics_path, 'r') as f:
        best_metrics = json.load(f)
    
    # Compare metrics
    print(f"\n📊 Comparison:")
    print(f"{'Metric':<15} {'Best (v'+str(best_version)+')':<15} {'Current (v'+str(current_metrics['version'])+')':<15} {'Status'}")
    print(f"{'-'*60}")
    
    current_accuracy = current_metrics['accuracy']
    best_accuracy = best_metrics['accuracy']
    
    print(f"{'Accuracy':<15} {best_accuracy:.4f}{'':<10} {current_accuracy:.4f}{'':<10} {'✅ Better' if current_accuracy > best_accuracy else '❌ Worse'}")
    
    current_f1 = current_metrics['f1_score']
    best_f1 = best_metrics['f1_score']
    
    print(f"{'F1-Score':<15} {best_f1:.4f}{'':<10} {current_f1:.4f}{'':<10} {'✅ Better' if current_f1 > best_f1 else '❌ Worse'}")
    
    # Decision: Current is better if accuracy AND f1 are better (or equal)
    is_better = current_accuracy >= best_accuracy and current_f1 >= best_f1
    
    if is_better:
        print(f"\n🎉 Current model is BETTER! Will replace best model.")
    else:
        print(f"\n⚠️  Current model is NOT better. Best model remains v{best_version}.")
    
    return is_better, best_metrics

def get_model_history():
    """
    Get history of all model versions
    """
    
    models_dir = 'models'
    
    if not os.path.exists(models_dir):
        return []
    
    history = []
    
    # Find all metric files
    metric_files = [f for f in os.listdir(models_dir) if f.endswith('_metrics.json')]
    
    for metric_file in sorted(metric_files):
        with open(os.path.join(models_dir, metric_file), 'r') as f:
            metrics = json.load(f)
            history.append(metrics)
    
    return history

def display_model_history():
    """
    Display all model versions and their performance
    """
    
    history = get_model_history()
    
    if not history:
        print("⚠️  No model history found")
        return
    
    print("\n📚 MODEL HISTORY")
    print(f"{'='*80}")
    print(f"{'Version':<10} {'Accuracy':<12} {'F1-Score':<12} {'Date':<20}")
    print(f"{'-'*80}")
    
    for metrics in history:
        print(f"v{metrics['version']:<9} {metrics['accuracy']:.4f}{'':<7} {metrics['f1_score']:.4f}{'':<7} {metrics['evaluated_at']}")
    
    print(f"{'='*80}\n")

# Test function
if __name__ == "__main__":
    from preprocess import preprocess_data
    from train import train_model, save_as_best_model
    
    # Preprocess data
    X_train, X_test, y_train, y_test = preprocess_data("data/customer_data.csv")
    
    # Train model
    model, version = train_model(X_train, y_train)
    
    # Evaluate
    metrics = evaluate_model(model, X_test, y_test, version)
    
    # Compare
    is_better, best_metrics = compare_with_best_model(metrics)
    
    if is_better:
        save_as_best_model(model, version)
    
    # Show history
    display_model_history()
    
    print("\n✅ Evaluation test completed!")