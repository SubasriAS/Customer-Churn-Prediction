# src/retrain.py - Auto Retraining Module

import os
import json
from datetime import datetime
from src.train import train_model, save_as_best_model
from src.evaluate import evaluate_model, compare_with_best_model

# Thresholds for retraining
ACCURACY_THRESHOLD = 0.75  # Retrain if accuracy drops below 75%
F1_THRESHOLD = 0.70        # Retrain if F1-score drops below 70%

def check_performance_degradation(metrics):
    """
    Check if model performance has degraded
    
    Returns:
        needs_retrain: True if retraining is needed
        reason: Reason for retraining
    """
    
    accuracy = metrics['accuracy']
    f1_score = metrics['f1_score']
    
    reasons = []
    
    if accuracy < ACCURACY_THRESHOLD:
        reasons.append(f"Accuracy ({accuracy:.4f}) below threshold ({ACCURACY_THRESHOLD})")
    
    if f1_score < F1_THRESHOLD:
        reasons.append(f"F1-Score ({f1_score:.4f}) below threshold ({F1_THRESHOLD})")
    
    needs_retrain = len(reasons) > 0
    
    if needs_retrain:
        print(f"\n⚠️  PERFORMANCE DEGRADATION DETECTED!")
        for reason in reasons:
            print(f"   - {reason}")
        print(f"   🔄 Retraining recommended!")
    else:
        print(f"\n✅ Model performance is satisfactory")
        print(f"   - Accuracy: {accuracy:.4f} (threshold: {ACCURACY_THRESHOLD})")
        print(f"   - F1-Score: {f1_score:.4f} (threshold: {F1_THRESHOLD})")
    
    return needs_retrain, reasons

def check_new_data_available():
    """
    Check if new data versions are available
    
    Returns:
        has_new_data: True if new data found
        new_data_files: List of new data files
    """
    
    data_dir = 'data'
    
    if not os.path.exists(data_dir):
        return False, []
    
    # Look for versioned data files
    data_files = [f for f in os.listdir(data_dir) if f.startswith('customer_data_v') and f.endswith('.csv')]
    
    if data_files:
        print(f"\n📦 New data versions detected:")
        for data_file in data_files:
            print(f"   - {data_file}")
        return True, data_files
    else:
        print(f"\n📂 No new data versions found")
        return False, []

def trigger_retraining(X_train, y_train, X_test, y_test, reason="Manual trigger"):
    """
    Trigger model retraining
    """
    
    print(f"\n{'='*60}")
    print(f"🔄 AUTO-RETRAINING TRIGGERED")
    print(f"📋 Reason: {reason}")
    print(f"{'='*60}")
    
    # Train new model
    print(f"\n🤖 Training new model...")
    new_model, new_version = train_model(X_train, y_train, model_type='RandomForest')
    
    # Evaluate new model
    print(f"\n📊 Evaluating new model...")
    new_metrics = evaluate_model(new_model, X_test, y_test, new_version)
    
    # Compare with best model
    is_better, old_best_metrics = compare_with_best_model(new_metrics)
    
    if is_better:
        print(f"\n🎉 New model performs better!")
        save_as_best_model(new_model, new_version)
        
        # Log retraining event
        log_retraining_event(new_version, reason, new_metrics)
        
        print(f"✅ Model v{new_version} is now the production model!")
        return True, new_version, new_metrics
    else:
        print(f"\n⚠️  New model does not perform better")
        print(f"   Keeping existing best model")
        return False, new_version, new_metrics

def log_retraining_event(version, reason, metrics):
    """
    Log retraining events for monitoring
    """
    
    log_dir = 'models/logs'
    os.makedirs(log_dir, exist_ok=True)
    
    log_file = os.path.join(log_dir, 'retraining_log.json')
    
    event = {
        'version': version,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'reason': reason,
        'accuracy': metrics['accuracy'],
        'f1_score': metrics['f1_score']
    }
    
    # Load existing log
    if os.path.exists(log_file):
        with open(log_file, 'r') as f:
            log = json.load(f)
    else:
        log = []
    
    # Append new event
    log.append(event)
    
    # Save log
    with open(log_file, 'w') as f:
        json.dump(log, f, indent=4)
    
    print(f"📝 Retraining event logged")

def check_and_retrain(metrics, X_train, y_train, X_test, y_test):
    """
    Main function to check if retraining is needed and execute
    """
    
    print(f"\n{'='*60}")
    print(f"🔍 AUTO-RETRAINING CHECK")
    print(f"{'='*60}")
    
    # Check 1: Performance degradation
    needs_retrain_perf, perf_reasons = check_performance_degradation(metrics)
    
    # Check 2: New data available
    has_new_data, new_data_files = check_new_data_available()
    
    # Decision
    should_retrain = needs_retrain_perf or has_new_data
    
    if should_retrain:
        reasons = []
        
        if needs_retrain_perf:
            reasons.extend(perf_reasons)
        
        if has_new_data:
            reasons.append(f"New data available: {len(new_data_files)} file(s)")
        
        reason_text = " | ".join(reasons)
        
        print(f"\n🔄 Retraining decision: YES")
        print(f"📋 Reasons: {reason_text}")
        
        # Trigger retraining
        success, new_version, new_metrics = trigger_retraining(
            X_train, y_train, X_test, y_test, 
            reason=reason_text
        )
        
        return success, new_version
    else:
        print(f"\n✅ Retraining decision: NO")
        print(f"   Model performance is good and no new data found")
        return False, None

def get_retraining_history():
    """
    Get history of all retraining events
    """
    
    log_file = 'models/logs/retraining_log.json'
    
    if not os.path.exists(log_file):
        return []
    
    with open(log_file, 'r') as f:
        return json.load(f)

def display_retraining_history():
    """
    Display retraining history
    """
    
    history = get_retraining_history()
    
    if not history:
        print("📋 No retraining history found")
        return
    
    print(f"\n{'='*80}")
    print(f"📚 RETRAINING HISTORY")
    print(f"{'='*80}")
    print(f"{'Version':<10} {'Date':<20} {'Accuracy':<12} {'Reason'}")
    print(f"{'-'*80}")
    
    for event in history:
        print(f"v{event['version']:<9} {event['timestamp']:<20} {event['accuracy']:.4f}{'':<7} {event['reason'][:30]}")
    
    print(f"{'='*80}\n")

# Test function
if __name__ == "__main__":
    from preprocess import preprocess_data
    from train import train_model
    from evaluate import evaluate_model
    
    # Preprocess data
    X_train, X_test, y_train, y_test = preprocess_data("data/customer_data.csv")
    
    # Train initial model
    model, version = train_model(X_train, y_train)
    
    # Evaluate
    metrics = evaluate_model(model, X_test, y_test, version)
    
    # Check and retrain
    success, new_version = check_and_retrain(metrics, X_train, y_train, X_test, y_test)
    
    # Show history
    display_retraining_history()
    
    print("\n✅ Retrain test completed!")