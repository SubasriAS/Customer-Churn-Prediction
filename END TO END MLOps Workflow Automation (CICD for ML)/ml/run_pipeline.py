# run_pipeline.py - Main MLOps Pipeline Orchestrator

import os
import sys
from datetime import datetime

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_generator import generate_customer_data
from src.preprocess import preprocess_data
from src.train import train_model, save_as_best_model
from src.evaluate import evaluate_model, compare_with_best_model, display_model_history
from src.retrain import check_and_retrain, display_retraining_history

def print_header(text):
    """Print formatted header"""
    print(f"\n{'='*60}")
    print(f"  {text}")
    print(f"{'='*60}")

def run_full_pipeline(force_retrain=False):
    """
    Complete offline MLOps pipeline
    
    Args:
        force_retrain: Force retraining even if not needed
    """
    
    print_header("🚀 CUSTOMER CHURN MLOPS PIPELINE STARTED")
    print(f"⏰ Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # ===== STEP 1: DATA INGESTION =====
        print_header("📊 STEP 1: DATA INGESTION")
        
        data_path = "data/customer_data.csv"
        
        if not os.path.exists(data_path):
            print("⚠️  No data found. Generating sample dataset...")
            generate_customer_data(num_samples=1000, filename=data_path)
        else:
            print(f"✅ Data found: {data_path}")
            # Display data info
            import pandas as pd
            df = pd.read_csv(data_path)
            print(f"📊 Dataset shape: {df.shape}")
            print(f"📊 Churn rate: {df['Churn'].mean()*100:.2f}%")
        
        # ===== STEP 2: DATA PREPROCESSING =====
        print_header("🧹 STEP 2: DATA PREPROCESSING")
        
        X_train, X_test, y_train, y_test = preprocess_data(data_path)
        
        print(f"\n✅ Preprocessing completed successfully!")
        print(f"   Training samples: {len(X_train)}")
        print(f"   Testing samples: {len(X_test)}")
        
        # ===== STEP 3: MODEL TRAINING =====
        print_header("🤖 STEP 3: MODEL TRAINING")
        
        model, version = train_model(X_train, y_train, model_type='RandomForest')
        
        print(f"\n✅ Model training completed!")
        print(f"   Model version: v{version}")
        
        # ===== STEP 4: MODEL EVALUATION =====
        print_header("📈 STEP 4: MODEL EVALUATION")
        
        metrics = evaluate_model(model, X_test, y_test, version)
        
        # ===== STEP 5: MODEL COMPARISON =====
        print_header("🔍 STEP 5: MODEL COMPARISON")
        
        is_better, best_metrics = compare_with_best_model(metrics)
        
        if is_better:
            save_as_best_model(model, version)
            print(f"\n🎉 Model v{version} saved as production model!")
        else:
            print(f"\n⚠️  Model v{version} not deployed (existing model is better)")
        
        # ===== STEP 6: AUTO-RETRAINING CHECK =====
        print_header("🔄 STEP 6: AUTO-RETRAINING CHECK")
        
        if force_retrain:
            print("⚠️  Force retrain enabled!")
            from src.retrain import trigger_retraining
            trigger_retraining(X_train, y_train, X_test, y_test, reason="Forced retrain")
        else:
            check_and_retrain(metrics, X_train, y_train, X_test, y_test)
        
        # ===== STEP 7: DISPLAY SUMMARY =====
        print_header("📚 PIPELINE SUMMARY")
        
        print("\n📊 Model History:")
        display_model_history()
        
        print("\n🔄 Retraining History:")
        display_retraining_history()
        
        # ===== PIPELINE COMPLETED =====
        print_header("✅ PIPELINE COMPLETED SUCCESSFULLY!")
        print(f"⏰ Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"\n🎯 Next Steps:")
        print(f"   1. Run Streamlit app: streamlit run app.py")
        print(f"   2. Upload new data and re-run pipeline")
        print(f"   3. Monitor model performance\n")
        
        return True
        
    except Exception as e:
        print(f"\n❌ PIPELINE FAILED!")
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def run_data_generation_only(num_samples=1000):
    """
    Generate new customer data only
    """
    print_header("🎲 GENERATING NEW CUSTOMER DATA")
    
    from src.data_generator import generate_new_version_data
    
    # Find next version number
    data_dir = 'data'
    existing_versions = [f for f in os.listdir(data_dir) if f.startswith('customer_data_v')]
    
    if existing_versions:
        versions = [int(f.replace('customer_data_v', '').replace('.csv', '')) for f in existing_versions]
        next_version = max(versions) + 1
    else:
        next_version = 1
    
    generate_new_version_data(next_version, num_samples)
    
    print(f"\n✅ New data generated: customer_data_v{next_version}.csv")
    print(f"💡 Run pipeline to retrain with new data!")

def main():
    """
    Main entry point with menu
    """
    
    print("""
    ╔══════════════════════════════════════════════════════════╗
    ║   CUSTOMER CHURN PREDICTION - MLOps PIPELINE             ║
    ║   Offline MLOps with Auto-Retraining                     ║
    ╚══════════════════════════════════════════════════════════╝
    """)
    
    if len(sys.argv) > 1:
        command = sys.argv[1]
        
        if command == "full":
            # Run full pipeline
            run_full_pipeline()
        
        elif command == "retrain":
            # Force retrain
            run_full_pipeline(force_retrain=True)
        
        elif command == "generate":
            # Generate new data
            num_samples = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
            run_data_generation_only(num_samples)
        
        else:
            print(f"❌ Unknown command: {command}")
            print("\nUsage:")
            print("  python run_pipeline.py full        - Run full pipeline")
            print("  python run_pipeline.py retrain     - Force retrain")
            print("  python run_pipeline.py generate [n] - Generate n samples")
    
    else:
        # Default: Run full pipeline
        run_full_pipeline()

if __name__ == "__main__":
    main()