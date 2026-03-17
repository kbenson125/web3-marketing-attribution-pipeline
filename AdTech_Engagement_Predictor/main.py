import os
import subprocess

def run_pipeline():
    print("🚀 Starting AdTech Engagement Pipeline...")
    
    # 1. Train the model
    print("\n--- Step 1: Training ---")
    subprocess.run(["python3", "scripts/train_model.py"])
    
    # 2. Evaluate
    print("\n--- Step 2: Evaluation ---")
    subprocess.run(["python3", "scripts/evaluate_model.py"])
    
    # 3. Sample Prediction
    print("\n--- Step 3: Sample Inference ---")
    subprocess.run(["python3", "scripts/predict.py"])

    print("\n✅ Pipeline Complete!")

if __name__ == "__main__":
    run_pipeline()
