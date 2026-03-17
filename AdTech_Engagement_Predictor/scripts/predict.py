import joblib
import pandas as pd
import os

def make_prediction(spend, clicks, source):
    # 1. Define the model path
    model_path = 'models/engagement_model.pkl'
    
    # 2. Check if the model exists before trying to load it
    if not os.path.exists(model_path):
        print(f"❌ Error: Model file not found at {model_path}.")
        print("Please run 'python3 scripts/train_model.py' first to generate the model.")
        return

    # 3. Load the saved pipeline (which includes the preprocessor + model)
    model = joblib.load(model_path)
    
    # 4. Create the input DataFrame
    # Note: Column names MUST match the X_train columns exactly
    new_data = pd.DataFrame({
        'spend': [float(spend)],
        'clicks': [int(clicks)],
        'source': [source.lower()]
    })
    
    # 5. Make the prediction (Outcome)
    prediction = model.predict(new_data)[0]
    
    # 6. Calculate Probability with Safety Check
    # This prevents the 'Index 1 out of bounds' error if the model only knows one class
    if len(model.classes_) > 1:
        probability = model.predict_proba(new_data)[0][1]
    else:
        # If the model only saw 'Failures' during training, probability of success is 0%
        # If it only saw 'Successes', probability of success is 100%
        probability = 1.0 if prediction == 1 else 0.0
    
    # 7. Format the output for the user
    status = "🌟 HIGH ENGAGEMENT" if prediction == 1 else "📉 LOW ENGAGEMENT"
    
    print(f"\n--- Prediction Results for {source.upper()} ---")
    print(f"Predicted Status: {status}")
    print(f"Success Probability: {probability:.2%}")
    print("-" * 40)

if __name__ == "__main__":
    # Test Case 1: High-performing scenario
    make_prediction(spend=450.0, clicks=4200, source='tiktok')
    
    # Test Case 2: Low-performing scenario
    make_prediction(spend=25.0, clicks=100, source='google ads')
    
    # Test Case 3: Mid-range scenario
    make_prediction(spend=150.0, clicks=1200, source='facebook')
