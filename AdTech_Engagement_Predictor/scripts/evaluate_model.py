import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

def evaluate():
    # 1. Load the data and model
    data_path = 'data/processed/cleaned_smartmedia_data.csv'
    model_path = 'models/engagement_model.pkl'
    
    df = pd.read_csv(data_path)
    model = joblib.load(model_path)

    # 2. Re-create the same Target used in training (The Median Fix)
    df['claim_rate'] = df['tokens_claimed'] / df['wallet_connects']
    df['high_engagement'] = (df['claim_rate'] > df['claim_rate'].median()).astype(int)

    # 3. Define Features and Target
    X = df[['spend', 'clicks', 'source']]
    y_true = df['high_engagement']

    # 4. Generate Predictions
    y_pred = model.predict(X)

    # 5. Print the "Engineering Truth"
    print("\n" + "="*30)
    print("  MODEL EVALUATION REPORT")
    print("="*30)
    
    # Classification Report gives us Precision, Recall, and F1-Score
    print(classification_report(y_true, y_pred))
    
    # Confusion Matrix shows exactly where the model tripped up
    print("--- Confusion Matrix ---")
    print(confusion_matrix(y_true, y_pred))
    print("="*30)

if __name__ == "__main__":
    evaluate()
