import pandas as pd
from sklearn.model_selection import train_test_split

def prepare_data(file_path):
    df = pd.read_csv(file_path)
    
    # 1. Create the Target: High Engagement (Success)
    # We define success as a Token Claim Rate > 2%
    df['claim_rate'] = df['tokens_claimed'] / df['wallet_connects']
    df['high_engagement'] = (df['claim_rate'] > 0.02).astype(int)
    
    # 2. Select Features
    # We use Spend, Clicks, and Source to predict success
    X = df[['spend', 'clicks', 'source']]
    y = df['high_engagement']
    
    # 3. Split the data (80% for training, 20% for testing)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"Data split complete. Training rows: {len(X_train)}")
    return X_train, X_test, y_train, y_test

# Usage
# X_train, X_test, y_train, y_test = prepare_data('data/processed/cleaned_smartmedia_data.csv')
