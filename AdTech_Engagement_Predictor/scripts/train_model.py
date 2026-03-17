import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

def run_training_process():
    # 1. Load the data
    # Ensure this path is correct relative to where you run the script!
    data_path = 'data/processed/cleaned_smartmedia_data.csv'
    
    if not os.path.exists(data_path):
        print(f"Error: Could not find {data_path}. Make sure the CSV is in the data/processed folder.")
        return

    df = pd.read_csv(data_path)
    
    # 2. Prepare Target and Features
    # Success = Token Claim Rate > 2%
    df['claim_rate'] = df['tokens_claimed'] / df['wallet_connects']
    df['high_engagement'] = (df['claim_rate'] > df['claim_rate'].median()).astype(int)
    
    X = df[['spend', 'clicks', 'source']]
    y = df['high_engagement']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Define the Preprocessing (Scaling numbers & Encoding categories)
    numeric_features = ['spend', 'clicks']
    categorical_features = ['source']

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])

    # 4. Create the Pipeline (Preprocessing + Model)
    clf = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
    ])

    # 5. Train
    print("Training the model...")
    clf.fit(X_train, y_train)

    # 6. Save the Model
    # This creates the folder if it's missing
    if not os.path.exists('models'):
        os.makedirs('models')
        print("Created 'models' directory.")

    model_filename = 'models/engagement_model.pkl'
    joblib.dump(clf, model_filename)
    
    print(f"✅ Success! Model saved at: {os.path.abspath(model_filename)}")

# THIS IS THE KEY: This tells Python to actually run the function above
if __name__ == "__main__":
    run_training_process()
