# Simple deployment script
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# Train and save a simple model for deployment
def create_deployment_model():
    # Create sample data for demonstration
    data = {
        'Store': [1, 2, 3, 4, 5] * 100,
        'Dept': [1, 2, 3, 4, 5] * 100,
        'Size': [150000, 200000, 100000, 180000, 120000] * 100,
        'Type_encoded': [0, 1, 2, 0, 1] * 100,
        'Month': [1, 2, 3, 4, 5] * 100,
        'Year': [2023] * 500,
        'Quarter': [1, 1, 1, 2, 2] * 100,
        'Weekly_Sales': [15000, 12000, 18000, 14000, 16000] * 100
    }
    
    df = pd.DataFrame(data)
    
    # Features and target
    feature_cols = ['Store', 'Dept', 'Size', 'Type_encoded', 'Month', 'Year', 'Quarter']
    X = df[feature_cols]
    y = df['Weekly_Sales']
    
    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    # Save model and features
    joblib.dump(model, 'best_sales_prediction_model.joblib')
    
    import pickle
    with open('feature_columns.pkl', 'wb') as f:
        pickle.dump(feature_cols, f)
    
    print("Model saved successfully!")
    print(f"Features: {feature_cols}")

if __name__ == "__main__":
    create_deployment_model()