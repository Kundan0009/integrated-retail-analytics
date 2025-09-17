import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

def load_and_preprocess_data():
    """Load and preprocess all datasets"""
    print("Loading datasets...")
    
    # Load datasets
    sales_data = pd.read_csv('sales data-set.csv')
    stores_data = pd.read_csv('stores data-set.csv')
    features_data = pd.read_csv('Features data set.csv')
    
    # Convert date columns
    sales_data['Date'] = pd.to_datetime(sales_data['Date'], format='%d/%m/%Y')
    features_data['Date'] = pd.to_datetime(features_data['Date'], format='%d/%m/%Y')
    
    # Convert IsHoliday to boolean
    sales_data['IsHoliday'] = sales_data['IsHoliday'].map({'TRUE': True, 'FALSE': False})
    
    # Merge datasets
    merged_data = sales_data.merge(stores_data, on='Store', how='left')
    merged_data = merged_data.merge(features_data, on=['Store', 'Date'], how='left')
    
    # Create time features
    merged_data['Year'] = merged_data['Date'].dt.year
    merged_data['Month'] = merged_data['Date'].dt.month
    merged_data['Week'] = merged_data['Date'].dt.isocalendar().week
    merged_data['Quarter'] = merged_data['Date'].dt.quarter
    
    print(f"Final merged data shape: {merged_data.shape}")
    return merged_data

def analyze_performance(data):
    """Analyze store and department performance"""
    print("\n=== PERFORMANCE ANALYSIS ===")
    
    # Store type performance
    type_performance = data.groupby('Type')['Weekly_Sales'].agg(['mean', 'sum', 'count'])
    print("\nStore Type Performance:")
    print(type_performance)
    
    # Top departments
    dept_performance = data.groupby('Dept')['Weekly_Sales'].mean().nlargest(10)
    print("\nTop 10 Departments by Average Sales:")
    print(dept_performance)
    
    # Seasonal analysis
    monthly_sales = data.groupby('Month')['Weekly_Sales'].mean()
    print(f"\nPeak sales month: {monthly_sales.idxmax()} (${monthly_sales.max():,.2f})")
    print(f"Lowest sales month: {monthly_sales.idxmin()} (${monthly_sales.min():,.2f})")

def build_models(data):
    """Build and compare ML models"""
    print("\n=== MODEL BUILDING ===")
    
    # Prepare features
    model_data = data.copy()
    numeric_cols = model_data.select_dtypes(include=[np.number]).columns
    model_data[numeric_cols] = model_data[numeric_cols].fillna(model_data[numeric_cols].median())
    
    # Encode categorical variables
    le_type = LabelEncoder()
    model_data['Type_encoded'] = le_type.fit_transform(model_data['Type'])
    
    # Select features
    potential_features = ['Store', 'Dept', 'Size', 'Type_encoded', 'Month', 'Quarter', 
                         'Week', 'Temperature', 'Fuel_Price', 'CPI', 'Unemployment']
    features = [f for f in potential_features if f in model_data.columns]
    
    # Prepare data
    model_data = model_data.dropna(subset=features + ['Weekly_Sales'])
    X = model_data[features]
    y = model_data['Weekly_Sales']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Models to compare
    models = {
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
        'Linear Regression': LinearRegression()
    }
    
    results = {}
    
    for name, model in models.items():
        # Train model
        model.fit(X_train, y_train)
        
        # Predictions
        pred = model.predict(X_test)
        
        # Metrics
        mae = mean_absolute_error(y_test, pred)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        r2 = r2_score(y_test, pred)
        
        results[name] = {'MAE': mae, 'RMSE': rmse, 'R²': r2}
        
        print(f"\n{name} Performance:")
        print(f"MAE: ${mae:,.2f}")
        print(f"RMSE: ${rmse:,.2f}")
        print(f"R²: {r2:.4f}")
    
    # Feature importance from best model (Random Forest)
    if 'Random Forest' in models:
        rf_model = models['Random Forest']
        feature_importance = pd.DataFrame({
            'feature': features,
            'importance': rf_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nTop Feature Importances:")
        print(feature_importance.head())
    
    return results, feature_importance

def create_visualizations(data):
    """Create key visualizations"""
    print("\n=== CREATING VISUALIZATIONS ===")
    
    plt.figure(figsize=(15, 12))
    
    # 1. Sales by Store Type
    plt.subplot(2, 3, 1)
    type_sales = data.groupby('Type')['Weekly_Sales'].mean()
    type_sales.plot(kind='bar', color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    plt.title('Average Weekly Sales by Store Type')
    plt.ylabel('Average Weekly Sales ($)')
    plt.xticks(rotation=0)
    
    # 2. Monthly Sales Trend
    plt.subplot(2, 3, 2)
    monthly_sales = data.groupby('Month')['Weekly_Sales'].mean()
    monthly_sales.plot(kind='line', marker='o', linewidth=2)
    plt.title('Monthly Sales Trend')
    plt.xlabel('Month')
    plt.ylabel('Average Weekly Sales ($)')
    plt.grid(True, alpha=0.3)
    
    # 3. Top 10 Departments
    plt.subplot(2, 3, 3)
    dept_sales = data.groupby('Dept')['Weekly_Sales'].mean().nlargest(10)
    dept_sales.plot(kind='barh', color='lightcoral')
    plt.title('Top 10 Departments by Average Sales')
    plt.xlabel('Average Weekly Sales ($)')
    
    # 4. Quarterly Performance
    plt.subplot(2, 3, 4)
    quarterly_sales = data.groupby('Quarter')['Weekly_Sales'].mean()
    quarterly_sales.plot(kind='bar', color=['#ff9999', '#66b3ff', '#99ff99', '#ffcc99'])
    plt.title('Quarterly Sales Performance')
    plt.xlabel('Quarter')
    plt.ylabel('Average Weekly Sales ($)')
    plt.xticks(rotation=0)
    
    # 5. Store Size Impact
    plt.subplot(2, 3, 5)
    if 'Size' in data.columns:
        size_bins = pd.cut(data['Size'], bins=5, labels=['Small', 'Medium-Small', 'Medium', 'Medium-Large', 'Large'])
        size_sales = data.groupby(size_bins)['Weekly_Sales'].mean()
        size_sales.plot(kind='bar', color='lightgreen')
        plt.title('Sales by Store Size Category')
        plt.xlabel('Store Size')
        plt.ylabel('Average Weekly Sales ($)')
        plt.xticks(rotation=45)
    
    # 6. Sales Trend Over Time
    plt.subplot(2, 3, 6)
    yearly_sales = data.groupby('Year')['Weekly_Sales'].mean()
    yearly_sales.plot(kind='line', marker='s', linewidth=2)
    plt.title('Yearly Sales Trend')
    plt.xlabel('Year')
    plt.ylabel('Average Weekly Sales ($)')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('retail_analytics_dashboard.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main execution function"""
    print("INTEGRATED RETAIL ANALYTICS FOR STORE OPTIMIZATION")
    print("=" * 60)
    
    # Load and preprocess data
    merged_data = load_and_preprocess_data()
    
    # Analyze performance
    analyze_performance(merged_data)
    
    # Build and compare models
    model_results, feature_importance = build_models(merged_data)
    
    # Create visualizations
    create_visualizations(merged_data)
    
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE! Check 'retail_analytics_dashboard.png' for visualizations.")
    print("=" * 60)
    
    return {
        'data': merged_data,
        'model_results': model_results,
        'feature_importance': feature_importance
    }

if __name__ == "__main__":
    results = main()