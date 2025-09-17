import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

class RetailAnalytics:
    def __init__(self):
        self.sales_data = None
        self.stores_data = None
        self.features_data = None
        self.merged_data = None
        self.model = None
        
    def load_data(self):
        """Load all datasets"""
        print("Loading datasets...")
        self.sales_data = pd.read_csv('sales data-set.csv')
        self.stores_data = pd.read_csv('stores data-set.csv')
        self.features_data = pd.read_csv('Features data set.csv')
        
        # Convert date column
        self.sales_data['Date'] = pd.to_datetime(self.sales_data['Date'], format='%d/%m/%Y')
        self.features_data['Date'] = pd.to_datetime(self.features_data['Date'], format='%d/%m/%Y')
        
        # Convert IsHoliday to boolean
        self.sales_data['IsHoliday'] = self.sales_data['IsHoliday'].map({'TRUE': True, 'FALSE': False})
        if 'IsHoliday' in self.features_data.columns:
            self.features_data['IsHoliday'] = self.features_data['IsHoliday'].map({'TRUE': True, 'FALSE': False})
        
        print(f"Sales data shape: {self.sales_data.shape}")
        print(f"Stores data shape: {self.stores_data.shape}")
        print(f"Features data shape: {self.features_data.shape}")
        
    def explore_data(self):
        """Perform exploratory data analysis"""
        print("\n=== DATA EXPLORATION ===")
        
        # Sales data overview
        print("\nSales Data Overview:")
        print(self.sales_data.describe())
        
        # Store types distribution
        print("\nStore Types Distribution:")
        print(self.stores_data['Type'].value_counts())
        
        # Holiday impact analysis
        holiday_impact = self.sales_data.groupby('IsHoliday')['Weekly_Sales'].mean()
        print(f"\nHoliday Impact on Sales:")
        if False in holiday_impact.index and True in holiday_impact.index:
            print(f"Non-Holiday: ${holiday_impact[False]:,.2f}")
            print(f"Holiday: ${holiday_impact[True]:,.2f}")
            print(f"Holiday Boost: {((holiday_impact[True] - holiday_impact[False]) / holiday_impact[False] * 100):.1f}%")
        else:
            print("Holiday impact data available:")
            for key, value in holiday_impact.items():
                print(f"{key}: ${value:,.2f}")
        
    def merge_datasets(self):
        """Merge all datasets for comprehensive analysis"""
        print("\nMerging datasets...")
        
        # Merge sales with stores
        self.merged_data = self.sales_data.merge(self.stores_data, on='Store', how='left')
        
        # Merge with features
        self.merged_data = self.merged_data.merge(self.features_data, on=['Store', 'Date'], how='left')
        
        # Create additional features
        self.merged_data['Year'] = self.merged_data['Date'].dt.year
        self.merged_data['Month'] = self.merged_data['Date'].dt.month
        self.merged_data['Week'] = self.merged_data['Date'].dt.isocalendar().week
        self.merged_data['Quarter'] = self.merged_data['Date'].dt.quarter
        
        print(f"Merged data shape: {self.merged_data.shape}")
        
    def analyze_store_performance(self):
        """Analyze store performance metrics"""
        print("\n=== STORE PERFORMANCE ANALYSIS ===")
        
        # Store performance by type
        store_performance = self.merged_data.groupby(['Store', 'Type', 'Size']).agg({
            'Weekly_Sales': ['mean', 'sum', 'std'],
            'Date': 'count'
        }).round(2)
        
        store_performance.columns = ['Avg_Weekly_Sales', 'Total_Sales', 'Sales_Volatility', 'Weeks_Active']
        store_performance = store_performance.reset_index()
        
        # Top performing stores
        top_stores = store_performance.nlargest(10, 'Total_Sales')
        print("\nTop 10 Performing Stores:")
        print(top_stores[['Store', 'Type', 'Size', 'Total_Sales', 'Avg_Weekly_Sales']])
        
        # Performance by store type
        type_performance = self.merged_data.groupby('Type')['Weekly_Sales'].agg(['mean', 'sum', 'count']).round(2)
        print("\nPerformance by Store Type:")
        print(type_performance)
        
        return store_performance
        
    def seasonal_analysis(self):
        """Analyze seasonal patterns"""
        print("\n=== SEASONAL ANALYSIS ===")
        
        # Monthly trends
        monthly_sales = self.merged_data.groupby('Month')['Weekly_Sales'].mean()
        print("\nAverage Sales by Month:")
        for month, sales in monthly_sales.items():
            print(f"Month {month}: ${sales:,.2f}")
            
        # Quarterly analysis
        quarterly_sales = self.merged_data.groupby('Quarter')['Weekly_Sales'].mean()
        print("\nAverage Sales by Quarter:")
        for quarter, sales in quarterly_sales.items():
            print(f"Q{quarter}: ${sales:,.2f}")
            
        return monthly_sales, quarterly_sales
        
    def department_analysis(self):
        """Analyze department performance"""
        print("\n=== DEPARTMENT ANALYSIS ===")
        
        dept_performance = self.merged_data.groupby('Dept').agg({
            'Weekly_Sales': ['mean', 'sum', 'count'],
            'Store': 'nunique'
        }).round(2)
        
        dept_performance.columns = ['Avg_Sales', 'Total_Sales', 'Records', 'Stores']
        dept_performance = dept_performance.reset_index().sort_values('Total_Sales', ascending=False)
        
        print("Top 10 Departments by Total Sales:")
        print(dept_performance.head(10))
        
        return dept_performance
        
    def build_predictive_model(self):
        """Build sales prediction model"""
        print("\n=== BUILDING PREDICTIVE MODEL ===")
        
        # Prepare features
        model_data = self.merged_data.copy()
        
        # Handle missing values
        numeric_cols = model_data.select_dtypes(include=[np.number]).columns
        model_data[numeric_cols] = model_data[numeric_cols].fillna(model_data[numeric_cols].median())
        
        # Encode categorical variables
        le_type = LabelEncoder()
        model_data['Type_encoded'] = le_type.fit_transform(model_data['Type'])
        
        # Select features (only use available columns)
        potential_features = ['Store', 'Dept', 'Size', 'Type_encoded', 'Month', 'Quarter', 
                             'Week', 'IsHoliday', 'Temperature', 'Fuel_Price', 'CPI', 'Unemployment']
        
        # Filter to only include available columns
        features = [f for f in potential_features if f in model_data.columns]
        print(f"Available features: {features}")
        
        # Remove rows with missing target or features
        model_data = model_data.dropna(subset=features + ['Weekly_Sales'])
        
        X = model_data[features]
        y = model_data['Weekly_Sales']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train model
        self.model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        self.model.fit(X_train, y_train)
        
        # Predictions
        y_pred = self.model.predict(X_test)
        
        # Evaluate
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        print(f"Model Performance:")
        print(f"MAE: ${mae:,.2f}")
        print(f"RMSE: ${rmse:,.2f}")
        print(f"R²: {r2:.3f}")
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': features,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nTop Feature Importances:")
        print(feature_importance.head(10))
        
        return self.model, feature_importance
        
    def generate_insights(self):
        """Generate business insights"""
        print("\n=== BUSINESS INSIGHTS ===")
        
        insights = []
        
        # Holiday impact (check if IsHoliday column exists)
        if 'IsHoliday' in self.merged_data.columns:
            holiday_boost = self.merged_data.groupby('IsHoliday')['Weekly_Sales'].mean()
            if False in holiday_boost.index and True in holiday_boost.index:
                boost_pct = ((holiday_boost[True] - holiday_boost[False]) / holiday_boost[False] * 100)
                insights.append(f"Holiday weeks show {boost_pct:.1f}% higher sales on average")
            else:
                insights.append("Holiday impact analysis: Data available for analysis")
        else:
            insights.append("Holiday impact analysis: IsHoliday data not available in merged dataset")
        
        # Store type performance
        type_avg = self.merged_data.groupby('Type')['Weekly_Sales'].mean()
        best_type = type_avg.idxmax()
        insights.append(f"Store Type {best_type} performs best with average sales of ${type_avg[best_type]:,.2f}")
        
        # Seasonal patterns
        monthly_avg = self.merged_data.groupby('Month')['Weekly_Sales'].mean()
        peak_month = monthly_avg.idxmax()
        low_month = monthly_avg.idxmin()
        insights.append(f"Peak sales month: {peak_month} (${monthly_avg[peak_month]:,.2f})")
        insights.append(f"Lowest sales month: {low_month} (${monthly_avg[low_month]:,.2f})")
        
        # Department insights
        dept_avg = self.merged_data.groupby('Dept')['Weekly_Sales'].mean().sort_values(ascending=False)
        top_dept = dept_avg.index[0]
        insights.append(f"Top performing department: {top_dept} with ${dept_avg.iloc[0]:,.2f} average sales")
        
        print("\nKey Business Insights:")
        for i, insight in enumerate(insights, 1):
            print(f"{i}. {insight}")
            
        return insights
        
    def create_visualizations(self):
        """Create key visualizations"""
        print("\n=== CREATING VISUALIZATIONS ===")
        
        plt.style.use('default')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Sales by Store Type
        type_sales = self.merged_data.groupby('Type')['Weekly_Sales'].mean()
        axes[0,0].bar(type_sales.index, type_sales.values, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
        axes[0,0].set_title('Average Weekly Sales by Store Type')
        axes[0,0].set_ylabel('Average Weekly Sales ($)')
        
        # 2. Monthly Sales Trend
        monthly_sales = self.merged_data.groupby('Month')['Weekly_Sales'].mean()
        axes[0,1].plot(monthly_sales.index, monthly_sales.values, marker='o', linewidth=2)
        axes[0,1].set_title('Monthly Sales Trend')
        axes[0,1].set_xlabel('Month')
        axes[0,1].set_ylabel('Average Weekly Sales ($)')
        axes[0,1].grid(True, alpha=0.3)
        
        # 3. Store Size vs Sales (replacing Holiday analysis)
        if 'Size' in self.merged_data.columns:
            size_sales = self.merged_data.groupby('Size')['Weekly_Sales'].mean().head(10)
            axes[1,0].bar(range(len(size_sales)), size_sales.values, color=['#d62728', '#ff7f0e', '#2ca02c'])
            axes[1,0].set_title('Sales by Store Size')
            axes[1,0].set_ylabel('Average Weekly Sales ($)')
            axes[1,0].set_xlabel('Store Size')
        else:
            axes[1,0].text(0.5, 0.5, 'Store Size Data\nNot Available', ha='center', va='center', transform=axes[1,0].transAxes)
            axes[1,0].set_title('Store Size Analysis')
        
        # 4. Top 10 Departments
        dept_sales = self.merged_data.groupby('Dept')['Weekly_Sales'].mean().nlargest(10)
        axes[1,1].barh(range(len(dept_sales)), dept_sales.values)
        axes[1,1].set_yticks(range(len(dept_sales)))
        axes[1,1].set_yticklabels([f'Dept {d}' for d in dept_sales.index])
        axes[1,1].set_title('Top 10 Departments by Average Sales')
        axes[1,1].set_xlabel('Average Weekly Sales ($)')
        
        plt.tight_layout()
        plt.savefig('retail_analytics_dashboard.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def run_complete_analysis(self):
        """Run the complete retail analytics pipeline"""
        print("INTEGRATED RETAIL ANALYTICS FOR STORE OPTIMIZATION")
        print("=" * 60)
        
        # Load and explore data
        self.load_data()
        self.explore_data()
        
        # Merge datasets
        self.merge_datasets()
        
        # Perform analyses
        store_performance = self.analyze_store_performance()
        monthly_sales, quarterly_sales = self.seasonal_analysis()
        dept_performance = self.department_analysis()
        
        # Build predictive model
        model, feature_importance = self.build_predictive_model()
        
        # Generate insights
        insights = self.generate_insights()
        
        # Create visualizations
        self.create_visualizations()
        
        print("\n" + "=" * 60)
        print("ANALYSIS COMPLETE! Check 'retail_analytics_dashboard.png' for visualizations.")
        print("=" * 60)
        
        return {
            'store_performance': store_performance,
            'dept_performance': dept_performance,
            'model': model,
            'feature_importance': feature_importance,
            'insights': insights
        }

if __name__ == "__main__":
    # Initialize and run analysis
    analytics = RetailAnalytics()
    results = analytics.run_complete_analysis()