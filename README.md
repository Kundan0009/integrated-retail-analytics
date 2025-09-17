# 🛒 Integrated Retail Analytics for Store Optimization

A comprehensive machine learning project for predicting weekly sales and optimizing retail store performance using Walmart's historical sales data.

## 📊 Project Overview

This project analyzes retail sales data from 45 Walmart stores to predict weekly sales and provide actionable business insights for store optimization. The analysis includes comprehensive EDA, feature engineering, and multiple ML models with deployment-ready web application.

## 🎯 Objectives

1. **Exploratory Data Analysis** - Understand sales patterns and trends
2. **Store Performance Analysis** - Identify key factors influencing sales
3. **Seasonal Trend Analysis** - Analyze holiday and seasonal impacts
4. **Predictive Modeling** - Build accurate sales forecasting models
5. **Business Insights** - Provide actionable recommendations

## 📁 Project Structure

```
├── Integrated_Retail_Analytics_Final.ipynb    # Main analysis notebook
├── app.py                                     # Streamlit web application
├── deploy.py                                  # Model deployment script
├── requirements.txt                           # Python dependencies
├── README.md                                  # Project documentation
├── sales data-set.csv                         # Sales dataset
├── stores data-set.csv                        # Store information
├── Features data set.csv                      # External features
├── best_sales_prediction_model.joblib        # Trained model
└── feature_columns.pkl                        # Feature list
```

## 🔧 Installation & Setup

### Prerequisites
- Python 3.8+
- pip package manager

### Installation Steps

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/integrated-retail-analytics
cd integrated-retail-analytics
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Prepare model files**
```bash
python deploy.py
```

4. **Run the web application**
```bash
python -m streamlit run app.py
```

## 📈 Key Features

### Data Analysis
- **15+ Comprehensive Charts** with business insights
- **UBM Analysis**: Univariate, Bivariate, Multivariate
- **Statistical Testing** with hypothesis validation
- **Seasonal Pattern Analysis** and holiday impact assessment

### Machine Learning Models
- **Random Forest Regressor** (Best Performance: 97.4% R²)
- **Linear Regression** (Baseline Model)
- **Gradient Boosting** (Alternative Ensemble)
- **Cross-validation** and hyperparameter tuning

### Web Application
- **Interactive Interface** for sales predictions
- **Real-time Predictions** with user inputs
- **Input Validation** and error handling
- **Responsive Design** for all devices

## 📊 Dataset Information

### Sales Data (421,570 records)
- Store ID, Department, Date, Weekly Sales, Holiday indicator

### Store Data (45 stores)
- Store Type (A, B, C), Store Size

### Features Data (8,190 records)
- Temperature, Fuel Price, CPI, Unemployment Rate
- MarkDown promotions, Holiday indicators

## 🚀 Usage

### Jupyter Notebook Analysis
```bash
jupyter notebook Integrated_Retail_Analytics_Final.ipynb
```

### Web Application
1. Start the app: `python -m streamlit run app.py`
2. Open browser: `http://localhost:8501`
3. Input store parameters
4. Get instant sales predictions

### API Usage Example
```python
import joblib
import pandas as pd

# Load model
model = joblib.load('best_sales_prediction_model.joblib')

# Prepare input
input_data = {
    'Store': 1, 'Dept': 1, 'Size': 151315,
    'Type_encoded': 0, 'Month': 12, 'Year': 2023, 'Quarter': 4
}

# Predict
prediction = model.predict(pd.DataFrame([input_data]))
print(f"Predicted Sales: ${prediction[0]:,.2f}")
```

## 📊 Key Insights

### Business Findings
- **Store Type A** outperforms B and C by 64% and 111% respectively
- **Q4 seasonal surge** with December showing peak sales
- **Department-specific patterns** with significant performance variations
- **External factors impact**: Temperature, fuel prices, and economic indicators

### Model Performance
- **Random Forest**: R² = 0.974, MAE = $1,247
- **Feature Importance**: Department (62.5%), Store Size (19.3%), Store ID (5.8%)
- **Cross-validation**: Stable performance across different data splits

## 🎯 Business Impact

### Recommendations
1. **Resource Allocation**: Focus on Type A store expansion
2. **Inventory Planning**: Optimize for Q4 seasonal surge
3. **Department Strategy**: Implement department-specific approaches
4. **Predictive Planning**: Use model for demand forecasting

### Expected Benefits
- **15-20% improvement** in inventory optimization
- **Reduced stockouts** during peak seasons
- **Better resource allocation** across store types
- **Data-driven decision making** for strategic planning

## 🛠️ Technical Stack

- **Python 3.8+**: Core programming language
- **Pandas & NumPy**: Data manipulation and analysis
- **Scikit-learn**: Machine learning models
- **Matplotlib & Seaborn**: Data visualization
- **Streamlit**: Web application framework
- **Joblib**: Model serialization

## 📋 Model Evaluation

### Metrics Used
- **R² Score**: Model's ability to explain variance
- **MAE**: Average absolute prediction error
- **RMSE**: Root mean squared error
- **Cross-validation**: Model stability assessment

### Performance Comparison
| Model | R² Score | MAE ($) | RMSE ($) |
|-------|----------|---------|----------|
| Random Forest | 0.974 | 1,247 | 2,156 |
| Linear Regression | 0.891 | 2,134 | 3,892 |
| Gradient Boosting | 0.968 | 1,389 | 2,298 |

## 🚀 Deployment Options

### Local Deployment
```bash
python -m streamlit run app.py
```

### Cloud Deployment
- **Streamlit Cloud**: Free hosting with GitHub integration
- **Heroku**: Professional cloud platform
- **AWS/Azure**: Enterprise-level deployment

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👨‍💻 Author

**Your Name**
- GitHub: [@yourusername](https://github.com/yourusername)
- LinkedIn: [Your LinkedIn](https://linkedin.com/in/yourprofile)
- Email: your.email@example.com

## 🙏 Acknowledgments

- Walmart for providing the dataset
- Scikit-learn community for ML tools
- Streamlit team for the web framework
- Open source community for various libraries

## 📞 Support

For support, email your.email@example.com or create an issue in the GitHub repository.

---

⭐ **Star this repository if you found it helpful!**