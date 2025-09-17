import streamlit as st
import pandas as pd
import numpy as np
import joblib
import pickle
from sklearn.preprocessing import LabelEncoder

# Load the trained model and preprocessing objects
@st.cache_resource
def load_model():
    try:
        model = joblib.load('best_sales_prediction_model.joblib')
        with open('feature_columns.pkl', 'rb') as f:
            feature_cols = pickle.load(f)
        return model, feature_cols
    except:
        st.error("Model files not found. Please train and save the model first.")
        return None, None

def main():
    st.title("🛒 Retail Sales Prediction App")
    st.markdown("### Predict weekly sales for Walmart stores")
    
    model, feature_cols = load_model()
    
    if model is None:
        st.stop()
    
    # Input form
    col1, col2 = st.columns(2)
    
    with col1:
        store = st.number_input("Store ID", min_value=1, max_value=45, value=1)
        dept = st.number_input("Department", min_value=1, max_value=99, value=1)
        size = st.number_input("Store Size (sq ft)", min_value=30000, max_value=220000, value=150000)
        store_type = st.selectbox("Store Type", ["A", "B", "C"])
        
    with col2:
        month = st.selectbox("Month", list(range(1, 13)), index=0)
        year = st.number_input("Year", min_value=2010, max_value=2025, value=2023)
        quarter = st.selectbox("Quarter", [1, 2, 3, 4])
        temperature = st.number_input("Temperature (°F)", min_value=0.0, max_value=100.0, value=70.0)
    
    # Additional inputs
    fuel_price = st.number_input("Fuel Price ($)", min_value=2.0, max_value=5.0, value=3.5)
    cpi = st.number_input("CPI", min_value=200.0, max_value=250.0, value=220.0)
    unemployment = st.number_input("Unemployment Rate (%)", min_value=3.0, max_value=15.0, value=7.0)
    is_holiday = st.checkbox("Is Holiday Week?")
    
    if st.button("Predict Sales", type="primary"):
        # Prepare input data
        input_data = {
            'Store': store,
            'Dept': dept,
            'Size': size,
            'Type_encoded': 0 if store_type == 'A' else (1 if store_type == 'B' else 2),
            'Month': month,
            'Year': year,
            'Quarter': quarter,
            'Temperature': temperature,
            'Fuel_Price': fuel_price,
            'CPI': cpi,
            'Unemployment': unemployment,
            'IsHoliday_num': int(is_holiday)
        }
        
        # Add season encoding
        season_map = {12: 'Winter', 1: 'Winter', 2: 'Winter',
                     3: 'Spring', 4: 'Spring', 5: 'Spring',
                     6: 'Summer', 7: 'Summer', 8: 'Summer',
                     9: 'Fall', 10: 'Fall', 11: 'Fall'}
        season = season_map[month]
        
        # Add season dummies
        for s in ['Fall', 'Spring', 'Summer', 'Winter']:
            input_data[f'Season_{s}'] = 1 if season == s else 0
        
        # Add missing columns with default values
        for col in feature_cols:
            if col not in input_data:
                input_data[col] = 0
        
        # Create DataFrame and predict
        input_df = pd.DataFrame([input_data])
        input_df = input_df[feature_cols]  # Ensure correct column order
        
        try:
            prediction = model.predict(input_df)[0]
            
            st.success(f"### Predicted Weekly Sales: ${prediction:,.2f}")
            
            # Display input summary
            st.markdown("#### Input Summary:")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Store", store)
                st.metric("Department", dept)
                st.metric("Store Type", store_type)
            with col2:
                st.metric("Month", month)
                st.metric("Year", year)
                st.metric("Season", season)
            with col3:
                st.metric("Temperature", f"{temperature}°F")
                st.metric("Fuel Price", f"${fuel_price}")
                st.metric("Holiday", "Yes" if is_holiday else "No")
                
        except Exception as e:
            st.error(f"Prediction error: {str(e)}")

if __name__ == "__main__":
    main()