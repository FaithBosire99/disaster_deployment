import streamlit as st
import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
from datetime import datetime
import traceback

# -------------------------------
# Streamlit App Configuration
# -------------------------------
st.title("Disaster Predictions 2024")
st.write("Predict Economic Loss and Fatalities based on Date")

# -------------------------------
# Load models with error handling
# -------------------------------
@st.cache_resource
def load_models():
    try:
        model_econ = joblib.load("economic_loss_model.pkl")
        model_fatal = joblib.load("fatalities_model.pkl")
        return model_econ, model_fatal
    except FileNotFoundError as e:
        st.error(f"Model file not found: {e}")
        st.stop()
    except Exception as e:
        st.error(f"Error loading models: {e}")
        st.stop()

# -------------------------------
# Load and preprocess data with error handling
# -------------------------------
@st.cache_data
def load_and_process_data():
    try:
        # Load data
        df = pd.read_csv("natural_disasters_2024.csv")
        
        # Display data info for debugging
        st.sidebar.write("Data shape:", df.shape)
        st.sidebar.write("Columns:", df.columns.tolist())
        
        # Check if Date column exists
        if 'Date' not in df.columns:
            st.error("'Date' column not found in CSV. Available columns: " + ", ".join(df.columns))
            st.stop()
        
        # Convert Date column
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
        
        # Check for invalid dates
        if df['Date'].isna().any():
            st.warning(f"Found {df['Date'].isna().sum()} invalid dates that were converted to NaT")
            df = df.dropna(subset=['Date'])
        
        df.set_index('Date', inplace=True)
        
        # Check required columns
        required_cols = ['Economic_Loss($)', 'Fatalities', 'Disaster_ID']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            st.error(f"Missing required columns: {missing_cols}")
            st.stop()
        
        # Monthly aggregation
        monthly_data = df.resample('M').agg({
            'Economic_Loss($)': 'sum',
            'Fatalities': 'sum',
            'Disaster_ID': 'count'  # Num_Disasters
        })
        monthly_data.rename(columns={'Disaster_ID': 'Num_Disasters'}, inplace=True)
        
        # Create lag & rolling features
        monthly_data = create_lag_features(monthly_data, 'Economic_Loss($)', 3)
        monthly_data = create_lag_features(monthly_data, 'Fatalities', 3)
        monthly_data['Economic_Loss_roll_mean_3'] = monthly_data['Economic_Loss($)'].rolling(3).mean()
        monthly_data['Fatalities_roll_mean_3'] = monthly_data['Fatalities'].rolling(3).mean()
        
        # Drop rows with NaN values
        monthly_data.dropna(inplace=True)
        
        if monthly_data.empty:
            st.error("No data remaining after preprocessing. Check your data quality.")
            st.stop()
        
        return monthly_data
        
    except FileNotFoundError:
        st.error("CSV file 'natural_disasters_2024.csv' not found. Please ensure the file is in the same directory.")
        st.stop()
    except Exception as e:
        st.error(f"Error loading/processing data: {e}")
        st.error("Traceback:", exc_info=True)
        st.stop()

def create_lag_features(df, target_col, n_lags=3):
    """Create lag features for time series"""
    for lag in range(1, n_lags + 1):
        df[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)
    return df

# -------------------------------
# Get feature names from trained models
# -------------------------------
def get_model_features():
    """Extract feature names from the trained models"""
    try:
        model_econ, model_fatal = load_models()
        
        # Get feature names from XGBoost models
        econ_features = model_econ.get_booster().feature_names
        fatal_features = model_fatal.get_booster().feature_names
        
        st.sidebar.write("**Economic Model Features:**")
        st.sidebar.write(econ_features)
        st.sidebar.write("**Fatal Model Features:**")
        st.sidebar.write(fatal_features)
        
        return econ_features, fatal_features
    except Exception as e:
        st.error(f"Could not extract feature names from models: {e}")
        # Fallback to the order shown in error message
        econ_features = [
            'Economic_Loss($)_lag_1', 'Economic_Loss($)_lag_2', 'Economic_Loss($)_lag_3',
            'Fatalities_lag_1', 'Fatalities_lag_2', 'Fatalities_lag_3',
            'Economic_Loss_roll_mean_3', 'Fatalities_roll_mean_3', 'Num_Disasters'
        ]
        
        # Based on error message, the fatal model expects this order:
        fatal_features = [
            'Fatalities', 'Num_Disasters', 'Fatalities_lag_1', 'Fatalities_lag_2', 'Fatalities_lag_3',
            'Economic_Loss($)_lag_1', 'Economic_Loss($)_lag_2', 'Economic_Loss($)_lag_3',
            'Fatalities_roll_mean_3', 'Economic_Loss_roll_mean_3'
        ]
        
        return econ_features, fatal_features

# -------------------------------
# Main App Logic
# -------------------------------
try:
    # Load models and data
    model_econ, model_fatal = load_models()
    monthly_data = load_and_process_data()
    
    # Get correct feature names from models
    econ_features, fatal_features = get_model_features()
    
    # Display data info
    st.write(f"Data available from {monthly_data.index.min().strftime('%Y-%m')} to {monthly_data.index.max().strftime('%Y-%m')}")
    st.write(f"Total months of data: {len(monthly_data)}")
    
    # Date selection
    min_date = monthly_data.index.min().date()
    max_date = monthly_data.index.max().date()
    
    selected_date = st.date_input(
        "Select a month:",
        value=max_date,  # Default to latest date
        min_value=min_date,
        max_value=max_date
    )
    
    # Convert to pandas datetime and normalize to first of month
    selected_date = pd.to_datetime(selected_date).replace(day=1)
    
    # Find the closest available date
    available_dates = monthly_data.index
    closest_date = min(available_dates, key=lambda x: abs(x - selected_date))
    
    if abs((closest_date - selected_date).days) > 31:  # More than a month difference
        st.warning(f"Selected date not available. Using closest date: {closest_date.strftime('%Y-%m')}")
    
    # -------------------------------
    # Make predictions
    # -------------------------------
    try:
        # Prepare features for Economic Loss Model
        st.write("**Preparing Economic Loss Features...**")
        
        # Check if we need to add current values for fatal model
        current_row = monthly_data.loc[closest_date].copy()
        if 'Fatalities' in fatal_features and 'Fatalities' not in current_row.index:
            current_row['Fatalities'] = monthly_data.loc[closest_date, 'Fatalities']
        
        # Economic Loss Prediction
        features_econ_data = []
        for feature in econ_features:
            if feature in current_row.index:
                features_econ_data.append(current_row[feature])
            else:
                st.warning(f"Missing feature {feature}, using 0")
                features_econ_data.append(0)
        
        features_econ = pd.DataFrame([features_econ_data], columns=econ_features)
        
        st.write("Economic features shape:", features_econ.shape)
        st.write("Economic features preview:", features_econ.head())
        
        pred_econ = model_econ.predict(features_econ)[0]
        
        # Fatalities Prediction  
        st.write("**Preparing Fatalities Features...**")
        
        features_fatal_data = []
        for feature in fatal_features:
            if feature in current_row.index:
                features_fatal_data.append(current_row[feature])
            else:
                st.warning(f"Missing feature {feature}, using 0")
                features_fatal_data.append(0)
        
        features_fatal = pd.DataFrame([features_fatal_data], columns=fatal_features)
        
        st.write("Fatal features shape:", features_fatal.shape)
        st.write("Fatal features preview:", features_fatal.head())
        
        pred_fatal = model_fatal.predict(features_fatal)[0]
        
        # Display results
        st.success("Predictions Generated Successfully!")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric(
                label=f"Economic Loss ({closest_date.strftime('%Y-%m')})",
                value=f"${pred_econ:,.0f}"
            )
        
        with col2:
            st.metric(
                label=f"Fatalities ({closest_date.strftime('%Y-%m')})",
                value=f"{int(pred_fatal)}"
            )
        
        # Show actual vs predicted if available
        if closest_date in monthly_data.index:
            actual_econ = monthly_data.loc[closest_date, 'Economic_Loss($)']
            actual_fatal = monthly_data.loc[closest_date, 'Fatalities']
            
            st.subheader("Actual vs Predicted Comparison")
            
            comparison_data = {
                'Metric': ['Economic Loss ($)', 'Fatalities'],
                'Actual': [f"{actual_econ:,.0f}", f"{int(actual_fatal)}"],
                'Predicted': [f"{pred_econ:,.0f}", f"{int(pred_fatal)}"]
            }
            
            st.table(pd.DataFrame(comparison_data))
        
        # Show feature values used for prediction
        with st.expander("Feature Values Used"):
            st.write("**Economic Loss Model Features:**")
            st.dataframe(features_econ)
            st.write("**Fatalities Model Features:**")
            st.dataframe(features_fatal)
            
    except Exception as e:
        st.error(f"Error making predictions: {e}")
        st.error("Full traceback:")
        st.text(traceback.format_exc())

except Exception as e:
    st.error(f"Application error: {e}")
    st.error("Full traceback:")
    st.text(traceback.format_exc())

# -------------------------------
# Debug Information
# -------------------------------
with st.sidebar:
    st.subheader("Debug Information")
    if 'monthly_data' in locals():
        st.write("Available dates:")
        st.write(monthly_data.index.strftime('%Y-%m').tolist())