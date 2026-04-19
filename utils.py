import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

def load_data(filepath):
    """Load the carrier dataset."""
    df = pd.read_csv(filepath)
    return df

def preprocess_data(df):
    """
    Handle missing values, encode categorical variables, and scale numerical data.
    """
    processed_df = df.copy()
    
    # Drop Student_ID if exists as it's just an index
    if 'Student_ID' in processed_df.columns:
        processed_df = processed_df.drop('Student_ID', axis=1)
        
    # Identification of columns
    categorical_cols = processed_df.select_dtypes(include=['object']).columns
    numerical_cols = processed_df.select_dtypes(exclude=['object']).columns
    
    # Handle missing values
    for col in categorical_cols:
        processed_df[col] = processed_df[col].fillna(processed_df[col].mode()[0])
    for col in numerical_cols:
        processed_df[col] = processed_df[col].fillna(processed_df[col].median())
        
    # Label Encoding for categoricals
    encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        processed_df[col] = le.fit_transform(processed_df[col])
        encoders[col] = le
        
    # Scaling
    scaler = MinMaxScaler()
    processed_df_scaled = pd.DataFrame(scaler.fit_transform(processed_df), columns=processed_df.columns)
    
    return processed_df_scaled, scaler, encoders

def evaluate_model(y_true, y_pred):
    """Calculate regression metrics."""
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return {
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    }

def get_recommendations(student_data, df_original, field_encoder, n=3):
    """
    Recommend top career paths based on profile characteristics.
    In RSVD context, we find fields that map well to the student's latent factors.
    For simplicity, we analyze correlations or use field labels.
    """
    # Simply list unique fields if needed, but here we can suggest 
    # based on the highest predicted satisfaction or salary across potential hypothetical fields.
    pass # To be expanded in train.py / app.py logic
