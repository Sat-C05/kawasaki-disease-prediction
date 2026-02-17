
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

def clean_data(df):
    """
    Cleans the dataset by handling missing values and duplicates.
    """
    # Remove duplicates
    initial_rows = len(df)
    df = df.drop_duplicates()
    if len(df) < initial_rows:
        print(f"Removed {initial_rows - len(df)} duplicate rows.")
    
    # Drop irrelevant columns for modeling
    drop_cols = ['Patient ID', 'Date of Diagnosis']
    df = df.drop(columns=[col for col in drop_cols if col in df.columns], errors='ignore')

    # Handle Missing Values
    # Numerical: Mean Imputation
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mean())
            print(f"Filled missing values in {col} with mean.")
            
    # Categorical: 
    # specific handling for 'Long-Term Effects' & 'Complications'
    if 'Long-Term Effects' in df.columns:
        df['Long-Term Effects'] = df['Long-Term Effects'].fillna('None')
        print("Filled missing 'Long-Term Effects' with 'None'.")
        
    if 'Complications' in df.columns:
        df['Complications'] = df['Complications'].fillna('None')
        print("Filled missing 'Complications' with 'None'.")

    # Mode imputation for other categorical columns if any
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        if df[col].isnull().sum() > 0:
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            print(f"Filled missing values in {col} with mode: {mode_val}")

    return df

def encode_data(df, target_col='Long-Term Effects'):
    """
    Encodes categorical variables.
    Target variable is Label Encoded.
    Features are Label Encoded (suitable for tree-based models).
    """
    le_dict = {}
    
    # Encode target first
    if target_col in df.columns:
        le_target = LabelEncoder()
        df[target_col] = le_target.fit_transform(df[target_col])
        le_dict[target_col] = le_target
        print(f"Encoded Target '{target_col}': {dict(zip(le_target.classes_, le_target.transform(le_target.classes_)))}")
    
    # Encode other categorical columns
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        if col != target_col:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            le_dict[col] = le
            
    return df, le_dict

def normalize_data(df, target_col='Long-Term Effects'):
    """
    Normalizes numerical features using Z-score (StandardScaler).
    Excludes the target column.
    """
    scaler = StandardScaler()
    num_cols = df.select_dtypes(include=[np.number]).columns
    # Exclude target from normalization
    feature_cols = [col for col in num_cols if col != target_col]
    
    if feature_cols:
        df[feature_cols] = scaler.fit_transform(df[feature_cols])
        print(f"Normalized columns: {feature_cols}")
        
    return df, scaler

def handle_outliers(df, target_col='Long-Term Effects'):
    """
    Detects and handles outliers using IQR method for numerical features.
    Caps outliers at 1.5*IQR bounds.
    """
    num_cols = df.select_dtypes(include=[np.number]).columns
    feature_cols = [col for col in num_cols if col != target_col]
    
    for col in feature_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # Cap values
        outliers_count = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
        if outliers_count > 0:
            df[col] = np.where(df[col] < lower_bound, lower_bound, df[col])
            df[col] = np.where(df[col] > upper_bound, upper_bound, df[col])
            print(f"Capped {outliers_count} outliers in {col}")
            
    return df

def preprocess_pipeline(df, target_col='Long-Term Effects'):
    print("--- Starting Preprocessing ---")
    df = clean_data(df)
    df, encoders = encode_data(df, target_col)
    df = handle_outliers(df, target_col)
    df, scaler = normalize_data(df, target_col)
    print("--- Preprocessing Complete ---")
    return df, encoders, scaler
