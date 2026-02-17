
import pandas as pd
import os

def load_data(filepath):
    """
    Loads the Kawasaki Disease dataset from a CSV file.
    
    Args:
        filepath (str): Path to the CSV file.
        
    Returns:
        pd.DataFrame: Loaded dataset.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"The file {filepath} was not found.")
    
    try:
        df = pd.read_csv(filepath)
        print(f"Successfully loaded dataset with {df.shape[0]} rows and {df.shape[1]} columns.")
        return df
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None

def inspect_data(df):
    """
    Performs basic exploratory data analysis (EDA).
    
    Args:
        df (pd.DataFrame): The dataset frame.
    """
    if df is None:
        print("No dataframe to inspect.")
        return

    print("\n--- Dataset Info ---")
    print(df.info())
    
    print("\n--- First 5 Rows ---")
    print(df.head())
    
    print("\n--- Missing Values ---")
    print(df.isnull().sum())
    
    print("\n--- Class Distribution (assuming 'Kawasaki' or similar target column exists) ---")
    # Identify potential target columns
    potential_targets = [col for col in df.columns if 'outcome' in col.lower() or 'target' in col.lower() or 'class' in col.lower() or 'diagnosis' in col.lower()]
    if potential_targets:
        print(f"Potential target columns found: {potential_targets}")
        for col in potential_targets:
            print(f"\nDistribution for {col}:")
            print(df[col].value_counts(normalize=True))
    else:
        print("No obvious target column found. Please inspect columns manually.")
        print(df.columns.tolist())
