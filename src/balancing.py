
import pandas as pd
from imblearn.over_sampling import ADASYN
from collections import Counter

def balance_data(X, y):
    """
    Applies ADASYN to balance the class distribution.
    
    Args:
        X (pd.DataFrame): Features
        y (pd.Series): Target
        
    Returns:
        X_resampled, y_resampled
    """
    print(f"Original Class Distribution: {Counter(y)}")
    
    # Check if balancing is actually needed
    # If standard deviation of counts is small, maybe skip? 
    # But ADASYN handles this usually.
    
    try:
        # sampling_strategy='auto' resamples all classes but the majority class
        adasyn = ADASYN(random_state=42, sampling_strategy='auto') 
        X_resampled, y_resampled = adasyn.fit_resample(X, y)
        
        print(f"Resampled Class Distribution: {Counter(y_resampled)}")
        print(f"Added {len(X_resampled) - len(X)} synthetic samples.")
        
        return X_resampled, y_resampled
        
    except ValueError as e:
        print(f"ADASYN skipped or failed: {e}")
        print("Returning original data.")
        return X, y
    except Exception as e:
        print(f"An unexpected error occurred during ADASYN: {e}")
        return X, y
