
import pandas as pd
import joblib
import numpy as np
import sys
import os
# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.ensemble import WeightedEnsemble
from src.models import ModelTrainer # needed for class definitions if loading pickle requires it? 
# Usually joblib saves the class instance, so we might need the class definition available in scope or just import.

def load_inference_artifacts(models_dir='models'):
    print("Loading artifacts...")
    try:
        scaler = joblib.load(os.path.join(models_dir, 'scaler.pkl'))
        encoders = joblib.load(os.path.join(models_dir, 'encoders.pkl'))
        features = joblib.load(os.path.join(models_dir, 'features.pkl'))
        
        # Load Models
        xgb = joblib.load(os.path.join(models_dir, 'XGBoost.pkl'))
        cat = joblib.load(os.path.join(models_dir, 'CatBoost.pkl'))
        ada = joblib.load(os.path.join(models_dir, 'AdaBoost.pkl'))
        
        try:
            weights = joblib.load(os.path.join(models_dir, 'weights.pkl'))
        except:
            weights = [1, 1, 1]
            
        return {
            'scaler': scaler,
            'encoders': encoders,
            'features': features,
            'weights': weights,
            'models': {
                'XGBoost': xgb,
                'CatBoost': cat,
                'AdaBoost': ada
            }
        }
    except Exception as e:
        print(f"Error loading artifacts: {e}")
        return None

def predict_patient(data_dict, artifacts):
    """
    Predicts outcome for a single patient dictionary.
    data_dict: {'Age at Diagnosis': 5, 'Gender': 'Male', ...}
    """
    # 1. Convert to DataFrame
    df = pd.DataFrame([data_dict])
    
    # 2. Preprocessing
    # Encode Categoricals
    encoders = artifacts['encoders']
    for col, le in encoders.items():
        if col in df.columns:
            # Handle unknown labels loosely for prototype
            val = str(df[col].iloc[0])
            if val in le.classes_:
                df[col] = le.transform([val])
            else:
                # Mode or default? For now, 0
                df[col] = 0
                
    # 3. Normalize
    scaler = artifacts['scaler']
    # Scaler expects all numeric columns used during fit.
    # We need to ensure df has all columns expected by scaler.
    # This is tricky if input is partial. 
    # For this prototype, let's assume input has all features used in training (before selection).
    # But wait, scaler was fitted on df_clean which had ALL columns.
    # We need to match that schema.
    
    # Actually, simpler approach for prototype:
    # Just select the features needed for the model and manually scale if possible?
    # No, we must use the scaler.
    
    # Ensure all columns exist (fill with 0 or defaults if missing)
    required_cols = scaler.feature_names_in_ if hasattr(scaler, 'feature_names_in_') else df.columns
    for col in required_cols:
        if col not in df.columns:
            df[col] = 0 # Dummy fill
            
    # Reorder columns to match scaler
    df_for_scale = df[required_cols]
    df_scaled = scaler.transform(df_for_scale)
    df_scaled = pd.DataFrame(df_scaled, columns=required_cols)
    
    # 4. Feature Selection
    selected_features = artifacts['features']
    # We actually need to map the scaled columns to the selected features.
    # Note: selected_features in main.py was from X_resampled (which was scaled).
    # So we just select them from df_scaled.
    
    X_final = df_scaled[selected_features]
    
    # 5. Prediction
    models = artifacts['models']
    
    # Load Weights for Transparency
    if 'weights' in artifacts:
        weights = artifacts['weights']
    else:
        weights = [1, 1, 1]

    # Recreate Ensemble
    # Try to unpack models dict carefully
    # The models dict keys are 'XGBoost', 'CatBoost', 'AdaBoost'
    estimators = [(name, model) for name, model in models.items()]
    
    ensemble = WeightedEnsemble(
        estimators=estimators,
        weights=weights
    )
    
    # Get prediction probability (Ensemble)
    try:
        probas = ensemble.predict_proba(X_final)[0]
        max_prob = np.max(probas) * 100
        pred_idx = ensemble.predict(X_final)[0]
    except:
        max_prob = 0.0
        pred_idx = 0
        
    # Get Individual Model Votes & Strategies
    model_votes = {}
    
    # Static Strategies (could be dynamic if we had feature importance per prediction)
    strategies = {
        'XGBoost': 'Prioritizes split accuracy on continuous features like Fever Duration.',
        'CatBoost': 'Specializes in categorical data, weighing Gender and Echo findings heavily.',
        'AdaBoost': 'Focuses on hard-to-classify cases to correct ensemble errors.'
    }
    
    # Calculate Voting Power (Normalized Weights)
    total_weight = sum(weights) if sum(weights) > 0 else 1
    norm_weights = {k: round((w/total_weight)*100, 1) for k, w in zip(models.keys(), weights)}

    for name, model in models.items():
        try:
            if hasattr(model, 'predict_proba'):
                m_proba = model.predict_proba(X_final)[0]
                m_conf = np.max(m_proba) * 100
                m_pred_idx = np.argmax(m_proba)
                
                # Decode label
                target_le = encoders.get('Long-Term Effects')
                if target_le:
                    m_label = target_le.inverse_transform([m_pred_idx])[0]
                else:
                    m_label = str(m_pred_idx)
                
                # Include weight and strategy
                model_votes[name] = {
                    'confidence': float(round(m_conf, 1)), 
                    'prediction': m_label,
                    'weight': float(norm_weights.get(name, 0)),
                    'strategy': strategies.get(name, 'General Classification')
                }
            else:
                model_votes[name] = {'confidence': 0.0, 'prediction': 'N/A', 'weight': 0.0, 'strategy': 'N/A'}
        except Exception as e:
            print(f"Error getting vote for {name}: {e}")
            model_votes[name] = {'confidence': 0.0, 'prediction': 'Error', 'weight': 0.0, 'strategy': 'Error'}
    
    # Decode target
    target_le = encoders.get('Long-Term Effects')
    if target_le:
        pred_label = target_le.inverse_transform([pred_idx])[0]
    else:
        pred_label = str(pred_idx)
        
    explanations = explain_risk_factors(data_dict, pred_label)
        
    return pred_label, float(max_prob), explanations, model_votes

def explain_risk_factors(data, prediction):
    """
    Generates rule-based explanations for the prediction.
    """
    reasons = []
    
    # 1. Biological Factors
    age = float(data.get('Age at Diagnosis', 10))
    if age < 1:
        reasons.append("Infant (<1 year) implies higher risk of coronary abnormalities.")
    elif age < 5:
        reasons.append("Age < 5 years is a known risk factor.")
        
    if data.get('Gender') == 'Male':
        reasons.append("Male gender is associated with slightly higher susceptibility.")
        
    # 2. Clinical Findings
    fever = float(data.get('Fever Duration', 0))
    if fever > 10:
        reasons.append(f"Prolonged fever ({int(fever)} days) significantly increases aneurysm risk.")
        
    lab = data.get('Laboratory Tests', '')
    if lab in ['High CRP', 'Elevated ESR', 'Low Albumin']:
        reasons.append(f"Abnormal labs ({lab}) indicate active inflammation.")
        
    # 3. Cardiac Status
    echo = data.get('Echocardiography', 'Normal')
    if echo != 'Normal':
        reasons.append(f"Echocardiography shows {echo}, a critical warning sign.")
        
    complications = data.get('Complications', 'None')
    if complications != 'None':
        reasons.append(f"Presence of {complications} confirms severity.")
        
    # 4. Treatment Response
    status = data.get('Clinical Outcomes', 'Stable')
    if status == 'Worsening':
        reasons.append("Worsening clinical status despite treatment suggests resistance.")
    elif status == 'Improvement':
        reasons.append("Positive response to treatment lowers long-term risk.")
        
    # 5. Treatment Type
    treatment = data.get('Treatment Approach', '')
    if treatment == 'Observational' and prediction == 'Severe':
        reasons.append("Lack of active treatment (IVIG) increases risk.")
        
    if not reasons and prediction == 'None':
        reasons.append("No significant risk factors identified.")
    elif not reasons and prediction != 'None':
        t_val = "Moderate" if prediction == 'Mild' else "High"
        reasons.append(f"{t_val} risk predicted based on combined feature interaction.")
        
    return reasons

def main():
    artifacts = load_inference_artifacts()
    if not artifacts:
        return
        
    print("\n--- Inference System Ready ---")
    print("Enter patient details (dummy example running):")
    
    # Dummy Patient
    # Features selected often: Gender, Location, Symptoms, Complications, Follow-up Visits
    new_patient = {
        'Age at Diagnosis': 5,
        'Gender': 'Male',
        'Ethnicity': 'Asian',
        'Location': 'Urban',
        'Fever Duration': 10,
        'Symptoms': 'Rash',
        'Laboratory Tests': 'High CRP',
        'Echocardiography': 'Normal',
        'Treatment Approach': 'IVIG',
        'Clinical Outcomes': 'Stable',
        'Complications': 'None',
        'Follow-up Visits': 'Scheduled'
    }
    
    print(f"Input: {new_patient}")
    try:
        prediction = predict_patient(new_patient, artifacts)
        print(f"\nPredicted Long-Term Effect: {prediction}")
    except Exception as e:
        print(f"Prediction failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
