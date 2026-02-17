
import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from src.data_loader import load_data, inspect_data
from src.preprocessing import preprocess_pipeline
from src.balancing import balance_data
from src.mgwo import MGWO
from src.models import ModelTrainer
from src.ensemble import WeightedEnsemble
from src.evaluation import ModelEvaluator

def main():
    filepath = r"c:\kawasaki_prototype\Kaggle Dataset\kawasaki_disease_dataset_enhanced.csv"
    print(f"Loading data from: {filepath}")
    
    df = load_data(filepath)
    
    if df is not None:
        inspect_data(df)
        
        # Preprocessing
        df_clean, encoder_dict, scaler = preprocess_pipeline(df)
        
        print("\n--- Processed Data Info ---")
        print(df_clean.info())
        
        # Check class distribution of target
        target_col = 'Long-Term Effects'
        if target_col in df_clean.columns:
             print(f"\nTarget Distribution ({target_col}):")
             print(df_clean[target_col].value_counts())
             
             # Balancing
             print("\n--- Balancing Data ---")
             X = df_clean.drop(columns=[target_col])
             y = df_clean[target_col]
             X_resampled, y_resampled = balance_data(X, y)
             
             # Convert back to DataFrame if needed
             if not isinstance(X_resampled, pd.DataFrame):
                 X_resampled = pd.DataFrame(X_resampled, columns=X.columns)
             if not isinstance(y_resampled, pd.Series):
                 y_resampled = pd.Series(y_resampled, name=target_col)

             # MGWO Optimization
             print("\n--- Starting Feature Optimization (MGWO) ---")
             mgwo = MGWO(num_wolves=8, max_iter=10) 
             selected_features = mgwo.optimize(X_resampled, y_resampled)
             
             print(f"\nSelected {len(selected_features)} features: {selected_features}")
             
             if not selected_features:
                 print("No features selected! Using all.")
                 selected_features = X.columns.tolist()

             X_final = X_resampled[selected_features]
             y_final = y_resampled
             
             # Split Data
             X_train, X_test, y_train, y_test = train_test_split(X_final, y_final, test_size=0.2, random_state=42)
             
             print("\n--- Training Individual Models ---")
             trainer = ModelTrainer()
             
             xgb = trainer.train_xgboost(X_train, y_train)
             cat = trainer.train_catboost(X_train, y_train) 
             ada = trainer.train_adaboost(X_train, y_train)
             
             # Evaluate Individual Models
             print("\n--- Individual Model Evaluation ---")
             results = trainer.evaluate(X_test, y_test)
             print(f"Individual Accuracy Scores: {results}")
             
             # Create Weighted Ensemble
             weights = [results.get('XGBoost',0), results.get('CatBoost',0), results.get('AdaBoost',0)]
             estimators = [('XGBoost', xgb), ('CatBoost', cat), ('AdaBoost', ada)]
             
             ensemble = WeightedEnsemble(estimators, weights)
             
             print("\n--- Ensemble Evaluation ---")
             y_pred_ens = ensemble.predict(X_test)
             y_proba_ens = ensemble.predict_proba(X_test)
             
             ens_acc = accuracy_score(y_test, y_pred_ens)
             print(f"Ensemble Accuracy: {ens_acc:.4f}")
             print("\nClassification Report (Ensemble):")
             print(classification_report(y_test, y_pred_ens))
             
             # Plots
             print("\n--- Generating Plots ---")
             evaluator = ModelEvaluator(output_dir='results')
             # Encoder logic mapping needs verification if possible, but assuming lexical sort
             # Mild (0), None (1), Severe (2)
             classes = ['Mild', 'None', 'Severe'] 
             
             evaluator.plot_confusion_matrix(y_test, y_pred_ens, labels=classes, filename='ensemble_cm.png')
             evaluator.plot_roc_curve(y_test, y_proba_ens, n_classes=3, labels=classes, filename='ensemble_roc.png')
             
             # Save Models
             trainer.save_models()
             
             # Save Artifacts for Inference
             if not os.path.exists('models'):
                 os.makedirs('models')
                 
             joblib.dump(scaler, 'models/scaler.pkl')
             joblib.dump(encoder_dict, 'models/encoders.pkl')
             joblib.dump(selected_features, 'models/features.pkl')
             joblib.dump(weights, 'models/weights.pkl')
             print("Saved Scaler, Encoders, Features, and Weights to models/")

if __name__ == "__main__":
    main()
