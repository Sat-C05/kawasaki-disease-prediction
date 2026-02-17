
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

class ModelTrainer:
    def __init__(self):
        self.models = {}

    def train_xgboost(self, X_train, y_train):
        print("Training XGBoost...")
        # default regularization (L2 reg_lambda=1) is usually on by default in XGBoost
        model = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', n_estimators=100)
        model.fit(X_train, y_train)
        self.models['XGBoost'] = model
        return model

    def train_catboost(self, X_train, y_train):
        print("Training CatBoost...")
        # CatBoost handles categorical features well, but we already encoded them.
        model = CatBoostClassifier(iterations=100, verbose=False)
        model.fit(X_train, y_train)
        self.models['CatBoost'] = model
        return model

    def train_adaboost(self, X_train, y_train):
        print("Training AdaBoost...")
        model = AdaBoostClassifier(n_estimators=100) # algorithm='SAMME' removed for sklearn 1.8+ compatibility
        model.fit(X_train, y_train)
        self.models['AdaBoost'] = model
        return model

    def evaluate(self, X_test, y_test):
        results = {}
        for name, model in self.models.items():
            try:
                y_pred = model.predict(X_test)
                # CatBoost might return [[pred]] or similar for some versions, ensure shape
                # but usually it's fine.
                acc = accuracy_score(y_test, y_pred)
                results[name] = acc
                print(f"{name} Accuracy: {acc:.4f}")
            except Exception as e:
                print(f"Error evaluating {name}: {e}")
        return results

    def save_models(self, directory='models'):
        if not os.path.exists(directory):
            os.makedirs(directory)
        for name, model in self.models.items():
            filepath = os.path.join(directory, f"{name}.pkl")
            joblib.dump(model, filepath)
            print(f"Saved {name} to {filepath}")
