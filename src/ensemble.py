
import numpy as np

class WeightedEnsemble:
    def __init__(self, estimators, weights=None):
        """
        Args:
            estimators: List of (name, model) tuples. Models must have predict_proba.
            weights: List of weights corresponding to estimators.
        """
        self.estimators = estimators
        self.weights = weights if weights else [1.0] * len(estimators)
        
    def predict(self, X):
        """
        Predict class labels for XWrapper around predict_proba.
        """
        avg_proba = self.predict_proba(X)
        return np.argmax(avg_proba, axis=1)
        
    def predict_proba(self, X):
        """
        Predict class probabilities for X using weighted average.
        """
        probas = []
        for name, clf in self.estimators:
            # Get probabilities
            # Some classifiers might panic if classes are not consistent, but we assume trained on same y.
            p = clf.predict_proba(X)
            probas.append(p)
            
        # probas is a list of (n_samples, n_classes) arrays
        # Stack them: (n_estimators, n_samples, n_classes)
        stacked_probas = np.array(probas)
        
        # Calculate weighted average along axis 0
        avg_proba = np.average(stacked_probas, axis=0, weights=self.weights)
        return avg_proba
