
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import random

class MGWO:
    def __init__(self, num_wolves=10, max_iter=50):
        self.num_wolves = num_wolves
        self.max_iter = max_iter
        self.alpha_pos = None
        self.alpha_score = float('-inf')
        self.beta_pos = None
        self.beta_score = float('-inf')
        self.delta_pos = None
        self.delta_score = float('-inf')

    def fitness(self, position, X_train, X_test, y_train, y_test):
        # Convert continuous position to binary mask
        mask = position > 0.5
        
        # If no features selected, return 0 (or very low fitness)
        if not np.any(mask):
            return 0.0

        # Select columns
        X_train_sel = X_train[:, mask]
        X_test_sel = X_test[:, mask]

        # Train lightweight classifier
        clf = KNeighborsClassifier(n_neighbors=5)
        clf.fit(X_train_sel, y_train)
        y_pred = clf.predict(X_test_sel)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Multi-objective fitness: Maximize Accuracy, Minimize Features
        # Fitness = 0.99 * Acc + 0.01 * (1 - (num_selected / total_features))
        num_selected = np.sum(mask)
        total_features = position.shape[0]
        fitness_val = 0.99 * accuracy + 0.01 * (1 - (num_selected / total_features))
        
        return fitness_val

    def optimize(self, X, y):
        # Initial Setup
        num_features = X.shape[1]
        X_np = X.values
        y_np = y.values
        
        # Split for internal validation during optimization
        X_train, X_test, y_train, y_test = train_test_split(X_np, y_np, test_size=0.3, random_state=42)

        # Initialize Population (random binary 0/1, continuous 0-1)
        positions = np.random.rand(self.num_wolves, num_features)
        
        # OBL Initialization: Check opposite of random population
        # (Simplified: Just add some opposite candidates?)
        # Standard GWO init
        
        for t in range(self.max_iter):
            # Nonlinear convergence factor 'a'
            # a decreases from 2 to 0 non-linearly
            a = 2 * (1 - (t / self.max_iter)**2) 
            
            for i in range(self.num_wolves):
                # Calculate fitness
                fit = self.fitness(positions[i], X_train, X_test, y_train, y_test)
                
                # Update Alpha, Beta, Delta
                if fit > self.alpha_score:
                    self.delta_score = self.beta_score
                    self.delta_pos = self.beta_pos.copy() if self.beta_pos is not None else None
                    self.beta_score = self.alpha_score
                    self.beta_pos = self.alpha_pos.copy() if self.alpha_pos is not None else None
                    self.alpha_score = fit
                    self.alpha_pos = positions[i].copy()
                elif fit > self.beta_score:
                    self.delta_score = self.beta_score
                    self.delta_pos = self.beta_pos.copy() if self.beta_pos is not None else None
                    self.beta_score = fit
                    self.beta_pos = positions[i].copy()
                elif fit > self.delta_score:
                    self.delta_score = fit
                    self.delta_pos = positions[i].copy()
            
            # --- Opposition-Based Learning (OBL) Phase ---
            # Generate opposite position for the current best (Alpha)
            # X_opp = 1 - X_alpha (for binary/continuous 0-1 space)
            # Check if opposite is better, if so replace worst?
            # Or simplified: Random OBL check for some wolves
            
            if self.alpha_pos is not None:
                alpha_opp = 1 - self.alpha_pos
                fit_opp = self.fitness(alpha_opp, X_train, X_test, y_train, y_test)
                if fit_opp > self.alpha_score:
                    # Found better solution in opposite space!
                    # print(f"Iter {t}: OBL found better Alpha! {fit_opp:.4f} > {self.alpha_score:.4f}")
                    self.alpha_score = fit_opp
                    self.alpha_pos = alpha_opp.copy()

            # Update positions of all wolves
            for i in range(self.num_wolves):
                for j in range(num_features):
                    r1 = np.random.rand()
                    r2 = np.random.rand()
                    
                    A1 = 2 * a * r1 - a
                    C1 = 2 * r2
                    D_alpha = abs(C1 * self.alpha_pos[j] - positions[i, j])
                    X1 = self.alpha_pos[j] - A1 * D_alpha
                    
                    r1 = np.random.rand()
                    r2 = np.random.rand()
                    
                    A2 = 2 * a * r1 - a
                    C2 = 2 * r2
                    D_beta = abs(C2 * self.beta_pos[j] - positions[i, j])
                    X2 = self.beta_pos[j] - A2 * D_beta
                    
                    r1 = np.random.rand()
                    r2 = np.random.rand()
                    
                    A3 = 2 * a * r1 - a
                    C3 = 2 * r2
                    D_delta = abs(C3 * self.delta_pos[j] - positions[i, j])
                    X3 = self.delta_pos[j] - A3 * D_delta
                    
                    # New position
                    positions[i, j] = (X1 + X2 + X3) / 3
                    
                    # Sigmoid transfer function for binary GWO
                    # positions[i, j] is continuous score.
                    # We keep it continuous for update, but interpret as binary in fitness.
                    # However, strictly binary GWO usually uses sigmoid to prob -> boolean.
                    # Here we clamp to [0,1] or just keep roaming.
                    # Let's simple clamp to [0, 1] to keep it in range for OBL logic (1-x)
                    positions[i, j] = np.clip(positions[i, j], 0, 1)

            print(f"Iteration {t+1}/{self.max_iter}, Best Fitness: {self.alpha_score:.4f}")

        # Return best feature mask
        best_mask = self.alpha_pos > 0.5
        selected_features = X.columns[best_mask].tolist()
        return selected_features
