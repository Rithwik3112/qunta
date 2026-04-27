import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from src.models.xgboost_model import XGBoostModel
from src.models.vqc import VQC

class HybridModel:
    def __init__(self, n_features, n_qubits=3, n_layers=2, random_state=42):
        self.n_features = n_features
        self.random_state = random_state
        
        # Classical model
        self.xgb = XGBoostModel(random_state=random_state)
        
        # Quantum model
        torch.manual_seed(random_state)
        self.vqc = VQC(n_features, n_qubits, n_layers)
        
        # Meta-learner (Logistic Head)
        # Takes in XGBoost log-odds and VQC outputs
        self.meta_head = nn.Linear(1 + n_qubits, 1)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.vqc.to(self.device)
        self.meta_head.to(self.device)

    def fit(self, X_train, y_train, epochs=20, lr=0.1):
        self.grad_norms = []
        self.losses = []
        
        # Phase 1: Train XGBoost
        self.xgb.fit(X_train, y_train, tune=True)
        
        # Get XGBoost predictions (probabilities)
        xgb_proba = self.xgb.predict_proba(X_train)
        xgb_preds = (xgb_proba > 0.5).astype(int)
        
        # Find misclassified samples
        misclassified_idx = np.where(xgb_preds != y_train)[0]
        
        # Convert to log-odds for meta-head input
        # Add epsilon to prevent inf
        eps = 1e-7
        xgb_proba = np.clip(xgb_proba, eps, 1 - eps)
        xgb_log_odds = np.log(xgb_proba / (1 - xgb_proba))
        
        # Initialize meta-head weights to heavily weight XGBoost initially
        with torch.no_grad():
            self.meta_head.weight[0, 0] = 1.0  # Weight for XGBoost
            self.meta_head.weight[0, 1:] = 0.0 # Weights for VQC
            self.meta_head.bias[0] = 0.0
            
        # Phase 2: Train VQC and Meta-head jointly on misclassified samples ONLY
        if len(misclassified_idx) == 0:
            print("No misclassified samples. Skipping Phase 2.")
            # If no grad norms were recorded because Phase 2 was skipped, add dummy list to avoid plots crashing
            self.grad_norms = [0.0] * epochs
            return
            
        X_mis = torch.tensor(X_train[misclassified_idx], dtype=torch.float32).to(self.device)
        y_mis = torch.tensor(y_train[misclassified_idx], dtype=torch.float32).view(-1, 1).to(self.device)
        xgb_lo_mis = torch.tensor(xgb_log_odds[misclassified_idx], dtype=torch.float32).view(-1, 1).to(self.device)
        
        optimizer = optim.Adam(list(self.vqc.parameters()) + list(self.meta_head.parameters()), lr=lr)
        criterion = nn.BCEWithLogitsLoss()
        
        self.vqc.train()
        self.meta_head.train()
        
        for epoch in range(epochs):
            optimizer.zero_grad()
            
            # VQC outputs (expectation values)
            x_proj = self.vqc.feature_proj(X_mis)
            x_proj = torch.tanh(x_proj) * np.pi
            q_out = torch.stack([self.vqc.qlayer(xi) for xi in x_proj])
            
            # Meta-head forward pass (XGBoost log-odds + VQC outputs)
            meta_input = torch.cat([xgb_lo_mis, q_out], dim=1)
            logits = self.meta_head(meta_input)
            
            loss = criterion(logits, y_mis)
            loss.backward()
            
            # Track gradient norms to show absence of barren plateau
            total_norm = 0.0
            for p in self.vqc.parameters():
                if p.grad is not None:
                    param_norm = p.grad.data.norm(2)
                    total_norm += param_norm.item() ** 2
            total_norm = total_norm ** (1. / 2)
            self.grad_norms.append(total_norm)
            self.losses.append(loss.item())
            
            optimizer.step()
            
    def predict_proba(self, X):
        self.vqc.eval()
        self.meta_head.eval()
        
        xgb_proba = self.xgb.predict_proba(X)
        eps = 1e-7
        xgb_proba = np.clip(xgb_proba, eps, 1 - eps)
        xgb_log_odds = np.log(xgb_proba / (1 - xgb_proba))
        
        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
        xgb_lo_tensor = torch.tensor(xgb_log_odds, dtype=torch.float32).view(-1, 1).to(self.device)
        
        with torch.no_grad():
            x_proj = self.vqc.feature_proj(X_tensor)
            x_proj = torch.tanh(x_proj) * np.pi
            q_out = torch.stack([self.vqc.qlayer(xi) for xi in x_proj])
            
            meta_input = torch.cat([xgb_lo_tensor, q_out], dim=1)
            logits = self.meta_head(meta_input)
            proba = torch.sigmoid(logits).cpu().numpy().flatten()
            
        return proba
        
    def predict(self, X):
        return (self.predict_proba(X) > 0.5).astype(int)
