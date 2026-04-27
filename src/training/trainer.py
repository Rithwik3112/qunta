import numpy as np
from src.utils.seed import set_seed
from src.models.logistic import LogisticRegressionModel
from src.models.xgboost_model import XGBoostModel
from src.models.vqc import VQC
from src.models.hybrid import HybridModel
from src.evaluation.metrics import calculate_metrics
import torch

def run_experiment(data_generator_func, model_type, n_seeds=5, **kwargs):
    all_metrics = {"accuracy": [], "f1": [], "auc": [], "precision": [], "recall": []}
    
    # Store predictions from the first seed for bootstrapping/plotting if needed
    first_seed_results = None
    
    for seed in range(42, 42 + n_seeds):
        set_seed(seed)
        
        X_train, X_test, y_train, y_test = data_generator_func(random_state=seed, **kwargs)
        
        if model_type == "logistic":
            model = LogisticRegressionModel(random_state=seed)
            model.fit(X_train, y_train)
            y_proba = model.predict_proba(X_test)
            y_pred = model.predict(X_test)
            
        elif model_type == "xgboost":
            model = XGBoostModel(random_state=seed)
            model.fit(X_train, y_train, tune=True)
            y_proba = model.predict_proba(X_test)
            y_pred = model.predict(X_test)
            
        elif model_type == "vqc":
            # Simple VQC training loop
            model = VQC(n_features=X_train.shape[1], n_qubits=3, n_layers=2)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model.to(device)
            
            # Subsample for VQC to speed up if needed, or use full batch
            optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
            criterion = torch.nn.BCELoss()
            
            X_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
            y_tensor = torch.tensor(y_train, dtype=torch.float32).view(-1, 1).to(device)
            
            model.train()
            for epoch in range(10): # Keep epochs small for VQC base
                optimizer.zero_grad()
                out = model(X_tensor)
                loss = criterion(out, y_tensor)
                loss.backward()
                optimizer.step()
                
            model.eval()
            with torch.no_grad():
                X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
                y_proba = model(X_test_tensor).cpu().numpy().flatten()
                y_pred = (y_proba > 0.5).astype(int)
                
        elif model_type == "hybrid":
            model = HybridModel(n_features=X_train.shape[1], n_qubits=3, n_layers=2, random_state=seed)
            model.fit(X_train, y_train, epochs=20, lr=0.1)
            y_proba = model.predict_proba(X_test)
            y_pred = model.predict(X_test)
            
        else:
            raise ValueError(f"Unknown model type: {model_type}")
            
        metrics = calculate_metrics(y_test, y_pred, y_proba)
        for k in all_metrics:
            all_metrics[k].append(metrics[k])
            
        if seed == 42:
            first_seed_results = {
                "y_test": y_test,
                "y_pred": y_pred,
                "y_proba": y_proba,
                "model": model
            }
            
    # Calculate mean and std
    summary = {}
    for k, v in all_metrics.items():
        summary[k] = {"mean": np.mean(v), "std": np.std(v)}
        
    return summary, first_seed_results
