import matplotlib.pyplot as plt
import os
import torch
import numpy as np
from src.data.generate_synthetic import generate_trend_data
from src.models.hybrid import HybridModel

def plot_gradient_norms():
    print("Generating Gradient Norm Plot...")
    # Train hybrid model briefly and capture grad norms
    X_train, X_test, y_train, y_test = generate_trend_data(random_state=42)
    model = HybridModel(n_features=X_train.shape[1], n_qubits=3, n_layers=2, random_state=42)
    model.fit(X_train, y_train, epochs=20, lr=0.1)
    
    plt.figure(figsize=(8, 5))
    plt.plot(model.grad_norms, marker='o', label='Hybrid Model (VQC)')
    plt.title("Gradient Norm vs Epoch (Mitigating Barren Plateaus)")
    plt.xlabel("Epoch")
    plt.ylabel("Gradient Norm")
    plt.legend()
    plt.grid(True)
    plt.savefig("outputs/figures/gradient_norms.png")
    plt.close()

if __name__ == "__main__":
    os.makedirs("outputs/figures", exist_ok=True)
    plot_gradient_norms()
