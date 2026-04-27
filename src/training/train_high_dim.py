import json
from src.data.generate_synthetic import generate_high_dim_data
from src.training.trainer import run_experiment

def main():
    models = ["logistic", "xgboost", "vqc", "hybrid"]
    dims = [3, 10, 25, 50]
    
    # Structure: results[d][model] = summary
    all_results = {d: {} for d in dims}
    
    for d in dims:
        print(f"\n--- High-Dim Task (d={d}) ---")
        for model in models:
            print(f"Training {model}...")
            # For VQC and Hybrid, we might need to project features if d > n_qubits, 
            # which is already handled in the model (via feature_proj)
            summary, _ = run_experiment(generate_high_dim_data, model, n_seeds=5, d=d)
            all_results[d][model] = summary
            print(f"{model} Accuracy: {summary['accuracy']['mean']:.3f} ± {summary['accuracy']['std']:.3f}")
            
    with open("outputs/tables/high_dim_results.json", "w") as f:
        json.dump(all_results, f, indent=4)

if __name__ == "__main__":
    import os
    os.makedirs("outputs/tables", exist_ok=True)
    main()
