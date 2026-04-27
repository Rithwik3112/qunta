import json
from src.data.generate_synthetic import generate_trend_data
from src.training.trainer import run_experiment

def main():
    models = ["logistic", "xgboost", "vqc", "hybrid"]
    results = {}
    
    for model in models:
        print(f"Training {model} on Trend task...")
        summary, _ = run_experiment(generate_trend_data, model, n_seeds=5)
        results[model] = summary
        print(f"{model} Accuracy: {summary['accuracy']['mean']:.3f} ± {summary['accuracy']['std']:.3f}")
        
    with open("outputs/tables/tpi_results.json", "w") as f:
        json.dump(results, f, indent=4)

if __name__ == "__main__":
    import os
    os.makedirs("outputs/tables", exist_ok=True)
    main()
