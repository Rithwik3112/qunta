import json
import os

def load_json(filepath):
    if not os.path.exists(filepath):
        return None
    with open(filepath, "r") as f:
        return json.load(f)

def reproduce_tables():
    print("=========================================")
    print("Table 1: High-Dimensional Synthetic Benchmark")
    print("=========================================")
    high_dim = load_json("outputs/tables/high_dim_results.json")
    if high_dim:
        print(f"{'Dimensions':<12} | {'Logistic':<15} | {'XGBoost':<15} | {'VQC':<15} | {'Hybrid':<15}")
        print("-" * 80)
        for d in ["3", "10", "25", "50"]:
            if d in high_dim:
                res = high_dim[d]
                log_acc = f"{res['logistic']['accuracy']['mean']:.3f}±{res['logistic']['accuracy']['std']:.3f}"
                xgb_acc = f"{res['xgboost']['accuracy']['mean']:.3f}±{res['xgboost']['accuracy']['std']:.3f}"
                vqc_acc = f"{res['vqc']['accuracy']['mean']:.3f}±{res['vqc']['accuracy']['std']:.3f}"
                hyb_acc = f"{res['hybrid']['accuracy']['mean']:.3f}±{res['hybrid']['accuracy']['std']:.3f}"
                print(f"d={d:<10} | {log_acc:<15} | {xgb_acc:<15} | {vqc_acc:<15} | {hyb_acc:<15}")

    print("\n=========================================")
    print("Table 3: Trend Prediction (TPI)")
    print("=========================================")
    tpi = load_json("outputs/tables/tpi_results.json")
    if tpi:
        print(f"{'Model':<15} | {'Accuracy':<15} | {'F1 Score':<15} | {'AUC':<15}")
        print("-" * 65)
        for model in ["logistic", "xgboost", "vqc", "hybrid"]:
            if model in tpi:
                res = tpi[model]
                acc = f"{res['accuracy']['mean']:.3f}±{res['accuracy']['std']:.3f}"
                f1 = f"{res['f1']['mean']:.3f}±{res['f1']['std']:.3f}"
                auc = f"{res['auc']['mean']:.3f}±{res['auc']['std']:.3f}"
                print(f"{model:<15} | {acc:<15} | {f1:<15} | {auc:<15}")

    print("\n=========================================")
    print("Table 4: Reversal Detection (RPI)")
    print("=========================================")
    rpi = load_json("outputs/tables/rpi_results.json")
    if rpi:
        print(f"{'Model':<15} | {'Accuracy':<15} | {'F1 Score':<15} | {'AUC':<15}")
        print("-" * 65)
        for model in ["logistic", "xgboost", "vqc", "hybrid"]:
            if model in rpi:
                res = rpi[model]
                acc = f"{res['accuracy']['mean']:.3f}±{res['accuracy']['std']:.3f}"
                f1 = f"{res['f1']['mean']:.3f}±{res['f1']['std']:.3f}"
                auc = f"{res['auc']['mean']:.3f}±{res['auc']['std']:.3f}"
                print(f"{model:<15} | {acc:<15} | {f1:<15} | {auc:<15}")

    print("\n=========================================")
    print("Table 5: Financial Backtest")
    print("=========================================")
    fin = load_json("outputs/tables/financial_results.json")
    if fin:
        print(f"{'Metric':<20} | {'Value':<15}")
        print("-" * 40)
        print(f"{'Annual Return':<20} | {fin['annual_return']*100:.1f}%")
        print(f"{'Max Drawdown':<20} | {fin['max_drawdown']*100:.1f}%")
        print(f"{'Sharpe Ratio':<20} | {fin['sharpe_ratio']:.2f}")

if __name__ == "__main__":
    reproduce_tables()
