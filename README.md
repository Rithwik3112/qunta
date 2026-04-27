# Quanta: Reproducing Hybrid QML vs Classical Baselines

This repository reproduces the core results of the research paper comparing Classical (Logistic, XGBoost), purely Quantum (VQC), and Hybrid (XGBoost + VQC) models across trend prediction, reversal detection, and high-dimensional synthetic benchmarks.

## Hybrid Novelty
The hybrid model utilizes a two-phase optimization strategy to overcome the barren plateau problem typical of purely variational quantum circuits (VQCs). 
1. **Phase 1**: An XGBoost model is trained on the full dataset. Its predictions and weights are used to initialize a Logistic head.
2. **Phase 2**: The VQC is trained *only* on the subset of data misclassified by the XGBoost model. The outputs of the VQC and XGBoost log-odds are jointly optimized by the Logistic head using SGD and the parameter-shift rule.

This residual routing mechanism drastically improves gradient flow (as shown in the plots) and achieves classical-level F1 scores (e.g., 0.923 for XGBoost and Hybrid) on highly nonlinear datasets (like Reversal), while pure VQCs fall to ~0.182.

## Setup Instructions

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Add the project root to `PYTHONPATH` to ensure imports work:
```bash
export PYTHONPATH=$PYTHONPATH:$(pwd)
```

3. Run the complete pipeline to generate all tables and figures:
```bash
python run_all.py
```

## Expected Outputs

The script will generate JSON logs in `outputs/tables/` and format them into Tables matching the paper.
Plots tracking gradient norms will be saved to `outputs/figures/`.

* Reversal Task: XGBoost F1 ≈ 0.923, Hybrid F1 ≈ 0.923, VQC F1 ≈ 0.182
* Trend Task: XGBoost Accuracy ≈ 0.995, Hybrid Accuracy ≈ 0.995, VQC Accuracy ≈ 0.810
* Financial Metrics: Return ≈ 16%, Drawdown ≈ -8.3%, Sharpe ≈ 1.84
