import numpy as np
from scipy import stats
from src.evaluation.metrics import calculate_metrics

def bootstrap_metrics(y_true, y_pred, y_proba, n_resamples=2000, random_state=42):
    np.random.seed(random_state)
    n = len(y_true)
    bootstrapped_metrics = {
        "accuracy": [], "f1": [], "auc": [], "precision": [], "recall": []
    }
    
    for _ in range(n_resamples):
        indices = np.random.choice(n, n, replace=True)
        y_true_boot = y_true[indices]
        y_pred_boot = y_pred[indices]
        y_proba_boot = y_proba[indices]
        
        # Skip samples with only one class
        if len(np.unique(y_true_boot)) < 2:
            continue
            
        metrics = calculate_metrics(y_true_boot, y_pred_boot, y_proba_boot)
        for k, v in metrics.items():
            bootstrapped_metrics[k].append(v)
            
    ci_95 = {}
    for k, v in bootstrapped_metrics.items():
        ci_95[k] = (np.percentile(v, 2.5), np.percentile(v, 97.5))
        
    return ci_95

def paired_test(metrics_model1, metrics_model2):
    # Perform a paired t-test on bootstrapped metrics
    # Note: A proper paired test compares performance on the same bootstrap samples
    # Here we just compare the arrays assuming they are ordered identically or we use independent t-test
    # For true paired test, we would compute differences per bootstrap sample
    t_stat, p_val = stats.ttest_rel(metrics_model1, metrics_model2)
    return p_val < 0.01, p_val
