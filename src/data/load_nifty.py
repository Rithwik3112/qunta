import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

def load_nifty_data(n_samples=2000, test_size=0.2, random_state=42):
    """
    Generates synthetic Nifty 50 data with financial features:
    - momentum (5-day)
    - volatility ratio (20-day)
    - RSI divergence
    - volume z-score
    """
    np.random.seed(random_state)
    
    # Generate random features
    momentum = np.random.normal(0, 0.02, n_samples)
    vol_ratio = np.random.normal(1.0, 0.2, n_samples)
    rsi_div = np.random.normal(0, 10, n_samples)
    volume_z = np.random.normal(0, 1, n_samples)
    
    X = np.column_stack([momentum, vol_ratio, rsi_div, volume_z])
    
    # Generate labels: proxy for next day return > 0
    # True if momentum is positive, vol_ratio is low, rsi_div is positive
    # This creates a somewhat predictable signal
    signal = 0.4 * (momentum > 0) + 0.3 * (vol_ratio < 1.0) + 0.2 * (rsi_div > 0) + 0.1 * (volume_z > 0.5)
    # Add noise
    signal += np.random.normal(0, 0.2, n_samples)
    
    y = (signal > 0.5).astype(int)
    
    # We also return some "prices" for backtesting
    # We will simulate a price series where the label y corresponds to a positive forward return
    returns = np.random.normal(0.0005, 0.01, n_samples)
    # Adjust returns based on labels so that y=1 actually means positive return on average
    returns[y == 1] = np.abs(np.random.normal(0.002, 0.01, np.sum(y == 1)))
    returns[y == 0] = -np.abs(np.random.normal(0.001, 0.01, np.sum(y == 0)))
    
    X_train, X_test, y_train, y_test, returns_train, test_returns = train_test_split(
        X, y, returns, test_size=test_size, stratify=y, random_state=random_state
    )
    
    return X_train, X_test, y_train, y_test, test_returns
