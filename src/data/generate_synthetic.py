import numpy as np
from sklearn.model_selection import train_test_split

def generate_trend_data(n_samples=2000, test_size=0.2, random_state=42):
    np.random.seed(random_state)
    # Use Uniform(0, 3) to get a reasonable class balance for > pi
    X = np.random.uniform(0, 3, size=(n_samples, 3))
    
    # y = 1 if x1 + x2 + 0.3*sin(x3) > π
    y_val = X[:, 0] + X[:, 1] + 0.3 * np.sin(X[:, 2])
    y = (y_val > np.pi).astype(int)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return X_train, X_test, y_train, y_test

def generate_reversal_data(n_samples=2000, test_size=0.2, random_state=42):
    np.random.seed(random_state)
    # Standard normal distribution
    X = np.random.normal(0, 1.5, size=(n_samples, 2))
    
    # y = 1 if x1 < -0.7 AND x2 > 1.0
    y = ((X[:, 0] < -0.7) & (X[:, 1] > 1.0)).astype(int)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return X_train, X_test, y_train, y_test

def generate_high_dim_data(n_samples=2000, d=10, test_size=0.2, random_state=42):
    np.random.seed(random_state)
    
    # To get a reasonable balance, we should scale the data based on d
    # If d is large, sum(x) will be large. We want sum(x1..x5) + ... > pi
    X = np.random.uniform(-1, 2, size=(n_samples, d))
    
    if d >= 7:
        y_val = np.sum(X[:, :5], axis=1) + 0.3 * np.sin(X[:, 5]) + 0.2 * np.cos(X[:, 6])
    elif d == 3:
        y_val = X[:, 0] + X[:, 1] + 0.3 * np.sin(X[:, 2])
    else:
        y_val = np.sum(X, axis=1)
        
    y = (y_val > np.pi).astype(int)
    
    # In case of single class due to bad random initialization, adjust threshold
    if len(np.unique(y)) == 1:
        y = (y_val > np.median(y_val)).astype(int)
        
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return X_train, X_test, y_train, y_test
