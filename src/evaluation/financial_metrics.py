import numpy as np

def calculate_annual_return(returns, periods_per_year=252):
    cumulative_return = np.prod(1 + returns) - 1
    # If the length of returns is not a full year, annualize it
    # Assuming the returns represent daily data for this synthetic dataset
    years = len(returns) / periods_per_year
    if years == 0:
        return 0
    annual_return = (1 + cumulative_return) ** (1 / years) - 1
    return annual_return

def calculate_sharpe_ratio(returns, risk_free_rate=0.0, periods_per_year=252):
    excess_returns = returns - risk_free_rate / periods_per_year
    if np.std(excess_returns) == 0:
        return 0
    sharpe = np.sqrt(periods_per_year) * np.mean(excess_returns) / np.std(excess_returns)
    return sharpe

def calculate_max_drawdown(returns):
    cumulative_returns = np.cumprod(1 + returns)
    peak = np.maximum.accumulate(cumulative_returns)
    drawdown = (cumulative_returns - peak) / peak
    return np.min(drawdown)
