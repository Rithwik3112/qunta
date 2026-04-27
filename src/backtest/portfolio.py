import numpy as np
from src.backtest.strategy import Strategy
from src.evaluation.financial_metrics import calculate_annual_return, calculate_sharpe_ratio, calculate_max_drawdown

class Portfolio:
    def __init__(self, initial_capital=100000.0):
        self.initial_capital = initial_capital
        
    def backtest(self, signals, returns):
        """
        Simulate portfolio performance.
        `signals`: Array of 1, -1, 0 indicating position for the day
        `returns`: Actual forward returns of the asset
        """
        # We assume position is taken at close and we capture next period's return
        # A signal of 1 means we are long and get `return`
        # A signal of -1 means we are short and get `-return`
        # A signal of 0 means we are flat and get 0
        
        portfolio_returns = signals * returns
        
        metrics = {
            "annual_return": calculate_annual_return(portfolio_returns),
            "sharpe_ratio": calculate_sharpe_ratio(portfolio_returns),
            "max_drawdown": calculate_max_drawdown(portfolio_returns)
        }
        
        return portfolio_returns, metrics
