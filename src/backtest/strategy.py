import numpy as np

class Strategy:
    def __init__(self, buy_threshold=0.60, sell_threshold=0.40):
        self.buy_threshold = buy_threshold
        self.sell_threshold = sell_threshold
        
    def generate_signals(self, probabilities):
        """
        Generate trading signals based on predicted probabilities.
        +1 for Buy (Long), -1 for Sell (Short), 0 for Neutral (Hold)
        """
        signals = np.zeros_like(probabilities)
        signals[probabilities > self.buy_threshold] = 1
        signals[probabilities < self.sell_threshold] = -1
        # Between 0.4 and 0.6 is neutral
        return signals
