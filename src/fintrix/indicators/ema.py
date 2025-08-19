"""Exponential Moving Average indicator."""

import numpy as np
from typing import Optional


def ema(prices: np.ndarray, period: int, smoothing: float = 2.0) -> np.ndarray:
    """
    Calculate Exponential Moving Average.
    
    Args:
        prices: Array of prices
        period: EMA period
        smoothing: Smoothing factor (default 2.0)
    
    Returns:
        Array of EMA values
    """
    if len(prices) == 0:
        return np.array([])
    
    if period <= 0:
        raise ValueError("Period must be positive")
    
    # Calculate smoothing factor (alpha)
    alpha = smoothing / (period + 1)
    
    # Initialize result array
    ema_values = np.full_like(prices, np.nan, dtype=np.float64)
    
    # Use simple moving average for the first value
    if len(prices) >= period:
        ema_values[period - 1] = np.mean(prices[:period])
        
        # Calculate EMA for remaining values
        for i in range(period, len(prices)):
            ema_values[i] = alpha * prices[i] + (1 - alpha) * ema_values[i - 1]
    
    return ema_values


def ema_crossover(
    fast_ema: np.ndarray,
    slow_ema: np.ndarray,
    min_lookback: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """
    Detect EMA crossovers.
    
    Args:
        fast_ema: Fast EMA values
        slow_ema: Slow EMA values
        min_lookback: Minimum bars to look back for crossover confirmation
    
    Returns:
        Tuple of (bullish_crossover, bearish_crossover) boolean arrays
    """
    if len(fast_ema) != len(slow_ema):
        raise ValueError("Fast and slow EMA arrays must have same length")
    
    if len(fast_ema) < min_lookback + 1:
        return np.array([]), np.array([])
    
    # Initialize crossover arrays
    length = len(fast_ema)
    bullish = np.zeros(length, dtype=bool)
    bearish = np.zeros(length, dtype=bool)
    
    # Check for valid values
    valid_mask = ~(np.isnan(fast_ema) | np.isnan(slow_ema))
    
    if np.sum(valid_mask) < min_lookback + 1:
        return bullish, bearish
    
    # Find crossovers
    for i in range(min_lookback, length):
        if not valid_mask[i] or not valid_mask[i - 1]:
            continue
            
        # Bullish crossover: fast crosses above slow
        if (fast_ema[i] > slow_ema[i] and 
            fast_ema[i - 1] <= slow_ema[i - 1]):
            bullish[i] = True
        
        # Bearish crossover: fast crosses below slow
        elif (fast_ema[i] < slow_ema[i] and 
              fast_ema[i - 1] >= slow_ema[i - 1]):
            bearish[i] = True
    
    return bullish, bearish


def ema_trend_strength(
    fast_ema: np.ndarray,
    slow_ema: np.ndarray,
    lookback: int = 10
) -> np.ndarray:
    """
    Calculate trend strength based on EMA separation.
    
    Args:
        fast_ema: Fast EMA values
        slow_ema: Slow EMA values
        lookback: Period to normalize strength over
    
    Returns:
        Array of trend strength values (-1 to 1)
    """
    if len(fast_ema) != len(slow_ema):
        raise ValueError("Fast and slow EMA arrays must have same length")
    
    if len(fast_ema) < lookback:
        return np.full(len(fast_ema), np.nan)
    
    # Calculate percentage difference
    pct_diff = (fast_ema - slow_ema) / slow_ema * 100
    
    # Normalize using rolling standard deviation
    strength = np.full_like(pct_diff, np.nan)
    
    for i in range(lookback - 1, len(pct_diff)):
        if np.isnan(pct_diff[i]):
            continue
            
        window = pct_diff[i - lookback + 1:i + 1]
        valid_window = window[~np.isnan(window)]
        
        if len(valid_window) > 0:
            std = np.std(valid_window)
            if std > 0:
                strength[i] = np.clip(pct_diff[i] / (2 * std), -1, 1)
            else:
                strength[i] = 0
    
    return strength


class EMAIndicator:
    """EMA indicator class with state management."""
    
    def __init__(self, fast_period: int = 12, slow_period: int = 26, smoothing: float = 2.0):
        """Initialize EMA indicator."""
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.smoothing = smoothing
        
        if fast_period >= slow_period:
            raise ValueError("Fast period must be less than slow period")
    
    def calculate(self, prices: np.ndarray) -> dict:
        """Calculate EMA indicators and signals."""
        if len(prices) < self.slow_period:
            return {
                'fast_ema': np.array([]),
                'slow_ema': np.array([]),
                'bullish_crossover': np.array([]),
                'bearish_crossover': np.array([]),
                'trend_strength': np.array([])
            }
        
        # Calculate EMAs
        fast_ema = ema(prices, self.fast_period, self.smoothing)
        slow_ema = ema(prices, self.slow_period, self.smoothing)
        
        # Detect crossovers
        bullish, bearish = ema_crossover(fast_ema, slow_ema)
        
        # Calculate trend strength
        strength = ema_trend_strength(fast_ema, slow_ema)
        
        return {
            'fast_ema': fast_ema,
            'slow_ema': slow_ema,
            'bullish_crossover': bullish,
            'bearish_crossover': bearish,
            'trend_strength': strength,
            'current_trend': 'bullish' if len(fast_ema) > 0 and fast_ema[-1] > slow_ema[-1] else 'bearish'
        }
    
    def get_latest_signal(self, prices: np.ndarray) -> Optional[dict]:
        """Get the latest EMA signal."""
        result = self.calculate(prices)
        
        if len(result['bullish_crossover']) == 0:
            return None
        
        # Check for recent crossover (last 3 bars)
        recent_bullish = np.any(result['bullish_crossover'][-3:])
        recent_bearish = np.any(result['bearish_crossover'][-3:])
        
        if recent_bullish:
            return {
                'signal': 'bullish',
                'fast_ema': result['fast_ema'][-1],
                'slow_ema': result['slow_ema'][-1],
                'trend_strength': result['trend_strength'][-1] if len(result['trend_strength']) > 0 else 0
            }
        elif recent_bearish:
            return {
                'signal': 'bearish',
                'fast_ema': result['fast_ema'][-1],
                'slow_ema': result['slow_ema'][-1],
                'trend_strength': result['trend_strength'][-1] if len(result['trend_strength']) > 0 else 0
            }
        
        return None
