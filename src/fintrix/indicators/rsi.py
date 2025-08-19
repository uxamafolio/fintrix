"""Relative Strength Index (RSI) indicator."""

import numpy as np
from typing import Optional, Tuple


def rsi(prices: np.ndarray, period: int = 14) -> np.ndarray:
    """
    Calculate Relative Strength Index.
    
    Args:
        prices: Array of prices (typically close prices)
        period: RSI period (default 14)
    
    Returns:
        Array of RSI values (0-100)
    """
    if len(prices) < period + 1:
        return np.full(len(prices), np.nan)
    
    if period <= 0:
        raise ValueError("Period must be positive")
    
    # Calculate price changes
    price_changes = np.diff(prices)
    
    # Separate gains and losses
    gains = np.where(price_changes > 0, price_changes, 0)
    losses = np.where(price_changes < 0, -price_changes, 0)
    
    # Initialize RSI array
    rsi_values = np.full(len(prices), np.nan, dtype=np.float64)
    
    # Calculate initial average gain and loss using SMA
    if len(gains) >= period:
        avg_gain = np.mean(gains[:period])
        avg_loss = np.mean(losses[:period])
        
        # Calculate first RSI value
        if avg_loss != 0:
            rs = avg_gain / avg_loss
            rsi_values[period] = 100 - (100 / (1 + rs))
        else:
            rsi_values[period] = 100
        
        # Calculate subsequent RSI values using smoothed averages
        for i in range(period + 1, len(prices)):
            idx = i - 1  # Index for gains/losses array
            
            # Wilder's smoothing method
            avg_gain = ((avg_gain * (period - 1)) + gains[idx]) / period
            avg_loss = ((avg_loss * (period - 1)) + losses[idx]) / period
            
            if avg_loss != 0:
                rs = avg_gain / avg_loss
                rsi_values[i] = 100 - (100 / (1 + rs))
            else:
                rsi_values[i] = 100
    
    return rsi_values


def rsi_divergence(
    prices: np.ndarray,
    rsi_values: np.ndarray,
    lookback: int = 20,
    min_distance: int = 5
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Detect RSI divergence signals.
    
    Args:
        prices: Price array
        rsi_values: RSI values
        lookback: Lookback period for finding peaks/troughs
        min_distance: Minimum distance between peaks/troughs
    
    Returns:
        Tuple of (bullish_divergence, bearish_divergence) boolean arrays
    """
    if len(prices) != len(rsi_values):
        raise ValueError("Prices and RSI arrays must have same length")
    
    length = len(prices)
    bullish_div = np.zeros(length, dtype=bool)
    bearish_div = np.zeros(length, dtype=bool)
    
    if length < lookback * 2:
        return bullish_div, bearish_div
    
    # Find local peaks and troughs
    price_peaks = _find_peaks(prices, lookback, min_distance)
    price_troughs = _find_troughs(prices, lookback, min_distance)
    rsi_peaks = _find_peaks(rsi_values, lookback, min_distance)
    rsi_troughs = _find_troughs(rsi_values, lookback, min_distance)
    
    # Check for bullish divergence (price makes lower low, RSI makes higher low)
    for i in range(min_distance, length):
        if not price_troughs[i]:
            continue
            
        # Find previous price trough
        for j in range(i - min_distance, max(0, i - lookback), -1):
            if price_troughs[j]:
                # Check if price made lower low but RSI made higher low
                if (prices[i] < prices[j] and 
                    rsi_troughs[i] and rsi_troughs[j] and
                    rsi_values[i] > rsi_values[j]):
                    bullish_div[i] = True
                break
    
    # Check for bearish divergence (price makes higher high, RSI makes lower high)
    for i in range(min_distance, length):
        if not price_peaks[i]:
            continue
            
        # Find previous price peak
        for j in range(i - min_distance, max(0, i - lookback), -1):
            if price_peaks[j]:
                # Check if price made higher high but RSI made lower high
                if (prices[i] > prices[j] and 
                    rsi_peaks[i] and rsi_peaks[j] and
                    rsi_values[i] < rsi_values[j]):
                    bearish_div[i] = True
                break
    
    return bullish_div, bearish_div


def _find_peaks(data: np.ndarray, lookback: int, min_distance: int) -> np.ndarray:
    """Find local peaks in data."""
    peaks = np.zeros(len(data), dtype=bool)
    
    for i in range(lookback, len(data) - lookback):
        if np.isnan(data[i]):
            continue
            
        window_start = max(0, i - lookback)
        window_end = min(len(data), i + lookback + 1)
        window = data[window_start:window_end]
        
        if data[i] == np.nanmax(window):
            # Check minimum distance from other peaks
            has_nearby_peak = False
            for j in range(max(0, i - min_distance), min(len(peaks), i + min_distance + 1)):
                if j != i and peaks[j]:
                    has_nearby_peak = True
                    break
            
            if not has_nearby_peak:
                peaks[i] = True
    
    return peaks


def _find_troughs(data: np.ndarray, lookback: int, min_distance: int) -> np.ndarray:
    """Find local troughs in data."""
    troughs = np.zeros(len(data), dtype=bool)
    
    for i in range(lookback, len(data) - lookback):
        if np.isnan(data[i]):
            continue
            
        window_start = max(0, i - lookback)
        window_end = min(len(data), i + lookback + 1)
        window = data[window_start:window_end]
        
        if data[i] == np.nanmin(window):
            # Check minimum distance from other troughs
            has_nearby_trough = False
            for j in range(max(0, i - min_distance), min(len(troughs), i + min_distance + 1)):
                if j != i and troughs[j]:
                    has_nearby_trough = True
                    break
            
            if not has_nearby_trough:
                troughs[i] = True
    
    return troughs


def rsi_overbought_oversold(
    rsi_values: np.ndarray,
    overbought: float = 70,
    oversold: float = 30
) -> dict:
    """
    Identify overbought and oversold conditions.
    
    Args:
        rsi_values: RSI values array
        overbought: Overbought threshold (default 70)
        oversold: Oversold threshold (default 30)
    
    Returns:
        Dictionary with overbought/oversold signals
    """
    return {
        'overbought': rsi_values > overbought,
        'oversold': rsi_values < oversold,
        'overbought_exit': (rsi_values < overbought) & (np.roll(rsi_values, 1) >= overbought),
        'oversold_exit': (rsi_values > oversold) & (np.roll(rsi_values, 1) <= oversold)
    }


class RSIIndicator:
    """RSI indicator class with state management."""
    
    def __init__(
        self,
        period: int = 14,
        overbought: float = 70,
        oversold: float = 30,
        long_threshold: float = 50,  # RSI level for long signals
        short_threshold: float = 50  # RSI level for short signals
    ):
        """Initialize RSI indicator."""
        self.period = period
        self.overbought = overbought
        self.oversold = oversold
        self.long_threshold = long_threshold
        self.short_threshold = short_threshold
        
        if period <= 0:
            raise ValueError("Period must be positive")
        if not (0 < oversold < overbought < 100):
            raise ValueError("Invalid overbought/oversold levels")
    
    def calculate(self, prices: np.ndarray) -> dict:
        """Calculate RSI and related signals."""
        if len(prices) < self.period + 1:
            return {
                'rsi': np.array([]),
                'overbought': np.array([]),
                'oversold': np.array([]),
                'bullish_divergence': np.array([]),
                'bearish_divergence': np.array([])
            }
        
        # Calculate RSI
        rsi_values = rsi(prices, self.period)
        
        # Overbought/Oversold conditions
        ob_os = rsi_overbought_oversold(rsi_values, self.overbought, self.oversold)
        
        # Divergence signals
        bull_div, bear_div = rsi_divergence(prices, rsi_values)
        
        return {
            'rsi': rsi_values,
            'overbought': ob_os['overbought'],
            'oversold': ob_os['oversold'],
            'overbought_exit': ob_os['overbought_exit'],
            'oversold_exit': ob_os['oversold_exit'],
            'bullish_divergence': bull_div,
            'bearish_divergence': bear_div
        }
    
    def get_signal_filter(self, prices: np.ndarray, direction: str) -> bool:
        """
        Get RSI filter for trade direction.
        
        Args:
            prices: Price array
            direction: 'long' or 'short'
        
        Returns:
            True if RSI allows the trade direction
        """
        result = self.calculate(prices)
        
        if len(result['rsi']) == 0:
            return False
        
        current_rsi = result['rsi'][-1]
        
        if np.isnan(current_rsi):
            return False
        
        if direction.lower() == 'long':
            # Allow long if RSI is above threshold and not overbought
            return (current_rsi > self.long_threshold and 
                   current_rsi < self.overbought)
        elif direction.lower() == 'short':
            # Allow short if RSI is below threshold and not oversold
            return (current_rsi < self.short_threshold and 
                   current_rsi > self.oversold)
        
        return False
    
    def get_latest_values(self, prices: np.ndarray) -> Optional[dict]:
        """Get latest RSI values and conditions."""
        result = self.calculate(prices)
        
        if len(result['rsi']) == 0:
            return None
        
        latest_idx = -1
        return {
            'rsi': result['rsi'][latest_idx],
            'overbought': bool(result['overbought'][latest_idx]),
            'oversold': bool(result['oversold'][latest_idx]),
            'bullish_divergence': bool(result['bullish_divergence'][latest_idx]),
            'bearish_divergence': bool(result['bearish_divergence'][latest_idx])
        }
