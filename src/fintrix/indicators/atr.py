"""Average True Range (ATR) indicator."""

import numpy as np
from typing import Optional


def true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """
    Calculate True Range.
    
    True Range is the maximum of:
    - Current High - Current Low
    - abs(Current High - Previous Close)
    - abs(Current Low - Previous Close)
    
    Args:
        high: Array of high prices
        low: Array of low prices  
        close: Array of close prices
    
    Returns:
        Array of True Range values
    """
    if len(high) != len(low) or len(low) != len(close):
        raise ValueError("High, low, and close arrays must have same length")
    
    if len(high) == 0:
        return np.array([])
    
    tr = np.zeros(len(high))
    
    # First TR is just high - low
    tr[0] = high[0] - low[0]
    
    # Calculate TR for remaining values
    for i in range(1, len(high)):
        tr1 = high[i] - low[i]
        tr2 = abs(high[i] - close[i - 1])
        tr3 = abs(low[i] - close[i - 1])
        tr[i] = max(tr1, tr2, tr3)
    
    return tr


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    """
    Calculate Average True Range using Wilder's smoothing method.
    
    Args:
        high: Array of high prices
        low: Array of low prices
        close: Array of close prices
        period: ATR period (default 14)
    
    Returns:
        Array of ATR values
    """
    if period <= 0:
        raise ValueError("Period must be positive")
    
    tr_values = true_range(high, low, close)
    
    if len(tr_values) < period:
        return np.full(len(tr_values), np.nan)
    
    atr_values = np.full(len(tr_values), np.nan, dtype=np.float64)
    
    # Calculate first ATR as simple average
    atr_values[period - 1] = np.mean(tr_values[:period])
    
    # Calculate subsequent ATR values using Wilder's smoothing
    for i in range(period, len(tr_values)):
        atr_values[i] = ((atr_values[i - 1] * (period - 1)) + tr_values[i]) / period
    
    return atr_values


def atr_bands(
    prices: np.ndarray,
    atr_values: np.ndarray,
    multiplier: float = 2.0
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate ATR-based bands around price.
    
    Args:
        prices: Price array (typically close prices)
        atr_values: ATR values
        multiplier: ATR multiplier for band width
    
    Returns:
        Tuple of (upper_band, lower_band)
    """
    if len(prices) != len(atr_values):
        raise ValueError("Prices and ATR arrays must have same length")
    
    upper_band = prices + (atr_values * multiplier)
    lower_band = prices - (atr_values * multiplier)
    
    return upper_band, lower_band


def atr_stop_loss(
    entry_price: float,
    atr_value: float,
    direction: str,
    multiplier: float = 2.0
) -> float:
    """
    Calculate ATR-based stop loss.
    
    Args:
        entry_price: Trade entry price
        atr_value: Current ATR value
        direction: 'long' or 'short'
        multiplier: ATR multiplier
    
    Returns:
        Stop loss price
    """
    if np.isnan(atr_value) or atr_value <= 0:
        raise ValueError("Invalid ATR value")
    
    atr_distance = atr_value * multiplier
    
    if direction.lower() == 'long':
        return entry_price - atr_distance
    elif direction.lower() == 'short':
        return entry_price + atr_distance
    else:
        raise ValueError("Direction must be 'long' or 'short'")


def atr_position_size(
    account_balance: float,
    risk_pct: float,
    entry_price: float,
    stop_loss_price: float,
    min_position_value: float = 10.0
) -> float:
    """
    Calculate position size based on ATR stop loss and risk percentage.
    
    Args:
        account_balance: Account balance
        risk_pct: Risk percentage (0.01 = 1%)
        entry_price: Entry price
        stop_loss_price: Stop loss price
        min_position_value: Minimum position value
    
    Returns:
        Position size in base currency
    """
    if risk_pct <= 0 or risk_pct > 1:
        raise ValueError("Risk percentage must be between 0 and 1")
    
    risk_amount = account_balance * risk_pct
    price_diff = abs(entry_price - stop_loss_price)
    
    if price_diff == 0:
        return 0
    
    position_size = risk_amount / price_diff
    
    # Ensure minimum position value
    if position_size * entry_price < min_position_value:
        return min_position_value / entry_price
    
    return position_size


def atr_volatility_regime(
    atr_values: np.ndarray,
    lookback: int = 50,
    low_threshold: float = 0.3,
    high_threshold: float = 0.7
) -> np.ndarray:
    """
    Identify volatility regime based on ATR percentile.
    
    Args:
        atr_values: ATR values array
        lookback: Lookback period for percentile calculation
        low_threshold: Low volatility threshold (percentile)
        high_threshold: High volatility threshold (percentile)
    
    Returns:
        Array of volatility regime values:
        0 = Low volatility, 1 = Normal volatility, 2 = High volatility
    """
    if lookback <= 0:
        raise ValueError("Lookback must be positive")
    
    regime = np.full(len(atr_values), np.nan, dtype=np.float64)
    
    for i in range(lookback - 1, len(atr_values)):
        if np.isnan(atr_values[i]):
            continue
            
        window = atr_values[i - lookback + 1:i + 1]
        valid_window = window[~np.isnan(window)]
        
        if len(valid_window) < lookback // 2:  # Need at least half the window
            continue
            
        percentile = np.sum(valid_window < atr_values[i]) / len(valid_window)
        
        if percentile <= low_threshold:
            regime[i] = 0  # Low volatility
        elif percentile >= high_threshold:
            regime[i] = 2  # High volatility
        else:
            regime[i] = 1  # Normal volatility
    
    return regime


class ATRIndicator:
    """ATR indicator class with utility methods."""
    
    def __init__(
        self,
        period: int = 14,
        stop_multiplier: float = 2.0,
        band_multiplier: float = 2.0
    ):
        """Initialize ATR indicator."""
        self.period = period
        self.stop_multiplier = stop_multiplier
        self.band_multiplier = band_multiplier
        
        if period <= 0:
            raise ValueError("Period must be positive")
        if stop_multiplier <= 0:
            raise ValueError("Stop multiplier must be positive")
    
    def calculate(
        self,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray
    ) -> dict:
        """Calculate ATR and related indicators."""
        if len(high) < self.period:
            return {
                'atr': np.array([]),
                'tr': np.array([]),
                'upper_band': np.array([]),
                'lower_band': np.array([]),
                'volatility_regime': np.array([])
            }
        
        # Calculate True Range and ATR
        tr_values = true_range(high, low, close)
        atr_values = atr(high, low, close, self.period)
        
        # Calculate ATR bands
        upper_band, lower_band = atr_bands(close, atr_values, self.band_multiplier)
        
        # Calculate volatility regime
        vol_regime = atr_volatility_regime(atr_values)
        
        return {
            'atr': atr_values,
            'tr': tr_values,
            'upper_band': upper_band,
            'lower_band': lower_band,
            'volatility_regime': vol_regime
        }
    
    def get_stop_loss(
        self,
        entry_price: float,
        current_atr: float,
        direction: str,
        multiplier: Optional[float] = None
    ) -> float:
        """Get ATR-based stop loss."""
        mult = multiplier or self.stop_multiplier
        return atr_stop_loss(entry_price, current_atr, direction, mult)
    
    def get_position_size(
        self,
        account_balance: float,
        risk_pct: float,
        entry_price: float,
        stop_loss_price: float
    ) -> float:
        """Get position size based on ATR stop and risk."""
        return atr_position_size(
            account_balance,
            risk_pct,
            entry_price,
            stop_loss_price
        )
    
    def get_latest_values(
        self,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray
    ) -> Optional[dict]:
        """Get latest ATR values."""
        result = self.calculate(high, low, close)
        
        if len(result['atr']) == 0:
            return None
        
        latest_idx = -1
        return {
            'atr': result['atr'][latest_idx],
            'tr': result['tr'][latest_idx],
            'upper_band': result['upper_band'][latest_idx],
            'lower_band': result['lower_band'][latest_idx],
            'volatility_regime': result['volatility_regime'][latest_idx]
        }
    
    def is_high_volatility(
        self,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        threshold: float = 1.5  # ATR regime threshold
    ) -> bool:
        """Check if current market is in high volatility regime."""
        latest = self.get_latest_values(high, low, close)
        
        if not latest or np.isnan(latest['volatility_regime']):
            return False
        
        return latest['volatility_regime'] >= threshold
