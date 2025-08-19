"""Exponential Moving Average (EMA) indicator"""

import logging
from typing import List, Optional
import polars as pl
from src.data.schema import Candle

logger = logging.getLogger(__name__)


def calculate_ema(candles: List[Candle], period: int, source: str = 'close') -> List[Optional[float]]:
    """
    Calculate Exponential Moving Average
    
    Args:
        candles: List of candle data
        period: EMA period
        source: Price source ('open', 'high', 'low', 'close')
        
    Returns:
        List of EMA values (None for insufficient data points)
    """
    if not candles or period <= 0:
        return []
        
    if len(candles) < period:
        logger.warning(f"Insufficient data for EMA calculation: {len(candles)} < {period}")
        return [None] * len(candles)
        
    # Extract price data
    prices = []
    for candle in candles:
        if source == 'open':
            prices.append(candle.open)
        elif source == 'high':
            prices.append(candle.high)
        elif source == 'low':
            prices.append(candle.low)
        elif source == 'close':
            prices.append(candle.close)
        else:
            raise ValueError(f"Invalid source: {source}")
            
    # Calculate EMA using Polars for efficiency
    df = pl.DataFrame({'price': prices})
    
    # Calculate EMA
    alpha = 2.0 / (period + 1)
    ema_values = []
    
    # First EMA value is SMA of first 'period' values
    sma = sum(prices[:period]) / period
    ema_values.extend([None] * (period - 1))
    ema_values.append(sma)
    
    # Calculate subsequent EMA values
    prev_ema = sma
    for i in range(period, len(prices)):
        ema = alpha * prices[i] + (1 - alpha) * prev_ema
        ema_values.append(ema)
        prev_ema = ema
        
    return ema_values


def calculate_multiple_emas(
    candles: List[Candle],
    periods: List[int],
    source: str = 'close'
) -> dict:
    """
    Calculate multiple EMAs efficiently
    
    Args:
        candles: List of candle data
        periods: List of EMA periods
        source: Price source
        
    Returns:
        Dictionary with period as key and EMA values as list
    """
    if not candles or not periods:
        return {}
        
    result = {}
    
    # Extract prices once
    prices = []
    for candle in candles:
        if source == 'open':
            prices.append(candle.open)
        elif source == 'high':
            prices.append(candle.high)
        elif source == 'low':
            prices.append(candle.low)
        elif source == 'close':
            prices.append(candle.close)
        else:
            raise ValueError(f"Invalid source: {source}")
            
    # Calculate each EMA
    for period in periods:
        if period <= 0:
            continue
            
        if len(prices) < period:
            result[period] = [None] * len(prices)
            continue
            
        alpha = 2.0 / (period + 1)
        ema_values = []
        
        # First EMA value is SMA
        sma = sum(prices[:period]) / period
        ema_values.extend([None] * (period - 1))
        ema_values.append(sma)
        
        # Calculate subsequent values
        prev_ema = sma
        for i in range(period, len(prices)):
            ema = alpha * prices[i] + (1 - alpha) * prev_ema
            ema_values.append(ema)
            prev_ema = ema
            
        result[period] = ema_values
        
    return result


def ema_crossover_signals(
    fast_ema: List[Optional[float]],
    slow_ema: List[Optional[float]]
) -> List[Optional[str]]:
    """
    Detect EMA crossover signals
    
    Args:
        fast_ema: Fast EMA values
        slow_ema: Slow EMA values
        
    Returns:
        List of signals ('bullish', 'bearish', or None)
    """
    if len(fast_ema) != len(slow_ema):
        raise ValueError("EMA arrays must have same length")
        
    signals = []
    
    for i in range(len(fast_ema)):
        if i == 0:
            signals.append(None)
            continue
            
        # Current and previous values
        fast_curr = fast_ema[i]
        fast_prev = fast_ema[i-1]
        slow_curr = slow_ema[i]
        slow_prev = slow_ema[i-1]
        
        # Check if we have valid data
        if any(val is None for val in [fast_curr, fast_prev, slow_curr, slow_prev]):
            signals.append(None)
            continue
            
        # Detect crossovers
        if fast_prev <= slow_prev and fast_curr > slow_curr:
            signals.append('bullish')  # Fast EMA crosses above slow EMA
        elif fast_prev >= slow_prev and fast_curr < slow_curr:
            signals.append('bearish')  # Fast EMA crosses below slow EMA
        else:
            signals.append(None)
            
    return signals


def ema_trend_direction(ema_values: List[Optional[float]], lookback: int = 3) -> List[Optional[str]]:
    """
    Determine trend direction based on EMA slope
    
    Args:
        ema_values: EMA values
        lookback: Number of periods to look back for trend calculation
        
    Returns:
        List of trend directions ('up', 'down', 'sideways', or None)
    """
    if not ema_values or lookback <= 0:
        return []
        
    trends = []
    
    for i in range(len(ema_values)):
        if i < lookback:
            trends.append(None)
            continue
            
        # Get current and past values
        current = ema_values[i]
        past = ema_values[i - lookback]
        
        if current is None or past is None:
            trends.append(None)
            continue
            
        # Calculate percentage change
        pct_change = (current - past) / past * 100
        
        # Classify trend
        if pct_change > 0.1:  # > 0.1% increase
            trends.append('up')
        elif pct_change < -0.1:  # > 0.1% decrease
            trends.append('down')
        else:
            trends.append('sideways')
            
    return trends


def get_ema_value_at_index(ema_values: List[Optional[float]], index: int) -> Optional[float]:
    """Safely get EMA value at given index"""
    if 0 <= index < len(ema_values):
        return ema_values[index]
    return None


def validate_ema_parameters(period: int, data_length: int) -> bool:
    """Validate EMA calculation parameters"""
    if period <= 0:
        logger.error(f"Invalid EMA period: {period}")
        return False
        
    if data_length < period:
        logger.warning(f"Insufficient data for EMA period {period}: {data_length} < {period}")
        return False
        
    return True
