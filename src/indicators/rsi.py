"""Relative Strength Index (RSI) indicator"""

import logging
from typing import List, Optional
import polars as pl
from src.data.schema import Candle

logger = logging.getLogger(__name__)


def calculate_rsi(candles: List[Candle], period: int = 14, source: str = 'close') -> List[Optional[float]]:
    """
    Calculate Relative Strength Index (RSI)
    
    Args:
        candles: List of candle data
        period: RSI period (default 14)
        source: Price source ('open', 'high', 'low', 'close')
        
    Returns:
        List of RSI values (0-100, None for insufficient data)
    """
    if not candles or period <= 0:
        return []
        
    if len(candles) <= period:
        logger.warning(f"Insufficient data for RSI calculation: {len(candles)} <= {period}")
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
            
    # Calculate price changes
    price_changes = []
    for i in range(1, len(prices)):
        change = prices[i] - prices[i-1]
        price_changes.append(change)
        
    # Separate gains and losses
    gains = [max(0, change) for change in price_changes]
    losses = [abs(min(0, change)) for change in price_changes]
    
    rsi_values = [None]  # First value is always None (no previous price)
    
    if len(gains) < period:
        return [None] * len(candles)
        
    # Calculate initial average gain and loss (SMA for first period)
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    
    # Add None values for the warmup period
    rsi_values.extend([None] * (period - 1))
    
    # Calculate first RSI value
    if avg_loss == 0:
        rs = float('inf')
        rsi = 100.0
    else:
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
    rsi_values.append(rsi)
    
    # Calculate subsequent RSI values using Wilder's smoothing
    for i in range(period, len(gains)):
        # Wilder's smoothing (similar to EMA with alpha = 1/period)
        avg_gain = ((avg_gain * (period - 1)) + gains[i]) / period
        avg_loss = ((avg_loss * (period - 1)) + losses[i]) / period
        
        if avg_loss == 0:
            rs = float('inf')
            rsi = 100.0
        else:
            rs = avg_gain / avg_loss
            rsi = 100 - (100 / (1 + rs))
            
        rsi_values.append(rsi)
        
    return rsi_values


def rsi_overbought_oversold(
    rsi_values: List[Optional[float]],
    overbought_level: float = 70.0,
    oversold_level: float = 30.0
) -> List[Optional[str]]:
    """
    Detect RSI overbought/oversold conditions
    
    Args:
        rsi_values: RSI values
        overbought_level: Overbought threshold (default 70)
        oversold_level: Oversold threshold (default 30)
        
    Returns:
        List of conditions ('overbought', 'oversold', 'neutral', or None)
    """
    conditions = []
    
    for rsi in rsi_values:
        if rsi is None:
            conditions.append(None)
        elif rsi >= overbought_level:
            conditions.append('overbought')
        elif rsi <= oversold_level:
            conditions.append('oversold')
        else:
            conditions.append('neutral')
            
    return conditions


def rsi_divergence_signals(
    rsi_values: List[Optional[float]],
    prices: List[float],
    lookback: int = 5
) -> List[Optional[str]]:
    """
    Detect RSI divergence signals
    
    Args:
        rsi_values: RSI values
        prices: Price values
        lookback: Lookback period for divergence detection
        
    Returns:
        List of divergence signals ('bullish_div', 'bearish_div', or None)
    """
    if len(rsi_values) != len(prices):
        raise ValueError("RSI and price arrays must have same length")
        
    signals = []
    
    for i in range(len(rsi_values)):
        if i < lookback:
            signals.append(None)
            continue
            
        # Get current and past values
        rsi_curr = rsi_values[i]
        rsi_past = rsi_values[i - lookback]
        price_curr = prices[i]
        price_past = prices[i - lookback]
        
        if any(val is None for val in [rsi_curr, rsi_past]):
            signals.append(None)
            continue
            
        # Check for divergences
        price_trend = price_curr - price_past
        rsi_trend = rsi_curr - rsi_past
        
        # Bullish divergence: price makes lower lows, RSI makes higher lows
        if price_trend < 0 and rsi_trend > 0 and rsi_curr < 50:
            signals.append('bullish_div')
        # Bearish divergence: price makes higher highs, RSI makes lower highs
        elif price_trend > 0 and rsi_trend < 0 and rsi_curr > 50:
            signals.append('bearish_div')
        else:
            signals.append(None)
            
    return signals


def rsi_trend_filter(
    rsi_values: List[Optional[float]],
    bullish_min: float = 50.0,
    bearish_max: float = 50.0
) -> List[Optional[str]]:
    """
    Use RSI as trend filter
    
    Args:
        rsi_values: RSI values
        bullish_min: Minimum RSI for bullish bias
        bearish_max: Maximum RSI for bearish bias
        
    Returns:
        List of trend bias ('bullish', 'bearish', or None)
    """
    bias = []
    
    for rsi in rsi_values:
        if rsi is None:
            bias.append(None)
        elif rsi >= bullish_min:
            bias.append('bullish')
        elif rsi <= bearish_max:
            bias.append('bearish')
        else:
            bias.append(None)  # Neutral zone
            
    return bias


def calculate_stochastic_rsi(
    rsi_values: List[Optional[float]],
    period: int = 14
) -> List[Optional[float]]:
    """
    Calculate Stochastic RSI
    
    Args:
        rsi_values: RSI values
        period: Stochastic period
        
    Returns:
        List of Stochastic RSI values (0-100)
    """
    if not rsi_values or period <= 0:
        return []
        
    stoch_rsi = []
    
    for i in range(len(rsi_values)):
        if i < period - 1:
            stoch_rsi.append(None)
            continue
            
        # Get RSI values for the period
        period_rsi = rsi_values[i - period + 1:i + 1]
        
        # Filter out None values
        valid_rsi = [x for x in period_rsi if x is not None]
        
        if len(valid_rsi) < period:
            stoch_rsi.append(None)
            continue
            
        # Calculate Stochastic RSI
        rsi_high = max(valid_rsi)
        rsi_low = min(valid_rsi)
        rsi_curr = rsi_values[i]
        
        if rsi_curr is None or rsi_high == rsi_low:
            stoch_rsi.append(None)
        else:
            stoch = ((rsi_curr - rsi_low) / (rsi_high - rsi_low)) * 100
            stoch_rsi.append(stoch)
            
    return stoch_rsi


def get_rsi_value_at_index(rsi_values: List[Optional[float]], index: int) -> Optional[float]:
    """Safely get RSI value at given index"""
    if 0 <= index < len(rsi_values):
        return rsi_values[index]
    return None


def validate_rsi_parameters(period: int, data_length: int) -> bool:
    """Validate RSI calculation parameters"""
    if period <= 0:
        logger.error(f"Invalid RSI period: {period}")
        return False
        
    if data_length <= period:
        logger.warning(f"Insufficient data for RSI period {period}: {data_length} <= {period}")
        return False
        
    return True


def rsi_regime_filter(
    rsi_values: List[Optional[float]],
    lookback: int = 10,
    regime_threshold: float = 10.0
) -> List[Optional[str]]:
    """
    Detect market regime based on RSI volatility
    
    Args:
        rsi_values: RSI values
        lookback: Period for regime calculation
        regime_threshold: Threshold for regime classification
        
    Returns:
        List of regimes ('trending', 'ranging', or None)
    """
    regimes = []
    
    for i in range(len(rsi_values)):
        if i < lookback:
            regimes.append(None)
            continue
            
        # Get RSI values for the lookback period
        period_rsi = rsi_values[i - lookback + 1:i + 1]
        
        # Filter out None values
        valid_rsi = [x for x in period_rsi if x is not None]
        
        if len(valid_rsi) < lookback // 2:  # Need at least half the data
            regimes.append(None)
            continue
            
        # Calculate RSI volatility (standard deviation)
        mean_rsi = sum(valid_rsi) / len(valid_rsi)
        variance = sum((x - mean_rsi) ** 2 for x in valid_rsi) / len(valid_rsi)
        std_rsi = variance ** 0.5
        
        # Classify regime
        if std_rsi > regime_threshold:
            regimes.append('trending')
        else:
            regimes.append('ranging')
            
    return regimes
