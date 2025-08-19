"""Average True Range (ATR) indicator"""

import logging
from typing import List, Optional
from src.data.schema import Candle

logger = logging.getLogger(__name__)


def calculate_true_range(candles: List[Candle]) -> List[Optional[float]]:
    """
    Calculate True Range for each candle
    
    True Range = max(high - low, abs(high - prev_close), abs(low - prev_close))
    
    Args:
        candles: List of candle data
        
    Returns:
        List of True Range values (None for first candle)
    """
    if not candles:
        return []
        
    true_ranges = [None]  # First candle has no previous close
    
    for i in range(1, len(candles)):
        current = candles[i]
        previous = candles[i-1]
        
        # Calculate the three components of True Range
        hl = current.high - current.low
        hc = abs(current.high - previous.close)
        lc = abs(current.low - previous.close)
        
        # True Range is the maximum of the three
        tr = max(hl, hc, lc)
        true_ranges.append(tr)
        
    return true_ranges


def calculate_atr(candles: List[Candle], period: int = 14) -> List[Optional[float]]:
    """
    Calculate Average True Range (ATR)
    
    Args:
        candles: List of candle data
        period: ATR period (default 14)
        
    Returns:
        List of ATR values (None for insufficient data)
    """
    if not candles or period <= 0:
        return []
        
    if len(candles) <= period:
        logger.warning(f"Insufficient data for ATR calculation: {len(candles)} <= {period}")
        return [None] * len(candles)
        
    # Calculate True Range first
    true_ranges = calculate_true_range(candles)
    
    # Filter out None values for ATR calculation
    valid_trs = []
    valid_indices = []
    
    for i, tr in enumerate(true_ranges):
        if tr is not None:
            valid_trs.append(tr)
            valid_indices.append(i)
            
    if len(valid_trs) < period:
        return [None] * len(candles)
        
    atr_values = [None] * len(candles)
    
    # Calculate initial ATR (Simple Moving Average of first 'period' TRs)
    first_atr = sum(valid_trs[:period]) / period
    first_atr_index = valid_indices[period - 1]
    atr_values[first_atr_index] = first_atr
    
    # Calculate subsequent ATRs using Wilder's smoothing
    prev_atr = first_atr
    for i in range(period, len(valid_trs)):
        # Wilder's smoothing: ATR = ((prev_ATR * (period-1)) + current_TR) / period
        current_tr = valid_trs[i]
        atr = ((prev_atr * (period - 1)) + current_tr) / period
        
        atr_index = valid_indices[i]
        atr_values[atr_index] = atr
        prev_atr = atr
        
    return atr_values


def atr_volatility_regime(
    atr_values: List[Optional[float]],
    lookback: int = 20,
    high_vol_threshold: float = 1.5,
    low_vol_threshold: float = 0.7
) -> List[Optional[str]]:
    """
    Classify volatility regime based on ATR
    
    Args:
        atr_values: ATR values
        lookback: Period for regime calculation
        high_vol_threshold: Multiplier for high volatility
        low_vol_threshold: Multiplier for low volatility
        
    Returns:
        List of volatility regimes ('high', 'normal', 'low', or None)
    """
    regimes = []
    
    for i in range(len(atr_values)):
        if i < lookback:
            regimes.append(None)
            continue
            
        # Get ATR values for the lookback period
        period_atr = atr_values[i - lookback + 1:i + 1]
        
        # Filter out None values
        valid_atr = [x for x in period_atr if x is not None]
        
        if len(valid_atr) < lookback // 2:  # Need at least half the data
            regimes.append(None)
            continue
            
        # Calculate average ATR over the period
        avg_atr = sum(valid_atr) / len(valid_atr)
        current_atr = atr_values[i]
        
        if current_atr is None:
            regimes.append(None)
            continue
            
        # Classify volatility regime
        atr_ratio = current_atr / avg_atr
        
        if atr_ratio >= high_vol_threshold:
            regimes.append('high')
        elif atr_ratio <= low_vol_threshold:
            regimes.append('low')
        else:
            regimes.append('normal')
            
    return regimes


def calculate_atr_bands(
    candles: List[Candle],
    atr_values: List[Optional[float]],
    multiplier: float = 2.0,
    source: str = 'close'
) -> tuple:
    """
    Calculate ATR-based bands (support/resistance levels)
    
    Args:
        candles: List of candle data
        atr_values: ATR values
        multiplier: ATR multiplier for band width
        source: Price source for center line
        
    Returns:
        Tuple of (upper_band, lower_band) lists
    """
    if len(candles) != len(atr_values):
        raise ValueError("Candles and ATR values must have same length")
        
    upper_bands = []
    lower_bands = []
    
    for i, (candle, atr) in enumerate(zip(candles, atr_values)):
        if atr is None:
            upper_bands.append(None)
            lower_bands.append(None)
            continue
            
        # Get center price
        if source == 'close':
            center = candle.close
        elif source == 'open':
            center = candle.open
        elif source == 'high':
            center = candle.high
        elif source == 'low':
            center = candle.low
        else:
            center = (candle.high + candle.low) / 2  # Typical price
            
        # Calculate bands
        band_width = atr * multiplier
        upper_band = center + band_width
        lower_band = center - band_width
        
        upper_bands.append(upper_band)
        lower_bands.append(lower_band)
        
    return upper_bands, lower_bands


def atr_stop_loss_levels(
    candles: List[Candle],
    atr_values: List[Optional[float]],
    multiplier: float = 2.0,
    direction: str = 'long'
) -> List[Optional[float]]:
    """
    Calculate ATR-based stop loss levels
    
    Args:
        candles: List of candle data
        atr_values: ATR values
        multiplier: ATR multiplier for stop distance
        direction: Trade direction ('long' or 'short')
        
    Returns:
        List of stop loss levels
    """
    if len(candles) != len(atr_values):
        raise ValueError("Candles and ATR values must have same length")
        
    stop_levels = []
    
    for candle, atr in zip(candles, atr_values):
        if atr is None:
            stop_levels.append(None)
            continue
            
        # Calculate stop distance
        stop_distance = atr * multiplier
        
        # Calculate stop level based on direction
        if direction.lower() == 'long':
            # For long positions, stop below the low
            stop_level = candle.low - stop_distance
        elif direction.lower() == 'short':
            # For short positions, stop above the high
            stop_level = candle.high + stop_distance
        else:
            raise ValueError(f"Invalid direction: {direction}")
            
        stop_levels.append(stop_level)
        
    return stop_levels


def atr_position_sizing(
    account_balance: float,
    risk_per_trade: float,
    entry_price: float,
    atr_value: float,
    atr_multiplier: float = 2.0,
    direction: str = 'long'
) -> dict:
    """
    Calculate position size based on ATR stop loss
    
    Args:
        account_balance: Total account balance
        risk_per_trade: Risk percentage per trade (0.01 = 1%)
        entry_price: Entry price
        atr_value: Current ATR value
        atr_multiplier: ATR multiplier for stop distance
        direction: Trade direction ('long' or 'short')
        
    Returns:
        Dictionary with position sizing details
    """
    if atr_value is None or atr_value <= 0:
        return {
            'position_size': 0,
            'stop_loss': None,
            'risk_amount': 0,
            'error': 'Invalid ATR value'
        }
        
    # Calculate stop loss level
    stop_distance = atr_value * atr_multiplier
    
    if direction.lower() == 'long':
        stop_loss = entry_price - stop_distance
    elif direction.lower() == 'short':
        stop_loss = entry_price + stop_distance
    else:
        return {
            'position_size': 0,
            'stop_loss': None,
            'risk_amount': 0,
            'error': 'Invalid direction'
        }
        
    # Calculate risk per share/unit
    risk_per_unit = abs(entry_price - stop_loss)
    
    if risk_per_unit <= 0:
        return {
            'position_size': 0,
            'stop_loss': stop_loss,
            'risk_amount': 0,
            'error': 'Invalid risk per unit'
        }
        
    # Calculate maximum risk amount
    max_risk_amount = account_balance * risk_per_trade
    
    # Calculate position size
    position_size = max_risk_amount / risk_per_unit
    
    return {
        'position_size': position_size,
        'stop_loss': stop_loss,
        'risk_amount': max_risk_amount,
        'risk_per_unit': risk_per_unit,
        'atr_stop_distance': stop_distance,
        'error': None
    }


def get_atr_value_at_index(atr_values: List[Optional[float]], index: int) -> Optional[float]:
    """Safely get ATR value at given index"""
    if 0 <= index < len(atr_values):
        return atr_values[index]
    return None


def validate_atr_parameters(period: int, data_length: int) -> bool:
    """Validate ATR calculation parameters"""
    if period <= 0:
        logger.error(f"Invalid ATR period: {period}")
        return False
        
    if data_length <= period:
        logger.warning(f"Insufficient data for ATR period {period}: {data_length} <= {period}")
        return False
        
    return True
