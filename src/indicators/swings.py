"""Swing point detection and pullback calculation"""

import logging
from typing import List, Optional, Tuple
from src.data.schema import Candle

logger = logging.getLogger(__name__)


def find_swing_points(
    candles: List[Candle],
    swing_length: int = 5,
    source: str = 'high_low'
) -> dict:
    """
    Find swing high and swing low points
    
    Args:
        candles: List of candle data
        swing_length: Number of bars on each side for swing confirmation
        source: Price source ('high_low', 'close', 'typical')
        
    Returns:
        Dictionary with 'swing_highs' and 'swing_lows' lists
    """
    if not candles or swing_length <= 0:
        return {'swing_highs': [], 'swing_lows': []}
        
    if len(candles) < (swing_length * 2 + 1):
        logger.warning(f"Insufficient data for swing detection: {len(candles)} < {swing_length * 2 + 1}")
        return {'swing_highs': [None] * len(candles), 'swing_lows': [None] * len(candles)}
        
    swing_highs = [None] * len(candles)
    swing_lows = [None] * len(candles)
    
    # Extract price data based on source
    if source == 'high_low':
        highs = [candle.high for candle in candles]
        lows = [candle.low for candle in candles]
    elif source == 'close':
        prices = [candle.close for candle in candles]
        highs = prices
        lows = prices
    elif source == 'typical':
        prices = [(candle.high + candle.low + candle.close) / 3 for candle in candles]
        highs = prices
        lows = prices
    else:
        raise ValueError(f"Invalid source: {source}")
        
    # Find swing highs and lows
    for i in range(swing_length, len(candles) - swing_length):
        # Check for swing high
        current_high = highs[i]
        is_swing_high = True
        
        # Check left side
        for j in range(i - swing_length, i):
            if highs[j] >= current_high:
                is_swing_high = False
                break
                
        # Check right side
        if is_swing_high:
            for j in range(i + 1, i + swing_length + 1):
                if highs[j] >= current_high:
                    is_swing_high = False
                    break
                    
        if is_swing_high:
            swing_highs[i] = current_high
            
        # Check for swing low
        current_low = lows[i]
        is_swing_low = True
        
        # Check left side
        for j in range(i - swing_length, i):
            if lows[j] <= current_low:
                is_swing_low = False
                break
                
        # Check right side
        if is_swing_low:
            for j in range(i + 1, i + swing_length + 1):
                if lows[j] <= current_low:
                    is_swing_low = False
                    break
                    
        if is_swing_low:
            swing_lows[i] = current_low
            
    return {
        'swing_highs': swing_highs,
        'swing_lows': swing_lows
    }


def calculate_pullback(
    candles: List[Candle],
    swing_highs: List[Optional[float]],
    swing_lows: List[Optional[float]],
    lookback: int = 20
) -> List[Optional[float]]:
    """
    Calculate pullback percentage from recent swing points
    
    Args:
        candles: List of candle data
        swing_highs: Swing high points
        swing_lows: Swing low points
        lookback: Maximum bars to look back for swing points
        
    Returns:
        List of pullback percentages (positive for pullback from high, negative from low)
    """
    if len(candles) != len(swing_highs) or len(candles) != len(swing_lows):
        raise ValueError("All arrays must have same length")
        
    pullbacks = []
    
    for i in range(len(candles)):
        current_price = candles[i].close
        
        # Find most recent swing high and low within lookback
        recent_swing_high = None
        recent_swing_low = None
        swing_high_distance = float('inf')
        swing_low_distance = float('inf')
        
        start_idx = max(0, i - lookback)
        
        for j in range(start_idx, i + 1):
            if swing_highs[j] is not None:
                distance = i - j
                if distance < swing_high_distance:
                    recent_swing_high = swing_highs[j]
                    swing_high_distance = distance
                    
            if swing_lows[j] is not None:
                distance = i - j
                if distance < swing_low_distance:
                    recent_swing_low = swing_lows[j]
                    swing_low_distance = distance
                    
        # Calculate pullback percentage
        pullback = None
        
        if recent_swing_high is not None and recent_swing_low is not None:
            # Use the more recent swing point
            if swing_high_distance <= swing_low_distance:
                # Pullback from swing high
                pullback = ((recent_swing_high - current_price) / recent_swing_high) * 100
            else:
                # Pullback from swing low (negative value)
                pullback = -((current_price - recent_swing_low) / recent_swing_low) * 100
        elif recent_swing_high is not None:
            # Only swing high available
            pullback = ((recent_swing_high - current_price) / recent_swing_high) * 100
        elif recent_swing_low is not None:
            # Only swing low available
            pullback = -((current_price - recent_swing_low) / recent_swing_low) * 100
            
        pullbacks.append(pullback)
        
    return pullbacks


def find_support_resistance(
    swing_highs: List[Optional[float]],
    swing_lows: List[Optional[float]],
    tolerance: float = 0.5
) -> dict:
    """
    Find support and resistance levels from swing points
    
    Args:
        swing_highs: Swing high points
        swing_lows: Swing low points
        tolerance: Price tolerance percentage for level clustering
        
    Returns:
        Dictionary with 'support_levels' and 'resistance_levels'
    """
    # Extract valid swing points
    valid_highs = [h for h in swing_highs if h is not None]
    valid_lows = [l for l in swing_lows if l is not None]
    
    # Cluster similar levels
    resistance_levels = _cluster_levels(valid_highs, tolerance)
    support_levels = _cluster_levels(valid_lows, tolerance)
    
    return {
        'resistance_levels': resistance_levels,
        'support_levels': support_levels
    }


def _cluster_levels(levels: List[float], tolerance: float) -> List[dict]:
    """
    Cluster similar price levels together
    
    Args:
        levels: List of price levels
        tolerance: Clustering tolerance percentage
        
    Returns:
        List of clustered levels with strength
    """
    if not levels:
        return []
        
    clustered = []
    levels = sorted(levels)
    
    current_cluster = [levels[0]]
    
    for i in range(1, len(levels)):
        current_level = levels[i]
        cluster_avg = sum(current_cluster) / len(current_cluster)
        
        # Check if current level belongs to current cluster
        price_diff_pct = abs(current_level - cluster_avg) / cluster_avg * 100
        
        if price_diff_pct <= tolerance:
            current_cluster.append(current_level)
        else:
            # Finalize current cluster and start new one
            cluster_level = sum(current_cluster) / len(current_cluster)
            clustered.append({
                'level': cluster_level,
                'strength': len(current_cluster),
                'touches': current_cluster
            })
            current_cluster = [current_level]
            
    # Don't forget the last cluster
    if current_cluster:
        cluster_level = sum(current_cluster) / len(current_cluster)
        clustered.append({
            'level': cluster_level,
            'strength': len(current_cluster),
            'touches': current_cluster
        })
        
    # Sort by strength (descending)
    clustered.sort(key=lambda x: x['strength'], reverse=True)
    
    return clustered


def validate_pullback_entry(
    current_price: float,
    swing_point: float,
    pullback_pct: float,
    min_pullback: float = 1.0,
    max_pullback: float = 8.0,
    direction: str = 'long'
) -> bool:
    """
    Validate if current pullback is suitable for entry
    
    Args:
        current_price: Current market price
        swing_point: Recent swing high/low
        pullback_pct: Current pullback percentage
        min_pullback: Minimum pullback required
        max_pullback: Maximum pullback allowed
        direction: Trade direction ('long' or 'short')
        
    Returns:
        True if pullback is valid for entry
    """
    if pullback_pct is None:
        return False
        
    # For long trades, we want pullback from swing high
    if direction.lower() == 'long':
        if pullback_pct > 0 and min_pullback <= pullback_pct <= max_pullback:
            return current_price < swing_point  # Price below swing high
            
    # For short trades, we want pullback from swing low
    elif direction.lower() == 'short':
        if pullback_pct < 0 and min_pullback <= abs(pullback_pct) <= max_pullback:
            return current_price > swing_point  # Price above swing low
            
    return False


def calculate_swing_failure(
    candles: List[Candle],
    swing_highs: List[Optional[float]],
    swing_lows: List[Optional[float]],
    lookback: int = 10
) -> List[Optional[str]]:
    """
    Detect swing failure patterns (false breakouts)
    
    Args:
        candles: List of candle data
        swing_highs: Swing high points
        swing_lows: Swing low points
        lookback: Bars to look back for swing comparison
        
    Returns:
        List of failure signals ('swing_high_failure', 'swing_low_failure', or None)
    """
    if len(candles) != len(swing_highs) or len(candles) != len(swing_lows):
        raise ValueError("All arrays must have same length")
        
    failures = []
    
    for i in range(len(candles)):
        if i < lookback:
            failures.append(None)
            continue
            
        current_candle = candles[i]
        
        # Look for recent swing high failure
        swing_high_failure = False
        for j in range(i - lookback, i):
            if swing_highs[j] is not None:
                swing_high = swing_highs[j]
                # Check if price broke above swing high but failed to hold
                if (current_candle.high > swing_high and 
                    current_candle.close < swing_high):
                    swing_high_failure = True
                    break
                    
        # Look for recent swing low failure
        swing_low_failure = False
        for j in range(i - lookback, i):
            if swing_lows[j] is not None:
                swing_low = swing_lows[j]
                # Check if price broke below swing low but failed to hold
                if (current_candle.low < swing_low and 
                    current_candle.close > swing_low):
                    swing_low_failure = True
                    break
                    
        # Determine failure type
        if swing_high_failure:
            failures.append('swing_high_failure')
        elif swing_low_failure:
            failures.append('swing_low_failure')
        else:
            failures.append(None)
            
    return failures


def get_nearest_swing_points(
    index: int,
    swing_highs: List[Optional[float]],
    swing_lows: List[Optional[float]],
    max_distance: int = 50
) -> dict:
    """
    Get nearest swing high and low from given index
    
    Args:
        index: Current bar index
        swing_highs: Swing high points
        swing_lows: Swing low points
        max_distance: Maximum distance to search
        
    Returns:
        Dictionary with nearest swing point information
    """
    if index < 0 or index >= len(swing_highs):
        return {'swing_high': None, 'swing_low': None}
        
    nearest_high = None
    nearest_low = None
    high_distance = float('inf')
    low_distance = float('inf')
    
    # Search backwards from current index
    start = max(0, index - max_distance)
    
    for i in range(index, start - 1, -1):
        if swing_highs[i] is not None:
            distance = index - i
            if distance < high_distance:
                nearest_high = {'price': swing_highs[i], 'index': i, 'distance': distance}
                high_distance = distance
                
        if swing_lows[i] is not None:
            distance = index - i
            if distance < low_distance:
                nearest_low = {'price': swing_lows[i], 'index': i, 'distance': distance}
                low_distance = distance
                
    return {
        'swing_high': nearest_high,
        'swing_low': nearest_low
    }
