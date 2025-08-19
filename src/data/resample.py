"""Data resampling utilities for converting timeframes"""

import logging
from datetime import datetime, timezone, timedelta
from typing import List, Dict, Optional
import polars as pl
from src.data.schema import Candle

logger = logging.getLogger(__name__)


def parse_timeframe(timeframe: str) -> int:
    """Parse timeframe string to minutes"""
    timeframe = timeframe.lower()
    
    if timeframe.endswith('m'):
        return int(timeframe[:-1])
    elif timeframe.endswith('h'):
        return int(timeframe[:-1]) * 60
    elif timeframe.endswith('d'):
        return int(timeframe[:-1]) * 24 * 60
    else:
        # Assume minutes if no suffix
        try:
            return int(timeframe)
        except ValueError:
            raise ValueError(f"Invalid timeframe format: {timeframe}")


def get_bar_open_time(timestamp: datetime, timeframe_minutes: int) -> datetime:
    """Get the bar open time for a given timestamp and timeframe"""
    # Ensure timestamp is UTC
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    else:
        timestamp = timestamp.astimezone(timezone.utc)
    
    # Calculate minutes since epoch
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    total_minutes = int((timestamp - epoch).total_seconds() / 60)
    
    # Round down to the nearest timeframe boundary
    bar_minutes = (total_minutes // timeframe_minutes) * timeframe_minutes
    
    # Convert back to datetime
    bar_open = epoch + timedelta(minutes=bar_minutes)
    
    return bar_open


def resample_candles(
    candles: List[Candle],
    target_timeframe: str,
    include_incomplete: bool = False
) -> List[Candle]:
    """Resample candles to a higher timeframe"""
    if not candles:
        return []
        
    # Get the source timeframe from the first candle
    source_timeframe = candles[0].timeframe
    symbol = candles[0].symbol
    
    # Parse timeframes
    source_minutes = parse_timeframe(source_timeframe)
    target_minutes = parse_timeframe(target_timeframe)
    
    if target_minutes <= source_minutes:
        raise ValueError(f"Target timeframe {target_timeframe} must be higher than source {source_timeframe}")
        
    logger.info(f"Resampling {len(candles)} candles from {source_timeframe} to {target_timeframe}")
    
    # Convert to Polars DataFrame for efficient processing
    df = pl.DataFrame([
        {
            'timestamp': candle.timestamp,
            'open': candle.open,
            'high': candle.high,
            'low': candle.low,
            'close': candle.close,
            'volume': candle.volume
        }
        for candle in candles
    ])
    
    # Sort by timestamp
    df = df.sort('timestamp')
    
    # Add bar open time column
    df = df.with_columns([
        pl.col('timestamp').map_elements(
            lambda ts: get_bar_open_time(ts, target_minutes),
            return_dtype=pl.Datetime
        ).alias('bar_open')
    ])
    
    # Group by bar open time and aggregate
    resampled_df = df.group_by('bar_open').agg([
        pl.col('open').first().alias('open'),
        pl.col('high').max().alias('high'),
        pl.col('low').min().alias('low'),
        pl.col('close').last().alias('close'),
        pl.col('volume').sum().alias('volume'),
        pl.col('timestamp').count().alias('count')
    ]).sort('bar_open')
    
    # Filter incomplete bars if requested
    if not include_incomplete:
        expected_count = target_minutes // source_minutes
        resampled_df = resampled_df.filter(pl.col('count') == expected_count)
        
    # Convert back to Candle objects
    resampled_candles = []
    for row in resampled_df.iter_rows(named=True):
        candle = Candle(
            symbol=symbol,
            timeframe=target_timeframe,
            timestamp=row['bar_open'],
            open=row['open'],
            high=row['high'],
            low=row['low'],
            close=row['close'],
            volume=row['volume']
        )
        resampled_candles.append(candle)
        
    logger.info(f"Resampled to {len(resampled_candles)} {target_timeframe} candles")
    return resampled_candles


def align_candles(candles: List[Candle], target_timeframe: str) -> List[Candle]:
    """Align candles to proper timeframe boundaries"""
    if not candles:
        return []
        
    target_minutes = parse_timeframe(target_timeframe)
    aligned_candles = []
    
    for candle in candles:
        # Calculate aligned timestamp
        aligned_timestamp = get_bar_open_time(candle.timestamp, target_minutes)
        
        # Create aligned candle
        aligned_candle = Candle(
            symbol=candle.symbol,
            timeframe=target_timeframe,
            timestamp=aligned_timestamp,
            open=candle.open,
            high=candle.high,
            low=candle.low,
            close=candle.close,
            volume=candle.volume
        )
        aligned_candles.append(aligned_candle)
        
    return aligned_candles


def fill_missing_bars(
    candles: List[Candle],
    fill_method: str = 'forward'
) -> List[Candle]:
    """Fill missing bars in candle data"""
    if not candles or len(candles) < 2:
        return candles
        
    # Sort candles by timestamp
    candles = sorted(candles, key=lambda x: x.timestamp)
    
    # Determine the timeframe interval
    first_candle = candles[0]
    timeframe_minutes = parse_timeframe(first_candle.timeframe)
    interval = timedelta(minutes=timeframe_minutes)
    
    filled_candles = []
    current_time = candles[0].timestamp
    candle_index = 0
    
    while candle_index < len(candles):
        current_candle = candles[candle_index]
        
        if current_candle.timestamp == current_time:
            # Found matching candle
            filled_candles.append(current_candle)
            candle_index += 1
        else:
            # Missing candle - create a filled one
            if fill_method == 'forward' and filled_candles:
                # Forward fill from last candle
                last_candle = filled_candles[-1]
                filled_candle = Candle(
                    symbol=first_candle.symbol,
                    timeframe=first_candle.timeframe,
                    timestamp=current_time,
                    open=last_candle.close,
                    high=last_candle.close,
                    low=last_candle.close,
                    close=last_candle.close,
                    volume=0.0
                )
                filled_candles.append(filled_candle)
            elif fill_method == 'zero':
                # Fill with zeros (not recommended for price data)
                filled_candle = Candle(
                    symbol=first_candle.symbol,
                    timeframe=first_candle.timeframe,
                    timestamp=current_time,
                    open=0.0,
                    high=0.0,
                    low=0.0,
                    close=0.0,
                    volume=0.0
                )
                filled_candles.append(filled_candle)
            # Skip filling if method is 'none' or unknown
            
        current_time += interval
        
    logger.info(f"Filled {len(filled_candles) - len(candles)} missing bars")
    return filled_candles


def validate_candle_sequence(candles: List[Candle]) -> Dict[str, any]:
    """Validate candle sequence for gaps and inconsistencies"""
    if not candles:
        return {'valid': True, 'issues': []}
        
    issues = []
    candles = sorted(candles, key=lambda x: x.timestamp)
    
    # Check for basic data integrity
    for i, candle in enumerate(candles):
        # Check OHLC relationships
        if not (candle.low <= candle.open <= candle.high and 
                candle.low <= candle.close <= candle.high):
            issues.append(f"Invalid OHLC at index {i}: {candle.timestamp}")
            
        # Check for zero or negative prices
        if any(price <= 0 for price in [candle.open, candle.high, candle.low, candle.close]):
            issues.append(f"Zero or negative price at index {i}: {candle.timestamp}")
            
    # Check for time sequence issues
    if len(candles) > 1:
        timeframe_minutes = parse_timeframe(candles[0].timeframe)
        expected_interval = timedelta(minutes=timeframe_minutes)
        
        gaps = []
        duplicates = []
        
        for i in range(1, len(candles)):
            time_diff = candles[i].timestamp - candles[i-1].timestamp
            
            if time_diff == timedelta(0):
                duplicates.append(candles[i].timestamp)
            elif time_diff > expected_interval:
                gaps.append((candles[i-1].timestamp, candles[i].timestamp))
                
        if gaps:
            issues.append(f"Found {len(gaps)} time gaps in data")
        if duplicates:
            issues.append(f"Found {len(duplicates)} duplicate timestamps")
            
    return {
        'valid': len(issues) == 0,
        'issues': issues,
        'total_candles': len(candles),
        'first_timestamp': candles[0].timestamp if candles else None,
        'last_timestamp': candles[-1].timestamp if candles else None
    }
