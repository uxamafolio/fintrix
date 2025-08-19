"""Data resampling utilities."""

from datetime import datetime, timedelta
from typing import List, Optional

import pandas as pd
import polars as pl

from .schema import Candle


class DataResampler:
    """Handle OHLCV data resampling with proper bar alignment."""
    
    TIMEFRAME_MINUTES = {
        '1m': 1,
        '5m': 5,
        '15m': 15,
        '30m': 30,
        '1h': 60,
        '4h': 240,
        '1d': 1440
    }
    
    @classmethod
    def resample_candles(
        cls,
        candles: List[Candle],
        target_timeframe: str,
        align_to_utc: bool = True
    ) -> List[Candle]:
        """Resample 1-minute candles to higher timeframes."""
        if not candles:
            return []
        
        # Convert to polars DataFrame
        df_data = []
        for candle in candles:
            df_data.append({
                'symbol': candle.symbol,
                'timeframe': candle.timeframe,
                'open_time': candle.open_time,
                'close_time': candle.close_time,
                'open': candle.open,
                'high': candle.high,
                'low': candle.low,
                'close': candle.close,
                'volume': candle.volume
            })
        
        df = pl.DataFrame(df_data)
        
        # Get target timeframe in minutes
        target_minutes = cls.TIMEFRAME_MINUTES.get(target_timeframe)
        if not target_minutes:
            raise ValueError(f"Unsupported timeframe: {target_timeframe}")
        
        # Align timestamps to target timeframe boundaries
        if align_to_utc:
            df = cls._align_to_utc_boundaries(df, target_minutes)
        
        # Group and aggregate
        resampled_df = (
            df
            .group_by_dynamic(
                index_column='aligned_time',
                every=f"{target_minutes}m",
                closed='left'
            )
            .agg([
                pl.col('open').first().alias('open'),
                pl.col('high').max().alias('high'),
                pl.col('low').min().alias('low'),
                pl.col('close').last().alias('close'),
                pl.col('volume').sum().alias('volume'),
                pl.col('symbol').first().alias('symbol')
            ])
            .filter(pl.col('open').is_not_null())  # Remove incomplete bars
        )
        
        # Convert back to Candle objects
        resampled_candles = []
        for row in resampled_df.to_dicts():
            open_time = row['aligned_time']
            close_time = open_time + timedelta(minutes=target_minutes)
            
            resampled_candles.append(Candle(
                symbol=row['symbol'],
                timeframe=target_timeframe,
                open_time=open_time,
                close_time=close_time,
                open=row['open'],
                high=row['high'],
                low=row['low'],
                close=row['close'],
                volume=row['volume']
            ))
        
        return resampled_candles
    
    @classmethod
    def _align_to_utc_boundaries(cls, df: pl.DataFrame, target_minutes: int) -> pl.DataFrame:
        """Align timestamps to UTC boundaries for the target timeframe."""
        def align_timestamp(timestamp: datetime) -> datetime:
            """Align a timestamp to the nearest boundary."""
            if target_minutes == 1:
                return timestamp.replace(second=0, microsecond=0)
            elif target_minutes == 5:
                minute = (timestamp.minute // 5) * 5
                return timestamp.replace(minute=minute, second=0, microsecond=0)
            elif target_minutes == 15:
                minute = (timestamp.minute // 15) * 15
                return timestamp.replace(minute=minute, second=0, microsecond=0)
            elif target_minutes == 30:
                minute = (timestamp.minute // 30) * 30
                return timestamp.replace(minute=minute, second=0, microsecond=0)
            elif target_minutes == 60:
                return timestamp.replace(minute=0, second=0, microsecond=0)
            elif target_minutes == 240:  # 4h
                hour = (timestamp.hour // 4) * 4
                return timestamp.replace(hour=hour, minute=0, second=0, microsecond=0)
            elif target_minutes == 1440:  # 1d
                return timestamp.replace(hour=0, minute=0, second=0, microsecond=0)
            else:
                return timestamp
        
        # Add aligned timestamp column
        df = df.with_columns([
            pl.col('open_time').map_elements(align_timestamp).alias('aligned_time')
        ])
        
        return df
    
    @classmethod
    def validate_completeness(
        cls,
        candles: List[Candle],
        timeframe: str,
        tolerance_minutes: int = 5
    ) -> tuple[bool, List[datetime]]:
        """Validate that candle data is complete (no major gaps)."""
        if not candles:
            return True, []
        
        timeframe_minutes = cls.TIMEFRAME_MINUTES.get(timeframe, 1)
        expected_interval = timedelta(minutes=timeframe_minutes)
        tolerance = timedelta(minutes=tolerance_minutes)
        
        gaps = []
        for i in range(1, len(candles)):
            expected_time = candles[i-1].close_time
            actual_time = candles[i].open_time
            
            if actual_time - expected_time > expected_interval + tolerance:
                gaps.append(expected_time)
        
        is_complete = len(gaps) == 0
        return is_complete, gaps
    
    @classmethod
    def fill_gaps(
        cls,
        candles: List[Candle],
        method: str = "forward_fill"
    ) -> List[Candle]:
        """Fill gaps in candle data."""
        if not candles or method != "forward_fill":
            return candles
        
        filled_candles = []
        timeframe_minutes = cls.TIMEFRAME_MINUTES.get(candles[0].timeframe, 1)
        expected_interval = timedelta(minutes=timeframe_minutes)
        
        for i, candle in enumerate(candles):
            filled_candles.append(candle)
            
            # Check if we need to fill gap to next candle
            if i < len(candles) - 1:
                next_candle = candles[i + 1]
                current_time = candle.close_time
                
                while current_time + expected_interval < next_candle.open_time:
                    # Create a gap-fill candle using last known close price
                    gap_open_time = current_time
                    gap_close_time = current_time + expected_interval
                    
                    gap_candle = Candle(
                        symbol=candle.symbol,
                        timeframe=candle.timeframe,
                        open_time=gap_open_time,
                        close_time=gap_close_time,
                        open=candle.close,
                        high=candle.close,
                        low=candle.close,
                        close=candle.close,
                        volume=0.0  # No volume for gap-filled bars
                    )
                    
                    filled_candles.append(gap_candle)
                    current_time = gap_close_time
        
        return filled_candles
    
    @classmethod
    def get_incomplete_bar_time(cls, timeframe: str) -> Optional[datetime]:
        """Get the open time of the current incomplete bar."""
        now = datetime.utcnow()
        timeframe_minutes = cls.TIMEFRAME_MINUTES.get(timeframe)
        
        if not timeframe_minutes:
            return None
        
        if timeframe_minutes == 1:
            return now.replace(second=0, microsecond=0)
        elif timeframe_minutes == 5:
            minute = (now.minute // 5) * 5
            return now.replace(minute=minute, second=0, microsecond=0)
        elif timeframe_minutes == 15:
            minute = (now.minute // 15) * 15
            return now.replace(minute=minute, second=0, microsecond=0)
        elif timeframe_minutes == 30:
            minute = (now.minute // 30) * 30
            return now.replace(minute=minute, second=0, microsecond=0)
        elif timeframe_minutes == 60:
            return now.replace(minute=0, second=0, microsecond=0)
        elif timeframe_minutes == 240:  # 4h
            hour = (now.hour // 4) * 4
            return now.replace(hour=hour, minute=0, second=0, microsecond=0)
        elif timeframe_minutes == 1440:  # 1d
            return now.replace(hour=0, minute=0, second=0, microsecond=0)
        
        return None
