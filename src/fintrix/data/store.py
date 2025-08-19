"""Data storage and persistence layer."""

import asyncio
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Union

import pandas as pd
import polars as pl
from pydantic import BaseModel

from ..config.settings import settings
from .schema import Candle, MarketData


class DataStore:
    """Handle data persistence using Parquet files."""
    
    def __init__(self, data_dir: Optional[Path] = None):
        """Initialize data store."""
        self.data_dir = data_dir or Path(settings.data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        
        # Create directories
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
    
    def _get_file_path(self, symbol: str, timeframe: str, data_type: str = "raw") -> Path:
        """Generate file path for symbol and timeframe."""
        base_dir = self.raw_dir if data_type == "raw" else self.processed_dir
        filename = f"{symbol}_{timeframe}.parquet"
        return base_dir / filename
    
    async def save_candles(
        self, 
        symbol: str, 
        timeframe: str, 
        candles: List[Candle],
        data_type: str = "raw"
    ) -> None:
        """Save candles to parquet file."""
        if not candles:
            return
        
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
        
        file_path = self._get_file_path(symbol, timeframe, data_type)
        
        # If file exists, append and deduplicate
        if file_path.exists():
            existing_df = pl.read_parquet(file_path)
            df = pl.concat([existing_df, df])
            df = df.unique(subset=['symbol', 'timeframe', 'open_time'], keep='last')
        
        # Sort by open_time and save
        df = df.sort('open_time')
        df.write_parquet(file_path)
    
    async def load_candles(
        self, 
        symbol: str, 
        timeframe: str, 
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        limit: Optional[int] = None,
        data_type: str = "raw"
    ) -> List[Candle]:
        """Load candles from parquet file."""
        file_path = self._get_file_path(symbol, timeframe, data_type)
        
        if not file_path.exists():
            return []
        
        try:
            df = pl.read_parquet(file_path)
            
            # Apply date filters
            if start_date:
                df = df.filter(pl.col('open_time') >= start_date)
            if end_date:
                df = df.filter(pl.col('open_time') <= end_date)
            
            # Apply limit
            if limit:
                df = df.tail(limit)
            
            # Convert to Candle objects
            candles = []
            for row in df.to_dicts():
                candles.append(Candle(**row))
            
            return candles
            
        except Exception as e:
            print(f"Error loading candles for {symbol} {timeframe}: {e}")
            return []
    
    async def get_latest_candle(
        self, 
        symbol: str, 
        timeframe: str,
        data_type: str = "raw"
    ) -> Optional[Candle]:
        """Get the latest candle for a symbol/timeframe."""
        candles = await self.load_candles(symbol, timeframe, limit=1, data_type=data_type)
        return candles[0] if candles else None
    
    async def get_market_data(
        self, 
        symbol: str, 
        timeframe: str,
        lookback_periods: int = 500,
        data_type: str = "raw"
    ) -> Optional[MarketData]:
        """Get market data container with recent candles."""
        candles = await self.load_candles(
            symbol, 
            timeframe, 
            limit=lookback_periods,
            data_type=data_type
        )
        
        if not candles:
            return None
        
        return MarketData(
            symbol=symbol,
            timeframe=timeframe,
            candles=candles,
            last_updated=candles[-1].close_time
        )
    
    async def save_backtest_results(
        self, 
        results: Dict, 
        symbol: str, 
        timeframe: str,
        strategy_name: str = "composite"
    ) -> None:
        """Save backtest results to parquet."""
        results_dir = self.data_dir / "backtests"
        results_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{strategy_name}_{symbol}_{timeframe}_{timestamp}.parquet"
        file_path = results_dir / filename
        
        # Convert results to DataFrame and save
        df = pl.DataFrame([results])
        df.write_parquet(file_path)
    
    async def save_signals(self, signals: List[Dict]) -> None:
        """Save generated signals to parquet."""
        if not signals:
            return
            
        signals_dir = self.data_dir / "signals"
        signals_dir.mkdir(exist_ok=True)
        
        # Create daily partitioned files
        today = datetime.now().strftime("%Y-%m-%d")
        file_path = signals_dir / f"signals_{today}.parquet"
        
        df = pl.DataFrame(signals)
        
        if file_path.exists():
            existing_df = pl.read_parquet(file_path)
            df = pl.concat([existing_df, df])
        
        df.write_parquet(file_path)
    
    def get_available_symbols(self, data_type: str = "raw") -> List[str]:
        """Get list of available symbols."""
        base_dir = self.raw_dir if data_type == "raw" else self.processed_dir
        symbols = set()
        
        for file_path in base_dir.glob("*.parquet"):
            symbol = file_path.stem.split('_')[0]
            symbols.add(symbol)
        
        return sorted(list(symbols))
    
    def get_available_timeframes(self, symbol: str, data_type: str = "raw") -> List[str]:
        """Get available timeframes for a symbol."""
        base_dir = self.raw_dir if data_type == "raw" else self.processed_dir
        timeframes = []
        
        for file_path in base_dir.glob(f"{symbol}_*.parquet"):
            timeframe = file_path.stem.split('_', 1)[1]
            timeframes.append(timeframe)
        
        return sorted(timeframes)
    
    async def cleanup_old_data(self, days_to_keep: int = 30) -> None:
        """Clean up old data files."""
        cutoff_date = datetime.now() - timedelta(days=days_to_keep)
        
        for data_dir in [self.raw_dir, self.processed_dir]:
            for file_path in data_dir.glob("*.parquet"):
                try:
                    # Check file modification time
                    if datetime.fromtimestamp(file_path.stat().st_mtime) < cutoff_date:
                        file_path.unlink()
                        print(f"Deleted old data file: {file_path}")
                except Exception as e:
                    print(f"Error deleting {file_path}: {e}")


# Global data store instance
data_store = DataStore()
