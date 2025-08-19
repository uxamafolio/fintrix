"""Data storage and retrieval with Parquet/CSV support"""

import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Dict, Any
import pandas as pd
import polars as pl
from src.data.schema import Candle, Signal, Trade, BacktestResult

logger = logging.getLogger(__name__)


class DataStore:
    """Data storage manager for market data and results"""
    
    def __init__(self, data_dir: str = "./data"):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        self.results_dir = self.data_dir / "results"
        
        # Create directories
        for directory in [self.raw_dir, self.processed_dir, self.results_dir]:
            directory.mkdir(parents=True, exist_ok=True)
            
        logger.info(f"Initialized data store at {self.data_dir}")
        
    def _get_candle_path(self, symbol: str, timeframe: str, processed: bool = False) -> Path:
        """Get file path for candle data"""
        base_dir = self.processed_dir if processed else self.raw_dir
        return base_dir / f"{symbol}_{timeframe}.parquet"
        
    def save_candles(
        self, 
        candles: List[Candle], 
        processed: bool = False,
        append: bool = True
    ) -> None:
        """Save candle data to Parquet file"""
        if not candles:
            logger.warning("No candles to save")
            return
            
        # Group candles by symbol and timeframe
        grouped = {}
        for candle in candles:
            key = (candle.symbol, candle.timeframe)
            if key not in grouped:
                grouped[key] = []
            grouped[key].append(candle)
            
        # Save each group
        for (symbol, timeframe), candle_group in grouped.items():
            try:
                # Convert to DataFrame
                df = pl.DataFrame([
                    {
                        'timestamp': candle.timestamp,
                        'open': candle.open,
                        'high': candle.high,
                        'low': candle.low,
                        'close': candle.close,
                        'volume': candle.volume
                    }
                    for candle in candle_group
                ])
                
                # Sort by timestamp and remove duplicates
                df = df.sort('timestamp').unique(subset=['timestamp'])
                
                file_path = self._get_candle_path(symbol, timeframe, processed)
                
                if append and file_path.exists():
                    # Load existing data and merge
                    existing_df = pl.read_parquet(file_path)
                    df = pl.concat([existing_df, df]).sort('timestamp').unique(subset=['timestamp'])
                    
                # Save to Parquet
                df.write_parquet(file_path)
                logger.info(f"Saved {len(df)} candles for {symbol} {timeframe} to {file_path}")
                
            except Exception as e:
                logger.error(f"Failed to save candles for {symbol} {timeframe}: {e}")
                raise
                
    def load_candles(
        self,
        symbol: str,
        timeframe: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        processed: bool = False
    ) -> List[Candle]:
        """Load candle data from Parquet file"""
        file_path = self._get_candle_path(symbol, timeframe, processed)
        
        if not file_path.exists():
            logger.warning(f"No data file found: {file_path}")
            return []
            
        try:
            df = pl.read_parquet(file_path)
            
            # Filter by date range if specified
            if start_date:
                df = df.filter(pl.col('timestamp') >= start_date)
            if end_date:
                df = df.filter(pl.col('timestamp') <= end_date)
                
            # Convert to Candle objects
            candles = []
            for row in df.iter_rows(named=True):
                candle = Candle(
                    symbol=symbol,
                    timeframe=timeframe,
                    timestamp=row['timestamp'].replace(tzinfo=timezone.utc),
                    open=row['open'],
                    high=row['high'],
                    low=row['low'],
                    close=row['close'],
                    volume=row['volume']
                )
                candles.append(candle)
                
            logger.info(f"Loaded {len(candles)} candles for {symbol} {timeframe}")
            return candles
            
        except Exception as e:
            logger.error(f"Failed to load candles for {symbol} {timeframe}: {e}")
            raise
            
    def save_signals(self, signals: List[Signal], filename: Optional[str] = None) -> None:
        """Save signals to Parquet file"""
        if not signals:
            logger.warning("No signals to save")
            return
            
        try:
            # Convert to DataFrame
            df = pl.DataFrame([
                {
                    'signal_key': signal.signal_key,
                    'symbol': signal.symbol,
                    'timeframe': signal.timeframe,
                    'direction': signal.direction.value,
                    'timestamp': signal.timestamp,
                    'bar_open_time': signal.bar_open_time,
                    'entry_price': signal.entry_price,
                    'stop_loss': signal.stop_loss,
                    'take_profits': [tp.dict() for tp in signal.take_profits],
                    'risk_reward_ratio': signal.risk_reward_ratio,
                    'confidence': signal.confidence,
                    'strategy_params': signal.strategy_params
                }
                for signal in signals
            ])
            
            if filename is None:
                filename = f"signals_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.parquet"
                
            file_path = self.results_dir / filename
            df.write_parquet(file_path)
            
            logger.info(f"Saved {len(signals)} signals to {file_path}")
            
        except Exception as e:
            logger.error(f"Failed to save signals: {e}")
            raise
            
    def save_backtest_result(self, result: BacktestResult, filename: Optional[str] = None) -> None:
        """Save backtest result to files"""
        if filename is None:
            timestamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
            filename = f"backtest_{timestamp}"
            
        try:
            # Save main result as JSON
            result_path = self.results_dir / f"{filename}.json"
            with open(result_path, 'w') as f:
                f.write(result.json(indent=2))
                
            # Save trades as Parquet
            if result.trades:
                trades_df = pl.DataFrame([trade.dict() for trade in result.trades])
                trades_path = self.results_dir / f"{filename}_trades.parquet"
                trades_df.write_parquet(trades_path)
                
            # Save equity curve as Parquet
            if result.equity_curve:
                equity_df = pl.DataFrame(result.equity_curve)
                equity_path = self.results_dir / f"{filename}_equity.parquet"
                equity_df.write_parquet(equity_path)
                
            logger.info(f"Saved backtest result to {result_path}")
            
        except Exception as e:
            logger.error(f"Failed to save backtest result: {e}")
            raise
            
    def load_backtest_result(self, filename: str) -> Optional[BacktestResult]:
        """Load backtest result from files"""
        result_path = self.results_dir / f"{filename}.json"
        
        if not result_path.exists():
            logger.warning(f"Backtest result file not found: {result_path}")
            return None
            
        try:
            with open(result_path, 'r') as f:
                data = f.read()
                
            result = BacktestResult.parse_raw(data)
            logger.info(f"Loaded backtest result from {result_path}")
            return result
            
        except Exception as e:
            logger.error(f"Failed to load backtest result: {e}")
            return None
            
    def get_available_data(self) -> Dict[str, List[str]]:
        """Get list of available data files"""
        available = {
            'raw': [],
            'processed': [],
            'results': []
        }
        
        try:
            # Raw data files
            for file_path in self.raw_dir.glob("*.parquet"):
                available['raw'].append(file_path.stem)
                
            # Processed data files
            for file_path in self.processed_dir.glob("*.parquet"):
                available['processed'].append(file_path.stem)
                
            # Result files
            for file_path in self.results_dir.glob("*.json"):
                available['results'].append(file_path.stem)
                
        except Exception as e:
            logger.error(f"Failed to get available data: {e}")
            
        return available
        
    def cleanup_old_files(self, days_old: int = 30) -> None:
        """Remove old data files"""
        import time
        
        cutoff_time = time.time() - (days_old * 24 * 60 * 60)
        removed_count = 0
        
        try:
            for directory in [self.raw_dir, self.processed_dir, self.results_dir]:
                for file_path in directory.glob("*"):
                    if file_path.stat().st_mtime < cutoff_time:
                        file_path.unlink()
                        removed_count += 1
                        
            logger.info(f"Cleaned up {removed_count} old files")
            
        except Exception as e:
            logger.error(f"Failed to cleanup old files: {e}")
            
    def export_to_csv(self, symbol: str, timeframe: str, processed: bool = False) -> Optional[Path]:
        """Export candle data to CSV format"""
        file_path = self._get_candle_path(symbol, timeframe, processed)
        
        if not file_path.exists():
            logger.warning(f"No data file found: {file_path}")
            return None
            
        try:
            df = pl.read_parquet(file_path)
            csv_path = file_path.with_suffix('.csv')
            df.write_csv(csv_path)
            
            logger.info(f"Exported {symbol} {timeframe} data to {csv_path}")
            return csv_path
            
        except Exception as e:
            logger.error(f"Failed to export to CSV: {e}")
            return None
