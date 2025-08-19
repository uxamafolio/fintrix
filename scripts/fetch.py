#!/usr/bin/env python3
"""Data fetching script for market data collection"""

import asyncio
import logging
import argparse
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.settings import get_settings
from src.adapters.ccxt_client import CCXTClient
from src.adapters.gold_provider import TwelveDataProvider
from src.data.store import DataStore
from src.data.resample import resample_candles

logger = logging.getLogger(__name__)


async def fetch_crypto_data(
    symbol: str,
    timeframe: str,
    limit: int,
    resample_to: list = None
) -> bool:
    """Fetch cryptocurrency data via CCXT"""
    settings = get_settings()
    
    try:
        async with CCXTClient(settings) as client:
            logger.info(f"Fetching {symbol} {timeframe} data (limit: {limit})")
            
            # Fetch OHLCV data
            candles = await client.fetch_ohlcv(symbol, timeframe, limit)
            
            if not candles:
                logger.error(f"No data received for {symbol} {timeframe}")
                return False
                
            logger.info(f"Fetched {len(candles)} candles for {symbol} {timeframe}")
            
            # Store raw data
            data_store = DataStore(settings.data_dir)
            data_store.save_candles(candles, processed=False)
            
            # Resample to higher timeframes if requested
            if resample_to:
                for target_tf in resample_to:
                    try:
                        if target_tf != timeframe:
                            resampled = resample_candles(candles, target_tf)
                            if resampled:
                                data_store.save_candles(resampled, processed=True)
                                logger.info(f"Resampled to {len(resampled)} {target_tf} candles")
                    except Exception as e:
                        logger.error(f"Failed to resample to {target_tf}: {e}")
                        
            return True
            
    except Exception as e:
        logger.error(f"Failed to fetch crypto data: {e}")
        return False


async def fetch_gold_data(
    symbol: str,
    timeframe: str,
    limit: int,
    resample_to: list = None
) -> bool:
    """Fetch gold data via Twelve Data"""
    settings = get_settings()
    
    try:
        async with TwelveDataProvider(settings) as provider:
            logger.info(f"Fetching {symbol} {timeframe} data (limit: {limit})")
            
            # Fetch OHLCV data
            candles = await provider.fetch_ohlcv(symbol, timeframe, limit)
            
            if not candles:
                logger.error(f"No data received for {symbol} {timeframe}")
                return False
                
            logger.info(f"Fetched {len(candles)} candles for {symbol} {timeframe}")
            
            # Store raw data
            data_store = DataStore(settings.data_dir)
            data_store.save_candles(candles, processed=False)
            
            # Resample to higher timeframes if requested
            if resample_to:
                for target_tf in resample_to:
                    try:
                        if target_tf != timeframe:
                            resampled = resample_candles(candles, target_tf)
                            if resampled:
                                data_store.save_candles(resampled, processed=True)
                                logger.info(f"Resampled to {len(resampled)} {target_tf} candles")
                    except Exception as e:
                        logger.error(f"Failed to resample to {target_tf}: {e}")
                        
            return True
            
    except Exception as e:
        logger.error(f"Failed to fetch gold data: {e}")
        return False


async def fetch_multiple_symbols(
    symbols: list,
    timeframe: str,
    limit: int,
    resample_to: list = None
) -> dict:
    """Fetch data for multiple symbols concurrently"""
    results = {}
    
    # Create tasks for all symbols
    tasks = []
    for symbol in symbols:
        if symbol == 'XAUUSD':
            task = fetch_gold_data(symbol, timeframe, limit, resample_to)
        else:
            task = fetch_crypto_data(symbol, timeframe, limit, resample_to)
        tasks.append((symbol, task))
        
    # Execute tasks with some concurrency control
    semaphore = asyncio.Semaphore(5)  # Limit concurrent requests
    
    async def fetch_with_semaphore(symbol, task):
        async with semaphore:
            return symbol, await task
            
    # Run all tasks
    concurrent_tasks = [fetch_with_semaphore(symbol, task) for symbol, task in tasks]
    task_results = await asyncio.gather(*concurrent_tasks, return_exceptions=True)
    
    # Process results
    for result in task_results:
        if isinstance(result, Exception):
            logger.error(f"Task failed: {result}")
        else:
            symbol, success = result
            results[symbol] = success
            
    return results


def main():
    parser = argparse.ArgumentParser(description="Fetch market data for Fintrix AI")
    
    parser.add_argument("--symbol", type=str, help="Symbol to fetch (e.g., BTCUSDT, XAUUSD)")
    parser.add_argument("--symbols", type=str, help="Comma-separated list of symbols")
    parser.add_argument("--tf", "--timeframe", type=str, default="1m", 
                       help="Timeframe (1m, 5m, 15m, 30m, 1h, 4h, 1d)")
    parser.add_argument("--limit", type=int, default=1000, 
                       help="Number of candles to fetch")
    parser.add_argument("--resample", type=str, 
                       help="Comma-separated list of timeframes to resample to")
    parser.add_argument("--all", action="store_true",
                       help="Fetch all configured symbols")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Verbose logging")
    
    args = parser.parse_args()
    
    # Setup logging
    if args.verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)
        
    # Determine symbols to fetch
    symbols = []
    
    if args.all:
        settings = get_settings()
        symbols = settings.scanner_symbols
    elif args.symbols:
        symbols = [s.strip() for s in args.symbols.split(',')]
    elif args.symbol:
        symbols = [args.symbol]
    else:
        parser.error("Must specify --symbol, --symbols, or --all")
        
    # Parse resample timeframes
    resample_to = None
    if args.resample:
        resample_to = [tf.strip() for tf in args.resample.split(',')]
        
    logger.info(f"Fetching data for symbols: {symbols}")
    logger.info(f"Timeframe: {args.tf}, Limit: {args.limit}")
    if resample_to:
        logger.info(f"Will resample to: {resample_to}")
        
    # Run fetching
    try:
        if len(symbols) == 1:
            # Single symbol
            symbol = symbols[0]
            if symbol == 'XAUUSD':
                success = asyncio.run(fetch_gold_data(symbol, args.tf, args.limit, resample_to))
            else:
                success = asyncio.run(fetch_crypto_data(symbol, args.tf, args.limit, resample_to))
                
            if success:
                logger.info(f"✅ Successfully fetched data for {symbol}")
                sys.exit(0)
            else:
                logger.error(f"❌ Failed to fetch data for {symbol}")
                sys.exit(1)
        else:
            # Multiple symbols
            results = asyncio.run(fetch_multiple_symbols(symbols, args.tf, args.limit, resample_to))
            
            # Report results
            successful = sum(1 for success in results.values() if success)
            total = len(results)
            
            logger.info(f"Fetch completed: {successful}/{total} successful")
            
            for symbol, success in results.items():
                status = "✅" if success else "❌"
                logger.info(f"{status} {symbol}")
                
            if successful == total:
                sys.exit(0)
            else:
                sys.exit(1)
                
    except KeyboardInterrupt:
        logger.info("Fetch interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Fetch failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
