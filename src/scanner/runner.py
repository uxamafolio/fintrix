"""Async multi-symbol, multi-timeframe scanner"""

import asyncio
import logging
from datetime import datetime, timezone, timedelta
from typing import List, Dict, Optional, Set, Any
import json
from pathlib import Path

from src.config.settings import Settings
from src.adapters.ccxt_client import CCXTClient
from src.adapters.gold_provider import TwelveDataProvider
from src.data.store import DataStore
from src.data.resample import resample_candles
from src.strategy.composite import CompositeStrategy
from src.strategy.params import get_default_params
from src.scanner.dedup import SignalDeduplicator
from src.scanner.risk import RiskManager
from src.alerts.telegram import TelegramBot

logger = logging.getLogger(__name__)


class AsyncScanner:
    """Async multi-symbol, multi-timeframe signal scanner"""
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self.data_store = DataStore(settings.data_dir)
        self.deduplicator = SignalDeduplicator(settings)
        self.risk_manager = RiskManager(settings)
        
        # Initialize providers
        self.ccxt_client: Optional[CCXTClient] = None
        self.gold_provider: Optional[TwelveDataProvider] = None
        self.telegram_bot: Optional[TelegramBot] = None
        
        # Scanner state
        self.symbols = settings.scanner_symbols
        self.timeframes = settings.scanner_timeframes
        self.running = False
        self.scan_count = 0
        
        # Load symbol-specific parameters
        self.symbol_params = self._load_symbol_params()
        
    async def __aenter__(self):
        await self.start()
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.stop()
        
    async def start(self) -> None:
        """Initialize all connections"""
        try:
            # Initialize CCXT client
            self.ccxt_client = CCXTClient(self.settings)
            await self.ccxt_client.connect()
            
            # Initialize gold provider
            self.gold_provider = TwelveDataProvider(self.settings)
            await self.gold_provider.connect()
            
            # Initialize Telegram bot
            if self.settings.telegram_bot_token and self.settings.telegram_chat_id:
                self.telegram_bot = TelegramBot(self.settings)
                await self.telegram_bot.start()
                
            logger.info("Scanner initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize scanner: {e}")
            raise
            
    async def stop(self) -> None:
        """Clean up connections"""
        self.running = False
        
        if self.ccxt_client:
            await self.ccxt_client.close()
            
        if self.gold_provider:
            await self.gold_provider.close()
            
        if self.telegram_bot:
            await self.telegram_bot.stop()
            
        logger.info("Scanner stopped")
        
    def _load_symbol_params(self) -> Dict[str, Dict[str, Any]]:
        """Load symbol-specific parameters from config"""
        params = {}
        
        # Load from config file if exists
        config_path = Path(self.settings.config_file)
        if config_path.exists():
            try:
                with open(config_path, 'r') as f:
                    config_data = json.load(f)
                    
                if 'symbol_params' in config_data:
                    params = config_data['symbol_params']
                    
            except Exception as e:
                logger.warning(f"Failed to load symbol params from config: {e}")
                
        # Set defaults for missing symbols
        for symbol in self.symbols:
            if symbol not in params:
                params[symbol] = {}
                
        return params
        
    async def run_single_scan(self) -> List[Any]:
        """Run a single scan across all symbols and timeframes"""
        if not self.ccxt_client or not self.gold_provider:
            raise RuntimeError("Scanner not initialized")
            
        self.scan_count += 1
        scan_start = datetime.now(timezone.utc)
        
        logger.info(f"Starting scan #{self.scan_count} with {len(self.symbols)} symbols, {len(self.timeframes)} timeframes")
        
        # Create scanning tasks
        tasks = []
        
        for symbol in self.symbols:
            for timeframe in self.timeframes:
                task = asyncio.create_task(
                    self._scan_symbol_timeframe(symbol, timeframe),
                    name=f"scan_{symbol}_{timeframe}"
                )
                tasks.append(task)
                
        # Execute all tasks concurrently
        try:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Process results
            signals = []
            errors = []
            
            for i, result in enumerate(results):
                task_name = tasks[i].get_name()
                
                if isinstance(result, Exception):
                    errors.append(f"{task_name}: {result}")
                    logger.error(f"Task {task_name} failed: {result}")
                elif result:
                    signals.append(result)
                    
            # Send signals via Telegram
            if signals and self.telegram_bot:
                await self._send_signals(signals)
                
            scan_duration = (datetime.now(timezone.utc) - scan_start).total_seconds()
            logger.info(f"Scan #{self.scan_count} completed in {scan_duration:.2f}s: {len(signals)} signals, {len(errors)} errors")
            
            return signals
            
        except Exception as e:
            logger.error(f"Scan failed: {e}")
            return []
            
    async def _scan_symbol_timeframe(self, symbol: str, timeframe: str) -> Optional[Any]:
        """Scan specific symbol and timeframe for signals"""
        try:
            # Get strategy parameters for this symbol/timeframe
            strategy_params = self._get_strategy_params(symbol, timeframe)
            strategy = CompositeStrategy(strategy_params)
            
            # Fetch recent data
            candles = await self._fetch_candles(symbol, timeframe)
            
            if not candles or len(candles) < strategy_params.min_data_points:
                logger.warning(f"Insufficient data for {symbol} {timeframe}: {len(candles) if candles else 0}")
                return None
                
            # Generate signal
            signal = strategy.generate_signal(candles)
            
            if not signal:
                return None
                
            # Validate signal quality
            if not strategy.validate_signal_quality(signal, candles):
                logger.debug(f"Signal quality check failed for {symbol} {timeframe}")
                return None
                
            # Check deduplication
            if self.deduplicator.is_duplicate(signal):
                logger.debug(f"Duplicate signal filtered for {symbol} {timeframe}")
                return None
                
            # Check risk limits
            if not self.risk_manager.check_signal_risk(signal):
                logger.debug(f"Risk check failed for {symbol} {timeframe}")
                return None
                
            # Record signal
            self.deduplicator.record_signal(signal)
            
            logger.info(f"New signal: {signal.symbol} {signal.timeframe} {signal.direction.value}")
            return signal
            
        except Exception as e:
            logger.error(f"Error scanning {symbol} {timeframe}: {e}")
            return None
            
    async def _fetch_candles(self, symbol: str, timeframe: str, limit: int = 500) -> List[Any]:
        """Fetch candle data for symbol and timeframe"""
        try:
            # Determine which provider to use
            if symbol == 'XAUUSD':
                # Use Twelve Data for gold
                candles = await self.gold_provider.fetch_ohlcv(symbol, timeframe, limit)
            else:
                # Use CCXT for crypto
                candles = await self.ccxt_client.fetch_ohlcv(symbol, timeframe, limit)
                
            if not candles:
                return []
                
            # Store raw data
            self.data_store.save_candles(candles, processed=False, append=True)
            
            # Resample if needed (for higher timeframes)
            if timeframe != '1m':
                try:
                    # Get 1m data for resampling
                    base_candles = await self._fetch_candles(symbol, '1m', limit * 5)
                    if base_candles:
                        candles = resample_candles(base_candles, timeframe)
                        
                        # Store processed data
                        self.data_store.save_candles(candles, processed=True, append=True)
                        
                except Exception as e:
                    logger.warning(f"Resampling failed for {symbol} {timeframe}: {e}")
                    # Fall back to direct data
                    
            return candles
            
        except Exception as e:
            logger.error(f"Failed to fetch candles for {symbol} {timeframe}: {e}")
            return []
            
    def _get_strategy_params(self, symbol: str, timeframe: str):
        """Get strategy parameters for symbol and timeframe"""
        # Start with default parameters
        params = get_default_params('conservative', symbol, timeframe)
        
        # Apply symbol-specific overrides
        if symbol in self.symbol_params:
            symbol_overrides = self.symbol_params[symbol]
            
            # Apply timeframe-specific overrides within symbol
            if timeframe in symbol_overrides:
                tf_overrides = symbol_overrides[timeframe]
                for key, value in tf_overrides.items():
                    if hasattr(params, key):
                        setattr(params, key, value)
            else:
                # Apply general symbol overrides
                for key, value in symbol_overrides.items():
                    if hasattr(params, key) and not isinstance(value, dict):
                        setattr(params, key, value)
                        
        return params
        
    async def _send_signals(self, signals: List[Any]) -> None:
        """Send signals via Telegram"""
        if not self.telegram_bot:
            return
            
        try:
            for signal in signals:
                await self.telegram_bot.send_signal_alert(signal)
                
                # Small delay between messages to avoid rate limits
                await asyncio.sleep(0.5)
                
        except Exception as e:
            logger.error(f"Failed to send signals: {e}")
            
    async def run_continuous(self, sleep_interval: int = 300) -> None:
        """Run continuous scanning with specified interval"""
        self.running = True
        
        logger.info(f"Starting continuous scanning with {sleep_interval}s interval")
        
        while self.running:
            try:
                # Run scan
                await self.run_single_scan()
                
                # Sleep until next scan
                if self.running:
                    await asyncio.sleep(sleep_interval)
                    
            except KeyboardInterrupt:
                logger.info("Scanning interrupted by user")
                break
            except Exception as e:
                logger.error(f"Error in continuous scanning: {e}")
                
                # Wait before retrying
                if self.running:
                    await asyncio.sleep(min(sleep_interval, 60))
                    
        logger.info("Continuous scanning stopped")
        
    async def run_scheduled(self, schedule: Dict[str, Any]) -> None:
        """Run scanning on a schedule"""
        # This is a placeholder for cron-like scheduling
        # In a full implementation, you would use a library like APScheduler
        
        logger.info("Scheduled scanning not yet implemented")
        await self.run_continuous(schedule.get('interval', 300))
        
    def get_status(self) -> Dict[str, Any]:
        """Get scanner status information"""
        return {
            'running': self.running,
            'scan_count': self.scan_count,
            'symbols': self.symbols,
            'timeframes': self.timeframes,
            'connections': {
                'ccxt': self.ccxt_client is not None,
                'gold_provider': self.gold_provider is not None,
                'telegram': self.telegram_bot is not None
            },
            'dedup_stats': self.deduplicator.get_stats(),
            'risk_stats': self.risk_manager.get_stats()
        }
        
    async def test_connections(self) -> Dict[str, bool]:
        """Test all connections"""
        results = {}
        
        # Test CCXT
        try:
            if self.ccxt_client:
                ticker = await self.ccxt_client.get_ticker('BTCUSDT')
                results['ccxt'] = ticker is not None
            else:
                results['ccxt'] = False
        except Exception as e:
            logger.error(f"CCXT test failed: {e}")
            results['ccxt'] = False
            
        # Test Gold provider
        try:
            if self.gold_provider:
                price = await self.gold_provider.get_latest_price('XAUUSD')
                results['gold'] = price is not None
            else:
                results['gold'] = False
        except Exception as e:
            logger.error(f"Gold provider test failed: {e}")
            results['gold'] = False
            
        # Test Telegram
        try:
            if self.telegram_bot:
                success = await self.telegram_bot.test_connection()
                results['telegram'] = success
            else:
                results['telegram'] = False
        except Exception as e:
            logger.error(f"Telegram test failed: {e}")
            results['telegram'] = False
            
        return results
        
    def add_symbol(self, symbol: str) -> None:
        """Add symbol to scanning list"""
        if symbol not in self.symbols:
            self.symbols.append(symbol)
            logger.info(f"Added symbol {symbol} to scanner")
            
    def remove_symbol(self, symbol: str) -> None:
        """Remove symbol from scanning list"""
        if symbol in self.symbols:
            self.symbols.remove(symbol)
            logger.info(f"Removed symbol {symbol} from scanner")
            
    def add_timeframe(self, timeframe: str) -> None:
        """Add timeframe to scanning list"""
        if timeframe not in self.timeframes:
            self.timeframes.append(timeframe)
            logger.info(f"Added timeframe {timeframe} to scanner")
            
    def remove_timeframe(self, timeframe: str) -> None:
        """Remove timeframe from scanning list"""
        if timeframe in self.timeframes:
            self.timeframes.remove(timeframe)
            logger.info(f"Removed timeframe {timeframe} from scanner")

