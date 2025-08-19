"""Real-time Market Data Monitor with Advanced Signal Generation"""
import asyncio
import logging
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import numpy as np

from src.adapters.market_data import BinanceWebSocketMarketData
from src.alerts.telegram import TelegramBot
from src.config.settings import Settings
from src.data.schema import Signal, Direction, TakeProfitLevel
from src.indicators.ema import (
    calculate_ema, 
    ema_crossover_signals, 
    ema_trend_direction
)
from src.indicators.rsi import (
    calculate_rsi, 
    rsi_overbought_oversold, 
    rsi_divergence_signals
)
from src.indicators.atr import (
    calculate_atr, 
    atr_volatility_regime, 
    atr_stop_loss_levels
)
from src.data.schema import Candle

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,  # Change to DEBUG for more detailed logs
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    filename='market_data_monitor.log',
    filemode='w'  # Overwrite log file on each run
)
logger = logging.getLogger(__name__)

# Add console handler for immediate visibility
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

def safe_float_convert(value) -> Optional[float]:
    """
    Safely convert value to float

    Args:
        value (Any): Value to convert
    
    Returns:
        Optional[float]: Converted float or None
    """
    if value is None:
        return None
    
    try:
        # Explicitly handle different types
        if isinstance(value, float):
            return value
        elif isinstance(value, int):
            return float(value)
        elif isinstance(value, str):
            # Remove any non-numeric characters
            import re
            cleaned_value = re.sub(r'[^\d.-]', '', value)
            return float(cleaned_value) if cleaned_value else None
        
        # Attempt to convert to float as a last resort
        return float(value)
    except (TypeError, ValueError):
        return None

def create_mock_candle(price: float, timestamp: Optional[datetime] = None) -> Candle:
    """
    Create a mock Candle object with default values
    
    Args:
        price (float): Price to use for candle
        timestamp (Optional[datetime]): Timestamp for the candle
    
    Returns:
        Candle: Mock candle object
    """
    now = timestamp or datetime.now()
    safe_price = float(price)
    return Candle(
        symbol='MOCK',
        timeframe='1m',
        timestamp=now,
        open=safe_price,
        high=safe_price * 1.01,
        low=safe_price * 0.99,
        close=safe_price,
        volume=1000.0
    )

class MultiTimeframeAnalyzer:
    """
    Advanced multi-timeframe analysis for trading signals
    
    Supports analyzing price action and indicators across multiple timeframes
    to provide more robust signal generation
    """
    
    def __init__(
        self, 
        symbol: str, 
        timeframes: List[str] = ['1m', '15m', '1h'],
        ema_fast_periods: Optional[Dict[str, int]] = None,
        ema_slow_periods: Optional[Dict[str, int]] = None,
        rsi_periods: Optional[Dict[str, int]] = None
    ):
        """
        Initialize multi-timeframe analyzer
        
        Args:
            symbol (str): Trading symbol
            timeframes (List[str]): Timeframes to analyze
            ema_fast_periods (Optional[Dict[str, int]]): Fast EMA periods per timeframe
            ema_slow_periods (Optional[Dict[str, int]]): Slow EMA periods per timeframe
            rsi_periods (Optional[Dict[str, int]]): RSI periods per timeframe
        """
        self.symbol = symbol
        self.timeframes = timeframes
        
        # Default indicator periods if not provided
        self.ema_fast_periods = ema_fast_periods or {
            '1m': 10, 
            '15m': 20, 
            '1h': 30
        }
        self.ema_slow_periods = ema_slow_periods or {
            '1m': 20, 
            '15m': 50, 
            '1h': 60
        }
        self.rsi_periods = rsi_periods or {
            '1m': 14, 
            '15m': 21, 
            '1h': 28
        }
        
        # Price and indicator storage
        self.price_history: Dict[str, List[float]] = {tf: [] for tf in timeframes}
        self.ema_fast_values: Dict[str, List[Optional[float]]] = {tf: [] for tf in timeframes}
        self.ema_slow_values: Dict[str, List[Optional[float]]] = {tf: [] for tf in timeframes}
        self.rsi_values: Dict[str, List[Optional[float]]] = {tf: [] for tf in timeframes}
        self.atr_values: Dict[str, List[Optional[float]]] = {tf: [] for tf in timeframes}
        
        # Dynamic thresholds per timeframe
        self.dynamic_rsi_overbought: Dict[str, float] = {tf: 70.0 for tf in timeframes}
        self.dynamic_rsi_oversold: Dict[str, float] = {tf: 30.0 for tf in timeframes}

    def _safe_float(self, value) -> Optional[float]:
        """
        Safely convert value to float
        
        Args:
            value (Any): Value to convert
        
        Returns:
            Optional[float]: Converted float or None
        """
        try:
            return float(value) if value is not None else None
        except (TypeError, ValueError):
            return None
    
    def _safe_div(self, a: Optional[float], b: Optional[float]) -> Optional[float]:
        """
        Safely divide two optional floats
        
        Args:
            a (Optional[float]): Numerator
            b (Optional[float]): Denominator
        
        Returns:
            Optional[float]: Division result or None
        """
        if a is None or b is None or b == 0:
            return None
        return a / b
    
    def _safe_subtract(self, a: Optional[float], b: Optional[float]) -> Optional[float]:
        """
        Safely subtract two optional floats
        
        Args:
            a (Optional[float]): First value
            b (Optional[float]): Value to subtract
        
        Returns:
            Optional[float]: Subtraction result or None
        """
        if a is None or b is None:
            return None
        return a - b
    
    def _safe_compare(self, a: Optional[float], b: Optional[float], op: str) -> bool:
        """
        Safely compare two optional floats
        
        Args:
            a (Optional[float]): First value
            b (Optional[float]): Second value
            op (str): Comparison operator ('>', '<', '>=', '<=')
        
        Returns:
            bool: Comparison result
        """
        if a is None or b is None:
            return False
        
        if op == '>':
            return a > b
        elif op == '<':
            return a < b
        elif op == '>=':
            return a >= b
        elif op == '<=':
            return a <= b
        
        return False
    
    def update_price(self, price: float, timeframe: str = '1m'):
        """
        Update price history and indicators for a specific timeframe
        
        Args:
            price (float): Current price
            timeframe (str): Timeframe of the price update
        """
        if timeframe not in self.timeframes:
            logger.warning(f"Unsupported timeframe: {timeframe}")
            return
        
        # Add new price
        self.price_history[timeframe].append(price)
        
        # Limit price history to 200 candles
        if len(self.price_history[timeframe]) > 200:
            self.price_history[timeframe] = self.price_history[timeframe][-200:]
        
        # Filter out None values and convert to float
        valid_prices = []
        for p in self.price_history[timeframe]:
            converted_price = safe_float_convert(p)
            if converted_price is not None:
                valid_prices.append(converted_price)
        
        # Create mock candles only for valid prices
        mock_candles = []
        from datetime import timezone  # Fix: ensure timezone is imported

        for p in valid_prices:
            try:
                mock_candle = create_mock_candle(p, timestamp=datetime.now(timezone.utc))
                mock_candles.append(mock_candle)
            except (TypeError, ValueError):
                continue
        # Recalculate indicators for this timeframe
        self.ema_fast_values[timeframe] = calculate_ema(
            mock_candles, 
            period=self.ema_fast_periods[timeframe]
        )
        self.ema_slow_values[timeframe] = calculate_ema(
            mock_candles, 
            period=self.ema_slow_periods[timeframe]
        )
        self.rsi_values[timeframe] = calculate_rsi(
            mock_candles, 
            period=self.rsi_periods[timeframe]
        )
        self.atr_values[timeframe] = calculate_atr(
            mock_candles, 
            period=14  # Fixed ATR period
        )
        
        # Update dynamic thresholds
        self._update_dynamic_thresholds(timeframe)
    
    def _update_dynamic_thresholds(self, timeframe: str):
        """
        Dynamically adjust RSI thresholds for a specific timeframe
        
        Args:
            timeframe (str): Timeframe to update
        """
        rsi_values = self.rsi_values[timeframe]
        
        if len(rsi_values) > 20:
            recent_rsi = rsi_values[-20:]
            rsi_mean = sum(r for r in recent_rsi if r is not None) / len([r for r in recent_rsi if r is not None])
            
            # Adaptive RSI thresholds
            self.dynamic_rsi_overbought[timeframe] = min(85.0, max(70.0, rsi_mean + 15))
            self.dynamic_rsi_oversold[timeframe] = max(15.0, min(30.0, rsi_mean - 15))
    
    def generate_signal(self) -> Optional[Signal]:
        """
        Generate trading signal using multi-timeframe analysis
        
        Returns:
            Optional[Signal]: Trading signal or None
        """
        # Signals will be generated based on 1m timeframe
        timeframe = '1m'
        
        # Ensure we have sufficient data across timeframes
        if not all(
            len(self.price_history[tf]) >= max(
                self.ema_fast_periods[tf], 
                self.ema_slow_periods[tf], 
                self.rsi_periods[tf]
            ) for tf in self.timeframes
        ):
            logger.debug(f"{self.symbol}: Insufficient data across timeframes")
            return None
        
        # Get latest prices and indicators for 1m timeframe
        current_price = self.price_history[timeframe][-1]
        last_ema_fast = self.ema_fast_values[timeframe][-1]
        last_ema_slow = self.ema_slow_values[timeframe][-1]
        last_rsi = self.rsi_values[timeframe][-1]
        last_atr = self.atr_values[timeframe][-1]
        
        # Check for None values
        if any(val is None for val in [last_ema_fast, last_ema_slow, last_rsi, last_atr]):
            logger.debug(f"{self.symbol}: Indicator values are None")
            return None
        
        # Multi-timeframe confirmation
        confirmations = {
            '1m': False,
            '15m': False,
            '1h': False
        }
        
        # Analyze each timeframe
        for tf in ['15m', '1h']:
            # Skip if insufficient data
            if len(self.rsi_values[tf]) < 20:
                continue
            
            # EMA Crossover
            ema_crossovers = ema_crossover_signals(
                self.ema_fast_values[tf][-20:], 
                self.ema_slow_values[tf][-20:]
            )
            last_crossover = ema_crossovers[-1]
            
            # RSI Conditions
            rsi_conditions = rsi_overbought_oversold(
                self.rsi_values[tf][-20:], 
                overbought_level=self.dynamic_rsi_overbought[tf], 
                oversold_level=self.dynamic_rsi_oversold[tf]
            )
            last_rsi_condition = rsi_conditions[-1]
            
            # More flexible confirmation logic
            confirmations[tf] = (
                (last_crossover == 'bullish' and last_rsi_condition == 'oversold') or
                (last_crossover == 'bearish' and last_rsi_condition == 'overbought') or
                # Add more flexible conditions
                (abs(self._safe_div(
                    self._safe_subtract(last_ema_fast, last_ema_slow), 
                    last_ema_slow
                ) or 0) > 0.001)  # Small but significant EMA difference
            )
        
        # Determine signal direction and type
        signal_type = None
        
        # Long Signal Conditions (More Sensitive)
        if ((confirmations['1m'] and confirmations['15m']) or  # At least two timeframes confirm
            (confirmations['1m'] and confirmations['1h']) or
            (confirmations['15m'] and confirmations['1h'])) and (
            self._safe_compare(last_ema_fast, last_ema_slow, '>') and 
            self._safe_compare(last_rsi, self.dynamic_rsi_oversold[timeframe], '<=') and
            # Additional momentum indicator
            (self._safe_div(
                self._safe_subtract(last_ema_fast, last_ema_slow), 
                last_ema_slow
            ) or 0) > 0.002  # Stronger momentum requirement
        ):
            signal_type = Direction.LONG
        
        # Short Signal Conditions (More Sensitive)
        elif ((confirmations['1m'] and confirmations['15m']) or  # At least two timeframes confirm
              (confirmations['1m'] and confirmations['1h']) or
              (confirmations['15m'] and confirmations['1h'])) and (
            self._safe_compare(last_ema_fast, last_ema_slow, '<') and 
            self._safe_compare(last_rsi, self.dynamic_rsi_overbought[timeframe], '>=') and
            # Additional momentum indicator
            (self._safe_div(
                self._safe_subtract(last_ema_slow, last_ema_fast), 
                last_ema_fast
            ) or 0) > 0.002  # Stronger momentum requirement
        ):
            signal_type = Direction.SHORT
        
        # Generate Signal if Conditions Met
        if signal_type:
            # ATR-based Stop Loss
            stop_loss = (
                current_price - (2 * (last_atr or 1.0)) if signal_type == Direction.LONG 
                else current_price + (2 * (last_atr or 1.0))
            )
            
            # Take Profit Levels
            take_profits = (
                [
                    TakeProfitLevel(price=current_price * 1.02, quantity_pct=0.5),
                    TakeProfitLevel(price=current_price * 1.04, quantity_pct=0.5)
                ] if signal_type == Direction.LONG
                else [
                    TakeProfitLevel(price=current_price * 0.98, quantity_pct=0.5),
                    TakeProfitLevel(price=current_price * 0.96, quantity_pct=0.5)
                ]
            )
            
            logger.info(f"{self.symbol} {signal_type.value} Signal Generated (Multi-Timeframe): "
                        f"Entry: {current_price}, "
                        f"Stop Loss: {stop_loss}, "
                        f"TP1: {take_profits[0].price}, "
                        f"TP2: {take_profits[1].price}")
            
            return Signal(
                symbol=self.symbol,
                direction=signal_type,
                entry_price=current_price,
                stop_loss=stop_loss,
                take_profits=take_profits,
                timeframe=timeframe,
                bar_open_time=datetime.utcnow(),
                timestamp=datetime.utcnow(),
                confidence=0.85,  # Higher confidence due to multi-timeframe confirmation
                risk_reward_ratio=2.0,
                strategy_params={
                    'timeframes': self.timeframes,
                    'confirmations': confirmations,
                    'ema_fast_periods': self.ema_fast_periods,
                    'ema_slow_periods': self.ema_slow_periods,
                    'rsi_periods': self.rsi_periods,
                    'dynamic_rsi_overbought': self.dynamic_rsi_overbought,
                    'dynamic_rsi_oversold': self.dynamic_rsi_oversold
                }
            )
        
        logger.debug(f"{self.symbol}: No multi-timeframe signal generated")
        return None

class AdvancedSignalGenerator:
    """Advanced trading signal generator using multi-timeframe analysis"""
    
    def __init__(
        self, 
        symbol: str,
        timeframes: List[str] = ['1m', '15m', '1h']
    ):
        """
        Initialize signal generator
        
        Args:
            symbol (str): Trading symbol
            timeframes (List[str]): Timeframes to analyze
        """
        self.symbol = symbol
        self.multi_timeframe_analyzer = MultiTimeframeAnalyzer(symbol, timeframes)
        
        # Signal tracking
        self.last_signal_direction: Optional[str] = None
        self.signal_cooldown: int = 0
        
    def update_price(self, price: float, timeframe: str = '1m'):
        """
        Update price history and indicators
        
        Args:
            price (float): Current price
            timeframe (str): Timeframe of the price update
        """
        # Update multi-timeframe analyzer
        self.multi_timeframe_analyzer.update_price(price, timeframe)
        
        # Decrement signal cooldown
        if self.signal_cooldown > 0:
            self.signal_cooldown -= 1
        
    def generate_signal(self) -> Optional[Signal]:
        """
        Generate trading signal
        
        Returns:
            Optional[Signal]: Trading signal or None
        """
        # Respect signal cooldown
        if self.signal_cooldown > 0:
            logger.debug(f"{self.symbol}: Signal on cooldown. Remaining: {self.signal_cooldown}")
            return None
        
        # Generate signal using multi-timeframe analysis
        signal = self.multi_timeframe_analyzer.generate_signal()
        
        # Set signal cooldown if signal generated
        if signal:
            self.signal_cooldown = 10  # 10 ticks/candles cooldown
        
        return signal

class SymbolSelector:
    """
    Dynamic symbol selector based on volume and volatility
    
    Manages a pool of trading symbols and selects the most promising 
    ones for trading based on real-time metrics
    """
    
    def __init__(
        self, 
        all_symbols: List[str], 
        max_symbols: int = 5,
        volatility_window: int = 20,
        volume_window: int = 20,
        min_volume_threshold: float = 1_000_000,  # Minimum 24h volume
        max_volatility_threshold: float = 0.05,   # 5% max volatility
        min_volatility_threshold: float = 0.01    # 1% min volatility
    ):
        """
        Initialize symbol selector
        
        Args:
            all_symbols (List[str]): All available trading symbols
            max_symbols (int): Maximum number of symbols to trade
            volatility_window (int): Number of periods to calculate volatility
            volume_window (int): Number of periods to calculate volume
            min_volume_threshold (float): Minimum 24h trading volume
            max_volatility_threshold (float): Maximum acceptable volatility
            min_volatility_threshold (float): Minimum acceptable volatility
        """
        self.all_symbols = all_symbols
        self.max_symbols = max_symbols
        
        # Tracking dictionaries
        self.symbol_prices: Dict[str, List[float]] = {sym: [] for sym in all_symbols}
        self.symbol_volumes: Dict[str, List[float]] = {sym: [] for sym in all_symbols}
        
        # Configuration parameters
        self.volatility_window = volatility_window
        self.volume_window = volume_window
        self.min_volume_threshold = min_volume_threshold
        self.max_volatility_threshold = max_volatility_threshold
        self.min_volatility_threshold = min_volatility_threshold
        
        # Metrics storage
        self.symbol_volatilities: Dict[str, float] = {}
        self.symbol_avg_volumes: Dict[str, float] = {}
        
        # Logging
        self.logger = logging.getLogger(__name__)
    
    def update_symbol_data(self, symbol: str, price: float, volume: float):
        """
        Update price and volume data for a symbol
        
        Args:
            symbol (str): Trading symbol
            price (float): Current price
            volume (float): Trading volume
        """
        # Maintain fixed-length lists
        if len(self.symbol_prices[symbol]) >= self.volatility_window:
            self.symbol_prices[symbol].pop(0)
        self.symbol_prices[symbol].append(price)
        
        if len(self.symbol_volumes[symbol]) >= self.volume_window:
            self.symbol_volumes[symbol].pop(0)
        self.symbol_volumes[symbol].append(volume)
    
    def _calculate_volatility(self, prices: List[float]) -> float:
        """
        Calculate price volatility using standard deviation
        
        Args:
            prices (List[float]): Price history
        
        Returns:
            float: Volatility measure
        """
        if len(prices) < 2:
            return 0.0
        
        returns = [
            (prices[i] - prices[i-1]) / prices[i-1] 
            for i in range(1, len(prices))
        ]

        # np.std returns a numpy floating type, so cast to float for type safety
        return float(np.std(returns)) if returns else 0.0

    def _calculate_avg_volume(self, volumes: List[float]) -> float:
        """
        Calculate average trading volume
        
        Args:
            volumes (List[float]): Volume history
        
        Returns:
            float: Average volume
        """
        # np.mean returns a numpy floating type, so cast to float for type safety
        return float(np.mean(volumes)) if volumes else 0.0

    def select_trading_symbols(self) -> List[str]:
        """
        Select top trading symbols based on volume and volatility
        
        Returns:
            List[str]: Selected trading symbols
        """
        # Calculate metrics for each symbol
        for symbol in self.all_symbols:
            # Skip symbols with insufficient data
            if len(self.symbol_prices[symbol]) < self.volatility_window:
                continue
            
            # Calculate volatility
            volatility = self._calculate_volatility(self.symbol_prices[symbol])
            self.symbol_volatilities[symbol] = volatility
            
            # Calculate average volume
            avg_volume = self._calculate_avg_volume(self.symbol_volumes[symbol])
            self.symbol_avg_volumes[symbol] = avg_volume
        
        # Filter symbols based on criteria
        qualified_symbols = [
            symbol for symbol in self.all_symbols
            if (self.symbol_avg_volumes.get(symbol, 0) >= self.min_volume_threshold and
                self.min_volatility_threshold <= 
                self.symbol_volatilities.get(symbol, 0) <= 
                self.max_volatility_threshold)
        ]
        
        # Sort by volatility (prefer moderate volatility)
        qualified_symbols.sort(
            key=lambda sym: abs(
                self.symbol_volatilities.get(sym, 0) - 
                ((self.max_volatility_threshold + self.min_volatility_threshold) / 2)
            )
        )
        
        # Log selection details
        self.logger.info("Symbol Selection Metrics:")
        for sym in qualified_symbols[:self.max_symbols]:
            self.logger.info(
                f"{sym}: Volatility = {self.symbol_volatilities.get(sym, 0):.4f}, "
                f"Avg Volume = {self.symbol_avg_volumes.get(sym, 0):.2f}"
            )
        
        # Return top symbols
        return qualified_symbols[:self.max_symbols]

# Modify MarketDataMonitor to use SymbolSelector
class MarketDataMonitor:
    def __init__(
        self, 
        symbols: List[str], 
        telegram_bot: TelegramBot,
        symbol_selector: Optional[SymbolSelector] = None
    ):
        """
        Initialize market data monitor with optional symbol selector
        
        Args:
            symbols (List[str]): Initial list of trading symbols
            telegram_bot (TelegramBot): Telegram bot for alerts
            symbol_selector (Optional[SymbolSelector]): Dynamic symbol selector
        """
        # Use provided symbol selector or create a default one
        self.symbol_selector = symbol_selector or SymbolSelector(symbols)
        
        # Rest of the initialization remains the same
        self.symbols = symbols
        self.telegram_bot = telegram_bot
        
        # Signal generators per symbol
        self.signal_generators: Dict[str, MultiTimeframeAnalyzer] = {
            symbol: MultiTimeframeAnalyzer(symbol) 
            for symbol in symbols
        }
        
        # Logging
        self.logger = logging.getLogger(__name__)
    
    async def _process_ticker(self, symbol: str, price: float):
        """
        Process ticker data for a symbol
        
        Args:
            symbol (str): Trading symbol
            price (float): Current price
        """
        # Update symbol selector data (assuming volume is not available in this example)
        self.symbol_selector.update_symbol_data(symbol, price, volume=price * 1000)  # Placeholder volume
        
        import random  # Ensure random is imported at the top of the file if not already

        # Periodically update trading symbols
        if random.random() < 0.1:  # 10% chance each tick
            dynamic_symbols = self.symbol_selector.select_trading_symbols()
            
            # Update signal generators for new symbols
            for sym in dynamic_symbols:
                if sym not in self.signal_generators:
                    self.signal_generators[sym] = MultiTimeframeAnalyzer(sym)
            
            # Remove signal generators for symbols no longer selected
            for sym in list(self.signal_generators.keys()):
                if sym not in dynamic_symbols:
                    del self.signal_generators[sym]
        
        # Rest of the processing remains the same
        generator = self.signal_generators.get(symbol)
        if generator:
            generator.update_price(price)
            signal = generator.generate_signal()
            
            if signal:
                # Send Telegram alert
                await self.telegram_bot.send_signal_alert(signal)
                self.logger.info(f"Signal generated for {symbol}: {signal}")

    def retry_with_backoff(self, func, *args, max_attempts=3, base_delay=1, **kwargs):
        """Stub for retry with exponential backoff."""
        import time
        attempt = 0
        while attempt < max_attempts:
            try:
                return func(*args, **kwargs)
            except Exception as e:
                self.logger.warning(f"Attempt {attempt+1} failed: {e}")
                time.sleep(base_delay * (2 ** attempt))
                attempt += 1
        self.logger.error(f"All {max_attempts} attempts failed for {func.__name__}")
        raise

    def get_price_precision(self, symbol: str) -> int:
        """Stub: Get price precision for a symbol from exchange metadata."""
        # TODO: Implement actual metadata lookup
        # For now, return 2 for fiat pairs, 4 for crypto
        if symbol.endswith('USDT'):
            return 2
        return 4

    def get_quantity_precision(self, symbol: str) -> int:
        """Stub: Get quantity precision for a symbol from exchange metadata."""
        # TODO: Implement actual metadata lookup
        return 3

    async def run(self):
        """Main run loop for market data monitoring."""
        self.logger.info("MarketDataMonitor started. Connecting to Binance WebSocket...")
        # Use BinanceWebSocketMarketData to stream live ticker data
        market_data = BinanceWebSocketMarketData()  # Remove settings argument
        # Get initial trading symbols
        symbols = self.symbol_selector.select_trading_symbols()
        self.logger.info(f"Subscribing to symbols: {symbols}")

        async def process_ticker(ticker):
            symbol = ticker.get('s') or ticker.get('symbol')
            price = ticker.get('c') or ticker.get('price')
            converted_price = safe_float_convert(price)
            if symbol and converted_price is not None:
                await self._process_ticker(symbol, converted_price)

        try:
            await market_data.mini_ticker_stream(symbols=symbols, callback=process_ticker)
        except Exception as e:
            self.logger.error(f"Error in main run loop: {e}")
            await asyncio.sleep(5)
            self.logger.info("Restarting run loop after error...")
            await self.run()

def main():
    """
    Main entry point for market data monitoring and signal generation
    """
    # Expanded list of trading symbols
    TRADING_SYMBOLS = [
        'BTCUSDT',   # Bitcoin
        'ETHUSDT',   # Ethereum
        'XRPUSDT',   # Ripple
        'SOLUSDT',   # Solana
        'BNBUSDT',   # Binance Coin
        'DOGEUSDT',  # Dogecoin
        'ADAUSDT',   # Cardano
        'LINKUSDT',  # Chainlink
        'MATICUSDT', # Polygon
        'AVAXUSDT',  # Avalanche
        'DOTUSDT',   # Polkadot
        'LTCUSDT',   # Litecoin
        'TRXUSDT',   # TRON
        'ATOMUSDT',  # Cosmos
        'NEARUSDT',  # NEAR Protocol
    ]
    
    # Create symbol selector
    symbol_selector = SymbolSelector(
        TRADING_SYMBOLS, 
        max_symbols=5,  # Trade top 5 symbols
        min_volume_threshold=500_000,  # Minimum 24h volume
        max_volatility_threshold=0.04,  # 4% max volatility
        min_volatility_threshold=0.02   # 2% min volatility
    )
    
    # Load settings
    settings = Settings()
    
    # Initialize Telegram bot
    telegram_bot = TelegramBot(settings)
    
    # Create monitor with symbol selector
    monitor = MarketDataMonitor(
        TRADING_SYMBOLS, 
        telegram_bot, 
        symbol_selector
    )
    
    try:
        # Start monitoring
        asyncio.run(monitor.run())
    except KeyboardInterrupt:
        monitor.logger.info("Received interrupt. Shutting down...")
        # If MarketDataMonitor does not have a stop() method, just exit gracefully
        # Optionally, you can add any cleanup here if needed
        pass

if __name__ == "__main__":
    main()
