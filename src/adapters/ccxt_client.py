"""CCXT client for cryptocurrency exchange data with rate limiting and retry logic"""

import asyncio
import logging
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
import ccxt
import ccxt.async_support as ccxt_async
from src.config.settings import Settings
from src.data.schema import Candle
import random
import asyncio
import aiohttp
from typing import List, Optional

logger = logging.getLogger(__name__)


async def select_optimal_binance_endpoint(
    endpoints: List[str], 
    timeout: float = 5.0
) -> Optional[str]:
    """
    Asynchronously test Binance API endpoints and return the fastest/most responsive one.
    
    Args:
        endpoints (List[str]): List of Binance API endpoints to test
        timeout (float): Maximum time to wait for each endpoint response
    
    Returns:
        Optional[str]: The most responsive endpoint, or None if all fail
    """
    async def test_endpoint(endpoint: str) -> Optional[float]:
        """Test a single endpoint's response time"""
        try:
            async with aiohttp.ClientSession() as session:
                start_time = asyncio.get_event_loop().time()
                async with session.get(
                    f"{endpoint}/api/v3/ping", 
                    timeout=aiohttp.ClientTimeout(total=timeout)
                ) as response:
                    if response.status == 200:
                        end_time = asyncio.get_event_loop().time()
                        return end_time - start_time
        except Exception:
            pass
        return None
    
    # Shuffle endpoints to distribute load
    shuffled_endpoints = random.sample(endpoints, len(endpoints))
    
    # Test endpoints concurrently
    tasks = [test_endpoint(endpoint) for endpoint in shuffled_endpoints]
    results = await asyncio.gather(*tasks)
    
    # Find the fastest responsive endpoint
    endpoint_times = [
        (endpoint, response_time) 
        for endpoint, response_time in zip(shuffled_endpoints, results) 
        if response_time is not None
    ]
    
    if not endpoint_times:
        return None
    
    # Return the fastest endpoint
    return min(endpoint_times, key=lambda x: x[1])[0]


class CCXTClient:
    """Async CCXT client with rate limiting, retries, and error handling"""
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self.exchange_id = settings.exchange_id
        self.api_key = settings.binance_api_key
        self.secret = settings.binance_secret_key
        self.testnet_api_key = settings.binance_testnet_api_key
        self.testnet_secret = settings.binance_testnet_secret_key
        self.sandbox = settings.sandbox_mode
        
        self._exchange: Optional[ccxt_async.Exchange] = None
        self._markets: Optional[Dict] = None
        self._rate_limit_semaphore = asyncio.Semaphore(10)  # Max 10 concurrent requests
        
    async def __aenter__(self):
        await self.connect()
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()
        
    async def connect(self) -> None:
        """Initialize exchange connection"""
        try:
            exchange_class = getattr(ccxt_async, self.exchange_id)
            
            config = {
                'enableRateLimit': True,
                'rateLimit': 1200,  # 1.2 seconds between requests
                'timeout': 30000,
                'options': {
                    'defaultType': 'spot',
                }
            }
            
            if self.sandbox:
                config.update({
                    'apiKey': self.testnet_api_key,
                    'secret': self.testnet_secret,
                    'sandbox': True,
                })
            else:
                config.update({
                    'apiKey': self.api_key,
                    'secret': self.secret,
                })
                
            self._exchange = exchange_class(config)
            
            # Load markets
            await self._load_markets()
            logger.info(f"Connected to {self.exchange_id} {'testnet' if self.sandbox else 'mainnet'}")
            
        except Exception as e:
            logger.error(f"Failed to connect to exchange: {e}")
            raise
            
    async def close(self) -> None:
        """Close exchange connection"""
        if self._exchange:
            await self._exchange.close()
            
    async def _load_markets(self) -> None:
        """Load market information from exchange"""
        if not self._exchange:
            raise RuntimeError("Exchange not connected")
            
        try:
            self._markets = await self._exchange.load_markets()
            logger.info(f"Loaded {len(self._markets)} markets")
        except Exception as e:
            logger.error(f"Failed to load markets: {e}")
            raise
            
    async def _retry_with_backoff(self, func, *args, max_retries: int = 3, **kwargs):
        """Execute function with exponential backoff retry logic"""
        for attempt in range(max_retries):
            try:
                async with self._rate_limit_semaphore:
                    return await func(*args, **kwargs)
            except (ccxt.NetworkError, ccxt.ExchangeNotAvailable) as e:
                if attempt == max_retries - 1:
                    raise
                    
                wait_time = 2 ** attempt + (0.1 * attempt)  # Exponential backoff with jitter
                logger.warning(f"Network error on attempt {attempt + 1}: {e}. Retrying in {wait_time}s")
                await asyncio.sleep(wait_time)
            except ccxt.RateLimitExceeded as e:
                if attempt == max_retries - 1:
                    raise
                    
                wait_time = 60 + (10 * attempt)  # Longer wait for rate limits
                logger.warning(f"Rate limit exceeded on attempt {attempt + 1}: {e}. Waiting {wait_time}s")
                await asyncio.sleep(wait_time)
                
    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = '1m',
        limit: int = 1000,
        since: Optional[int] = None
    ) -> List[Candle]:
        """Fetch OHLCV data for a symbol"""
        if not self._exchange:
            raise RuntimeError("Exchange not connected")
            
        try:
            # Validate symbol
            if symbol not in self._markets:
                raise ValueError(f"Symbol {symbol} not found in markets")
                
            # Fetch data with retry logic
            ohlcv_data = await self._retry_with_backoff(
                self._exchange.fetch_ohlcv,
                symbol,
                timeframe,
                since,
                limit
            )
            
            # Convert to Candle objects
            candles = []
            for row in ohlcv_data:
                timestamp, open_price, high, low, close, volume = row
                
                candle = Candle(
                    symbol=symbol,
                    timeframe=timeframe,
                    timestamp=datetime.fromtimestamp(timestamp / 1000, tz=timezone.utc),
                    open=float(open_price),
                    high=float(high),
                    low=float(low),
                    close=float(close),
                    volume=float(volume) if volume else 0.0
                )
                candles.append(candle)
                
            logger.info(f"Fetched {len(candles)} candles for {symbol} {timeframe}")
            return candles
            
        except Exception as e:
            logger.error(f"Failed to fetch OHLCV for {symbol}: {e}")
            raise
            
    async def get_symbol_info(self, symbol: str) -> Dict:
        """Get symbol trading information (precision, limits, etc.)"""
        if not self._exchange or not self._markets:
            raise RuntimeError("Exchange not connected or markets not loaded")
            
        if symbol not in self._markets:
            raise ValueError(f"Symbol {symbol} not found")
            
        market = self._markets[symbol]
        
        return {
            'symbol': symbol,
            'base': market['base'],
            'quote': market['quote'],
            'precision': {
                'price': market['precision']['price'],
                'amount': market['precision']['amount'],
            },
            'limits': {
                'amount': market['limits']['amount'],
                'price': market['limits']['price'],
                'cost': market['limits']['cost'],
            },
            'active': market['active'],
            'fees': {
                'maker': market['maker'],
                'taker': market['taker'],
            }
        }
        
    async def get_ticker(self, symbol: str) -> Dict:
        """Get current ticker information"""
        if not self._exchange:
            raise RuntimeError("Exchange not connected")
            
        try:
            ticker = await self._retry_with_backoff(
                self._exchange.fetch_ticker,
                symbol
            )
            
            return {
                'symbol': symbol,
                'bid': float(ticker['bid']) if ticker['bid'] else None,
                'ask': float(ticker['ask']) if ticker['ask'] else None,
                'last': float(ticker['last']) if ticker['last'] else None,
                'timestamp': datetime.fromtimestamp(ticker['timestamp'] / 1000, tz=timezone.utc),
                'volume': float(ticker['baseVolume']) if ticker['baseVolume'] else 0.0,
            }
            
        except Exception as e:
            logger.error(f"Failed to fetch ticker for {symbol}: {e}")
            raise
            
    async def create_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        amount: float,
        price: Optional[float] = None,
        params: Optional[Dict] = None
    ) -> Dict:
        """Create an order (for paper trading)"""
        if not self._exchange:
            raise RuntimeError("Exchange not connected")
            
        try:
            order = await self._retry_with_backoff(
                self._exchange.create_order,
                symbol,
                order_type,
                side,
                amount,
                price,
                params or {}
            )
            
            logger.info(f"Created {side} {order_type} order for {amount} {symbol}")
            return order
            
        except Exception as e:
            logger.error(f"Failed to create order: {e}")
            raise
            
    async def cancel_order(self, order_id: str, symbol: str) -> Dict:
        """Cancel an order"""
        if not self._exchange:
            raise RuntimeError("Exchange not connected")
            
        try:
            result = await self._retry_with_backoff(
                self._exchange.cancel_order,
                order_id,
                symbol
            )
            
            logger.info(f"Cancelled order {order_id} for {symbol}")
            return result
            
        except Exception as e:
            logger.error(f"Failed to cancel order {order_id}: {e}")
            raise
            
    async def fetch_order(self, order_id: str, symbol: str) -> Dict:
        """Fetch order status"""
        if not self._exchange:
            raise RuntimeError("Exchange not connected")
            
        try:
            order = await self._retry_with_backoff(
                self._exchange.fetch_order,
                order_id,
                symbol
            )
            
            return order
            
        except Exception as e:
            logger.error(f"Failed to fetch order {order_id}: {e}")
            raise
            
    def get_supported_symbols(self) -> List[str]:
        """Get list of supported trading symbols"""
        if not self._markets:
            return []
            
        return [symbol for symbol, market in self._markets.items() if market['active']]
