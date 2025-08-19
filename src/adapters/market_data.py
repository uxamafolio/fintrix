"""Advanced Binance Market Data Adapters with Resilience and Rate Limiting"""
import asyncio
import logging
import random
from typing import Dict, List, Optional, Callable, Any
from datetime import datetime, timedelta

import aiohttp
import json
from binance.client import Client
from binance import BinanceSocketManager
import websockets

logger = logging.getLogger(__name__)

class BinanceRateLimiter:
    """Implement intelligent rate limiting for Binance API"""
    
    def __init__(
        self, 
        max_requests_per_minute: int = 20, 
        max_concurrent_requests: int = 5
    ):
        """
        Initialize rate limiter
        
        Args:
            max_requests_per_minute (int): Maximum requests allowed per minute
            max_concurrent_requests (int): Maximum concurrent requests
        """
        self._request_timestamps = []
        self._max_requests_per_minute = max_requests_per_minute
        self._semaphore = asyncio.Semaphore(max_concurrent_requests)
    
    async def acquire(self):
        """
        Acquire rate limit permission
        
        Returns:
            bool: Whether request can be made
        """
        # Remove timestamps older than 1 minute
        now = datetime.now()
        self._request_timestamps = [
            ts for ts in self._request_timestamps 
            if now - ts < timedelta(minutes=1)
        ]
        
        # Check if we've exceeded rate limit
        if len(self._request_timestamps) >= self._max_requests_per_minute:
            # Calculate wait time
            oldest = self._request_timestamps[0]
            wait_time = (oldest + timedelta(minutes=1) - now).total_seconds()
            logger.warning(f"Rate limit reached. Waiting {wait_time:.2f} seconds")
            await asyncio.sleep(max(0, wait_time))
        
        # Acquire semaphore and record timestamp
        await self._semaphore.acquire()
        self._request_timestamps.append(now)
        return True
    
    def release(self):
        """Release semaphore"""
        self._semaphore.release()

class BinanceMarketDataClient:
    """Resilient Binance market data client with advanced features"""
    
    BASE_REST_URLS = [
        "https://api.binance.com/api/v3",
        "https://api1.binance.com/api/v3",
        "https://api2.binance.com/api/v3",
        "https://api3.binance.com/api/v3"
    ]
    
    VALID_SYMBOLS_CACHE = {}
    
    def __init__(
        self, 
        rate_limiter: Optional['BinanceRateLimiter'] = None,
        timeout: float = 10.0,
        retries: int = 3
    ):
        """
        Initialize Binance market data client
        
        Args:
            rate_limiter (Optional[BinanceRateLimiter]): Custom rate limiter
            timeout (float): Request timeout in seconds
            retries (int): Number of retry attempts
        """
        self._rate_limiter = rate_limiter or BinanceRateLimiter()
        self._timeout = timeout
        self._retries = retries
    
    @classmethod
    async def validate_symbols(cls, symbols: List[str]) -> List[str]:
        """
        Validate and filter valid Binance trading symbols
        
        Args:
            symbols (List[str]): Symbols to validate
        
        Returns:
            List[str]: List of valid symbols
        """
        # Use cached results if available
        if cls.VALID_SYMBOLS_CACHE:
            return [
                symbol for symbol in symbols 
                if symbol in cls.VALID_SYMBOLS_CACHE
            ]
        
        # Fetch exchange info to validate symbols
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    "https://api.binance.com/api/v3/exchangeInfo",
                    timeout=aiohttp.ClientTimeout(total=10)
                ) as response:
                    if response.status == 200:
                        data = await response.json()
                        # Cache valid symbols
                        cls.VALID_SYMBOLS_CACHE = {
                            symbol_info['symbol']: True 
                            for symbol_info in data.get('symbols', [])
                        }
                        
                        # Return valid symbols from input
                        return [
                            symbol for symbol in symbols 
                            if symbol in cls.VALID_SYMBOLS_CACHE
                        ]
        except Exception as e:
            logger.error(f"Error fetching exchange info: {e}")
        
        # Fallback to a predefined list of common symbols
        fallback_symbols = [
            "BTCUSDT", "ETHUSDT", "BNBUSDT", 
            "ADAUSDT", "XRPUSDT", "DOGEUSDT", 
            "SOLUSDT", "LINKUSDT"
        ]
        return [symbol for symbol in symbols if symbol in fallback_symbols]
    
    async def _make_request(
        self, 
        endpoint: str, 
        params: Optional[Dict[str, Any]] = None
    ) -> Optional[Dict]:
        """
        Make a resilient request to Binance API
        
        Args:
            endpoint (str): API endpoint
            params (Optional[Dict[str, Any]]): Request parameters
        
        Returns:
            Optional[Dict]: Response data or None
        """
        # Shuffle base URLs for load balancing
        base_urls = random.sample(self.BASE_REST_URLS, len(self.BASE_REST_URLS))
        
        for attempt in range(self._retries):
            for base_url in base_urls:
                try:
                    # Acquire rate limit permission
                    await self._rate_limiter.acquire()
                    
                    async with aiohttp.ClientSession() as session:
                        async with session.get(
                            f"{base_url}/{endpoint}", 
                            params=params,
                            timeout=aiohttp.ClientTimeout(total=self._timeout)
                        ) as response:
                            # Successful response
                            if response.status == 200:
                                return await response.json()
                            
                            # Handle specific error codes
                            if response.status == 429:  # Rate limit exceeded
                                retry_after = int(response.headers.get('Retry-After', 60))
                                logger.warning(f"Rate limit hit. Waiting {retry_after} seconds")
                                await asyncio.sleep(retry_after)
                                break
                            
                            # Log other errors
                            logger.error(f"Request failed: {response.status}")
                
                except aiohttp.ClientError as e:
                    logger.error(f"Connection error: {e}")
                
                finally:
                    # Always release rate limiter
                    self._rate_limiter.release()
            
            # Exponential backoff between retry attempts
            await asyncio.sleep(2 ** attempt)
        
        return None
    
    async def fetch_last_prices(
        self, 
        symbols: List[str]
    ) -> Dict[str, float]:
        """
        Fetch last traded prices for multiple symbols
        
        Args:
            symbols (List[str]): List of trading symbols
        
        Returns:
            Dict[str, float]: Dictionary of symbol to last price
        """
        # Validate symbols first
        valid_symbols = await self.validate_symbols(symbols)
        
        prices = {}
        for symbol in valid_symbols:
            try:
                result = await self._make_request(
                    "ticker/price", 
                    params={"symbol": symbol}
                )
                
                if result:
                    prices[symbol] = float(result['price'])
            
            except Exception as e:
                logger.error(f"Error fetching price for {symbol}: {e}")
        
        return prices
    
    async def fetch_book_tickers(
        self, 
        symbols: List[str]
    ) -> Dict[str, Dict[str, float]]:
        """
        Fetch best bid and ask prices for multiple symbols
        
        Args:
            symbols (List[str]): List of trading symbols
        
        Returns:
            Dict[str, Dict[str, float]]: Dictionary of symbol to book ticker info
        """
        # Validate symbols first
        valid_symbols = await self.validate_symbols(symbols)
        
        book_tickers = {}
        for symbol in valid_symbols:
            try:
                result = await self._make_request(
                    "ticker/bookTicker", 
                    params={"symbol": symbol}
                )
                
                if result:
                    book_tickers[symbol] = {
                        'bid_price': float(result['bidPrice']),
                        'bid_qty': float(result['bidQty']),
                        'ask_price': float(result['askPrice']),
                        'ask_qty': float(result['askQty'])
                    }
            
            except Exception as e:
                logger.error(f"Error fetching book ticker for {symbol}: {e}")
        
        return book_tickers

class BinanceWebSocketMarketData:
    """Advanced WebSocket market data stream with connection management"""
    
    BASE_WS_URL = "wss://stream.binance.com:9443/ws"
    
    def __init__(
        self, 
        reconnect_interval: float = 5.0,
        max_reconnect_attempts: int = 10
    ):
        """
        Initialize WebSocket market data stream
        
        Args:
            reconnect_interval (float): Seconds between reconnection attempts
            max_reconnect_attempts (int): Maximum number of reconnection attempts
        """
        self._reconnect_interval = reconnect_interval
        self._max_reconnect_attempts = max_reconnect_attempts
        self._websocket = None
        self._running = False
        self._callback = None
        self._symbols = []
    
    async def _validate_symbols(self, symbols: List[str]) -> List[str]:
        """
        Validate WebSocket symbols
        
        Args:
            symbols (List[str]): Symbols to validate
        
        Returns:
            List[str]: Validated symbols
        """
        # Use the class method from BinanceMarketDataClient
        return await BinanceMarketDataClient.validate_symbols(symbols)
    
    async def mini_ticker_stream(
        self, 
        symbols: Optional[List[str]] = None, 
        callback: Optional[Callable[[Dict], Any]] = None
    ):
        """
        Robust WebSocket stream for mini-ticker updates
        
        Args:
            symbols (Optional[List[str]]): Symbols to track
            callback (Optional[Callable]): Async callback for processing updates
        """
        # Validate symbols
        if symbols:
            symbols = await self._validate_symbols(symbols)
        
        # If no valid symbols, use a default set
        if not symbols:
            symbols = ["BTCUSDT", "ETHUSDT", "BNBUSDT"]
        
        # Store symbols and callback
        self._symbols = [symbol.lower() for symbol in symbols]
        self._callback = callback
        
        # Start WebSocket connection
        await self._connect()
    
    async def _connect(self):
        """
        Establish WebSocket connection
        """
        reconnect_attempts = 0
        
        while reconnect_attempts < self._max_reconnect_attempts:
            try:
                # Construct WebSocket URL for mini ticker streams
                streams = [f"{symbol.lower()}@miniTicker" for symbol in self._symbols]
                
                # Create a single WebSocket connection
                ws_url = f"{self.BASE_WS_URL}/{'/'.join(streams)}"
                
                logger.info(f"Connecting to WebSocket: {ws_url}")
                
                # Establish WebSocket connection
                async with websockets.connect(ws_url) as websocket:
                    self._websocket = websocket
                    self._running = True
                    logger.info("WebSocket connection established")
                    
                    # Receive and process messages
                    async for message_str in websocket:
                        try:
                            message = json.loads(message_str)
                            
                            # Call the callback if provided
                            if self._callback:
                                await self._callback(message)
                        
                        except json.JSONDecodeError:
                            logger.error(f"Invalid JSON: {message_str}")
                        except Exception as e:
                            logger.error(f"Error processing message: {e}")
                
                # If connection closes normally, break the reconnection loop
                break
            
            except (websockets.exceptions.ConnectionClosed, OSError) as e:
                reconnect_attempts += 1
                logger.warning(
                    f"WebSocket connection attempt {reconnect_attempts} failed: {e}"
                )
                
                # Exponential backoff
                await asyncio.sleep(
                    self._reconnect_interval * (2 ** min(reconnect_attempts, 5))
                )
            
            except Exception as e:
                logger.critical(f"Unexpected WebSocket error: {e}")
                break
        
        # Reset connection state
        self._running = False
        self._websocket = None
        
        logger.error("WebSocket connection lost. Reconnection attempts exhausted.")
    
    def is_running(self) -> bool:
        """
        Check if WebSocket connection is active
        
        Returns:
            bool: True if connection is running, False otherwise
        """
        return self._running
    
    async def stop(self):
        """
        Stop WebSocket connection
        """
        if self._websocket:
            await self._websocket.close()
        self._running = False

# Example usage functions
async def example_rest_usage():
    """Demonstrate REST market data client usage"""
    client = BinanceMarketDataClient()
    symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    
    # Fetch last prices
    last_prices = await client.fetch_last_prices(symbols)
    print("Last Prices:", last_prices)
    
    # Fetch book tickers
    book_tickers = await client.fetch_book_tickers(symbols)
    print("Book Tickers:", book_tickers)

async def example_websocket_usage():
    """Demonstrate WebSocket market data stream"""
    async def process_ticker(ticker):
        """Callback to process each ticker update"""
        try:
            symbol = ticker.get('s')
            last_price = float(ticker.get('c'))
            print(f"{symbol}: {last_price}")
        except Exception as e:
            logger.error(f"Error processing ticker: {e}")
    
    ws_client = BinanceWebSocketMarketData()
    symbols = ["BTCUSDT", "ETHUSDT"]
    
    await ws_client.mini_ticker_stream(
        symbols=symbols, 
        callback=process_ticker
    )

if __name__ == "__main__":
    asyncio.run(example_rest_usage())
