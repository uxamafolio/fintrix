"""Twelve Data provider for gold (XAUUSD) price data"""

import asyncio
import logging
from datetime import datetime, timezone
from typing import List, Optional
import aiohttp
from src.config.settings import Settings
from src.data.schema import Candle

logger = logging.getLogger(__name__)


class TwelveDataProvider:
    """Twelve Data API client for gold price data"""
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self.api_key = settings.twelve_data_api_key
        self.base_url = "https://api.twelvedata.com"
        self._session: Optional[aiohttp.ClientSession] = None
        self._rate_limit_semaphore = asyncio.Semaphore(8)  # Conservative rate limiting
        
    async def __aenter__(self):
        await self.connect()
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()
        
    async def connect(self) -> None:
        """Initialize HTTP session"""
        timeout = aiohttp.ClientTimeout(total=30)
        self._session = aiohttp.ClientSession(timeout=timeout)
        logger.info("Connected to Twelve Data API")
        
    async def close(self) -> None:
        """Close HTTP session"""
        if self._session:
            await self._session.close()
            
    async def _make_request(self, endpoint: str, params: dict) -> dict:
        """Make API request with rate limiting and error handling"""
        if not self._session:
            raise RuntimeError("Session not initialized")
            
        params['apikey'] = self.api_key
        url = f"{self.base_url}/{endpoint}"
        
        async with self._rate_limit_semaphore:
            try:
                async with self._session.get(url, params=params) as response:
                    if response.status == 429:
                        # Rate limit exceeded
                        await asyncio.sleep(60)
                        raise aiohttp.ClientError("Rate limit exceeded")
                        
                    response.raise_for_status()
                    data = await response.json()
                    
                    if 'status' in data and data['status'] == 'error':
                        raise ValueError(f"API error: {data.get('message', 'Unknown error')}")
                        
                    return data
                    
            except aiohttp.ClientError as e:
                logger.error(f"HTTP error in Twelve Data request: {e}")
                raise
            except Exception as e:
                logger.error(f"Unexpected error in Twelve Data request: {e}")
                raise
                
    async def _retry_with_backoff(self, func, *args, max_retries: int = 3, **kwargs):
        """Execute function with exponential backoff retry logic"""
        for attempt in range(max_retries):
            try:
                return await func(*args, **kwargs)
            except (aiohttp.ClientError, ValueError) as e:
                if attempt == max_retries - 1:
                    raise
                    
                wait_time = 2 ** attempt + (0.1 * attempt)
                logger.warning(f"Request failed on attempt {attempt + 1}: {e}. Retrying in {wait_time}s")
                await asyncio.sleep(wait_time)
                
    def _convert_timeframe(self, timeframe: str) -> str:
        """Convert our timeframe format to Twelve Data format"""
        mapping = {
            '1m': '1min',
            '5m': '5min',
            '15m': '15min',
            '30m': '30min',
            '1h': '1h',
            '4h': '4h',
            '1d': '1day'
        }
        return mapping.get(timeframe, timeframe)
        
    async def fetch_ohlcv(
        self,
        symbol: str = "XAUUSD",
        timeframe: str = '1m',
        limit: int = 1000
    ) -> List[Candle]:
        """Fetch OHLCV data for gold"""
        try:
            # Convert timeframe
            td_timeframe = self._convert_timeframe(timeframe)
            
            # Prepare request parameters
            params = {
                'symbol': symbol,
                'interval': td_timeframe,
                'outputsize': min(limit, 5000),  # Twelve Data limit
                'format': 'json'
            }
            
            # Make request with retry logic
            data = await self._retry_with_backoff(
                self._make_request,
                'time_series',
                params
            )
            
            # Parse response
            if 'values' not in data:
                raise ValueError("No data returned from Twelve Data API")
                
            candles = []
            for item in reversed(data['values']):  # Twelve Data returns newest first
                try:
                    # Parse timestamp
                    timestamp = datetime.fromisoformat(item['datetime'].replace('Z', '+00:00'))
                    if timestamp.tzinfo is None:
                        timestamp = timestamp.replace(tzinfo=timezone.utc)
                        
                    candle = Candle(
                        symbol=symbol,
                        timeframe=timeframe,
                        timestamp=timestamp,
                        open=float(item['open']),
                        high=float(item['high']),
                        low=float(item['low']),
                        close=float(item['close']),
                        volume=float(item.get('volume', 0))  # Volume might not be available for forex
                    )
                    candles.append(candle)
                    
                except (KeyError, ValueError) as e:
                    logger.warning(f"Failed to parse candle data: {e}")
                    continue
                    
            logger.info(f"Fetched {len(candles)} candles for {symbol} {timeframe}")
            return candles
            
        except Exception as e:
            logger.error(f"Failed to fetch OHLCV for {symbol}: {e}")
            raise
            
    async def get_latest_price(self, symbol: str = "XAUUSD") -> dict:
        """Get the latest price for gold"""
        try:
            params = {
                'symbol': symbol,
                'format': 'json'
            }
            
            data = await self._retry_with_backoff(
                self._make_request,
                'price',
                params
            )
            
            return {
                'symbol': symbol,
                'price': float(data['price']),
                'timestamp': datetime.now(timezone.utc)
            }
            
        except Exception as e:
            logger.error(f"Failed to fetch latest price for {symbol}: {e}")
            raise
            
    async def get_exchange_rate(self, symbol: str = "USD/USD") -> dict:
        """Get exchange rate (placeholder for currency conversion if needed)"""
        try:
            params = {
                'symbol': symbol,
                'format': 'json'
            }
            
            data = await self._retry_with_backoff(
                self._make_request,
                'exchange_rate',
                params
            )
            
            return {
                'symbol': symbol,
                'rate': float(data['rate']),
                'timestamp': datetime.now(timezone.utc)
            }
            
        except Exception as e:
            logger.error(f"Failed to fetch exchange rate for {symbol}: {e}")
            raise
