"""Twelve Data API client for gold/forex data."""

import asyncio
from datetime import datetime, timedelta
from typing import List, Optional

import aiohttp
import structlog
from pydantic import BaseModel

from ..config.settings import settings
from ..data.schema import Candle

logger = structlog.get_logger(__name__)


class TwelveDataClient:
    """Twelve Data API client for gold and forex data."""
    
    BASE_URL = "https://api.twelvedata.com"
    
    def __init__(self, api_key: Optional[str] = None):
        """Initialize Twelve Data client."""
        self.api_key = api_key or settings.twelve_data_api_key
        self.session: Optional[aiohttp.ClientSession] = None
        self.rate_limiter = asyncio.Semaphore(5)  # 5 concurrent requests
        self._last_request_time = 0.0
        self._min_request_interval = 60.0 / 800  # 800 requests per minute for free tier
        
    async def __aenter__(self):
        """Async context manager entry."""
        await self.connect()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.disconnect()
    
    async def connect(self) -> None:
        """Initialize HTTP session."""
        if not self.session:
            timeout = aiohttp.ClientTimeout(total=30)
            self.session = aiohttp.ClientSession(timeout=timeout)
    
    async def disconnect(self) -> None:
        """Close HTTP session."""
        if self.session:
            await self.session.close()
            self.session = None
    
    async def _rate_limit(self) -> None:
        """Apply rate limiting."""
        async with self.rate_limiter:
            now = asyncio.get_event_loop().time()
            time_since_last = now - self._last_request_time
            
            if time_since_last < self._min_request_interval:
                await asyncio.sleep(self._min_request_interval - time_since_last)
            
            self._last_request_time = asyncio.get_event_loop().time()
    
    def _map_timeframe(self, timeframe: str) -> str:
        """Map our timeframe format to Twelve Data format."""
        mapping = {
            '1m': '1min',
            '5m': '5min',
            '15m': '15min',
            '30m': '30min',
            '1h': '1h',
            '4h': '4h',
            '1d': '1day'
        }
        return mapping.get(timeframe, '1min')
    
    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = '1m',
        since: Optional[datetime] = None,
        limit: int = 500
    ) -> List[Candle]:
        """Fetch OHLCV data for gold/forex symbols."""
        if not self.session:
            await self.connect()
        
        if not self.api_key:
            raise ValueError("Twelve Data API key is required")
        
        await self._rate_limit()
        
        # Map symbol format (XAUUSD -> XAU/USD for Twelve Data)
        if symbol == "XAUUSD":
            api_symbol = "XAU/USD"
        else:
            api_symbol = symbol
        
        # Prepare parameters
        params = {
            'symbol': api_symbol,
            'interval': self._map_timeframe(timeframe),
            'apikey': self.api_key,
            'outputsize': min(limit, 5000),  # API limit
            'format': 'JSON'
        }
        
        # Add date range if specified
        if since:
            end_date = datetime.utcnow()
            params['start_date'] = since.strftime('%Y-%m-%d')
            params['end_date'] = end_date.strftime('%Y-%m-%d')
        
        url = f"{self.BASE_URL}/time_series"
        
        try:
            candles = await self._fetch_with_retry(url, params, symbol, timeframe)
            
            logger.info(
                "Fetched Twelve Data OHLCV",
                symbol=symbol,
                timeframe=timeframe,
                count=len(candles),
                start_time=candles[0].open_time if candles else None,
                end_time=candles[-1].open_time if candles else None
            )
            
            return candles
            
        except Exception as e:
            logger.error(
                "Failed to fetch Twelve Data OHLCV",
                symbol=symbol,
                timeframe=timeframe,
                error=str(e)
            )
            raise
    
    async def _fetch_with_retry(
        self,
        url: str,
        params: dict,
        symbol: str,
        timeframe: str,
        max_retries: int = 3,
        base_delay: float = 1.0
    ) -> List[Candle]:
        """Fetch data with retry logic."""
        last_exception = None
        
        for attempt in range(max_retries):
            try:
                async with self.session.get(url, params=params) as response:
                    if response.status == 429:  # Rate limit
                        retry_after = int(response.headers.get('Retry-After', base_delay * (2 ** attempt)))
                        logger.warning(
                            "Rate limited, waiting",
                            retry_after=retry_after,
                            attempt=attempt + 1
                        )
                        await asyncio.sleep(retry_after)
                        continue
                    
                    response.raise_for_status()
                    data = await response.json()
                    
                    # Check for API errors
                    if 'status' in data and data['status'] == 'error':
                        raise ValueError(f"API Error: {data.get('message', 'Unknown error')}")
                    
                    # Parse response
                    return self._parse_response(data, symbol, timeframe)
                    
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                last_exception = e
                if attempt < max_retries - 1:
                    delay = base_delay * (2 ** attempt)
                    jitter = delay * 0.1
                    total_delay = delay + (jitter * (0.5 - asyncio.get_event_loop().time() % 1))
                    
                    logger.warning(
                        "Request failed, retrying",
                        attempt=attempt + 1,
                        max_retries=max_retries,
                        delay=total_delay,
                        error=str(e)
                    )
                    
                    await asyncio.sleep(total_delay)
                else:
                    logger.error(
                        "All retry attempts failed",
                        max_retries=max_retries,
                        error=str(e)
                    )
        
        raise last_exception
    
    def _parse_response(
        self,
        data: dict,
        symbol: str,
        timeframe: str
    ) -> List[Candle]:
        """Parse Twelve Data API response into Candle objects."""
        if 'values' not in data:
            logger.warning("No values in API response", data=data)
            return []
        
        candles = []
        values = data['values']
        
        # Reverse list to get chronological order
        if isinstance(values, list):
            values = reversed(values)
        
        for item in values:
            try:
                # Parse timestamp
                datetime_str = item['datetime']
                if 'T' not in datetime_str:
                    datetime_str += ' 00:00:00'  # Add time for daily data
                
                open_time = datetime.fromisoformat(datetime_str.replace('Z', '+00:00'))
                close_time = self._get_close_time(open_time, timeframe)
                
                # Parse OHLCV values
                candle = Candle(
                    symbol=symbol,
                    timeframe=timeframe,
                    open_time=open_time,
                    close_time=close_time,
                    open=float(item['open']),
                    high=float(item['high']),
                    low=float(item['low']),
                    close=float(item['close']),
                    volume=float(item.get('volume', 0))  # Gold doesn't have volume
                )
                
                candles.append(candle)
                
            except (KeyError, ValueError) as e:
                logger.warning(
                    "Failed to parse candle data",
                    item=item,
                    error=str(e)
                )
                continue
        
        return candles
    
    def _get_close_time(self, open_time: datetime, timeframe: str) -> datetime:
        """Calculate close time based on timeframe."""
        timeframe_map = {
            '1m': timedelta(minutes=1),
            '5m': timedelta(minutes=5),
            '15m': timedelta(minutes=15),
            '30m': timedelta(minutes=30),
            '1h': timedelta(hours=1),
            '4h': timedelta(hours=4),
            '1d': timedelta(days=1)
        }
        
        interval = timeframe_map.get(timeframe, timedelta(minutes=1))
        return open_time + interval
    
    async def get_quote(self, symbol: str) -> dict:
        """Get current quote for a symbol."""
        if not self.session:
            await self.connect()
        
        if not self.api_key:
            raise ValueError("Twelve Data API key is required")
        
        await self._rate_limit()
        
        # Map symbol
        if symbol == "XAUUSD":
            api_symbol = "XAU/USD"
        else:
            api_symbol = symbol
        
        params = {
            'symbol': api_symbol,
            'apikey': self.api_key
        }
        
        url = f"{self.BASE_URL}/quote"
        
        try:
            async with self.session.get(url, params=params) as response:
                response.raise_for_status()
                data = await response.json()
                
                if 'status' in data and data['status'] == 'error':
                    raise ValueError(f"API Error: {data.get('message', 'Unknown error')}")
                
                return {
                    'symbol': symbol,
                    'price': float(data['close']),
                    'bid': float(data.get('bid', data['close'])),
                    'ask': float(data.get('ask', data['close'])),
                    'change_pct': float(data.get('percent_change', 0)),
                    'timestamp': datetime.utcnow()
                }
                
        except Exception as e:
            logger.error("Failed to get quote", symbol=symbol, error=str(e))
            raise


async def create_gold_client() -> TwelveDataClient:
    """Factory function to create Twelve Data client."""
    return TwelveDataClient()
