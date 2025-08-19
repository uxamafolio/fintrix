"""CCXT client for cryptocurrency data and trading."""

import asyncio
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import ccxt.async_support as ccxt
import structlog
from pydantic import BaseModel

from ..config.settings import ExchangeConfig, settings
from ..data.schema import Candle

logger = structlog.get_logger(__name__)


class ExchangeInfo(BaseModel):
    """Exchange metadata."""
    
    symbol: str
    base_asset: str
    quote_asset: str
    price_precision: int
    quantity_precision: int
    min_qty: float
    min_notional: float
    tick_size: float


class CCXTClient:
    """Async CCXT client with rate limiting and error handling."""
    
    def __init__(self, config: ExchangeConfig, exchange_name: str = "binance"):
        """Initialize CCXT client."""
        self.config = config
        self.exchange_name = exchange_name.lower()
        self.exchange: Optional[ccxt.Exchange] = None
        self.rate_limiter = asyncio.Semaphore(10)  # Concurrent requests limit
        self._last_request_time = 0.0
        self._min_request_interval = 60.0 / config.rate_limit  # seconds between requests
        
    async def __aenter__(self):
        """Async context manager entry."""
        await self.connect()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.disconnect()
    
    async def connect(self) -> None:
        """Initialize the exchange connection."""
        if self.exchange:
            return
        
        exchange_class = getattr(ccxt, self.exchange_name, None)
        if not exchange_class:
            raise ValueError(f"Unsupported exchange: {self.exchange_name}")
        
        self.exchange = exchange_class({
            'apiKey': self.config.api_key,
            'secret': self.config.secret_key,
            'sandbox': self.config.sandbox,
            'enableRateLimit': True,
            'rateLimit': self._min_request_interval * 1000,  # ccxt expects milliseconds
            'timeout': 30000,
            'options': {
                'adjustForTimeDifference': True
            }
        })
        
        logger.info(
            "Connected to exchange",
            exchange=self.exchange_name,
            sandbox=self.config.sandbox
        )
    
    async def disconnect(self) -> None:
        """Close the exchange connection."""
        if self.exchange:
            await self.exchange.close()
            self.exchange = None
    
    async def _rate_limit(self) -> None:
        """Apply rate limiting."""
        async with self.rate_limiter:
            now = asyncio.get_event_loop().time()
            time_since_last = now - self._last_request_time
            
            if time_since_last < self._min_request_interval:
                await asyncio.sleep(self._min_request_interval - time_since_last)
            
            self._last_request_time = asyncio.get_event_loop().time()
    
    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = '1m',
        since: Optional[datetime] = None,
        limit: int = 500
    ) -> List[Candle]:
        """Fetch OHLCV data with error handling and retries."""
        if not self.exchange:
            await self.connect()
        
        await self._rate_limit()
        
        try:
            # Convert datetime to timestamp
            since_ts = None
            if since:
                since_ts = int(since.timestamp() * 1000)
            
            # Fetch data with retries
            ohlcv_data = await self._fetch_with_retry(
                self.exchange.fetch_ohlcv,
                symbol,
                timeframe,
                since_ts,
                limit
            )
            
            # Convert to Candle objects
            candles = []
            for item in ohlcv_data:
                timestamp, open_price, high, low, close, volume = item
                
                open_time = datetime.fromtimestamp(timestamp / 1000)
                close_time = self._get_close_time(open_time, timeframe)
                
                candles.append(Candle(
                    symbol=symbol,
                    timeframe=timeframe,
                    open_time=open_time,
                    close_time=close_time,
                    open=open_price,
                    high=high,
                    low=low,
                    close=close,
                    volume=volume
                ))
            
            logger.info(
                "Fetched OHLCV data",
                symbol=symbol,
                timeframe=timeframe,
                count=len(candles),
                start_time=candles[0].open_time if candles else None,
                end_time=candles[-1].open_time if candles else None
            )
            
            return candles
            
        except Exception as e:
            logger.error(
                "Failed to fetch OHLCV data",
                symbol=symbol,
                timeframe=timeframe,
                error=str(e)
            )
            raise
    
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
    
    async def _fetch_with_retry(
        self,
        func,
        *args,
        max_retries: int = 3,
        base_delay: float = 1.0,
        **kwargs
    ):
        """Execute function with exponential backoff retry."""
        last_exception = None
        
        for attempt in range(max_retries):
            try:
                return await func(*args, **kwargs)
            except (
                ccxt.NetworkError,
                ccxt.RequestTimeout,
                ccxt.DDoSProtection
            ) as e:
                last_exception = e
                if attempt < max_retries - 1:
                    delay = base_delay * (2 ** attempt)
                    jitter = delay * 0.1  # 10% jitter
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
            except ccxt.BaseError as e:
                # Non-retryable errors
                logger.error("Non-retryable error", error=str(e))
                raise
        
        raise last_exception
    
    async def get_exchange_info(self, symbol: str) -> ExchangeInfo:
        """Get exchange trading rules and precision info."""
        if not self.exchange:
            await self.connect()
        
        await self._rate_limit()
        
        try:
            markets = await self.exchange.load_markets()
            market = markets.get(symbol)
            
            if not market:
                raise ValueError(f"Symbol {symbol} not found on {self.exchange_name}")
            
            return ExchangeInfo(
                symbol=symbol,
                base_asset=market['base'],
                quote_asset=market['quote'],
                price_precision=market['precision']['price'],
                quantity_precision=market['precision']['amount'],
                min_qty=market['limits']['amount']['min'] or 0.001,
                min_notional=market['limits']['cost']['min'] or 10.0,
                tick_size=market['precision']['price']
            )
            
        except Exception as e:
            logger.error(
                "Failed to get exchange info",
                symbol=symbol,
                error=str(e)
            )
            raise
    
    async def get_ticker(self, symbol: str) -> Dict:
        """Get current ticker data."""
        if not self.exchange:
            await self.connect()
        
        await self._rate_limit()
        
        try:
            ticker = await self._fetch_with_retry(
                self.exchange.fetch_ticker,
                symbol
            )
            
            return {
                'symbol': symbol,
                'price': ticker['last'],
                'bid': ticker['bid'],
                'ask': ticker['ask'],
                'volume': ticker['baseVolume'],
                'change_24h_pct': ticker['percentage'],
                'timestamp': datetime.fromtimestamp(ticker['timestamp'] / 1000)
            }
            
        except Exception as e:
            logger.error("Failed to get ticker", symbol=symbol, error=str(e))
            raise
    
    async def create_market_order(
        self,
        symbol: str,
        side: str,
        amount: float,
        params: Optional[Dict] = None
    ) -> Dict:
        """Create a market order (for paper trading)."""
        if not self.exchange:
            await self.connect()
        
        await self._rate_limit()
        
        try:
            order = await self._fetch_with_retry(
                self.exchange.create_market_order,
                symbol,
                side,
                amount,
                None,  # price not needed for market orders
                params or {}
            )
            
            logger.info(
                "Created market order",
                symbol=symbol,
                side=side,
                amount=amount,
                order_id=order.get('id'),
                status=order.get('status')
            )
            
            return order
            
        except Exception as e:
            logger.error(
                "Failed to create market order",
                symbol=symbol,
                side=side,
                amount=amount,
                error=str(e)
            )
            raise
    
    async def create_limit_order(
        self,
        symbol: str,
        side: str,
        amount: float,
        price: float,
        params: Optional[Dict] = None
    ) -> Dict:
        """Create a limit order."""
        if not self.exchange:
            await self.connect()
        
        await self._rate_limit()
        
        try:
            order = await self._fetch_with_retry(
                self.exchange.create_limit_order,
                symbol,
                side,
                amount,
                price,
                params or {}
            )
            
            logger.info(
                "Created limit order",
                symbol=symbol,
                side=side,
                amount=amount,
                price=price,
                order_id=order.get('id'),
                status=order.get('status')
            )
            
            return order
            
        except Exception as e:
            logger.error(
                "Failed to create limit order",
                symbol=symbol,
                side=side,
                amount=amount,
                price=price,
                error=str(e)
            )
            raise
    
    async def cancel_order(self, order_id: str, symbol: str) -> Dict:
        """Cancel an existing order."""
        if not self.exchange:
            await self.connect()
        
        await self._rate_limit()
        
        try:
            result = await self._fetch_with_retry(
                self.exchange.cancel_order,
                order_id,
                symbol
            )
            
            logger.info("Cancelled order", order_id=order_id, symbol=symbol)
            return result
            
        except Exception as e:
            logger.error(
                "Failed to cancel order",
                order_id=order_id,
                symbol=symbol,
                error=str(e)
            )
            raise
    
    async def get_balance(self) -> Dict:
        """Get account balance."""
        if not self.exchange:
            await self.connect()
        
        await self._rate_limit()
        
        try:
            balance = await self._fetch_with_retry(
                self.exchange.fetch_balance
            )
            
            return balance
            
        except Exception as e:
            logger.error("Failed to get balance", error=str(e))
            raise


async def create_ccxt_client(sandbox: bool = False) -> CCXTClient:
    """Factory function to create CCXT client."""
    config = settings.testnet_config if sandbox else settings.exchange_config
    return CCXTClient(config)
