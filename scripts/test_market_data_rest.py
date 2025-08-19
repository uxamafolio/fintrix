import asyncio
import logging
from src.config.settings import get_settings
from src.adapters.market_data import BinanceMarketDataClient, BinanceRateLimiter

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

async def main():
    # Get settings
    settings = get_settings()
    
    # Create rate limiter with custom configuration
    rate_limiter = BinanceRateLimiter(
        max_requests_per_minute=20,  # Binance's recommended limit
        max_concurrent_requests=5
    )
    
    # Initialize market data client with rate limiter
    client = BinanceMarketDataClient(
        rate_limiter=rate_limiter,
        timeout=10.0,
        retries=3
    )
    
    # Use symbols from scanner settings
    symbols = settings.scanner_symbols
    
    try:
        # Fetch last prices
        logger.info("Fetching last prices...")
        last_prices = await client.fetch_last_prices(symbols)
        for symbol, price in last_prices.items():
            logger.info(f"{symbol}: ${price:,.2f}")
        
        # Fetch book tickers
        logger.info("\nFetching book tickers...")
        book_tickers = await client.fetch_book_tickers(symbols)
        for symbol, ticker in book_tickers.items():
            logger.info(f"{symbol}:")
            logger.info(f"  Bid: ${ticker['bid_price']:,.2f} (Qty: {ticker['bid_qty']:,.4f})")
            logger.info(f"  Ask: ${ticker['ask_price']:,.2f} (Qty: {ticker['ask_qty']:,.4f})")
    
    except Exception as e:
        logger.error(f"Error fetching market data: {e}")

if __name__ == "__main__":
    asyncio.run(main())
