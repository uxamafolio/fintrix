import asyncio
import logging
from src.config.settings import get_settings
from src.adapters.market_data import BinanceWebSocketMarketData

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

async def main():
    # Get settings
    settings = get_settings()
    
    # Use symbols from scanner settings
    symbols = settings.scanner_symbols
    
    # Track the last received price for each symbol
    last_prices = {}
    
    async def process_ticker(ticker):
        """Callback to process each ticker update"""
        try:
            symbol = ticker.get('s')
            last_price = float(ticker.get('c'))
            
            # Only log if price changed
            if symbol not in last_prices or last_prices[symbol] != last_price:
                logger.info(f"{symbol}: ${last_price:,.2f}")
                last_prices[symbol] = last_price
        except Exception as e:
            logger.error(f"Error processing ticker: {e}")
    
    try:
        # Initialize WebSocket client with custom reconnection settings
        ws_client = BinanceWebSocketMarketData(
            reconnect_interval=5.0,  # Wait 5 seconds between reconnection attempts
            max_reconnect_attempts=10  # Maximum of 10 reconnection attempts
        )
        
        logger.info(f"Starting WebSocket stream for symbols: {symbols}")
        await ws_client.mini_ticker_stream(
            symbols=symbols, 
            callback=process_ticker
        )
    
    except Exception as e:
        logger.error(f"WebSocket stream error: {e}")

if __name__ == "__main__":
    asyncio.run(main())
