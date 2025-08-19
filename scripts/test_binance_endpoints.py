import asyncio
import logging
from src.config.settings import get_settings
from src.adapters.ccxt_client import select_optimal_binance_endpoint

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

async def main():
    # Get settings
    settings = get_settings()
    
    # Get Binance API endpoints
    endpoints = settings.binance_api_endpoints
    
    try:
        # Select optimal endpoint
        optimal_endpoint = await select_optimal_binance_endpoint(endpoints)
        
        if optimal_endpoint:
            logger.info(f"Optimal Binance API endpoint: {optimal_endpoint}")
        else:
            logger.error("No responsive Binance API endpoint found")
    
    except Exception as e:
        logger.error(f"Error selecting Binance API endpoint: {e}")

if __name__ == "__main__":
    asyncio.run(main())
