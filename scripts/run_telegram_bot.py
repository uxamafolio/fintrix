import asyncio
import logging
from src.alerts.telegram import TelegramBot
from src.config.settings import get_settings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

async def main():
    try:
        # Get application settings
        settings = get_settings()
        
        # Initialize Telegram bot
        telegram_bot = TelegramBot(settings)
        
        # Start the bot session
        await telegram_bot.start()
        
        # Send startup message
        await telegram_bot.send_startup_message()
        
        # Keep the script running (you can modify this based on your specific needs)
        logger.info("Telegram bot is running. Press Ctrl+C to stop.")
        
        # Optional: Add a long-running task or keep-alive mechanism
        while True:
            await asyncio.sleep(3600)  # Sleep for an hour
    
    except Exception as e:
        logger.error(f"Error running Telegram bot: {e}")
    finally:
        # Ensure bot session is closed
        if 'telegram_bot' in locals():
            await telegram_bot.stop()

if __name__ == "__main__":
    asyncio.run(main())
