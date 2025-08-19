import asyncio
import logging
from datetime import datetime, timezone
from src.alerts.telegram import TelegramBot
from src.config.settings import get_settings
from src.data.schema import Signal, Direction, TakeProfitLevel

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

async def create_test_signal() -> Signal:
    """Create a sample trading signal for testing"""
    now = datetime.now(timezone.utc)
    
    return Signal(
        symbol="BTCUSDT",
        timeframe="1h",
        direction=Direction.LONG,
        timestamp=now,
        bar_open_time=now,
        entry_price=70000.00,
        stop_loss=69500.00,
        take_profits=[
            TakeProfitLevel(price=71000.00, quantity_pct=0.5),
            TakeProfitLevel(price=72000.00, quantity_pct=0.3),
            TakeProfitLevel(price=73000.00, quantity_pct=0.2)
        ],
        risk_reward_ratio=2.5,
        confidence=0.75,
        strategy_params={
            "ema_fast": 10,
            "ema_slow": 50,
            "rsi_period": 14,
            "atr_stop_mult": 2.0
        }
    )

async def main():
    try:
        # Get application settings
        settings = get_settings()
        
        # Initialize Telegram bot
        telegram_bot = TelegramBot(settings)
        
        # Start the bot session
        await telegram_bot.start()
        
        # Create test signal
        test_signal = await create_test_signal()
        
        # Send signal alert
        success = await telegram_bot.send_signal_alert(test_signal)
        
        if success:
            logger.info("Test signal sent successfully!")
        else:
            logger.error("Failed to send test signal")
        
    except Exception as e:
        logger.error(f"Error sending test signal: {e}")
    finally:
        # Ensure bot session is closed
        if 'telegram_bot' in locals():
            await telegram_bot.stop()

if __name__ == "__main__":
    asyncio.run(main())
