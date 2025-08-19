"""Pydantic settings configuration with environment variable support"""

import os
import logging
from typing import List, Optional, Dict, Any
from pathlib import Path
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
import yaml

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """Application settings with environment variable support"""
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        env_prefix="",
        env_nested_delimiter="__",
        env_ignore_empty=True,
        nested_model_default_partial_update=True,
        env_nested_max_split=2
    )
    
    # Application info
    app_name: str = "Fintrix AI"
    app_version: str = "1.0.0"
    debug: bool = False
    
    # Data directory
    data_dir: str = "./data"
    
    # Exchange settings
    exchange_id: str = "binance"
    sandbox_mode: bool = True
    
    # Binance API credentials
    binance_api_key: str = ""
    binance_secret_key: str = ""
    binance_testnet_api_key: str = ""
    binance_testnet_secret_key: str = ""
    
    # Binance API endpoints
    binance_api_endpoints: List[str] = [
        "https://api.binance.com",
        "https://api-gcp.binance.com",
        "https://api1.binance.com",
        "https://api2.binance.com",
        "https://api3.binance.com",
        "https://api4.binance.com"
    ]
    
    # Twelve Data API
    twelve_data_api_key: str = ""
    
    # Telegram Bot Configuration
    telegram_bot_token: str = Field(
        default=os.getenv("TELEGRAM_BOT_TOKEN", ""), 
        description="Telegram bot token for sending alerts"
    )
    telegram_chat_id: str = Field(
        default=os.getenv("TELEGRAM_CHAT_ID", ""), 
        description="Telegram chat ID for sending alerts"
    )
    
    # Database settings
    database_url: str = "sqlite:///./fintrix.db"
    redis_url: Optional[str] = None
    
    # Scanner settings
    scanner_symbols: List[str] = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT", "BNBUSDT", "LINKUSDT"]
    scanner_timeframes: List[str] = ["1m", "15m", "30m", "1h"]
    scanner_interval: int = 60  # Default scan interval in seconds
    max_positions: int = 5  # Maximum concurrent positions
    
    # Risk management
    max_risk_per_trade_pct: float = 1.0  # Default to 1% risk per trade
    max_portfolio_exposure_pct: float = 10.0  # Default to 10% max portfolio exposure
    max_daily_loss_pct: float = 5.0  # Default to 5% max daily loss
    min_risk_reward_ratio: float = 1.2  # Default to 1.2
    
    # Signal deduplication
    dedup_expiry_hours: int = 24  # Hours before signal expires from dedup cache
    
    # Logging
    log_level: str = "INFO"
    json_logging: bool = False
    log_format: str = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

    # Correlation filter
    max_correlation_threshold: float = 0.8  # Default to 0.8 max correlation

    # Concurrency
    max_concurrent_requests: int = 8  # Default to 8 concurrent requests

    # Request timeout
    request_timeout: int = 30  # Default to 30 seconds

    # Retry logic
    retry_attempts: int = 3  # Default to 3 retry attempts

    # Initial trading capital
    initial_capital: float = 10000.0  # Default to $10,000

    # Trading commission rate
    commission_rate: float = 0.001  # Default to 0.1%

    # Slippage rate
    slippage_rate: float = 0.0005  # Default to 0.05%

    # Dashboard port
    dashboard_port: int = 8501  # Default Streamlit port

    # Dashboard host
    dashboard_host: str = 'localhost'  # Default host for dashboard

    # Symbol-specific parameter overrides
    symbol_params: dict = Field(default_factory=dict)

    # Timeframe-specific overrides
    timeframe_overrides: dict = Field(default_factory=dict)

    # Alerts, database, cache, features, optimization, advanced, telegram
    alerts: dict = Field(default_factory=dict)
    database: dict = Field(default_factory=dict)
    cache: dict = Field(default_factory=dict)
    features: dict = Field(default_factory=dict)
    optimization: dict = Field(default_factory=dict)
    advanced: dict = Field(default_factory=dict)
    telegram: dict = Field(default_factory=dict)

    # Use Binance websocket only
    use_binance_websocket_only: bool = False


    def __init__(self, **data):
        # Manually parse environment variables
        scanner_symbols_env = os.environ.get('SCANNER_SYMBOLS')
        scanner_timeframes_env = os.environ.get('SCANNER_TIMEFRAMES')
        scanner_interval_env = os.environ.get('SCANNER_INTERVAL')
        max_positions_env = os.environ.get('MAX_POSITIONS')

        # Prepare data dictionary with environment variable overrides
        if scanner_symbols_env:
            data['scanner_symbols'] = [
                symbol.strip() for symbol in scanner_symbols_env.split(',') 
                if symbol.strip()
            ]
        
        if scanner_timeframes_env:
            data['scanner_timeframes'] = [
                timeframe.strip() for timeframe in scanner_timeframes_env.split(',') 
                if timeframe.strip()
            ]
        
        if scanner_interval_env:
            data['scanner_interval'] = int(scanner_interval_env)
        
        if max_positions_env:
            data['max_positions'] = int(max_positions_env)
        
        # Call parent constructor
        super().__init__(**data)

    def validate_api_keys(self) -> Dict[str, bool]:
        """Validate that required API keys are present"""
        validation = {
            'binance_keys': bool(self.binance_api_key and self.binance_secret_key),
            'binance_testnet_keys': bool(self.binance_testnet_api_key and self.binance_testnet_secret_key),
            'twelve_data_key': bool(self.twelve_data_api_key),
            'telegram_bot': bool(self.telegram_bot_token and self.telegram_chat_id)
        }
        
        # Log missing keys
        missing_keys = [key for key, valid in validation.items() if not valid]
        if missing_keys:
            logger.warning(f"Missing API keys: {missing_keys}")
            
        return validation

    def validate_config(self) -> None:
        """Validate critical config values at startup."""
        errors = []
        # Allow skipping Binance API key validation if using websocket only
        use_ws_only = getattr(self, 'use_binance_websocket_only', False)
        if not use_ws_only:
            if not self.binance_api_key or not self.binance_secret_key:
                errors.append("Missing Binance API keys.")
            if not self.binance_testnet_api_key or not self.binance_testnet_secret_key:
                errors.append("Missing Binance Testnet API keys.")
        if not self.twelve_data_api_key:
            errors.append("Missing Twelve Data API key.")
        if not self.telegram_bot_token or not self.telegram_chat_id:
            errors.append("Missing Telegram bot token or chat ID.")
        if self.dedup_expiry_hours < 1:
            errors.append("dedup_expiry_hours must be >= 1.")
        if errors:
            for err in errors:
                logger.error(f"Config error: {err}")
            raise ValueError("Critical configuration errors detected. See logs.")

    def get_summary(self) -> Dict[str, Any]:
        """Get configuration summary for logging"""
        return {
            'app_name': self.app_name,
            'version': self.app_version,
            'debug': self.debug,
            'sandbox': self.sandbox_mode,
            'exchange': self.exchange_id,
            'symbols_count': len(self.scanner_symbols),
            'timeframes_count': len(self.scanner_timeframes),
            'scanner_interval': self.scanner_interval,
            'max_positions': self.max_positions,
        }

# Global settings instance
_settings: Optional[Settings] = None

def get_settings() -> Settings:
    """Get global settings instance"""
    global _settings
    
    if _settings is None:
        _settings = Settings()
        
        # Load from YAML if exists
        yaml_path = Path("config.yaml")
        if yaml_path.exists():
            with open(yaml_path, "r") as f:
                yaml_config = yaml.safe_load(f)
                for key, value in yaml_config.items():
                    setattr(_settings, key, value)
        
        # Validate configuration
        validation = _settings.validate_api_keys()
        logger.info(f"Settings loaded: {_settings.get_summary()}")
        logger.info(f"API key validation: {validation}")
        # Call config validation and fail fast if needed
        _settings.validate_config()
        
    return _settings

def reload_settings() -> Settings:
    """Reload settings (useful for testing)"""
    global _settings
    _settings = None
    return get_settings()
