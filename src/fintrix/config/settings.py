"""Configuration management using Pydantic Settings."""

import os
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ExchangeConfig(BaseModel):
    """Exchange configuration."""
    
    api_key: str
    secret_key: str
    sandbox: bool = False
    rate_limit: int = 1200  # requests per minute


class TelegramConfig(BaseModel):
    """Telegram bot configuration."""
    
    bot_token: str
    chat_id: str
    enabled: bool = True
    retry_attempts: int = 3
    retry_delay: float = 1.0


class RiskConfig(BaseModel):
    """Risk management configuration."""
    
    max_risk_per_trade: float = Field(default=0.02, ge=0.001, le=0.1)
    max_portfolio_exposure: float = Field(default=0.10, ge=0.01, le=1.0)
    daily_loss_limit: float = Field(default=0.05, ge=0.01, le=0.5)
    position_size_method: str = Field(default="fixed_pct", pattern="^(fixed_pct|atr_based)$")


class DataConfig(BaseModel):
    """Data storage and processing configuration."""
    
    data_dir: Path = Path("./data")
    raw_dir: Optional[Path] = None
    processed_dir: Optional[Path] = None
    cache_ttl_minutes: int = 5
    file_format: str = Field(default="parquet", pattern="^(parquet|csv)$")
    
    def __post_init__(self) -> None:
        """Set default subdirectories if not provided."""
        if not self.raw_dir:
            self.raw_dir = self.data_dir / "raw"
        if not self.processed_dir:
            self.processed_dir = self.data_dir / "processed"


class Settings(BaseSettings):
    """Main application settings."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )
    
    # API Keys
    binance_api_key: str = Field(default="", description="Binance API key")
    binance_secret_key: str = Field(default="", description="Binance secret key")
    binance_testnet_api_key: str = Field(default="", description="Binance Testnet API key")
    binance_testnet_secret_key: str = Field(default="", description="Binance Testnet secret key")
    twelve_data_api_key: str = Field(default="", description="Twelve Data API key")
    telegram_bot_token: str = Field(default="", description="Telegram bot token")
    telegram_chat_id: str = Field(default="", description="Telegram chat ID")
    
    # Database
    database_url: str = Field(default="sqlite:///./data/fintrix.db")
    redis_url: str = Field(default="redis://localhost:6379/0")
    
    # Logging
    log_level: str = Field(default="INFO", pattern="^(DEBUG|INFO|WARNING|ERROR|CRITICAL)$")
    log_format: str = Field(default="json", pattern="^(json|text)$")
    
    # Trading Assets
    crypto_symbols: List[str] = Field(default=[
        "BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT",
        "ADAUSDT", "DOGEUSDT", "BNBUSDT", "LINKUSDT"
    ])
    forex_symbols: List[str] = Field(default=["XAUUSD"])
    timeframes: List[str] = Field(default=["1m", "15m", "30m", "1h"])
    
    # Risk Management
    max_risk_per_trade: float = Field(default=0.02, ge=0.001, le=0.1)
    max_portfolio_exposure: float = Field(default=0.10, ge=0.01, le=1.0)
    daily_loss_limit: float = Field(default=0.05, ge=0.01, le=0.5)
    
    # Data Configuration
    data_dir: str = Field(default="./data")
    cache_ttl_minutes: int = Field(default=5, ge=1, le=60)
    
    # Scanner Configuration
    scan_sleep_seconds: int = Field(default=300, ge=10, le=3600)
    dedup_ttl_hours: int = Field(default=24, ge=1, le=168)
    
    @property
    def exchange_config(self) -> ExchangeConfig:
        """Get exchange configuration."""
        return ExchangeConfig(
            api_key=self.binance_api_key,
            secret_key=self.binance_secret_key,
            sandbox=False
        )
    
    @property
    def testnet_config(self) -> ExchangeConfig:
        """Get testnet configuration."""
        return ExchangeConfig(
            api_key=self.binance_testnet_api_key,
            secret_key=self.binance_testnet_secret_key,
            sandbox=True
        )
    
    @property
    def telegram_config(self) -> TelegramConfig:
        """Get Telegram configuration."""
        return TelegramConfig(
            bot_token=self.telegram_bot_token,
            chat_id=self.telegram_chat_id,
            enabled=bool(self.telegram_bot_token and self.telegram_chat_id)
        )
    
    @property
    def risk_config(self) -> RiskConfig:
        """Get risk management configuration."""
        return RiskConfig(
            max_risk_per_trade=self.max_risk_per_trade,
            max_portfolio_exposure=self.max_portfolio_exposure,
            daily_loss_limit=self.daily_loss_limit
        )
    
    @property
    def data_config(self) -> DataConfig:
        """Get data configuration."""
        return DataConfig(
            data_dir=Path(self.data_dir),
            cache_ttl_minutes=self.cache_ttl_minutes
        )
    
    def create_directories(self) -> None:
        """Create necessary directories."""
        data_config = self.data_config
        data_config.data_dir.mkdir(parents=True, exist_ok=True)
        if data_config.raw_dir:
            data_config.raw_dir.mkdir(parents=True, exist_ok=True)
        if data_config.processed_dir:
            data_config.processed_dir.mkdir(parents=True, exist_ok=True)


# Global settings instance
settings = Settings()
