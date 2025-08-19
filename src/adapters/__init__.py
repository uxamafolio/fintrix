"""Data adapters for external market data providers"""

from .ccxt_client import CCXTClient
from .gold_provider import TwelveDataProvider

__all__ = ["CCXTClient", "TwelveDataProvider"]
