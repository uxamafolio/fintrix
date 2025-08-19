"""Pydantic models for data structures."""

from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Union

import numpy as np
from pydantic import BaseModel, Field, validator


class Direction(str, Enum):
    """Trade direction enum."""
    LONG = "LONG"
    SHORT = "SHORT"
    NO_TRADE = "NO_TRADE"


class Timeframe(str, Enum):
    """Supported timeframes."""
    ONE_MINUTE = "1m"
    FIFTEEN_MINUTES = "15m"
    THIRTY_MINUTES = "30m"
    ONE_HOUR = "1h"
    FOUR_HOURS = "4h"
    ONE_DAY = "1d"


class Candle(BaseModel):
    """OHLCV candlestick data model."""
    
    symbol: str
    timeframe: str
    open_time: datetime
    close_time: datetime
    open: float = Field(..., gt=0)
    high: float = Field(..., gt=0)
    low: float = Field(..., gt=0)
    close: float = Field(..., gt=0)
    volume: float = Field(..., ge=0)
    
    @validator('high')
    def high_must_be_highest(cls, v: float, values: Dict) -> float:
        """Validate that high is the highest price."""
        if 'low' in values and v < values['low']:
            raise ValueError('high must be >= low')
        return v
    
    @validator('low')
    def low_must_be_lowest(cls, v: float, values: Dict) -> float:
        """Validate that low is the lowest price."""
        if 'high' in values and v > values['high']:
            raise ValueError('low must be <= high')
        return v


class Signal(BaseModel):
    """Trading signal model."""
    
    symbol: str
    timeframe: str
    direction: Direction
    entry: float = Field(..., gt=0)
    stop_loss: float = Field(..., gt=0)
    take_profits: List[float] = Field(..., min_items=1)
    risk_reward: float = Field(..., gt=0)
    confidence: float = Field(..., ge=0, le=1)
    bar_open_time: datetime
    params_hash: str
    
    # Strategy parameters that generated this signal
    strategy_params: Optional[Dict[str, Union[str, int, float]]] = None
    
    # Technical indicators values at signal time
    indicators: Optional[Dict[str, float]] = None
    
    @validator('take_profits')
    def validate_take_profits(cls, v: List[float], values: Dict) -> List[float]:
        """Validate take profit levels."""
        if not v:
            raise ValueError('At least one take profit level required')
        
        direction = values.get('direction')
        entry = values.get('entry')
        
        if direction and entry:
            if direction == Direction.LONG:
                for tp in v:
                    if tp <= entry:
                        raise ValueError('TP levels must be above entry for LONG')
            elif direction == Direction.SHORT:
                for tp in v:
                    if tp >= entry:
                        raise ValueError('TP levels must be below entry for SHORT')
        
        return sorted(v, reverse=(direction == Direction.SHORT))


class Position(BaseModel):
    """Trading position model."""
    
    id: str
    symbol: str
    direction: Direction
    entry_price: float = Field(..., gt=0)
    size: float = Field(..., gt=0)
    stop_loss: float = Field(..., gt=0)
    take_profits: List[float]
    
    # Position state
    status: str = Field(default="open")  # open, closed, partially_closed
    remaining_size: float = Field(..., gt=0)
    avg_exit_price: Optional[float] = None
    
    # Timestamps
    entry_time: datetime
    exit_time: Optional[datetime] = None
    
    # PnL tracking
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0
    
    # Risk metrics
    risk_amount: float = Field(..., gt=0)
    max_risk_pct: float = Field(..., gt=0, le=1)


class Trade(BaseModel):
    """Completed trade model."""
    
    id: str
    symbol: str
    direction: Direction
    entry_price: float = Field(..., gt=0)
    exit_price: float = Field(..., gt=0)
    size: float = Field(..., gt=0)
    
    # Timestamps
    entry_time: datetime
    exit_time: datetime
    
    # Performance metrics
    pnl: float
    pnl_pct: float
    commission: float = Field(default=0.0, ge=0)
    
    # Trade metadata
    exit_reason: str  # tp1, tp2, stop_loss, manual
    bars_held: int = Field(..., ge=1)
    strategy_params: Optional[Dict[str, Union[str, int, float]]] = None


class BacktestResult(BaseModel):
    """Comprehensive backtest results."""
    
    # Test configuration
    symbol: str
    timeframe: str
    start_date: datetime
    end_date: datetime
    initial_capital: float = Field(..., gt=0)
    
    # Performance metrics
    final_capital: float = Field(..., gt=0)
    total_return_pct: float
    cagr_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    
    # Trading statistics
    total_trades: int = Field(..., ge=0)
    winning_trades: int = Field(..., ge=0)
    losing_trades: int = Field(..., ge=0)
    win_rate_pct: float = Field(..., ge=0, le=100)
    
    # PnL statistics
    avg_win_pct: float
    avg_loss_pct: float
    profit_factor: float = Field(..., ge=0)
    
    # Risk metrics
    volatility_pct: float = Field(..., ge=0)
    max_consecutive_losses: int = Field(..., ge=0)
    
    # Trade details
    trades: List[Trade] = Field(default_factory=list)
    equity_curve: List[Dict[str, Union[datetime, float]]] = Field(default_factory=list)
    
    @property
    def is_profitable(self) -> bool:
        """Check if backtest was profitable."""
        return self.total_return_pct > 0
    
    @property
    def risk_adjusted_return(self) -> float:
        """Calculate risk-adjusted return (return/max_drawdown)."""
        if self.max_drawdown_pct == 0:
            return float('inf') if self.total_return_pct > 0 else 0
        return self.total_return_pct / abs(self.max_drawdown_pct)


class MarketData(BaseModel):
    """Market data container."""
    
    symbol: str
    timeframe: str
    candles: List[Candle]
    last_updated: datetime
    
    def to_arrays(self) -> Dict[str, np.ndarray]:
        """Convert to numpy arrays for indicator calculations."""
        return {
            'open': np.array([c.open for c in self.candles]),
            'high': np.array([c.high for c in self.candles]),
            'low': np.array([c.low for c in self.candles]),
            'close': np.array([c.close for c in self.candles]),
            'volume': np.array([c.volume for c in self.candles]),
            'timestamp': np.array([c.open_time for c in self.candles])
        }
