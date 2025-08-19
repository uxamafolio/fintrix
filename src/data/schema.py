"""Pydantic data models for trading system"""

from datetime import datetime
from enum import Enum
from typing import List, Optional, Dict, Any
from decimal import Decimal
import hashlib
import json
from pydantic import BaseModel, Field, validator


class Direction(str, Enum):
    """Trade direction enum"""
    LONG = "LONG"
    SHORT = "SHORT"
    NO_TRADE = "NO_TRADE"


class OrderType(str, Enum):
    """Order type enum"""
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"


class OrderStatus(str, Enum):
    """Order status enum"""
    PENDING = "pending"
    OPEN = "open"
    CLOSED = "closed"
    CANCELED = "canceled"
    FILLED = "filled"
    PARTIALLY_FILLED = "partially_filled"


class Candle(BaseModel):
    """OHLCV candle data"""
    symbol: str
    timeframe: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    
    @validator('timestamp')
    def timestamp_must_be_utc(cls, v):
        """Ensure timestamp is UTC"""
        if v.tzinfo is None:
            raise ValueError('Timestamp must be timezone-aware')
        return v.astimezone(tz=None).replace(tzinfo=None) if v.tzinfo else v
        
    @validator('open', 'high', 'low', 'close', 'volume')
    def prices_must_be_positive(cls, v):
        """Ensure prices are positive"""
        if v < 0:
            raise ValueError('Prices and volume must be non-negative')
        return v
        
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class TakeProfitLevel(BaseModel):
    """Take profit level with price and quantity percentage"""
    price: float
    quantity_pct: float = Field(ge=0.0, le=1.0, description="Percentage of position to close (0.0-1.0)")
    
    @validator('price')
    def price_must_be_positive(cls, v):
        if v <= 0:
            raise ValueError('Take profit price must be positive')
        return v


class Signal(BaseModel):
    """Trading signal with entry, stop loss, and take profit levels"""
    symbol: str
    timeframe: str
    direction: Direction
    timestamp: datetime
    bar_open_time: datetime
    entry_price: float
    stop_loss: float
    take_profits: List[TakeProfitLevel]
    risk_reward_ratio: float
    confidence: float = Field(ge=0.0, le=1.0, description="Signal confidence (0.0-1.0)")
    strategy_params: Dict[str, Any] = Field(default_factory=dict)
    
    @validator('timestamp', 'bar_open_time')
    def timestamps_must_be_utc(cls, v):
        """Ensure timestamps are UTC"""
        if v.tzinfo is None:
            raise ValueError('Timestamps must be timezone-aware')
        return v
        
    @validator('entry_price', 'stop_loss')
    def prices_must_be_positive(cls, v):
        """Ensure prices are positive"""
        if v <= 0:
            raise ValueError('Prices must be positive')
        return v
        
    @validator('take_profits')
    def validate_take_profits(cls, v, values):
        """Validate take profit levels"""
        if not v:
            raise ValueError('At least one take profit level is required')
            
        # Check total quantity doesn't exceed 100%
        total_qty = sum(tp.quantity_pct for tp in v)
        if total_qty > 1.0:
            raise ValueError('Total take profit quantity cannot exceed 100%')
            
        # Check price ordering based on direction
        direction = values.get('direction')
        entry_price = values.get('entry_price')
        
        if direction and entry_price:
            for tp in v:
                if direction == Direction.LONG and tp.price <= entry_price:
                    raise ValueError('Long take profit prices must be above entry price')
                elif direction == Direction.SHORT and tp.price >= entry_price:
                    raise ValueError('Short take profit prices must be below entry price')
                    
        return v
        
    @property
    def signal_key(self) -> str:
        """Generate deterministic signal key for deduplication"""
        key_data = {
            'symbol': self.symbol,
            'timeframe': self.timeframe,
            'bar_open_time': self.bar_open_time.isoformat(),
            'direction': self.direction.value,
            'entry_price': round(self.entry_price, 8),
            'stop_loss': round(self.stop_loss, 8),
            'take_profits': [
                {'price': round(tp.price, 8), 'qty_pct': tp.quantity_pct}
                for tp in self.take_profits
            ]
        }
        
        key_str = json.dumps(key_data, sort_keys=True)
        return hashlib.sha256(key_str.encode()).hexdigest()[:16]
        
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class Trade(BaseModel):
    """Individual trade execution record"""
    trade_id: str
    signal_key: str
    symbol: str
    direction: Direction
    entry_time: datetime
    entry_price: float
    quantity: float
    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None  # "stop_loss", "take_profit_1", "take_profit_2", etc.
    pnl: Optional[float] = None
    pnl_pct: Optional[float] = None
    commission: float = 0.0
    slippage: float = 0.0
    status: OrderStatus = OrderStatus.OPEN
    
    @validator('entry_time', 'exit_time')
    def timestamps_must_be_utc(cls, v):
        """Ensure timestamps are UTC"""
        if v and v.tzinfo is None:
            raise ValueError('Timestamps must be timezone-aware')
        return v
        
    @property
    def is_closed(self) -> bool:
        """Check if trade is closed"""
        return self.status in [OrderStatus.CLOSED, OrderStatus.FILLED]
        
    @property
    def is_profitable(self) -> bool:
        """Check if trade is profitable"""
        return self.pnl is not None and self.pnl > 0
        
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat() if v else None
        }


class Position(BaseModel):
    """Current position state"""
    symbol: str
    direction: Direction
    entry_time: datetime
    entry_price: float
    quantity: float
    unrealized_pnl: float = 0.0
    unrealized_pnl_pct: float = 0.0
    stop_loss: Optional[float] = None
    take_profits: List[TakeProfitLevel] = Field(default_factory=list)
    signal_key: str
    
    @validator('entry_time')
    def timestamp_must_be_utc(cls, v):
        """Ensure timestamp is UTC"""
        if v.tzinfo is None:
            raise ValueError('Timestamp must be timezone-aware')
        return v
        
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class BacktestResult(BaseModel):
    """Comprehensive backtest results"""
    start_date: datetime
    end_date: datetime
    initial_capital: float
    final_capital: float
    total_return: float
    total_return_pct: float
    
    # Trade statistics
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    
    # Performance metrics
    profit_factor: float
    max_drawdown: float
    max_drawdown_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    
    # Additional metrics
    avg_trade_duration_hours: float
    max_consecutive_wins: int
    max_consecutive_losses: int
    largest_win: float
    largest_loss: float
    
    # Risk metrics
    value_at_risk_95: float
    conditional_var_95: float
    
    # Trade breakdown
    trades: List[Trade]
    equity_curve: List[Dict[str, Any]] = Field(default_factory=list)
    
    @validator('start_date', 'end_date')
    def timestamps_must_be_utc(cls, v):
        """Ensure timestamps are UTC"""
        if v.tzinfo is None:
            raise ValueError('Timestamps must be timezone-aware')
        return v
        
    @property
    def cagr(self) -> float:
        """Calculate Compound Annual Growth Rate"""
        if self.total_return_pct <= -100:
            return -100.0
            
        days = (self.end_date - self.start_date).days
        if days <= 0:
            return 0.0
            
        years = days / 365.25
        if years <= 0:
            return 0.0
            
        return (((1 + self.total_return_pct / 100) ** (1 / years)) - 1) * 100
        
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class MarketDataSnapshot(BaseModel):
    """Real-time market data snapshot"""
    symbol: str
    timestamp: datetime
    bid: Optional[float] = None
    ask: Optional[float] = None
    last: Optional[float] = None
    volume_24h: Optional[float] = None
    change_24h: Optional[float] = None
    change_24h_pct: Optional[float] = None
    
    @validator('timestamp')
    def timestamp_must_be_utc(cls, v):
        """Ensure timestamp is UTC"""
        if v.tzinfo is None:
            raise ValueError('Timestamp must be timezone-aware')
        return v
        
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }
