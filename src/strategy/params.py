"""Strategy parameter configuration and defaults"""

import logging
from typing import Dict, Any, Optional
from pydantic import BaseModel, Field, field_validator, model_validator
import yaml
import json

logger = logging.getLogger(__name__)


class StrategyParams(BaseModel):
    """Strategy parameters with validation"""
    
    # EMA parameters
    ema_fast_period: int = Field(default=20, ge=5, le=50, description="Fast EMA period")
    ema_slow_period: int = Field(default=50, ge=20, le=200, description="Slow EMA period")
    
    # RSI parameters
    rsi_period: int = Field(default=14, ge=5, le=30, description="RSI calculation period")
    rsi_long_min: float = Field(default=50.0, ge=30.0, le=70.0, description="Minimum RSI for long bias")
    rsi_short_max: float = Field(default=50.0, ge=30.0, le=70.0, description="Maximum RSI for short bias")
    
    # ATR parameters
    atr_period: int = Field(default=14, ge=5, le=30, description="ATR calculation period")
    atr_stop_multiplier: float = Field(default=2.0, ge=1.0, le=5.0, description="ATR multiplier for stop loss")
    
    # Pullback parameters
    swing_length: int = Field(default=5, ge=3, le=10, description="Swing point detection length")
    pullback_min_pct: float = Field(default=1.0, ge=0.5, le=5.0, description="Minimum pullback percentage")
    pullback_max_pct: float = Field(default=8.0, ge=5.0, le=15.0, description="Maximum pullback percentage")
    pullback_lookback: int = Field(default=20, ge=10, le=50, description="Pullback lookback period")
    
    # Take profit parameters
    tp1_risk_reward: float = Field(default=1.5, ge=1.0, le=5.0, description="First TP risk-reward ratio")
    tp2_risk_reward: float = Field(default=3.0, ge=2.0, le=10.0, description="Second TP risk-reward ratio")
    tp1_quantity_pct: float = Field(default=0.5, ge=0.1, le=1.0, description="First TP quantity percentage")
    tp2_quantity_pct: float = Field(default=0.5, ge=0.1, le=1.0, description="Second TP quantity percentage")
    
    # Signal quality parameters
    min_confidence: float = Field(default=0.6, ge=0.3, le=1.0, description="Minimum signal confidence")
    min_risk_reward: float = Field(default=1.2, ge=1.0, le=5.0, description="Minimum risk-reward ratio")
    
    # Data requirements
    min_data_points: int = Field(default=100, ge=50, le=500, description="Minimum data points required")
    
    @field_validator('ema_slow_period')
    @classmethod
    def slow_ema_must_be_greater_than_fast(cls, v, info):
        """Ensure slow EMA period is greater than fast EMA period"""
        values = info.data
        if 'ema_fast_period' in values and v <= values['ema_fast_period']:
            raise ValueError('Slow EMA period must be greater than fast EMA period')
        return v
    
    @field_validator('tp2_risk_reward')
    @classmethod
    def tp2_must_be_greater_than_tp1(cls, v, info):
        """Ensure TP2 risk-reward is greater than TP1"""
        values = info.data
        if 'tp1_risk_reward' in values and v <= values['tp1_risk_reward']:
            raise ValueError('TP2 risk-reward must be greater than TP1 risk-reward')
        return v
    
    @field_validator('pullback_max_pct')
    @classmethod
    def max_pullback_must_be_greater_than_min(cls, v, info):
        """Ensure max pullback is greater than min pullback"""
        values = info.data
        if 'pullback_min_pct' in values and v <= values['pullback_min_pct']:
            raise ValueError('Max pullback must be greater than min pullback')
        return v

    @model_validator(mode="before")
    @classmethod
    def validate_tp_quantities(cls, values):
        """Validate take profit quantities sum to <= 1.0"""
        tp1 = values.get('tp1_quantity_pct', 0)
        tp2 = values.get('tp2_quantity_pct', 0)
        if tp1 + tp2 > 1.0:
            raise ValueError('Total take profit quantities cannot exceed 100%')
        return values
        
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return self.dict()
        
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'StrategyParams':
        """Create from dictionary"""
        return cls(**data)
        
    @classmethod
    def from_yaml(cls, file_path: str) -> 'StrategyParams':
        """Load parameters from YAML file"""
        try:
            with open(file_path, 'r') as f:
                data = yaml.safe_load(f)
            return cls(**data)
        except Exception as e:
            logger.error(f"Failed to load parameters from {file_path}: {e}")
            raise
            
    @classmethod
    def from_json(cls, file_path: str) -> 'StrategyParams':
        """Load parameters from JSON file"""
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            return cls(**data)
        except Exception as e:
            logger.error(f"Failed to load parameters from {file_path}: {e}")
            raise
            
    def save_yaml(self, file_path: str) -> None:
        """Save parameters to YAML file"""
        try:
            with open(file_path, 'w') as f:
                yaml.dump(self.dict(), f, default_flow_style=False)
            logger.info(f"Saved parameters to {file_path}")
        except Exception as e:
            logger.error(f"Failed to save parameters to {file_path}: {e}")
            raise
            
    def save_json(self, file_path: str) -> None:
        """Save parameters to JSON file"""
        try:
            with open(file_path, 'w') as f:
                json.dump(self.dict(), f, indent=2)
            logger.info(f"Saved parameters to {file_path}")
        except Exception as e:
            logger.error(f"Failed to save parameters to {file_path}: {e}")
            raise


# Default parameter sets for different symbols/timeframes
DEFAULT_PARAMS = {
    'conservative': StrategyParams(
        ema_fast_period=20,
        ema_slow_period=50,
        rsi_period=14,
        rsi_long_min=52,
        rsi_short_max=48,
        atr_stop_multiplier=2.5,
        pullback_min_pct=2.0,
        pullback_max_pct=6.0,
        min_confidence=0.7,
        min_risk_reward=1.5
    ),
    'aggressive': StrategyParams(
        ema_fast_period=12,
        ema_slow_period=26,
        rsi_period=14,
        rsi_long_min=45,
        rsi_short_max=55,
        atr_stop_multiplier=1.8,
        pullback_min_pct=1.0,
        pullback_max_pct=8.0,
        min_confidence=0.5,
        min_risk_reward=1.2
    ),
    'scalping': StrategyParams(
        ema_fast_period=8,
        ema_slow_period=21,
        rsi_period=14,
        rsi_long_min=40,
        rsi_short_max=60,
        atr_stop_multiplier=1.5,
        pullback_min_pct=0.5,
        pullback_max_pct=5.0,  # Updated to meet minimum constraint
        min_confidence=0.4,
        min_risk_reward=1.0,
        tp1_risk_reward=1.0,
        tp2_risk_reward=2.0
    )
}

# Symbol-specific parameter overrides
SYMBOL_PARAMS = {
    'BTCUSDT': {
        'atr_stop_multiplier': 2.2,
        'pullback_max_pct': 8.0,
        'min_confidence': 0.65
    },
    'ETHUSDT': {
        'atr_stop_multiplier': 2.0,
        'pullback_max_pct': 7.0,
        'min_confidence': 0.6
    },
    'SOLUSDT': {
        'atr_stop_multiplier': 2.5,
        'pullback_max_pct': 10.0,
        'min_confidence': 0.55
    },
    'XAUUSD': {
        'ema_fast_period': 15,
        'ema_slow_period': 35,
        'atr_stop_multiplier': 1.8,
        'pullback_max_pct': 5.0,
        'min_confidence': 0.7
    }
}

# Timeframe-specific parameter overrides
TIMEFRAME_PARAMS = {
    '1m': {
        'ema_fast_period': 8,
        'ema_slow_period': 21,
        'atr_stop_multiplier': 1.5,
        'min_confidence': 0.4
    },
    '15m': {
        'ema_fast_period': 12,
        'ema_slow_period': 26,
        'atr_stop_multiplier': 2.0,
        'min_confidence': 0.6
    },
    '30m': {
        'ema_fast_period': 20,
        'ema_slow_period': 50,
        'atr_stop_multiplier': 2.2,
        'min_confidence': 0.65
    },
    '1h': {
        'ema_fast_period': 20,
        'ema_slow_period': 50,
        'atr_stop_multiplier': 2.5,
        'min_confidence': 0.7
    }
}


def get_default_params(
    style: str = 'conservative',
    symbol: Optional[str] = None,
    timeframe: Optional[str] = None
) -> StrategyParams:
    """
    Get default parameters with optional overrides
    
    Args:
        style: Parameter style ('conservative', 'aggressive', 'scalping')
        symbol: Symbol for symbol-specific overrides
        timeframe: Timeframe for timeframe-specific overrides
        
    Returns:
        StrategyParams with appropriate overrides applied
    """
    if style not in DEFAULT_PARAMS:
        logger.warning(f"Unknown style '{style}', using 'conservative'")
        style = 'conservative'
        
    # Start with base parameters
    params_dict = DEFAULT_PARAMS[style].dict()
    
    # Apply timeframe overrides
    if timeframe and timeframe in TIMEFRAME_PARAMS:
        params_dict.update(TIMEFRAME_PARAMS[timeframe])
        
    # Apply symbol overrides
    if symbol and symbol in SYMBOL_PARAMS:
        params_dict.update(SYMBOL_PARAMS[symbol])
        
    return StrategyParams(**params_dict)


def optimize_parameters_for_symbol(
    symbol: str,
    timeframe: str,
    historical_data: list,
    optimization_metric: str = 'sharpe_ratio'
) -> StrategyParams:
    """
    Optimize parameters for specific symbol and timeframe using Optuna (stub).
    
    Args:
        symbol: Trading symbol
        timeframe: Timeframe
        historical_data: Historical candle data
        optimization_metric: Metric to optimize
        
    Returns:
        Optimized StrategyParams
    """
    # TODO: Implement Optuna optimization sweep
    logger.info(f"Parameter optimization for {symbol} {timeframe} not yet implemented (Optuna stub)")
    return get_default_params('conservative', symbol, timeframe)


def validate_params_for_data(params: StrategyParams, data_length: int) -> bool:
    """
    Validate that parameters are suitable for given data length
    
    Args:
        params: Strategy parameters
        data_length: Length of available data
        
    Returns:
        True if parameters are valid for data length
    """
    required_length = max(
        params.ema_slow_period,
        params.rsi_period,
        params.atr_period,
        params.pullback_lookback,
        params.swing_length * 2
    ) + 10  # Add buffer
    
    if data_length < required_length:
        logger.error(f"Insufficient data: {data_length} < {required_length}")
        return False
        
    return True


def get_parameter_ranges_for_optimization() -> Dict[str, tuple]:
    """
    Get parameter ranges for optimization
    
    Returns:
        Dictionary with parameter names and (min, max) ranges
    """
    return {
        'ema_fast_period': (8, 30),
        'ema_slow_period': (20, 100),
        'rsi_period': (10, 20),
        'rsi_long_min': (45, 60),
        'rsi_short_max': (40, 55),
        'atr_stop_multiplier': (1.5, 3.0),
        'pullback_min_pct': (0.5, 3.0),
        'pullback_max_pct': (5.0, 12.0),
        'min_confidence': (0.4, 0.8),
        'min_risk_reward': (1.0, 2.5)
    }

