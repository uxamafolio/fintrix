"""Composite technical strategy combining EMA, RSI, Pullback, and ATR"""

import logging
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any
from src.data.schema import Candle, Signal, Direction, TakeProfitLevel
from src.indicators.ema import calculate_ema, ema_crossover_signals
from src.indicators.rsi import calculate_rsi, rsi_trend_filter
from src.indicators.atr import calculate_atr, atr_stop_loss_levels
from src.indicators.swings import find_swing_points, calculate_pullback, validate_pullback_entry
from src.strategy.params import StrategyParams

logger = logging.getLogger(__name__)


class CompositeStrategy:
    """
    Composite technical strategy that combines:
    - EMA crossover (fast/slow)
    - RSI filter for trend bias
    - Pullback validation
    - ATR-based stops and position sizing
    """
    
    def __init__(self, params: StrategyParams):
        self.params = params
        
    def generate_signal(
        self, 
        candles: List[Candle],
        current_time: Optional[datetime] = None
    ) -> Optional[Signal]:
        """
        Generate trading signal based on composite strategy
        
        Args:
            candles: Historical candle data (should be enough for all indicators)
            current_time: Current timestamp for signal generation
            
        Returns:
            Signal object or None if no signal
        """
        if len(candles) < self.params.min_data_points:
            logger.warning(f"Insufficient data: {len(candles)} < {self.params.min_data_points}")
            return None
            
        try:
            # Calculate all indicators
            indicators = self._calculate_indicators(candles)
            
            # Get current index (last complete bar)
            current_idx = len(candles) - 1
            current_candle = candles[current_idx]
            
            # Check all signal conditions
            signal_result = self._evaluate_signal_conditions(
                candles, indicators, current_idx
            )
            
            if signal_result['direction'] == Direction.NO_TRADE:
                return None
                
            # Calculate entry, stop loss, and take profit levels
            levels = self._calculate_trade_levels(
                candles, indicators, current_idx, signal_result['direction']
            )
            
            if not levels:
                return None
                
            # Create signal
            signal = Signal(
                symbol=current_candle.symbol,
                timeframe=current_candle.timeframe,
                direction=signal_result['direction'],
                timestamp=current_time or datetime.now(timezone.utc),
                bar_open_time=current_candle.timestamp,
                entry_price=levels['entry'],
                stop_loss=levels['stop_loss'],
                take_profits=levels['take_profits'],
                risk_reward_ratio=levels['risk_reward'],
                confidence=signal_result['confidence'],
                strategy_params=self._get_signal_params()
            )
            
            logger.info(f"Generated {signal.direction.value} signal for {signal.symbol} at {signal.entry_price}")
            return signal
            
        except Exception as e:
            logger.error(f"Error generating signal: {e}")
            return None
            
    def _calculate_indicators(self, candles: List[Candle]) -> Dict[str, Any]:
        """Calculate all required technical indicators"""
        indicators = {}
        
        # EMA calculations
        fast_ema = calculate_ema(candles, self.params.ema_fast_period)
        slow_ema = calculate_ema(candles, self.params.ema_slow_period)
        ema_signals = ema_crossover_signals(fast_ema, slow_ema)
        
        indicators['fast_ema'] = fast_ema
        indicators['slow_ema'] = slow_ema
        indicators['ema_signals'] = ema_signals
        
        # RSI calculation
        rsi_values = calculate_rsi(candles, self.params.rsi_period)
        rsi_bias = rsi_trend_filter(
            rsi_values, 
            self.params.rsi_long_min, 
            self.params.rsi_short_max
        )
        
        indicators['rsi'] = rsi_values
        indicators['rsi_bias'] = rsi_bias
        
        # ATR calculation
        atr_values = calculate_atr(candles, self.params.atr_period)
        indicators['atr'] = atr_values
        
        # Swing points and pullback
        swing_data = find_swing_points(candles, self.params.swing_length)
        pullbacks = calculate_pullback(
            candles, 
            swing_data['swing_highs'],
            swing_data['swing_lows'],
            self.params.pullback_lookback
        )
        
        indicators['swing_highs'] = swing_data['swing_highs']
        indicators['swing_lows'] = swing_data['swing_lows']
        indicators['pullbacks'] = pullbacks
        
        return indicators
        
    def _evaluate_signal_conditions(
        self, 
        candles: List[Candle],
        indicators: Dict[str, Any],
        current_idx: int
    ) -> Dict[str, Any]:
        """Evaluate all signal conditions and determine direction"""
        
        # Initialize result
        result = {
            'direction': Direction.NO_TRADE,
            'confidence': 0.0,
            'reasons': []
        }
        
        # Get current values
        current_candle = candles[current_idx]
        fast_ema_curr = indicators['fast_ema'][current_idx]
        slow_ema_curr = indicators['slow_ema'][current_idx]
        ema_signal = indicators['ema_signals'][current_idx]
        rsi_curr = indicators['rsi'][current_idx]
        rsi_bias = indicators['rsi_bias'][current_idx]
        pullback_curr = indicators['pullbacks'][current_idx]
        atr_curr = indicators['atr'][current_idx]
        
        # Check if we have valid indicator values
        if any(val is None for val in [fast_ema_curr, slow_ema_curr, rsi_curr, atr_curr]):
            return result
            
        confidence_score = 0.0
        
        # 1. EMA Crossover Signal (30% weight)
        if ema_signal == 'bullish':
            result['reasons'].append('EMA bullish crossover')
            confidence_score += 0.3
            trend_direction = 'bullish'
        elif ema_signal == 'bearish':
            result['reasons'].append('EMA bearish crossover')
            confidence_score += 0.3
            trend_direction = 'bearish'
        else:
            # No fresh crossover, check current EMA alignment
            if fast_ema_curr > slow_ema_curr:
                trend_direction = 'bullish'
                result['reasons'].append('EMA bullish alignment')
                confidence_score += 0.1
            else:
                trend_direction = 'bearish'
                result['reasons'].append('EMA bearish alignment')
                confidence_score += 0.1
                
        # 2. RSI Filter (25% weight)
        if rsi_bias == 'bullish' and trend_direction == 'bullish':
            result['reasons'].append(f'RSI bullish bias ({rsi_curr:.1f})')
            confidence_score += 0.25
        elif rsi_bias == 'bearish' and trend_direction == 'bearish':
            result['reasons'].append(f'RSI bearish bias ({rsi_curr:.1f})')
            confidence_score += 0.25
        elif rsi_bias != trend_direction:
            # RSI conflicts with trend
            confidence_score -= 0.1
            result['reasons'].append(f'RSI conflict ({rsi_curr:.1f})')
            
        # 3. Pullback Validation (25% weight)
        pullback_valid = False
        if pullback_curr is not None:
            if trend_direction == 'bullish':
                # For long trades, want pullback from swing high
                pullback_valid = validate_pullback_entry(
                    current_candle.close,
                    current_candle.high,  # Simplified, should use actual swing high
                    pullback_curr,
                    self.params.pullback_min_pct,
                    self.params.pullback_max_pct,
                    'long'
                )
            else:
                # For short trades, want pullback from swing low
                pullback_valid = validate_pullback_entry(
                    current_candle.close,
                    current_candle.low,  # Simplified, should use actual swing low
                    abs(pullback_curr) if pullback_curr < 0 else 0,
                    self.params.pullback_min_pct,
                    self.params.pullback_max_pct,
                    'short'
                )
                
        if pullback_valid:
            result['reasons'].append(f'Valid pullback ({pullback_curr:.1f}%)')
            confidence_score += 0.25
        else:
            # Reduce confidence if no valid pullback
            confidence_score -= 0.1
            
        # 4. Volume Confirmation (10% weight) - Simple volume filter
        if current_idx > 0:
            prev_volume = candles[current_idx - 1].volume
            curr_volume = current_candle.volume
            
            if curr_volume > prev_volume * 1.2:  # 20% volume increase
                result['reasons'].append('Volume confirmation')
                confidence_score += 0.1
                
        # 5. Price Action Confirmation (10% weight)
        if trend_direction == 'bullish':
            if current_candle.close > current_candle.open:  # Bullish candle
                result['reasons'].append('Bullish price action')
                confidence_score += 0.1
        else:
            if current_candle.close < current_candle.open:  # Bearish candle
                result['reasons'].append('Bearish price action')
                confidence_score += 0.1
                
        # Determine final direction based on confidence threshold
        result['confidence'] = min(1.0, max(0.0, confidence_score))
        
        if confidence_score >= self.params.min_confidence:
            if trend_direction == 'bullish':
                result['direction'] = Direction.LONG
            else:
                result['direction'] = Direction.SHORT
                
        return result
        
    def _calculate_trade_levels(
        self,
        candles: List[Candle],
        indicators: Dict[str, Any],
        current_idx: int,
        direction: Direction
    ) -> Optional[Dict[str, Any]]:
        """Calculate entry, stop loss, and take profit levels"""
        
        current_candle = candles[current_idx]
        atr_curr = indicators['atr'][current_idx]
        
        if atr_curr is None:
            logger.warning("No ATR value available for level calculation")
            return None
            
        # Entry price (current close or next open)
        entry_price = current_candle.close
        
        # Calculate ATR-based stop loss
        stop_distance = atr_curr * self.params.atr_stop_multiplier
        
        if direction == Direction.LONG:
            stop_loss = entry_price - stop_distance
            
            # Take profit levels
            tp1_distance = stop_distance * self.params.tp1_risk_reward
            tp2_distance = stop_distance * self.params.tp2_risk_reward
            
            tp1_price = entry_price + tp1_distance
            tp2_price = entry_price + tp2_distance
            
        else:  # SHORT
            stop_loss = entry_price + stop_distance
            
            # Take profit levels
            tp1_distance = stop_distance * self.params.tp1_risk_reward
            tp2_distance = stop_distance * self.params.tp2_risk_reward
            
            tp1_price = entry_price - tp1_distance
            tp2_price = entry_price - tp2_distance
            
        # Create take profit levels
        take_profits = [
            TakeProfitLevel(price=tp1_price, quantity_pct=self.params.tp1_quantity_pct),
            TakeProfitLevel(price=tp2_price, quantity_pct=self.params.tp2_quantity_pct)
        ]
        
        # Calculate risk-reward ratio
        risk_amount = abs(entry_price - stop_loss)
        reward_amount = abs(tp1_price - entry_price)  # Based on first TP
        risk_reward = reward_amount / risk_amount if risk_amount > 0 else 0
        
        return {
            'entry': entry_price,
            'stop_loss': stop_loss,
            'take_profits': take_profits,
            'risk_reward': risk_reward
        }
        
    def _get_signal_params(self) -> Dict[str, Any]:
        """Get strategy parameters for signal metadata"""
        return {
            'ema_fast': self.params.ema_fast_period,
            'ema_slow': self.params.ema_slow_period,
            'rsi_period': self.params.rsi_period,
            'rsi_long_min': self.params.rsi_long_min,
            'rsi_short_max': self.params.rsi_short_max,
            'atr_period': self.params.atr_period,
            'atr_stop_mult': self.params.atr_stop_multiplier,
            'pullback_min': self.params.pullback_min_pct,
            'pullback_max': self.params.pullback_max_pct,
            'min_confidence': self.params.min_confidence
        }
        
    def validate_signal_quality(self, signal: Signal, candles: List[Candle]) -> bool:
        """Validate signal quality before sending"""
        
        # Basic validation
        if signal.risk_reward_ratio < self.params.min_risk_reward:
            logger.warning(f"Signal RR too low: {signal.risk_reward_ratio}")
            return False
            
        if signal.confidence < self.params.min_confidence:
            logger.warning(f"Signal confidence too low: {signal.confidence}")
            return False
            
        # Price validation
        current_price = candles[-1].close
        
        if signal.direction == Direction.LONG:
            if signal.stop_loss >= signal.entry_price:
                logger.warning("Invalid long signal: stop loss above entry")
                return False
            if signal.take_profits[0].price <= signal.entry_price:
                logger.warning("Invalid long signal: take profit below entry")
                return False
        else:
            if signal.stop_loss <= signal.entry_price:
                logger.warning("Invalid short signal: stop loss below entry")
                return False
            if signal.take_profits[0].price >= signal.entry_price:
                logger.warning("Invalid short signal: take profit above entry")
                return False
                
        # Entry price should be reasonable relative to current price
        entry_diff_pct = abs(signal.entry_price - current_price) / current_price * 100
        if entry_diff_pct > 5.0:  # More than 5% difference
            logger.warning(f"Entry price too far from current: {entry_diff_pct:.2f}%")
            return False
            
        return True
        
    def optimize_parameters(
        self,
        candles: List[Candle],
        param_ranges: Dict[str, tuple],
        optimization_metric: str = 'sharpe_ratio'
    ) -> StrategyParams:
        """
        Basic parameter optimization (placeholder for future Optuna integration)
        
        Args:
            candles: Historical data for optimization
            param_ranges: Dictionary of parameter ranges to test
            optimization_metric: Metric to optimize
            
        Returns:
            Optimized StrategyParams
        """
        # This is a placeholder for future implementation
        # In a full implementation, this would use Optuna or similar
        # to systematically test parameter combinations
        
        logger.info("Parameter optimization not yet implemented")
        return self.params
