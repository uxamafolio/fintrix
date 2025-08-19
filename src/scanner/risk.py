"""Risk management for trading signals and positions"""

import logging
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Any
from decimal import Decimal
from src.config.settings import Settings
from src.data.schema import Signal, Direction, Trade

logger = logging.getLogger(__name__)


class RiskManager:
    """Risk management system for signal validation and position sizing"""
    
    def __init__(self, settings: Settings):
        self.settings = settings
        
        # Risk limits
        self.max_risk_per_trade_pct = settings.max_risk_per_trade_pct
        self.max_portfolio_exposure_pct = settings.max_portfolio_exposure_pct
        self.max_daily_loss_pct = settings.max_daily_loss_pct
        self.max_positions = settings.max_positions
        self.max_correlation_threshold = settings.max_correlation_threshold
        
        # Current state
        self.current_positions: List[Dict[str, Any]] = []
        self.daily_pnl = 0.0
        self.daily_trades = 0
        self.last_reset_date = datetime.now(timezone.utc).date()
        
        # Statistics
        self._stats = {
            'signals_checked': 0,
            'signals_rejected': 0,
            'rejection_reasons': {},
            'max_risk_breaches': 0,
            'correlation_blocks': 0,
            'daily_limit_hits': 0
        }
        
    def check_signal_risk(self, signal: Signal) -> bool:
        """
        Check if signal passes all risk criteria
        
        Args:
            signal: Signal to validate
            
        Returns:
            True if signal passes risk checks
        """
        self._stats['signals_checked'] += 1
        self._reset_daily_stats_if_needed()
        
        # Check individual risk criteria
        checks = [
            ('risk_reward', self._check_risk_reward_ratio(signal)),
            ('position_size', self._check_position_size_risk(signal)),
            ('portfolio_exposure', self._check_portfolio_exposure(signal)),
            ('daily_loss_limit', self._check_daily_loss_limit()),
            ('max_positions', self._check_max_positions()),
            ('correlation', self._check_correlation_risk(signal)),
            ('price_validation', self._check_price_validation(signal)),
            ('symbol_exposure', self._check_symbol_exposure(signal))
        ]
        
        # Evaluate all checks
        for check_name, passed in checks:
            if not passed:
                self._record_rejection(check_name)
                return False
                
        return True
        
    def _check_risk_reward_ratio(self, signal: Signal) -> bool:
        """Check if risk-reward ratio meets minimum threshold"""
        min_rr = self.settings.min_risk_reward_ratio
        
        if signal.risk_reward_ratio < min_rr:
            logger.debug(f"Signal RR too low: {signal.risk_reward_ratio} < {min_rr}")
            return False
            
        return True
        
    def _check_position_size_risk(self, signal: Signal) -> bool:
        """Check if position size risk is within limits"""
        # Calculate risk per trade as percentage of portfolio
        entry_price = signal.entry_price
        stop_loss = signal.stop_loss
        
        risk_per_unit = abs(entry_price - stop_loss) / entry_price
        
        # For now, assume standard position sizing
        # In practice, this would be calculated based on account size
        risk_pct = risk_per_unit * 100  # Convert to percentage
        
        if risk_pct > self.max_risk_per_trade_pct:
            logger.debug(f"Position risk too high: {risk_pct:.2f}% > {self.max_risk_per_trade_pct}%")
            return False
            
        return True
        
    def _check_portfolio_exposure(self, signal: Signal) -> bool:
        """Check total portfolio exposure including new signal"""
        # Calculate current exposure
        current_exposure = sum(pos.get('exposure_pct', 0) for pos in self.current_positions)
        
        # Estimate new position exposure (simplified)
        new_exposure = self.max_risk_per_trade_pct  # Simplified assumption
        
        total_exposure = current_exposure + new_exposure
        
        if total_exposure > self.max_portfolio_exposure_pct:
            logger.debug(f"Portfolio exposure too high: {total_exposure:.2f}% > {self.max_portfolio_exposure_pct}%")
            return False
            
        return True
        
    def _check_daily_loss_limit(self) -> bool:
        """Check if daily loss limit has been reached"""
        daily_loss_pct = (self.daily_pnl / 10000) * 100  # Assuming $10k account
        
        if daily_loss_pct < -self.max_daily_loss_pct:
            logger.warning(f"Daily loss limit reached: {daily_loss_pct:.2f}% < -{self.max_daily_loss_pct}%")
            self._stats['daily_limit_hits'] += 1
            return False
            
        return True
        
    def _check_max_positions(self) -> bool:
        """Check if maximum number of positions would be exceeded"""
        if len(self.current_positions) >= self.max_positions:
            logger.debug(f"Max positions reached: {len(self.current_positions)} >= {self.max_positions}")
            return False
            
        return True
        
    def _check_correlation_risk(self, signal: Signal) -> bool:
        """Check correlation with existing positions"""
        # Simplified correlation check based on symbol groups
        signal_group = self._get_asset_group(signal.symbol)
        
        # Count positions in same group
        same_group_positions = sum(
            1 for pos in self.current_positions
            if self._get_asset_group(pos.get('symbol', '')) == signal_group
        )
        
        # Limit positions in same asset group
        max_per_group = max(1, self.max_positions // 3)  # Allow 1/3 of positions per group
        
        if same_group_positions >= max_per_group:
            logger.debug(f"Too many positions in {signal_group} group: {same_group_positions} >= {max_per_group}")
            self._stats['correlation_blocks'] += 1
            return False
            
        return True
        
    def _check_price_validation(self, signal: Signal) -> bool:
        """Validate signal price levels"""
        entry = signal.entry_price
        stop_loss = signal.stop_loss
        
        # Basic price validation
        if entry <= 0 or stop_loss <= 0:
            logger.warning(f"Invalid prices: entry={entry}, stop={stop_loss}")
            return False
            
        # Check stop loss is on correct side
        if signal.direction == Direction.LONG and stop_loss >= entry:
            logger.warning(f"Invalid long stop loss: {stop_loss} >= {entry}")
            return False
            
        if signal.direction == Direction.SHORT and stop_loss <= entry:
            logger.warning(f"Invalid short stop loss: {stop_loss} <= {entry}")
            return False
            
        # Check take profit levels
        for tp in signal.take_profits:
            if signal.direction == Direction.LONG and tp.price <= entry:
                logger.warning(f"Invalid long take profit: {tp.price} <= {entry}")
                return False
                
            if signal.direction == Direction.SHORT and tp.price >= entry:
                logger.warning(f"Invalid short take profit: {tp.price} >= {entry}")
                return False
                
        return True
        
    def _check_symbol_exposure(self, signal: Signal) -> bool:
        """Check exposure to specific symbol"""
        # Count existing positions for this symbol
        symbol_positions = sum(
            1 for pos in self.current_positions
            if pos.get('symbol') == signal.symbol
        )
        
        # Limit to 1 position per symbol for now
        max_per_symbol = 1
        
        if symbol_positions >= max_per_symbol:
            logger.debug(f"Max positions for {signal.symbol}: {symbol_positions} >= {max_per_symbol}")
            return False
            
        return True
        
    def _get_asset_group(self, symbol: str) -> str:
        """Get asset group for correlation analysis"""
        if symbol in ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'ADAUSDT', 'LINKUSDT']:
            return 'crypto_major'
        elif symbol in ['XRPUSDT', 'DOGEUSDT', 'BNBUSDT']:
            return 'crypto_alt'
        elif symbol in ['XAUUSD']:
            return 'commodities'
        else:
            return 'other'
            
    def _record_rejection(self, reason: str) -> None:
        """Record signal rejection reason"""
        self._stats['signals_rejected'] += 1
        
        if reason not in self._stats['rejection_reasons']:
            self._stats['rejection_reasons'][reason] = 0
        self._stats['rejection_reasons'][reason] += 1
        
        if reason == 'position_size':
            self._stats['max_risk_breaches'] += 1
            
    def _reset_daily_stats_if_needed(self) -> None:
        """Reset daily statistics if new day"""
        current_date = datetime.now(timezone.utc).date()
        
        if current_date != self.last_reset_date:
            self.daily_pnl = 0.0
            self.daily_trades = 0
            self.last_reset_date = current_date
            logger.info("Reset daily risk statistics")
            
    def add_position(self, signal: Signal, position_size: float, account_value: float) -> None:
        """Add new position to risk tracking"""
        position = {
            'symbol': signal.symbol,
            'direction': signal.direction.value,
            'entry_price': signal.entry_price,
            'stop_loss': signal.stop_loss,
            'position_size': position_size,
            'entry_time': datetime.now(timezone.utc),
            'exposure_pct': (position_size * signal.entry_price / account_value) * 100,
            'signal_key': signal.signal_key
        }
        
        self.current_positions.append(position)
        logger.info(f"Added position: {signal.symbol} {signal.direction.value}")
        
    def remove_position(self, signal_key: str, exit_pnl: float) -> None:
        """Remove position and update daily PnL"""
        position_found = False
        
        for i, pos in enumerate(self.current_positions):
            if pos.get('signal_key') == signal_key:
                self.current_positions.pop(i)
                position_found = True
                break
                
        if position_found:
            self.daily_pnl += exit_pnl
            self.daily_trades += 1
            logger.info(f"Removed position, daily PnL: {self.daily_pnl:.2f}")
        else:
            logger.warning(f"Position not found for signal key: {signal_key}")
            
    def update_position_pnl(self, signal_key: str, current_price: float) -> Optional[float]:
        """Update unrealized PnL for position"""
        for pos in self.current_positions:
            if pos.get('signal_key') == signal_key:
                entry_price = pos['entry_price']
                position_size = pos['position_size']
                direction = pos['direction']
                
                if direction == 'LONG':
                    unrealized_pnl = (current_price - entry_price) * position_size
                else:
                    unrealized_pnl = (entry_price - current_price) * position_size
                    
                pos['unrealized_pnl'] = unrealized_pnl
                pos['current_price'] = current_price
                pos['last_update'] = datetime.now(timezone.utc)
                
                return unrealized_pnl
                
        return None
        
    def calculate_portfolio_risk(self, account_value: float) -> Dict[str, Any]:
        """Calculate current portfolio risk metrics"""
        if not self.current_positions:
            return {
                'total_exposure_pct': 0.0,
                'unrealized_pnl': 0.0,
                'positions_count': 0,
                'daily_pnl': self.daily_pnl,
                'risk_utilization_pct': 0.0
            }
            
        total_exposure = sum(pos.get('exposure_pct', 0) for pos in self.current_positions)
        total_unrealized = sum(pos.get('unrealized_pnl', 0) for pos in self.current_positions)
        
        risk_utilization = (total_exposure / self.max_portfolio_exposure_pct) * 100
        
        return {
            'total_exposure_pct': total_exposure,
            'unrealized_pnl': total_unrealized,
            'positions_count': len(self.current_positions),
            'daily_pnl': self.daily_pnl,
            'daily_trades': self.daily_trades,
            'risk_utilization_pct': risk_utilization,
            'max_exposure_pct': self.max_portfolio_exposure_pct,
            'daily_loss_limit_pct': self.max_daily_loss_pct
        }
        
    def get_position_sizes(
        self,
        signal: Signal,
        account_value: float,
        risk_method: str = 'fixed_pct'
    ) -> Dict[str, float]:
        """
        Calculate position sizes based on risk management
        
        Args:
            signal: Trading signal
            account_value: Current account value
            risk_method: Risk sizing method ('fixed_pct', 'atr', 'volatility')
            
        Returns:
            Dictionary with position sizing details
        """
        if risk_method == 'fixed_pct':
            # Fixed percentage of account
            risk_amount = account_value * (self.max_risk_per_trade_pct / 100)
            
            # Calculate position size based on stop loss distance
            risk_per_unit = abs(signal.entry_price - signal.stop_loss)
            position_size = risk_amount / risk_per_unit if risk_per_unit > 0 else 0
            
        elif risk_method == 'atr':
            # ATR-based sizing (placeholder for future implementation)
            position_size = account_value * 0.01 / signal.entry_price
            
        else:
            # Default to fixed percentage
            position_size = account_value * 0.01 / signal.entry_price
            
        # Calculate notional value
        notional_value = position_size * signal.entry_price
        
        return {
            'position_size': position_size,
            'notional_value': notional_value,
            'risk_amount': abs(position_size * (signal.entry_price - signal.stop_loss)),
            'risk_pct': (notional_value / account_value) * 100,
            'method': risk_method
        }
        
    def get_stats(self) -> Dict[str, Any]:
        """Get risk management statistics"""
        stats = self._stats.copy()
        
        # Add current state
        stats.update({
            'current_positions': len(self.current_positions),
            'daily_pnl': self.daily_pnl,
            'daily_trades': self.daily_trades,
            'last_reset_date': self.last_reset_date.isoformat()
        })
        
        # Calculate acceptance rate
        if stats['signals_checked'] > 0:
            stats['acceptance_rate'] = ((stats['signals_checked'] - stats['signals_rejected']) / stats['signals_checked']) * 100
        else:
            stats['acceptance_rate'] = 0.0
            
        return stats
        
    def reset_daily_limits(self) -> None:
        """Manual reset of daily limits (for testing or emergency)"""
        self.daily_pnl = 0.0
        self.daily_trades = 0
        self.last_reset_date = datetime.now(timezone.utc).date()
        logger.warning("Manually reset daily risk limits")
        
    def emergency_stop(self) -> None:
        """Emergency stop - reject all new signals"""
        # This could be expanded to include automatic position closing
        self.max_positions = 0
        logger.critical("Emergency stop activated - no new positions allowed")
        
    def validate_account_balance(self, account_value: float) -> bool:
        """Validate account balance for trading"""
        min_balance = 1000.0  # Minimum account balance
        
        if account_value < min_balance:
            logger.error(f"Account balance too low: ${account_value:.2f} < ${min_balance:.2f}")
            return False
            
        return True

