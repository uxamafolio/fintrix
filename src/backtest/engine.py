"""Backtesting engine for strategy evaluation"""

import logging
from datetime import datetime, timezone
from typing import List, Dict, Optional, Any
from decimal import Decimal
import uuid
from src.data.schema import Candle, Signal, Trade, BacktestResult, Direction, OrderStatus
from src.strategy.composite import CompositeStrategy
from src.backtest.metrics import MetricsCalculator

logger = logging.getLogger(__name__)


class BacktestEngine:
    """Event-driven backtesting engine"""
    
    def __init__(
        self,
        initial_capital: float = 10000.0,
        commission_rate: float = 0.0004,  # 0.04% per side
        slippage_rate: float = 0.0001,     # 0.01% slippage
        max_positions: int = 1,            # Maximum concurrent positions
        position_size_pct: float = 0.1     # 10% of capital per trade
    ):
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.slippage_rate = slippage_rate
        self.max_positions = max_positions
        self.position_size_pct = position_size_pct
        
        # Backtest state
        self.current_capital = initial_capital
        self.open_trades: List[Trade] = []
        self.closed_trades: List[Trade] = []
        self.equity_curve: List[Dict[str, Any]] = []
        
        # Metrics calculator
        self.metrics_calculator = MetricsCalculator()
        
    def run_backtest(
        self,
        candles: List[Candle],
        strategy: CompositeStrategy,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> BacktestResult:
        """
        Run complete backtest
        
        Args:
            candles: Historical candle data
            strategy: Trading strategy
            start_date: Start date for backtest
            end_date: End date for backtest
            
        Returns:
            Complete backtest results
        """
        if not candles:
            raise ValueError("No candle data provided")
            
        # Filter candles by date range
        filtered_candles = self._filter_candles_by_date(candles, start_date, end_date)
        
        if len(filtered_candles) < strategy.params.min_data_points:
            raise ValueError(f"Insufficient data after filtering: {len(filtered_candles)}")
            
        logger.info(f"Starting backtest with {len(filtered_candles)} candles")
        
        # Reset backtest state
        self._reset_state()
        
        # Main backtest loop
        for i in range(strategy.params.min_data_points, len(filtered_candles)):
            current_candle = filtered_candles[i]
            historical_data = filtered_candles[:i+1]
            
            # Update open positions
            self._update_open_positions(current_candle)
            
            # Generate signal if no open positions
            if len(self.open_trades) < self.max_positions:
                signal = strategy.generate_signal(historical_data, current_candle.timestamp)
                
                if signal and strategy.validate_signal_quality(signal, historical_data):
                    self._execute_signal(signal, current_candle)
                    
            # Record equity curve
            self._record_equity_point(current_candle)
            
        # Close any remaining open positions
        if filtered_candles:
            self._close_all_positions(filtered_candles[-1])
            
        # Calculate final results
        return self._generate_results(filtered_candles[0].timestamp, filtered_candles[-1].timestamp)
        
    def _filter_candles_by_date(
        self,
        candles: List[Candle],
        start_date: Optional[datetime],
        end_date: Optional[datetime]
    ) -> List[Candle]:
        """Filter candles by date range"""
        filtered = candles
        
        if start_date:
            filtered = [c for c in filtered if c.timestamp >= start_date]
            
        if end_date:
            filtered = [c for c in filtered if c.timestamp <= end_date]
            
        return filtered
        
    def _reset_state(self) -> None:
        """Reset backtest state"""
        self.current_capital = self.initial_capital
        self.open_trades = []
        self.closed_trades = []
        self.equity_curve = []
        
    def _execute_signal(self, signal: Signal, current_candle: Candle) -> None:
        """Execute a trading signal"""
        try:
            # Calculate position size
            position_size = self._calculate_position_size(signal)
            
            if position_size <= 0:
                logger.warning("Position size too small, skipping signal")
                return
                
            # Calculate execution price with slippage
            if signal.direction == Direction.LONG:
                execution_price = signal.entry_price * (1 + self.slippage_rate)
            else:
                execution_price = signal.entry_price * (1 - self.slippage_rate)
                
            # Calculate commission
            trade_value = position_size * execution_price
            commission = trade_value * self.commission_rate
            
            # Check if we have enough capital
            required_capital = trade_value + commission
            if required_capital > self.current_capital:
                logger.warning(f"Insufficient capital for trade: {required_capital} > {self.current_capital}")
                return
                
            # Create trade
            trade = Trade(
                trade_id=str(uuid.uuid4()),
                signal_key=signal.signal_key,
                symbol=signal.symbol,
                direction=signal.direction,
                entry_time=signal.bar_open_time,
                entry_price=execution_price,
                quantity=position_size,
                commission=commission,
                status=OrderStatus.OPEN
            )
            
            # Update capital
            self.current_capital -= required_capital
            
            # Add to open trades
            self.open_trades.append(trade)
            
            logger.info(f"Opened {signal.direction.value} position: {signal.symbol} @ {execution_price}")
            
        except Exception as e:
            logger.error(f"Failed to execute signal: {e}")
            
    def _calculate_position_size(self, signal: Signal) -> float:
        """Calculate position size based on risk management"""
        # Simple position sizing: fixed percentage of capital
        trade_value = self.current_capital * self.position_size_pct
        
        # Account for commission
        effective_capital = trade_value / (1 + self.commission_rate)
        
        # Calculate position size
        position_size = effective_capital / signal.entry_price
        
        return position_size
        
    def _update_open_positions(self, current_candle: Candle) -> None:
        """Update open positions and check for exits"""
        positions_to_close = []
        
        for trade in self.open_trades:
            if trade.symbol != current_candle.symbol:
                continue
                
            # Check for stop loss
            if self._check_stop_loss(trade, current_candle):
                exit_price = self._get_stop_loss_exit_price(trade, current_candle)
                self._close_position(trade, current_candle, exit_price, "stop_loss")
                positions_to_close.append(trade)
                continue
                
            # Check for take profit levels
            # For simplicity, using close price for TP checks
            tp_hit = self._check_take_profit(trade, current_candle)
            if tp_hit:
                exit_price = current_candle.close
                self._close_position(trade, current_candle, exit_price, f"take_profit_{tp_hit}")
                positions_to_close.append(trade)
                
        # Remove closed positions
        for trade in positions_to_close:
            if trade in self.open_trades:
                self.open_trades.remove(trade)
                
    def _check_stop_loss(self, trade: Trade, candle: Candle) -> bool:
        """Check if stop loss is hit"""
        if trade.direction == Direction.LONG:
            # For long trades, stop loss is hit if low goes below stop
            # We need to get the stop loss from the original signal
            # For now, using a simple ATR-based stop
            stop_loss = trade.entry_price * 0.95  # 5% stop loss
            return candle.low <= stop_loss
        else:
            # For short trades, stop loss is hit if high goes above stop
            stop_loss = trade.entry_price * 1.05  # 5% stop loss
            return candle.high >= stop_loss
            
    def _get_stop_loss_exit_price(self, trade: Trade, candle: Candle) -> float:
        """Get actual exit price when stop loss is hit"""
        if trade.direction == Direction.LONG:
            stop_loss = trade.entry_price * 0.95
            # Exit at stop loss price or candle low, whichever is worse
            return min(stop_loss, candle.low)
        else:
            stop_loss = trade.entry_price * 1.05
            # Exit at stop loss price or candle high, whichever is worse
            return max(stop_loss, candle.high)
            
    def _check_take_profit(self, trade: Trade, candle: Candle) -> Optional[int]:
        """Check if any take profit level is hit"""
        if trade.direction == Direction.LONG:
            # Simple TP levels
            tp1 = trade.entry_price * 1.02  # 2% profit
            tp2 = trade.entry_price * 1.04  # 4% profit
            
            if candle.high >= tp2:
                return 2
            elif candle.high >= tp1:
                return 1
        else:
            # For short trades
            tp1 = trade.entry_price * 0.98  # 2% profit
            tp2 = trade.entry_price * 0.96  # 4% profit
            
            if candle.low <= tp2:
                return 2
            elif candle.low <= tp1:
                return 1
                
        return None
        
    def _close_position(
        self,
        trade: Trade,
        candle: Candle,
        exit_price: float,
        exit_reason: str
    ) -> None:
        """Close a position"""
        try:
            # Apply slippage to exit price
            if trade.direction == Direction.LONG:
                exit_price = exit_price * (1 - self.slippage_rate)
            else:
                exit_price = exit_price * (1 + self.slippage_rate)
                
            # Calculate PnL
            if trade.direction == Direction.LONG:
                pnl = (exit_price - trade.entry_price) * trade.quantity
            else:
                pnl = (trade.entry_price - exit_price) * trade.quantity
                
            # Calculate exit commission
            exit_value = trade.quantity * exit_price
            exit_commission = exit_value * self.commission_rate
            
            # Net PnL after commissions
            net_pnl = pnl - trade.commission - exit_commission
            pnl_pct = (net_pnl / (trade.entry_price * trade.quantity)) * 100
            
            # Update trade
            trade.exit_time = candle.timestamp
            trade.exit_price = exit_price
            trade.exit_reason = exit_reason
            trade.pnl = net_pnl
            trade.pnl_pct = pnl_pct
            trade.commission += exit_commission
            trade.status = OrderStatus.CLOSED
            
            # Update capital
            self.current_capital += exit_value + net_pnl
            
            # Move to closed trades
            self.closed_trades.append(trade)
            
            logger.info(f"Closed {trade.direction.value} position: {trade.symbol} @ {exit_price}, PnL: {net_pnl:.2f}")
            
        except Exception as e:
            logger.error(f"Failed to close position: {e}")
            
    def _close_all_positions(self, final_candle: Candle) -> None:
        """Close all remaining open positions at market"""
        for trade in self.open_trades[:]:  # Copy list to avoid modification issues
            self._close_position(trade, final_candle, final_candle.close, "end_of_backtest")
            
        self.open_trades.clear()
        
    def _record_equity_point(self, candle: Candle) -> None:
        """Record current equity for equity curve"""
        # Calculate unrealized PnL for open positions
        unrealized_pnl = 0.0
        for trade in self.open_trades:
            if trade.symbol == candle.symbol:
                if trade.direction == Direction.LONG:
                    unrealized = (candle.close - trade.entry_price) * trade.quantity
                else:
                    unrealized = (trade.entry_price - candle.close) * trade.quantity
                unrealized_pnl += unrealized
                
        total_equity = self.current_capital + unrealized_pnl
        
        equity_point = {
            'timestamp': candle.timestamp,
            'equity': total_equity,
            'cash': self.current_capital,
            'unrealized_pnl': unrealized_pnl,
            'open_positions': len(self.open_trades),
            'total_trades': len(self.closed_trades)
        }
        
        self.equity_curve.append(equity_point)
        
    def _generate_results(self, start_date: datetime, end_date: datetime) -> BacktestResult:
        """Generate comprehensive backtest results"""
        try:
            # Calculate basic metrics
            final_capital = self.equity_curve[-1]['equity'] if self.equity_curve else self.initial_capital
            total_return = final_capital - self.initial_capital
            total_return_pct = (total_return / self.initial_capital) * 100
            
            # Calculate trade statistics
            total_trades = len(self.closed_trades)
            winning_trades = sum(1 for trade in self.closed_trades if trade.pnl and trade.pnl > 0)
            losing_trades = total_trades - winning_trades
            win_rate = (winning_trades / total_trades) * 100 if total_trades > 0 else 0.0
            
            # Calculate advanced metrics using MetricsCalculator
            advanced_metrics = self.metrics_calculator.calculate_all_metrics(
                self.closed_trades,
                self.equity_curve,
                self.initial_capital
            )
            
            # Create result
            result = BacktestResult(
                start_date=start_date,
                end_date=end_date,
                initial_capital=self.initial_capital,
                final_capital=final_capital,
                total_return=total_return,
                total_return_pct=total_return_pct,
                total_trades=total_trades,
                winning_trades=winning_trades,
                losing_trades=losing_trades,
                win_rate=win_rate,
                profit_factor=advanced_metrics['profit_factor'],
                max_drawdown=advanced_metrics['max_drawdown'],
                max_drawdown_pct=advanced_metrics['max_drawdown_pct'],
                sharpe_ratio=advanced_metrics['sharpe_ratio'],
                sortino_ratio=advanced_metrics['sortino_ratio'],
                calmar_ratio=advanced_metrics['calmar_ratio'],
                avg_trade_duration_hours=advanced_metrics['avg_trade_duration_hours'],
                max_consecutive_wins=advanced_metrics['max_consecutive_wins'],
                max_consecutive_losses=advanced_metrics['max_consecutive_losses'],
                largest_win=advanced_metrics['largest_win'],
                largest_loss=advanced_metrics['largest_loss'],
                value_at_risk_95=advanced_metrics['value_at_risk_95'],
                conditional_var_95=advanced_metrics['conditional_var_95'],
                trades=self.closed_trades.copy(),
                equity_curve=self.equity_curve.copy()
            )
            
            logger.info(f"Backtest completed: {total_trades} trades, {win_rate:.1f}% win rate, {total_return_pct:.2f}% return")
            return result
            
        except Exception as e:
            logger.error(f"Failed to generate backtest results: {e}")
            raise
            
    def walk_forward_analysis(
        self,
        candles: List[Candle],
        strategy: CompositeStrategy,
        train_ratio: float = 0.7,
        step_ratio: float = 0.1
    ) -> List[BacktestResult]:
        """
        Perform walk-forward analysis
        
        Args:
            candles: Historical data
            strategy: Trading strategy
            train_ratio: Ratio of data for training
            step_ratio: Ratio of data to step forward each iteration
            
        Returns:
            List of backtest results for each walk-forward window
        """
        if not candles:
            raise ValueError("No candle data provided")
            
        results = []
        total_length = len(candles)
        train_length = int(total_length * train_ratio)
        step_length = int(total_length * step_ratio)
        
        start_idx = 0
        
        while start_idx + train_length < total_length:
            # Define training and testing windows
            train_end = start_idx + train_length
            test_end = min(train_end + step_length, total_length)
            
            if test_end <= train_end:
                break
                
            # Get data for this window
            train_data = candles[start_idx:train_end]
            test_data = candles[train_end:test_end]
            
            logger.info(f"Walk-forward window: train {len(train_data)}, test {len(test_data)}")
            
            # Run backtest on test data
            try:
                # For this implementation, we use the same strategy parameters
                # In a full implementation, you would optimize parameters on train_data
                result = self.run_backtest(
                    test_data,
                    strategy,
                    test_data[0].timestamp,
                    test_data[-1].timestamp
                )
                results.append(result)
                
            except Exception as e:
                logger.error(f"Walk-forward window failed: {e}")
                
            # Move to next window
            start_idx += step_length
            
        logger.info(f"Walk-forward analysis completed: {len(results)} windows")
        return results

