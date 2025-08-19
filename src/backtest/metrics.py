"""Metrics calculation for backtesting results"""

import logging
import math
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
import numpy as np
from src.data.schema import Trade, OrderStatus

logger = logging.getLogger(__name__)


class MetricsCalculator:
    """Calculate comprehensive trading metrics"""
    
    def __init__(self, risk_free_rate: float = 0.02):
        self.risk_free_rate = risk_free_rate  # Annual risk-free rate
        
    def calculate_all_metrics(
        self,
        trades: List[Trade],
        equity_curve: List[Dict[str, Any]],
        initial_capital: float
    ) -> Dict[str, float]:
        """Calculate all available metrics"""
        
        metrics = {}
        
        # Basic trade metrics
        metrics.update(self._calculate_trade_metrics(trades))
        
        # Performance metrics
        metrics.update(self._calculate_performance_metrics(equity_curve, initial_capital))
        
        # Risk metrics
        metrics.update(self._calculate_risk_metrics(trades, equity_curve, initial_capital))
        
        # Additional metrics
        metrics.update(self._calculate_additional_metrics(trades, equity_curve))
        
        return metrics
        
    def _calculate_trade_metrics(self, trades: List[Trade]) -> Dict[str, float]:
        """Calculate basic trade statistics"""
        if not trades:
            return {
                'total_trades': 0,
                'winning_trades': 0,
                'losing_trades': 0,
                'win_rate': 0.0,
                'avg_win': 0.0,
                'avg_loss': 0.0,
                'profit_factor': 0.0,
                'largest_win': 0.0,
                'largest_loss': 0.0,
                'avg_trade_duration_hours': 0.0
            }
            
        closed_trades = [t for t in trades if t.status == OrderStatus.CLOSED and t.pnl is not None]
        
        if not closed_trades:
            return {
                'total_trades': len(trades),
                'winning_trades': 0,
                'losing_trades': 0,
                'win_rate': 0.0,
                'avg_win': 0.0,
                'avg_loss': 0.0,
                'profit_factor': 0.0,
                'largest_win': 0.0,
                'largest_loss': 0.0,
                'avg_trade_duration_hours': 0.0
            }
            
        # Separate winning and losing trades
        winning_trades = [t for t in closed_trades if t.pnl > 0]
        losing_trades = [t for t in closed_trades if t.pnl <= 0]
        
        # Basic statistics
        total_trades = len(closed_trades)
        win_count = len(winning_trades)
        loss_count = len(losing_trades)
        win_rate = (win_count / total_trades) * 100 if total_trades > 0 else 0.0
        
        # Win/Loss amounts
        total_wins = sum(t.pnl for t in winning_trades)
        total_losses = abs(sum(t.pnl for t in losing_trades))
        
        avg_win = total_wins / win_count if win_count > 0 else 0.0
        avg_loss = total_losses / loss_count if loss_count > 0 else 0.0
        
        # Profit factor
        profit_factor = total_wins / total_losses if total_losses > 0 else float('inf')
        
        # Largest win/loss
        largest_win = max((t.pnl for t in winning_trades), default=0.0)
        largest_loss = min((t.pnl for t in losing_trades), default=0.0)
        
        # Average trade duration
        durations = []
        for trade in closed_trades:
            if trade.entry_time and trade.exit_time:
                duration = (trade.exit_time - trade.entry_time).total_seconds() / 3600
                durations.append(duration)
                
        avg_duration = sum(durations) / len(durations) if durations else 0.0
        
        return {
            'total_trades': total_trades,
            'winning_trades': win_count,
            'losing_trades': loss_count,
            'win_rate': win_rate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor,
            'largest_win': largest_win,
            'largest_loss': largest_loss,
            'avg_trade_duration_hours': avg_duration
        }
        
    def _calculate_performance_metrics(
        self,
        equity_curve: List[Dict[str, Any]],
        initial_capital: float
    ) -> Dict[str, float]:
        """Calculate performance metrics from equity curve"""
        if not equity_curve:
            return {
                'total_return_pct': 0.0,
                'cagr': 0.0,
                'sharpe_ratio': 0.0,
                'sortino_ratio': 0.0,
                'calmar_ratio': 0.0
            }
            
        # Extract equity values
        equity_values = [point['equity'] for point in equity_curve]
        
        # Calculate returns
        returns = []
        for i in range(1, len(equity_values)):
            ret = (equity_values[i] - equity_values[i-1]) / equity_values[i-1]
            returns.append(ret)
            
        if not returns:
            return {
                'total_return_pct': 0.0,
                'cagr': 0.0,
                'sharpe_ratio': 0.0,
                'sortino_ratio': 0.0,
                'calmar_ratio': 0.0
            }
            
        # Total return
        total_return_pct = ((equity_values[-1] - initial_capital) / initial_capital) * 100
        
        # CAGR
        start_date = equity_curve[0]['timestamp']
        end_date = equity_curve[-1]['timestamp']
        years = (end_date - start_date).days / 365.25
        
        if years > 0 and equity_values[-1] > 0:
            cagr = (((equity_values[-1] / initial_capital) ** (1 / years)) - 1) * 100
        else:
            cagr = 0.0
            
        # Sharpe ratio
        sharpe_ratio = calculate_sharpe_ratio(returns, self.risk_free_rate)
        
        # Sortino ratio
        sortino_ratio = calculate_sortino_ratio(returns, self.risk_free_rate)
        
        # Calmar ratio
        max_dd = calculate_max_drawdown(equity_values)[1]  # Get percentage drawdown
        calmar_ratio = cagr / abs(max_dd) if max_dd != 0 else 0.0
        
        return {
            'total_return_pct': total_return_pct,
            'cagr': cagr,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'calmar_ratio': calmar_ratio
        }
        
    def _calculate_risk_metrics(
        self,
        trades: List[Trade],
        equity_curve: List[Dict[str, Any]],
        initial_capital: float
    ) -> Dict[str, float]:
        """Calculate risk-related metrics"""
        if not equity_curve:
            return {
                'max_drawdown': 0.0,
                'max_drawdown_pct': 0.0,
                'value_at_risk_95': 0.0,
                'conditional_var_95': 0.0,
                'volatility_annualized': 0.0
            }
            
        # Extract equity values
        equity_values = [point['equity'] for point in equity_curve]
        
        # Maximum drawdown
        max_dd_abs, max_dd_pct = calculate_max_drawdown(equity_values)
        
        # Calculate daily returns for VaR
        returns = []
        for i in range(1, len(equity_values)):
            ret = (equity_values[i] - equity_values[i-1]) / equity_values[i-1]
            returns.append(ret)
            
        if returns:
            # Value at Risk (95% confidence)
            var_95 = np.percentile(returns, 5) * initial_capital
            
            # Conditional VaR (Expected Shortfall)
            worst_5pct = [r for r in returns if r <= np.percentile(returns, 5)]
            cvar_95 = np.mean(worst_5pct) * initial_capital if worst_5pct else 0.0
            
            # Annualized volatility
            volatility = np.std(returns) * np.sqrt(252)  # Assuming daily data
        else:
            var_95 = 0.0
            cvar_95 = 0.0
            volatility = 0.0
            
        return {
            'max_drawdown': max_dd_abs,
            'max_drawdown_pct': max_dd_pct,
            'value_at_risk_95': var_95,
            'conditional_var_95': cvar_95,
            'volatility_annualized': volatility
        }
        
    def _calculate_additional_metrics(
        self,
        trades: List[Trade],
        equity_curve: List[Dict[str, Any]]
    ) -> Dict[str, float]:
        """Calculate additional metrics"""
        closed_trades = [t for t in trades if t.status == OrderStatus.CLOSED and t.pnl is not None]
        
        if not closed_trades:
            return {
                'max_consecutive_wins': 0,
                'max_consecutive_losses': 0,
                'expectancy': 0.0,
                'ulcer_index': 0.0
            }
            
        # Consecutive wins/losses
        max_consecutive_wins = 0
        max_consecutive_losses = 0
        current_wins = 0
        current_losses = 0
        
        for trade in closed_trades:
            if trade.pnl > 0:
                current_wins += 1
                current_losses = 0
                max_consecutive_wins = max(max_consecutive_wins, current_wins)
            else:
                current_losses += 1
                current_wins = 0
                max_consecutive_losses = max(max_consecutive_losses, current_losses)
                
        # Expectancy
        total_pnl = sum(t.pnl for t in closed_trades)
        expectancy = total_pnl / len(closed_trades)
        
        # Ulcer Index
        ulcer_index = 0.0
        if equity_curve:
            equity_values = [point['equity'] for point in equity_curve]
            ulcer_index = calculate_ulcer_index(equity_values)
            
        return {
            'max_consecutive_wins': max_consecutive_wins,
            'max_consecutive_losses': max_consecutive_losses,
            'expectancy': expectancy,
            'ulcer_index': ulcer_index
        }


def calculate_sharpe_ratio(returns: List[float], risk_free_rate: float = 0.02) -> float:
    """Calculate Sharpe ratio from returns"""
    if not returns:
        return 0.0
        
    # Convert annual risk-free rate to period rate
    # Assuming returns are daily
    daily_rf_rate = risk_free_rate / 252
    
    # Calculate excess returns
    excess_returns = [r - daily_rf_rate for r in returns]
    
    # Calculate Sharpe ratio
    if len(excess_returns) > 1:
        mean_excess = np.mean(excess_returns)
        std_excess = np.std(excess_returns, ddof=1)
        
        if std_excess > 0:
            sharpe = (mean_excess / std_excess) * np.sqrt(252)  # Annualized
            return sharpe
            
    return 0.0


def calculate_sortino_ratio(returns: List[float], risk_free_rate: float = 0.02) -> float:
    """Calculate Sortino ratio from returns"""
    if not returns:
        return 0.0
        
    # Convert annual risk-free rate to period rate
    daily_rf_rate = risk_free_rate / 252
    
    # Calculate excess returns
    excess_returns = [r - daily_rf_rate for r in returns]
    
    # Calculate downside deviation
    negative_returns = [r for r in excess_returns if r < 0]
    
    if len(negative_returns) > 1:
        mean_excess = np.mean(excess_returns)
        downside_std = np.std(negative_returns, ddof=1)
        
        if downside_std > 0:
            sortino = (mean_excess / downside_std) * np.sqrt(252)  # Annualized
            return sortino
            
    return 0.0


def calculate_max_drawdown(equity_values: List[float]) -> tuple:
    """
    Calculate maximum drawdown
    
    Returns:
        Tuple of (max_drawdown_absolute, max_drawdown_percentage)
    """
    if not equity_values:
        return 0.0, 0.0
        
    peak = equity_values[0]
    max_dd_abs = 0.0
    max_dd_pct = 0.0
    
    for value in equity_values:
        if value > peak:
            peak = value
        else:
            dd_abs = peak - value
            dd_pct = (dd_abs / peak) * 100 if peak > 0 else 0.0
            
            max_dd_abs = max(max_dd_abs, dd_abs)
            max_dd_pct = max(max_dd_pct, dd_pct)
            
    return max_dd_abs, max_dd_pct


def calculate_ulcer_index(equity_values: List[float]) -> float:
    """Calculate Ulcer Index"""
    if len(equity_values) < 2:
        return 0.0
        
    squared_drawdowns = []
    peak = equity_values[0]
    
    for value in equity_values:
        if value > peak:
            peak = value
            
        drawdown_pct = ((value - peak) / peak) * 100 if peak > 0 else 0.0
        squared_drawdowns.append(drawdown_pct ** 2)
        
    if squared_drawdowns:
        ulcer = math.sqrt(sum(squared_drawdowns) / len(squared_drawdowns))
        return ulcer
        
    return 0.0


def calculate_kelly_criterion(win_rate: float, avg_win: float, avg_loss: float) -> float:
    """Calculate Kelly Criterion for optimal position sizing"""
    if avg_loss <= 0:
        return 0.0
        
    win_ratio = avg_win / abs(avg_loss)
    kelly = (win_rate * win_ratio - (1 - win_rate)) / win_ratio
    
    # Cap Kelly at reasonable levels
    return max(0.0, min(0.25, kelly))


def calculate_information_ratio(
    portfolio_returns: List[float],
    benchmark_returns: List[float]
) -> float:
    """Calculate Information Ratio vs benchmark"""
    if len(portfolio_returns) != len(benchmark_returns) or not portfolio_returns:
        return 0.0
        
    # Calculate excess returns
    excess_returns = [p - b for p, b in zip(portfolio_returns, benchmark_returns)]
    
    if len(excess_returns) > 1:
        mean_excess = np.mean(excess_returns)
        tracking_error = np.std(excess_returns, ddof=1)
        
        if tracking_error > 0:
            information_ratio = mean_excess / tracking_error
            return information_ratio * np.sqrt(252)  # Annualized
            
    return 0.0


def calculate_omega_ratio(returns: List[float], threshold: float = 0.0) -> float:
    """Calculate Omega ratio"""
    if not returns:
        return 0.0
        
    gains = sum(max(0, r - threshold) for r in returns)
    losses = sum(max(0, threshold - r) for r in returns)
    
    return gains / losses if losses > 0 else float('inf')

