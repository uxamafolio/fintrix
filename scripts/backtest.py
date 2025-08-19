#!/usr/bin/env python3
"""Backtesting script for strategy evaluation"""

import asyncio
import logging
import argparse
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.settings import get_settings
from src.data.store import DataStore
from src.strategy.composite import CompositeStrategy
from src.strategy.params import get_default_params, StrategyParams
from src.backtest.engine import BacktestEngine

logger = logging.getLogger(__name__)


def load_backtest_data(
    symbol: str,
    timeframe: str,
    start_date: datetime = None,
    end_date: datetime = None,
    processed: bool = True
) -> list:
    """Load data for backtesting"""
    settings = get_settings()
    data_store = DataStore(settings.data_dir)
    
    logger.info(f"Loading data for {symbol} {timeframe}")
    
    candles = data_store.load_candles(
        symbol=symbol,
        timeframe=timeframe,
        start_date=start_date,
        end_date=end_date,
        processed=processed
    )
    
    if not candles:
        logger.error(f"No data found for {symbol} {timeframe}")
        return []
        
    logger.info(f"Loaded {len(candles)} candles from {candles[0].timestamp} to {candles[-1].timestamp}")
    return candles


def create_strategy_from_args(args) -> StrategyParams:
    """Create strategy parameters from command line arguments"""
    # Start with default parameters
    params = get_default_params('conservative', args.symbol, args.timeframe)
    
    # Override with command line arguments
    if args.fast:
        params.ema_fast_period = args.fast
    if args.slow:
        params.ema_slow_period = args.slow
    if args.rsi_period:
        params.rsi_period = args.rsi_period
    if args.rsi_long_min:
        params.rsi_long_min = args.rsi_long_min
    if args.rsi_short_max:
        params.rsi_short_max = args.rsi_short_max
    if args.atr_period:
        params.atr_period = args.atr_period
    if args.atr_mult:
        params.atr_stop_multiplier = args.atr_mult
    if args.pb_min:
        params.pullback_min_pct = args.pb_min
    if args.pb_max:
        params.pullback_max_pct = args.pb_max
    if args.min_confidence:
        params.min_confidence = args.min_confidence
    if args.min_rr:
        params.min_risk_reward = args.min_rr
        
    return params


def print_backtest_results(result) -> None:
    """Print formatted backtest results"""
    print("\n" + "="*60)
    print("                 BACKTEST RESULTS")
    print("="*60)
    
    # Basic info
    print(f"Period:           {result.start_date.strftime('%Y-%m-%d')} to {result.end_date.strftime('%Y-%m-%d')}")
    print(f"Initial Capital:  ${result.initial_capital:,.2f}")
    print(f"Final Capital:    ${result.final_capital:,.2f}")
    print(f"Total Return:     ${result.total_return:,.2f} ({result.total_return_pct:.2f}%)")
    print(f"CAGR:            {result.cagr:.2f}%")
    
    print("\n" + "-"*40 + " TRADE STATISTICS " + "-"*40)
    print(f"Total Trades:     {result.total_trades}")
    print(f"Winning Trades:   {result.winning_trades}")
    print(f"Losing Trades:    {result.losing_trades}")
    print(f"Win Rate:         {result.win_rate:.1f}%")
    print(f"Profit Factor:    {result.profit_factor:.2f}")
    
    print("\n" + "-"*40 + " RISK METRICS " + "-"*40)
    print(f"Max Drawdown:     ${result.max_drawdown:,.2f} ({result.max_drawdown_pct:.2f}%)")
    print(f"Sharpe Ratio:     {result.sharpe_ratio:.2f}")
    print(f"Sortino Ratio:    {result.sortino_ratio:.2f}")
    print(f"Calmar Ratio:     {result.calmar_ratio:.2f}")
    
    print("\n" + "-"*40 + " ADDITIONAL METRICS " + "-"*40)
    print(f"Largest Win:      ${result.largest_win:.2f}")
    print(f"Largest Loss:     ${result.largest_loss:.2f}")
    print(f"Avg Trade Dur:    {result.avg_trade_duration_hours:.1f} hours")
    print(f"Max Cons. Wins:   {result.max_consecutive_wins}")
    print(f"Max Cons. Loss:   {result.max_consecutive_losses}")
    print(f"VaR (95%):        ${result.value_at_risk_95:.2f}")
    print(f"CVaR (95%):       ${result.conditional_var_95:.2f}")
    
    print("\n" + "="*60)
    
    # Performance summary
    if result.total_return_pct > 0:
        print("🟢 PROFITABLE STRATEGY")
    else:
        print("🔴 LOSING STRATEGY")
        
    if result.win_rate >= 50:
        print(f"✅ Good win rate: {result.win_rate:.1f}%")
    else:
        print(f"⚠️ Low win rate: {result.win_rate:.1f}%")
        
    if result.profit_factor >= 1.5:
        print(f"✅ Good profit factor: {result.profit_factor:.2f}")
    else:
        print(f"⚠️ Low profit factor: {result.profit_factor:.2f}")
        
    if result.sharpe_ratio >= 1.0:
        print(f"✅ Good Sharpe ratio: {result.sharpe_ratio:.2f}")
    else:
        print(f"⚠️ Low Sharpe ratio: {result.sharpe_ratio:.2f}")


def save_results(result, args) -> None:
    """Save backtest results"""
    settings = get_settings()
    data_store = DataStore(settings.data_dir)
    
    # Generate filename
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    filename = f"backtest_{args.symbol}_{args.timeframe}_{timestamp}"
    
    # Save results
    data_store.save_backtest_result(result, filename)
    
    # Also save trades as CSV for analysis
    if result.trades:
        import pandas as pd
        
        trades_data = []
        for trade in result.trades:
            trades_data.append({
                'trade_id': trade.trade_id,
                'symbol': trade.symbol,
                'direction': trade.direction.value,
                'entry_time': trade.entry_time,
                'entry_price': trade.entry_price,
                'exit_time': trade.exit_time,
                'exit_price': trade.exit_price,
                'exit_reason': trade.exit_reason,
                'quantity': trade.quantity,
                'pnl': trade.pnl,
                'pnl_pct': trade.pnl_pct,
                'commission': trade.commission
            })
            
        df = pd.DataFrame(trades_data)
        csv_path = Path(settings.data_dir) / "results" / f"{filename}_trades.csv"
        df.to_csv(csv_path, index=False)
        
        logger.info(f"Results saved: {filename}")
        logger.info(f"Trades CSV: {csv_path}")


def run_walk_forward(
    symbol: str,
    timeframe: str,
    strategy_params: StrategyParams,
    candles: list,
    args
) -> None:
    """Run walk-forward analysis"""
    logger.info("Running walk-forward analysis...")
    
    settings = get_settings()
    engine = BacktestEngine(
        initial_capital=args.capital,
        commission_rate=args.commission,
        slippage_rate=args.slippage
    )
    
    strategy = CompositeStrategy(strategy_params)
    
    # Run walk-forward
    results = engine.walk_forward_analysis(
        candles=candles,
        strategy=strategy,
        train_ratio=0.7,
        step_ratio=0.1
    )
    
    if not results:
        logger.error("Walk-forward analysis failed")
        return
        
    logger.info(f"Walk-forward completed: {len(results)} windows")
    
    # Aggregate results
    total_returns = [r.total_return_pct for r in results]
    win_rates = [r.win_rate for r in results]
    sharpe_ratios = [r.sharpe_ratio for r in results]
    
    print("\n" + "="*50)
    print("         WALK-FORWARD ANALYSIS RESULTS")
    print("="*50)
    print(f"Windows:              {len(results)}")
    print(f"Avg Return:           {sum(total_returns)/len(total_returns):.2f}%")
    print(f"Avg Win Rate:         {sum(win_rates)/len(win_rates):.1f}%")
    print(f"Avg Sharpe:           {sum(sharpe_ratios)/len(sharpe_ratios):.2f}")
    print(f"Best Return:          {max(total_returns):.2f}%")
    print(f"Worst Return:         {min(total_returns):.2f}%")
    print(f"Consistent Profit:    {sum(1 for r in total_returns if r > 0)}/{len(total_returns)} windows")


def main():
    parser = argparse.ArgumentParser(description="Run backtests for Fintrix AI")
    
    # Required arguments
    parser.add_argument("--symbol", type=str, required=True,
                       help="Symbol to backtest (e.g., BTCUSDT)")
    parser.add_argument("--tf", "--timeframe", type=str, default="15m",
                       help="Timeframe to backtest")
    
    # Date range
    parser.add_argument("--start", type=str,
                       help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=str,
                       help="End date (YYYY-MM-DD)")
    parser.add_argument("--days", type=int,
                       help="Number of days to backtest (from latest data)")
    
    # Strategy parameters
    parser.add_argument("--fast", type=int, help="Fast EMA period")
    parser.add_argument("--slow", type=int, help="Slow EMA period")
    parser.add_argument("--rsi-period", type=int, help="RSI period")
    parser.add_argument("--rsi-long-min", type=float, help="RSI minimum for long")
    parser.add_argument("--rsi-short-max", type=float, help="RSI maximum for short")
    parser.add_argument("--atr-period", type=int, help="ATR period")
    parser.add_argument("--atr-mult", type=float, help="ATR stop multiplier")
    parser.add_argument("--pb-min", type=float, help="Minimum pullback %")
    parser.add_argument("--pb-max", type=float, help="Maximum pullback %")
    parser.add_argument("--min-confidence", type=float, help="Minimum signal confidence")
    parser.add_argument("--min-rr", type=float, help="Minimum risk-reward ratio")
    
    # Backtest settings
    parser.add_argument("--capital", type=float, default=10000,
                       help="Initial capital")
    parser.add_argument("--commission", type=float, default=0.0004,
                       help="Commission rate per side")
    parser.add_argument("--slippage", type=float, default=0.0001,
                       help="Slippage rate")
    
    # Options
    parser.add_argument("--walk-forward", action="store_true",
                       help="Run walk-forward analysis")
    parser.add_argument("--save", action="store_true",
                       help="Save results to file")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Verbose logging")
    
    args = parser.parse_args()
    
    # Setup logging
    if args.verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)
        
    # Parse dates
    start_date = None
    end_date = None
    
    if args.start:
        start_date = datetime.fromisoformat(args.start).replace(tzinfo=timezone.utc)
    if args.end:
        end_date = datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc)
    if args.days:
        end_date = datetime.now(timezone.utc)
        start_date = end_date - timedelta(days=args.days)
        
    logger.info(f"Running backtest for {args.symbol} {args.tf}")
    if start_date and end_date:
        logger.info(f"Date range: {start_date.date()} to {end_date.date()}")
        
    try:
        # Load data
        candles = load_backtest_data(args.symbol, args.tf, start_date, end_date)
        
        if not candles:
            logger.error("No data available for backtesting")
            sys.exit(1)
            
        # Create strategy
        strategy_params = create_strategy_from_args(args)
        strategy = CompositeStrategy(strategy_params)
        
        logger.info(f"Strategy parameters: {strategy_params.dict()}")
        
        if args.walk_forward:
            # Run walk-forward analysis
            run_walk_forward(args.symbol, args.tf, strategy_params, candles, args)
        else:
            # Run single backtest
            engine = BacktestEngine(
                initial_capital=args.capital,
                commission_rate=args.commission,
                slippage_rate=args.slippage
            )
            
            result = engine.run_backtest(
                candles=candles,
                strategy=strategy,
                start_date=start_date,
                end_date=end_date
            )
            
            # Print results
            print_backtest_results(result)
            
            # Save results if requested
            if args.save:
                save_results(result, args)
                
    except KeyboardInterrupt:
        logger.info("Backtest interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Backtest failed: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
