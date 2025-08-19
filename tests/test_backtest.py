"""Tests for backtesting engine and metrics"""

import pytest
from datetime import datetime, timezone, timedelta
from unittest.mock import Mock, patch
from src.data.schema import Candle, Signal, Direction, TakeProfitLevel
from src.backtest.engine import BacktestEngine
from src.backtest.metrics import MetricsCalculator, calculate_sharpe_ratio, calculate_max_drawdown
from src.strategy.composite import CompositeStrategy
from src.strategy.params import StrategyParams


@pytest.fixture
def sample_candles():
    """Create sample candles for backtesting"""
    candles = []
    base_time = datetime(2023, 1, 1, tzinfo=timezone.utc)
    base_price = 100.0
    
    for i in range(365):  # One year of daily data
        # Create trending price movement
        trend = i * 0.05  # Gradual upward trend
        volatility = (i % 20 - 10) * 0.5  # Some volatility
        price = base_price + trend + volatility
        
        high = price + abs(i % 5) * 0.3
        low = price - abs(i % 5) * 0.3
        open_price = price + (i % 7 - 3) * 0.2
        
        candle = Candle(
            symbol="BTCUSDT",
            timeframe="1d",
            timestamp=base_time + timedelta(days=i),
            open=open_price,
            high=high,
            low=low,
            close=price,
            volume=1000.0 + i * 10
        )
        candles.append(candle)
    
    return candles


@pytest.fixture
def mock_strategy():
    """Create a mock strategy that generates predictable signals"""
    strategy = Mock(spec=CompositeStrategy)
    
    def generate_signal_side_effect(candles, current_time=None):
        # Generate signal every 10th candle
        if len(candles) % 10 == 0 and len(candles) > 50:
            current_candle = candles[-1]
            
            # Alternate between LONG and SHORT
            direction = Direction.LONG if len(candles) % 20 == 0 else Direction.SHORT
            
            signal = Signal(
                symbol=current_candle.symbol,
                timeframe=current_candle.timeframe,
                direction=direction,
                timestamp=current_candle.timestamp,
                bar_open_time=current_candle.timestamp,
                entry_price=current_candle.close,
                stop_loss=current_candle.close * (0.95 if direction == Direction.LONG else 1.05),
                take_profits=[
                    TakeProfitLevel(price=current_candle.close * (1.02 if direction == Direction.LONG else 0.98), quantity_pct=0.5),
                    TakeProfitLevel(price=current_candle.close * (1.04 if direction == Direction.LONG else 0.96), quantity_pct=0.5)
                ],
                risk_reward_ratio=2.0,
                confidence=0.7,
                strategy_params={}
            )
            return signal
        return None
    
    strategy.generate_signal.side_effect = generate_signal_side_effect
    strategy.validate_signal_quality.return_value = True
    strategy.params = StrategyParams()
    
    return strategy


class TestBacktestEngine:
    """Test backtesting engine functionality"""
    
    def test_engine_initialization(self):
        """Test backtest engine initialization"""
        engine = BacktestEngine(
            initial_capital=10000.0,
            commission_rate=0.001,
            slippage_rate=0.0005,
            max_positions=3
        )
        
        assert engine.initial_capital == 10000.0
        assert engine.commission_rate == 0.001
        assert engine.slippage_rate == 0.0005
        assert engine.max_positions == 3
        assert engine.current_capital == 10000.0
        assert len(engine.open_trades) == 0
        assert len(engine.closed_trades) == 0
    
    def test_basic_backtest_run(self, sample_candles, mock_strategy):
        """Test basic backtest execution"""
        engine = BacktestEngine(initial_capital=10000.0)
        
        result = engine.run_backtest(
            candles=sample_candles,
            strategy=mock_strategy
        )
        
        # Check result structure
        assert result.initial_capital == 10000.0
        assert result.final_capital > 0
        assert result.start_date == sample_candles[0].timestamp
        assert result.end_date == sample_candles[-1].timestamp
        assert result.total_trades >= 0
        assert isinstance(result.equity_curve, list)
        assert len(result.trades) >= 0
    
    def test_profitable_backtest(self, sample_candles, mock_strategy):
        """Test backtest with profitable strategy"""
        # Modify mock strategy to be consistently profitable
        def profitable_signal(candles, current_time=None):
            if len(candles) % 20 == 0 and len(candles) > 50:
                current_candle = candles[-1]
                signal = Signal(
                    symbol=current_candle.symbol,
                    timeframe=current_candle.timeframe,
                    direction=Direction.LONG,  # Always long in uptrend
                    timestamp=current_candle.timestamp,
                    bar_open_time=current_candle.timestamp,
                    entry_price=current_candle.close,
                    stop_loss=current_candle.close * 0.95,
                    take_profits=[
                        TakeProfitLevel(price=current_candle.close * 1.1, quantity_pct=1.0)
                    ],
                    risk_reward_ratio=2.0,
                    confidence=0.8,
                    strategy_params={}
                )
                return signal
            return None
        
        mock_strategy.generate_signal.side_effect = profitable_signal
        
        engine = BacktestEngine(initial_capital=10000.0)
        result = engine.run_backtest(candles=sample_candles, strategy=mock_strategy)
        
        # Should be profitable in uptrending market
        assert result.total_return >= 0  # At least break even
        assert result.total_trades > 0
        
        if result.total_trades > 0:
            assert result.win_rate >= 0
            assert result.profit_factor >= 0
    
    def test_date_filtering(self, sample_candles, mock_strategy):
        """Test backtest with date range filtering"""
        start_date = sample_candles[100].timestamp
        end_date = sample_candles[200].timestamp
        
        engine = BacktestEngine(initial_capital=10000.0)
        result = engine.run_backtest(
            candles=sample_candles,
            strategy=mock_strategy,
            start_date=start_date,
            end_date=end_date
        )
        
        assert result.start_date >= start_date
        assert result.end_date <= end_date
    
    def test_commission_and_slippage(self, sample_candles, mock_strategy):
        """Test that commission and slippage are applied"""
        # Test with high commission/slippage
        engine_high_costs = BacktestEngine(
            initial_capital=10000.0,
            commission_rate=0.01,  # 1% commission
            slippage_rate=0.005   # 0.5% slippage
        )
        
        # Test with low commission/slippage
        engine_low_costs = BacktestEngine(
            initial_capital=10000.0,
            commission_rate=0.0001,  # 0.01% commission
            slippage_rate=0.0001     # 0.01% slippage
        )
        
        result_high = engine_high_costs.run_backtest(candles=sample_candles, strategy=mock_strategy)
        result_low = engine_low_costs.run_backtest(candles=sample_candles, strategy=mock_strategy)
        
        # High costs should result in lower performance
        if result_high.total_trades > 0 and result_low.total_trades > 0:
            assert result_low.total_return >= result_high.total_return
    
    def test_max_positions_limit(self, sample_candles):
        """Test maximum positions limit"""
        # Create strategy that generates many signals
        strategy = Mock(spec=CompositeStrategy)
        
        def frequent_signals(candles, current_time=None):
            if len(candles) > 50:  # Generate signal every time
                current_candle = candles[-1]
                signal = Signal(
                    symbol=current_candle.symbol,
                    timeframe=current_candle.timeframe,
                    direction=Direction.LONG,
                    timestamp=current_candle.timestamp,
                    bar_open_time=current_candle.timestamp,
                    entry_price=current_candle.close,
                    stop_loss=current_candle.close * 0.95,
                    take_profits=[
                        TakeProfitLevel(price=current_candle.close * 1.05, quantity_pct=1.0)
                    ],
                    risk_reward_ratio=1.0,
                    confidence=0.6,
                    strategy_params={}
                )
                return signal
            return None
        
        strategy.generate_signal.side_effect = frequent_signals
        strategy.validate_signal_quality.return_value = True
        strategy.params = StrategyParams()
        
        engine = BacktestEngine(initial_capital=10000.0, max_positions=2)
        result = engine.run_backtest(candles=sample_candles, strategy=strategy)
        
        # Should respect max positions limit
        # Check that we never had more than 2 open positions at once
        max_open = max(point.get('open_positions', 0) for point in result.equity_curve)
        assert max_open <= 2
    
    def test_empty_data_handling(self, mock_strategy):
        """Test backtest with empty data"""
        engine = BacktestEngine(initial_capital=10000.0)
        
        with pytest.raises(ValueError):
            engine.run_backtest(candles=[], strategy=mock_strategy)
    
    def test_insufficient_data_handling(self, mock_strategy):
        """Test backtest with insufficient data"""
        # Create minimal candles
        few_candles = []
        base_time = datetime(2023, 1, 1, tzinfo=timezone.utc)
        
        for i in range(10):  # Less than min_data_points
            candle = Candle(
                symbol="TEST", timeframe="1d",
                timestamp=base_time + timedelta(days=i),
                open=100, high=101, low=99, close=100, volume=1000
            )
            few_candles.append(candle)
        
        engine = BacktestEngine(initial_capital=10000.0)
        
        with pytest.raises(ValueError):
            engine.run_backtest(candles=few_candles, strategy=mock_strategy)


class TestWalkForwardAnalysis:
    """Test walk-forward analysis functionality"""
    
    def test_walk_forward_basic(self, sample_candles, mock_strategy):
        """Test basic walk-forward analysis"""
        engine = BacktestEngine(initial_capital=10000.0)
        
        results = engine.walk_forward_analysis(
            candles=sample_candles,
            strategy=mock_strategy,
            train_ratio=0.7,
            step_ratio=0.1
        )
        
        assert isinstance(results, list)
        assert len(results) > 0
        
        # Check each result
        for result in results:
            assert result.initial_capital == 10000.0
            assert result.total_trades >= 0
            assert isinstance(result.equity_curve, list)
    
    def test_walk_forward_parameters(self, sample_candles, mock_strategy):
        """Test walk-forward with different parameters"""
        engine = BacktestEngine(initial_capital=10000.0)
        
        # Test different ratios
        results1 = engine.walk_forward_analysis(
            candles=sample_candles,
            strategy=mock_strategy,
            train_ratio=0.8,
            step_ratio=0.05
        )
        
        results2 = engine.walk_forward_analysis(
            candles=sample_candles,
            strategy=mock_strategy,
            train_ratio=0.6,
            step_ratio=0.2
        )
        
        # Different parameters should give different number of windows
        assert len(results1) != len(results2)


class TestMetricsCalculator:
    """Test metrics calculation"""
    
    def test_metrics_calculator_initialization(self):
        """Test metrics calculator initialization"""
        calc = MetricsCalculator(risk_free_rate=0.03)
        assert calc.risk_free_rate == 0.03
    
    def test_sharpe_ratio_calculation(self):
        """Test Sharpe ratio calculation"""
        # Positive returns
        returns = [0.01, 0.02, -0.005, 0.015, 0.008]
        sharpe = calculate_sharpe_ratio(returns, risk_free_rate=0.02)
        
        assert isinstance(sharpe, float)
        
        # Empty returns
        assert calculate_sharpe_ratio([], risk_free_rate=0.02) == 0.0
        
        # Single return
        assert calculate_sharpe_ratio([0.01], risk_free_rate=0.02) == 0.0
    
    def test_max_drawdown_calculation(self):
        """Test maximum drawdown calculation"""
        # Equity curve with drawdown
        equity_values = [10000, 10500, 10200, 9800, 9500, 10000, 11000]
        
        max_dd_abs, max_dd_pct = calculate_max_drawdown(equity_values)
        
        assert max_dd_abs > 0
        assert max_dd_pct > 0
        assert max_dd_pct <= 100
        
        # Monotonically increasing should have zero drawdown
        increasing_values = [10000, 10500, 11000, 11500, 12000]
        max_dd_abs, max_dd_pct = calculate_max_drawdown(increasing_values)
        
        assert max_dd_abs == 0.0
        assert max_dd_pct == 0.0
        
        # Empty values
        assert calculate_max_drawdown([]) == (0.0, 0.0)
    
    def test_comprehensive_metrics(self, sample_candles, mock_strategy):
        """Test comprehensive metrics calculation"""
        engine = BacktestEngine(initial_capital=10000.0)
        result = engine.run_backtest(candles=sample_candles, strategy=mock_strategy)
        
        # Check all metrics are present and reasonable
        assert result.total_return_pct is not None
        assert result.win_rate >= 0 and result.win_rate <= 100
        assert result.profit_factor >= 0
        assert result.max_drawdown_pct >= 0
        assert result.sharpe_ratio is not None
        assert result.sortino_ratio is not None
        assert result.calmar_ratio is not None
        
        # CAGR calculation
        cagr = result.cagr
        assert isinstance(cagr, float)
        
        # Risk metrics
        assert result.value_at_risk_95 is not None
        assert result.conditional_var_95 is not None


class TestBacktestEdgeCases:
    """Test backtest edge cases"""
    
    def test_no_signals_generated(self, sample_candles):
        """Test backtest when strategy generates no signals"""
        strategy = Mock(spec=CompositeStrategy)
        strategy.generate_signal.return_value = None
        strategy.validate_signal_quality.return_value = True
        strategy.params = StrategyParams()
        
        engine = BacktestEngine(initial_capital=10000.0)
        result = engine.run_backtest(candles=sample_candles, strategy=strategy)
        
        assert result.total_trades == 0
        assert result.final_capital == result.initial_capital
        assert result.total_return == 0.0
        assert result.win_rate == 0.0
    
    def test_all_losing_trades(self, sample_candles):
        """Test backtest with all losing trades"""
        strategy = Mock(spec=CompositeStrategy)
        
        def losing_signal(candles, current_time=None):
            if len(candles) % 50 == 0 and len(candles) > 50:
                current_candle = candles[-1]
                # Create signal that will lose money (wrong direction)
                signal = Signal(
                    symbol=current_candle.symbol,
                    timeframe=current_candle.timeframe,
                    direction=Direction.SHORT,  # Short in uptrend = loss
                    timestamp=current_candle.timestamp,
                    bar_open_time=current_candle.timestamp,
                    entry_price=current_candle.close,
                    stop_loss=current_candle.close * 1.02,  # Tight stop loss
                    take_profits=[
                        TakeProfitLevel(price=current_candle.close * 0.95, quantity_pct=1.0)
                    ],
                    risk_reward_ratio=1.0,
                    confidence=0.6,
                    strategy_params={}
                )
                return signal
            return None
        
        strategy.generate_signal.side_effect = losing_signal
        strategy.validate_signal_quality.return_value = True
        strategy.params = StrategyParams()
        
        engine = BacktestEngine(initial_capital=10000.0)
        result = engine.run_backtest(candles=sample_candles, strategy=strategy)
        
        if result.total_trades > 0:
            assert result.win_rate == 0.0
            assert result.final_capital < result.initial_capital
            assert result.profit_factor == 0.0
    
    def test_extreme_position_sizing(self, sample_candles, mock_strategy):
        """Test backtest with extreme position sizing"""
        # Test with very high risk per trade
        engine = BacktestEngine(
            initial_capital=10000.0,
            position_size_pct=0.9  # 90% of capital per trade
        )
        
        result = engine.run_backtest(candles=sample_candles, strategy=mock_strategy)
        
        # Should still complete without errors
        assert result.final_capital >= 0
        assert isinstance(result.total_trades, int)


@pytest.mark.integration
class TestBacktestIntegration:
    """Integration tests for backtesting"""
    
    def test_full_backtest_pipeline(self, sample_candles):
        """Test complete backtest pipeline with real strategy"""
        from src.strategy.composite import CompositeStrategy
        from src.strategy.params import get_default_params
        
        # Use real strategy
        params = get_default_params('conservative')
        strategy = CompositeStrategy(params)
        
        engine = BacktestEngine(initial_capital=10000.0)
        result = engine.run_backtest(candles=sample_candles, strategy=strategy)
        
        # Should complete successfully
        assert result.initial_capital == 10000.0
        assert result.final_capital > 0
        assert len(result.equity_curve) > 0
        
        # All metrics should be calculated
        assert result.sharpe_ratio is not None
        assert result.max_drawdown_pct >= 0
    
    def test_backtest_persistence(self, sample_candles, mock_strategy, tmp_path):
        """Test saving and loading backtest results"""
        from src.data.store import DataStore
        
        # Run backtest
        engine = BacktestEngine(initial_capital=10000.0)
        result = engine.run_backtest(candles=sample_candles, strategy=mock_strategy)
        
        # Save result
        data_store = DataStore(str(tmp_path))
        data_store.save_backtest_result(result, "test_backtest")
        
        # Load result
        loaded_result = data_store.load_backtest_result("test_backtest")
        
        assert loaded_result is not None
        assert loaded_result.initial_capital == result.initial_capital
        assert loaded_result.final_capital == result.final_capital
        assert loaded_result.total_trades == result.total_trades


@pytest.mark.slow
class TestBacktestPerformance:
    """Performance tests for backtesting"""
    
    def test_large_dataset_performance(self, mock_strategy):
        """Test backtest performance with large dataset"""
        import time
        
        # Create large dataset (10 years of hourly data)
        large_candles = []
        base_time = datetime(2013, 1, 1, tzinfo=timezone.utc)
        
        for i in range(87600):  # 10 years * 365 days * 24 hours
            candle = Candle(
                symbol="BTCUSDT", timeframe="1h",
                timestamp=base_time + timedelta(hours=i),
                open=100 + i * 0.01,
                high=101 + i * 0.01,
                low=99 + i * 0.01,
                close=100.5 + i * 0.01,
                volume=1000
            )
            large_candles.append(candle)
        
        engine = BacktestEngine(initial_capital=10000.0)
        
        start_time = time.time()
        result = engine.run_backtest(candles=large_candles, strategy=mock_strategy)
        end_time = time.time()
        
        # Should complete in reasonable time (less than 60 seconds)
        execution_time = end_time - start_time
        assert execution_time < 60.0
        
        # Should still produce valid results
        assert result.total_trades >= 0
        assert len(result.equity_curve) > 0
