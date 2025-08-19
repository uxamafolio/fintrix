"""Smoke tests for end-to-end system functionality"""

import pytest
import asyncio
import tempfile
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import patch, MagicMock
from src.config.settings import Settings
from src.data.schema import Candle
from src.data.store import DataStore
from src.strategy.composite import CompositeStrategy
from src.strategy.params import get_default_params
from src.backtest.engine import BacktestEngine
from src.scanner.dedup import SignalDeduplicator
from src.scanner.risk import RiskManager


@pytest.fixture
def test_settings():
    """Create test settings with temporary directory"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        settings = Settings(
            data_dir=tmp_dir,
            debug=True,
            scanner_symbols=["BTCUSDT", "ETHUSDT"],
            scanner_timeframes=["15m", "30m"],
            max_positions=2,
            max_risk_per_trade_pct=1.0
        )
        yield settings


@pytest.fixture
def sample_market_data():
    """Create sample market data for testing"""
    candles = []
    base_time = datetime(2023, 1, 1, tzinfo=timezone.utc)
    base_price = 50000.0
    
    # Create 30 days of 15-minute candles with realistic price movement
    for i in range(2880):  # 30 days * 24 hours * 4 (15-min intervals)
        # Simulate price movement with trend and volatility
        time_hours = i / 4
        trend = 0.1 * time_hours  # Slight upward trend
        cycle = 100 * (1 + 0.5 * (time_hours % 168) / 168)  # Weekly cycle
        noise = (i % 17 - 8) * 2  # Random-like noise
        
        price = base_price + trend + cycle + noise
        
        # OHLC with realistic relationships
        high = price + abs(i % 7) * 5
        low = price - abs(i % 7) * 5
        open_price = price + (i % 9 - 4) * 2
        
        candle = Candle(
            symbol="BTCUSDT",
            timeframe="15m",
            timestamp=base_time + timedelta(minutes=15 * i),
            open=open_price,
            high=high,
            low=low,
            close=price,
            volume=1000 + i * 5
        )
        candles.append(candle)
    
    return candles


class TestDataPipeline:
    """Test the complete data pipeline"""
    
    def test_data_storage_and_retrieval(self, test_settings, sample_market_data):
        """Test storing and retrieving market data"""
        data_store = DataStore(test_settings.data_dir)
        
        # Save candles
        data_store.save_candles(sample_market_data, processed=False)
        
        # Load candles back
        loaded_candles = data_store.load_candles("BTCUSDT", "15m", processed=False)
        
        assert len(loaded_candles) == len(sample_market_data)
        assert loaded_candles[0].symbol == "BTCUSDT"
        assert loaded_candles[0].timeframe == "15m"
        
        # Test date filtering
        start_date = sample_market_data[100].timestamp
        end_date = sample_market_data[200].timestamp
        
        filtered_candles = data_store.load_candles(
            "BTCUSDT", "15m", 
            start_date=start_date, 
            end_date=end_date,
            processed=False
        )
        
        assert len(filtered_candles) <= 101  # Should be around 100 candles
        assert all(start_date <= c.timestamp <= end_date for c in filtered_candles)
    
    def test_data_resampling(self, test_settings, sample_market_data):
        """Test data resampling functionality"""
        from src.data.resample import resample_candles
        
        # Resample 15m to 1h
        hourly_candles = resample_candles(sample_market_data, "1h")
        
        # Should have roughly 1/4 the number of candles
        expected_count = len(sample_market_data) // 4
        assert abs(len(hourly_candles) - expected_count) <= 2
        
        # Check OHLC integrity
        for candle in hourly_candles:
            assert candle.low <= candle.open <= candle.high
            assert candle.low <= candle.close <= candle.high
            assert candle.timeframe == "1h"
    
    def test_data_export(self, test_settings, sample_market_data):
        """Test data export functionality"""
        data_store = DataStore(test_settings.data_dir)
        
        # Save and export data
        data_store.save_candles(sample_market_data, processed=False)
        csv_path = data_store.export_to_csv("BTCUSDT", "15m", processed=False)
        
        assert csv_path is not None
        assert csv_path.exists()
        assert csv_path.suffix == '.csv'
        
        # Verify CSV content
        import pandas as pd
        df = pd.read_csv(csv_path)
        
        assert len(df) == len(sample_market_data)
        required_columns = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
        assert all(col in df.columns for col in required_columns)


class TestStrategyPipeline:
    """Test the complete strategy pipeline"""
    
    def test_strategy_signal_generation(self, test_settings, sample_market_data):
        """Test strategy signal generation"""
        params = get_default_params('conservative', 'BTCUSDT', '15m')
        strategy = CompositeStrategy(params)
        
        # Generate signal from data
        signal = strategy.generate_signal(sample_market_data)
        
        if signal:  # Strategy might not always generate signals
            assert signal.symbol == "BTCUSDT"
            assert signal.timeframe == "15m"
            assert signal.entry_price > 0
            assert signal.stop_loss > 0
            assert len(signal.take_profits) > 0
            assert signal.risk_reward_ratio > 0
            assert 0 <= signal.confidence <= 1
            
            # Validate signal quality
            is_valid = strategy.validate_signal_quality(signal, sample_market_data)
            if is_valid:
                assert signal.risk_reward_ratio >= params.min_risk_reward
                assert signal.confidence >= params.min_confidence
    
    def test_strategy_with_different_parameters(self, test_settings, sample_market_data):
        """Test strategy with different parameter sets"""
        # Test conservative parameters
        conservative_params = get_default_params('conservative', 'BTCUSDT', '15m')
        conservative_strategy = CompositeStrategy(conservative_params)
        conservative_signal = conservative_strategy.generate_signal(sample_market_data)
        
        # Test aggressive parameters
        aggressive_params = get_default_params('aggressive', 'BTCUSDT', '15m')
        aggressive_strategy = CompositeStrategy(aggressive_params)
        aggressive_signal = aggressive_strategy.generate_signal(sample_market_data)
        
        # Both strategies should work without errors
        # Aggressive might be more likely to generate signals
        if conservative_signal and aggressive_signal:
            # Conservative should have higher confidence threshold
            assert conservative_signal.confidence >= aggressive_signal.confidence or \
                   conservative_params.min_confidence >= aggressive_params.min_confidence


class TestBacktestPipeline:
    """Test the complete backtesting pipeline"""
    
    def test_full_backtest_workflow(self, test_settings, sample_market_data):
        """Test complete backtest workflow"""
        # Setup strategy
        params = get_default_params('conservative', 'BTCUSDT', '15m')
        strategy = CompositeStrategy(params)
        
        # Setup backtest engine
        engine = BacktestEngine(
            initial_capital=10000.0,
            commission_rate=0.001,
            slippage_rate=0.0005
        )
        
        # Run backtest
        result = engine.run_backtest(
            candles=sample_market_data,
            strategy=strategy
        )
        
        # Validate results
        assert result.initial_capital == 10000.0
        assert result.final_capital > 0
        assert result.total_trades >= 0
        assert isinstance(result.win_rate, float)
        assert result.win_rate >= 0 and result.win_rate <= 100
        assert result.profit_factor >= 0
        assert result.max_drawdown_pct >= 0
        assert isinstance(result.sharpe_ratio, float)
        assert len(result.equity_curve) > 0
        
        # Save backtest results
        data_store = DataStore(test_settings.data_dir)
        data_store.save_backtest_result(result, "smoke_test_backtest")
        
        # Load results back
        loaded_result = data_store.load_backtest_result("smoke_test_backtest")
        assert loaded_result is not None
        assert loaded_result.initial_capital == result.initial_capital
        assert loaded_result.total_trades == result.total_trades
    
    def test_walk_forward_analysis(self, test_settings, sample_market_data):
        """Test walk-forward analysis"""
        params = get_default_params('conservative', 'BTCUSDT', '15m')
        strategy = CompositeStrategy(params)
        
        engine = BacktestEngine(initial_capital=10000.0)
        
        # Run walk-forward analysis
        results = engine.walk_forward_analysis(
            candles=sample_market_data,
            strategy=strategy,
            train_ratio=0.7,
            step_ratio=0.1
        )
        
        assert isinstance(results, list)
        assert len(results) > 0
        
        # Each result should be valid
        for result in results:
            assert result.initial_capital == 10000.0
            assert result.total_trades >= 0
            assert len(result.equity_curve) > 0


class TestRiskManagementPipeline:
    """Test risk management integration"""
    
    def test_risk_manager_integration(self, test_settings):
        """Test risk manager with signal validation"""
        risk_manager = RiskManager(test_settings)
        
        # Create test signal
        from src.data.schema import Signal, Direction, TakeProfitLevel
        
        signal = Signal(
            symbol="BTCUSDT",
            timeframe="15m",
            direction=Direction.LONG,
            timestamp=datetime.now(timezone.utc),
            bar_open_time=datetime.now(timezone.utc),
            entry_price=50000.0,
            stop_loss=49000.0,
            take_profits=[
                TakeProfitLevel(price=51000.0, quantity_pct=0.5),
                TakeProfitLevel(price=52000.0, quantity_pct=0.5)
            ],
            risk_reward_ratio=2.0,
            confidence=0.7,
            strategy_params={}
        )
        
        # Test risk validation
        is_valid = risk_manager.check_signal_risk(signal)
        assert isinstance(is_valid, bool)
        
        # Test position sizing
        position_sizing = risk_manager.get_position_sizes(signal, 10000.0, 'fixed_pct')
        assert position_sizing['position_size'] > 0
        assert position_sizing['notional_value'] > 0
        assert position_sizing['risk_amount'] > 0
        
        # Test portfolio risk calculation
        portfolio_risk = risk_manager.calculate_portfolio_risk(10000.0)
        assert 'total_exposure_pct' in portfolio_risk
        assert 'positions_count' in portfolio_risk
        assert portfolio_risk['positions_count'] == 0  # No positions yet
    
    def test_deduplication_integration(self, test_settings):
        """Test signal deduplication"""
        deduplicator = SignalDeduplicator(test_settings)
        
        # Create test signal
        from src.data.schema import Signal, Direction, TakeProfitLevel
        
        signal = Signal(
            symbol="BTCUSDT",
            timeframe="15m",
            direction=Direction.LONG,
            timestamp=datetime.now(timezone.utc),
            bar_open_time=datetime(2023, 1, 1, 12, 0, tzinfo=timezone.utc),
            entry_price=50000.0,
            stop_loss=49000.0,
            take_profits=[TakeProfitLevel(price=51000.0, quantity_pct=1.0)],
            risk_reward_ratio=2.0,
            confidence=0.7,
            strategy_params={}
        )
        
        # First check should not be duplicate
        assert not deduplicator.is_duplicate(signal)
        
        # Record signal
        deduplicator.record_signal(signal)
        
        # Second check should be duplicate
        assert deduplicator.is_duplicate(signal)
        
        # Get statistics
        stats = deduplicator.get_stats()
        assert stats['total_signals'] >= 1
        assert stats['duplicates_filtered'] >= 1


class TestAsyncComponents:
    """Test async components integration"""
    
    @pytest.mark.asyncio
    async def test_mock_scanner_workflow(self, test_settings, sample_market_data):
        """Test scanner-like workflow with mocked external services"""
        from src.scanner.runner import AsyncScanner
        
        # Mock external API calls
        with patch('src.adapters.ccxt_client.CCXTClient') as mock_ccxt, \
             patch('src.adapters.gold_provider.TwelveDataProvider') as mock_gold, \
             patch('src.alerts.telegram.TelegramBot') as mock_telegram:
            
            # Setup mocks
            mock_ccxt_instance = MagicMock()
            mock_ccxt_instance.fetch_ohlcv.return_value = sample_market_data[:100]
            mock_ccxt.return_value.__aenter__.return_value = mock_ccxt_instance
            
            mock_gold_instance = MagicMock()
            mock_gold.return_value.__aenter__.return_value = mock_gold_instance
            
            mock_telegram_instance = MagicMock()
            mock_telegram.return_value = mock_telegram_instance
            
            # Test scanner initialization
            scanner = AsyncScanner(test_settings)
            
            # Test status without connection
            status = scanner.get_status()
            assert 'running' in status
            assert 'scan_count' in status
            assert 'symbols' in status
            assert 'timeframes' in status
    
    @pytest.mark.asyncio
    async def test_mock_data_fetching(self, test_settings, sample_market_data):
        """Test data fetching workflow"""
        from src.adapters.ccxt_client import CCXTClient
        
        with patch('ccxt.async_support.binance') as mock_exchange_class:
            # Setup mock exchange
            mock_exchange = MagicMock()
            mock_exchange.load_markets.return_value = {"BTCUSDT": {"active": True}}
            mock_exchange.fetch_ohlcv.return_value = [
                [candle.timestamp.timestamp() * 1000, candle.open, candle.high, 
                 candle.low, candle.close, candle.volume]
                for candle in sample_market_data[:10]
            ]
            mock_exchange_class.return_value = mock_exchange
            
            # Test client
            client = CCXTClient(test_settings)
            await client.connect()
            
            # Fetch data
            candles = await client.fetch_ohlcv("BTCUSDT", "15m", 10)
            
            assert len(candles) == 10
            assert all(isinstance(c.open, float) for c in candles)
            assert all(c.symbol == "BTCUSDT" for c in candles)
            
            await client.close()


class TestSystemIntegration:
    """Test complete system integration"""
    
    def test_configuration_loading(self, test_settings):
        """Test configuration system"""
        # Test settings validation
        api_validation = test_settings.validate_api_keys()
        assert isinstance(api_validation, dict)
        assert 'binance_keys' in api_validation
        assert 'telegram_bot' in api_validation
        
        # Test configuration summary
        summary = test_settings.get_summary()
        assert 'app_name' in summary
        assert 'symbols_count' in summary
        assert 'timeframes_count' in summary
    
    def test_logging_configuration(self, test_settings):
        """Test logging setup"""
        import logging
        
        # Setup logging
        test_settings.setup_logging()
        
        # Test that logger works
        logger = logging.getLogger("test_logger")
        logger.info("Test log message")
        
        # Should not raise any exceptions
        assert True
    
    def test_data_directory_structure(self, test_settings):
        """Test data directory structure creation"""
        data_store = DataStore(test_settings.data_dir)
        
        # Check directory structure
        assert data_store.raw_dir.exists()
        assert data_store.processed_dir.exists()
        assert data_store.results_dir.exists()
        
        # Test available data listing
        available = data_store.get_available_data()
        assert 'raw' in available
        assert 'processed' in available
        assert 'results' in available
    
    def test_error_handling_resilience(self, test_settings):
        """Test system resilience to errors"""
        # Test with invalid data
        data_store = DataStore(test_settings.data_dir)
        
        # Should handle empty data gracefully
        empty_candles = []
        data_store.save_candles(empty_candles)
        
        loaded = data_store.load_candles("NONEXISTENT", "1m")
        assert loaded == []
        
        # Test with invalid backtest result
        invalid_result = data_store.load_backtest_result("nonexistent")
        assert invalid_result is None


@pytest.mark.integration
class TestEndToEndWorkflow:
    """End-to-end workflow tests"""
    
    def test_complete_trading_workflow(self, test_settings, sample_market_data):
        """Test complete workflow from data to signal to backtest"""
        # 1. Data storage
        data_store = DataStore(test_settings.data_dir)
        data_store.save_candles(sample_market_data, processed=False)
        
        # 2. Strategy setup
        params = get_default_params('conservative', 'BTCUSDT', '15m')
        strategy = CompositeStrategy(params)
        
        # 3. Signal generation
        signal = strategy.generate_signal(sample_market_data)
        
        # 4. Risk management
        risk_manager = RiskManager(test_settings)
        if signal:
            risk_check = risk_manager.check_signal_risk(signal)
            assert isinstance(risk_check, bool)
        
        # 5. Deduplication
        deduplicator = SignalDeduplicator(test_settings)
        if signal:
            is_duplicate = deduplicator.is_duplicate(signal)
            if not is_duplicate:
                deduplicator.record_signal(signal)
        
        # 6. Backtesting
        engine = BacktestEngine(initial_capital=10000.0)
        backtest_result = engine.run_backtest(
            candles=sample_market_data,
            strategy=strategy
        )
        
        # 7. Results storage
        data_store.save_backtest_result(backtest_result, "end_to_end_test")
        
        # Verify complete workflow
        assert backtest_result.initial_capital == 10000.0
        assert backtest_result.total_trades >= 0
        
        # Check that result was saved
        loaded_result = data_store.load_backtest_result("end_to_end_test")
        assert loaded_result is not None
    
    def test_multi_symbol_workflow(self, test_settings):
        """Test workflow with multiple symbols"""
        # Create data for multiple symbols
        symbols = ["BTCUSDT", "ETHUSDT"]
        data_store = DataStore(test_settings.data_dir)
        
        for symbol in symbols:
            # Create sample data for each symbol
            candles = []
            base_time = datetime(2023, 1, 1, tzinfo=timezone.utc)
            base_price = 50000.0 if symbol == "BTCUSDT" else 3000.0
            
            for i in range(100):
                candle = Candle(
                    symbol=symbol,
                    timeframe="15m",
                    timestamp=base_time + timedelta(minutes=15 * i),
                    open=base_price + i,
                    high=base_price + i + 10,
                    low=base_price + i - 10,
                    close=base_price + i + 5,
                    volume=1000
                )
                candles.append(candle)
            
            # Store data
            data_store.save_candles(candles, processed=False)
            
            # Test strategy for each symbol
            params = get_default_params('conservative', symbol, '15m')
            strategy = CompositeStrategy(params)
            signal = strategy.generate_signal(candles)
            
            if signal:
                assert signal.symbol == symbol
        
        # Verify data for all symbols
        available = data_store.get_available_data()
        assert len(available['raw']) >= len(symbols)


@pytest.mark.slow
class TestPerformanceSmokeTest:
    """Performance smoke tests"""
    
    def test_large_dataset_processing(self, test_settings):
        """Test system with larger dataset"""
        # Create larger dataset (1 year of 15-minute data)
        large_dataset = []
        base_time = datetime(2023, 1, 1, tzinfo=timezone.utc)
        
        for i in range(35040):  # 365 days * 24 hours * 4 (15-min intervals)
            candle = Candle(
                symbol="BTCUSDT",
                timeframe="15m",
                timestamp=base_time + timedelta(minutes=15 * i),
                open=50000 + i * 0.1,
                high=50010 + i * 0.1,
                low=49990 + i * 0.1,
                close=50005 + i * 0.1,
                volume=1000
            )
            large_dataset.append(candle)
        
        # Test data storage
        data_store = DataStore(test_settings.data_dir)
        data_store.save_candles(large_dataset, processed=False)
        
        # Test strategy
        params = get_default_params('conservative', 'BTCUSDT', '15m')
        strategy = CompositeStrategy(params)
        
        # Should complete without timeout
        signal = strategy.generate_signal(large_dataset)
        
        # Test backtest (with subset to avoid long runtime)
        subset = large_dataset[:5000]  # Use subset for performance
        engine = BacktestEngine(initial_capital=10000.0)
        result = engine.run_backtest(candles=subset, strategy=strategy)
        
        assert result.total_trades >= 0
        assert len(result.equity_curve) > 0
    
    def test_concurrent_operations_simulation(self, test_settings):
        """Test simulated concurrent operations"""
        import threading
        import queue
        
        results = queue.Queue()
        
        def worker(worker_id):
            try:
                # Each worker processes different symbol
                symbol = f"TEST{worker_id}"
                
                # Create small dataset
                candles = []
                base_time = datetime(2023, 1, 1, tzinfo=timezone.utc)
                
                for i in range(100):
                    candle = Candle(
                        symbol=symbol,
                        timeframe="15m",
                        timestamp=base_time + timedelta(minutes=15 * i),
                        open=1000 + i,
                        high=1010 + i,
                        low=990 + i,
                        close=1005 + i,
                        volume=1000
                    )
                    candles.append(candle)
                
                # Process with strategy
                params = get_default_params('conservative', symbol, '15m')
                strategy = CompositeStrategy(params)
                signal = strategy.generate_signal(candles)
                
                results.put((worker_id, "SUCCESS", signal is not None))
                
            except Exception as e:
                results.put((worker_id, "ERROR", str(e)))
        
        # Run multiple workers
        threads = []
        for worker_id in range(3):
            thread = threading.Thread(target=worker, args=(worker_id,))
            threads.append(thread)
            thread.start()
        
        # Wait for completion
        for thread in threads:
            thread.join()
        
        # Check results
        result_list = []
        while not results.empty():
            result_list.append(results.get())
        
        # All workers should succeed
        assert len(result_list) == 3
        errors = [r for r in result_list if r[1] == "ERROR"]
        assert len(errors) == 0


def test_end_to_end_flow(test_settings, sample_market_data):
    """End-to-end smoke test: fetch, scan, alert, backtest, paper trade (stub)."""
    # Fetch & store data
    store = DataStore(test_settings.data_dir)
    store.save_candles(sample_market_data)
    loaded = store.load_candles("BTCUSDT", "15m")
    assert loaded
    # Run strategy
    params = get_default_params('conservative', symbol="BTCUSDT", timeframe="15m")
    strategy = CompositeStrategy(params)
    signal = strategy.generate_signal(loaded)
    # Deduplication
    dedup = SignalDeduplicator(test_settings)
    if signal:
        dedup.record_signal(signal)
        assert dedup.is_duplicate(signal)
    # Backtest
    engine = BacktestEngine(initial_capital=10000.0)
    result = engine.run_backtest(candles=loaded, strategy=strategy)
    assert result.final_capital > 0
    # Paper trade (stub)
    # TODO: Implement actual paper trading logic
    print("End-to-end smoke test passed.")
