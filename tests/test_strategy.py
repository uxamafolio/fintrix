"""Tests for trading strategy components"""

import pytest
from datetime import datetime, timezone, timedelta
from src.data.schema import Candle, Direction
from src.strategy.composite import CompositeStrategy
from src.strategy.params import StrategyParams, get_default_params


@pytest.fixture
def strategy_params():
    """Create default strategy parameters for testing"""
    return StrategyParams(
        ema_fast_period=12,
        ema_slow_period=26,
        rsi_period=14,
        rsi_long_min=50,
        rsi_short_max=50,
        atr_period=14,
        atr_stop_multiplier=2.0,
        pullback_min_pct=1.0,
        pullback_max_pct=5.0,
        min_confidence=0.6,
        min_risk_reward=1.2
    )


@pytest.fixture
def trending_up_candles():
    """Create candles with upward trend"""
    candles = []
    base_time = datetime(2023, 1, 1, tzinfo=timezone.utc)
    base_price = 100.0
    
    for i in range(200):
        # Gradual upward trend with some volatility
        trend = i * 0.1
        volatility = (i % 7 - 3) * 0.3
        price = base_price + trend + volatility
        
        high = price + abs(i % 3) * 0.2
        low = price - abs(i % 3) * 0.2
        open_price = price + (i % 5 - 2) * 0.1
        
        candle = Candle(
            symbol="BTCUSDT",
            timeframe="15m",
            timestamp=base_time + timedelta(minutes=15*i),
            open=open_price,
            high=high,
            low=low,
            close=price,
            volume=1000.0 + i * 10
        )
        candles.append(candle)
    
    return candles


@pytest.fixture
def trending_down_candles():
    """Create candles with downward trend"""
    candles = []
    base_time = datetime(2023, 1, 1, tzinfo=timezone.utc)
    base_price = 200.0
    
    for i in range(200):
        # Gradual downward trend with some volatility
        trend = -i * 0.1
        volatility = (i % 7 - 3) * 0.3
        price = max(50.0, base_price + trend + volatility)
        
        high = price + abs(i % 3) * 0.2
        low = price - abs(i % 3) * 0.2
        open_price = price + (i % 5 - 2) * 0.1
        
        candle = Candle(
            symbol="BTCUSDT",
            timeframe="15m",
            timestamp=base_time + timedelta(minutes=15*i),
            open=open_price,
            high=high,
            low=low,
            close=price,
            volume=1000.0 + i * 10
        )
        candles.append(candle)
    
    return candles


@pytest.fixture
def sideways_candles():
    """Create candles with sideways movement"""
    candles = []
    base_time = datetime(2023, 1, 1, tzinfo=timezone.utc)
    base_price = 100.0
    
    for i in range(200):
        # Sideways movement with volatility
        volatility = (i % 11 - 5) * 0.5
        price = base_price + volatility
        
        high = price + abs(i % 3) * 0.2
        low = price - abs(i % 3) * 0.2
        open_price = price + (i % 5 - 2) * 0.1
        
        candle = Candle(
            symbol="BTCUSDT",
            timeframe="15m",
            timestamp=base_time + timedelta(minutes=15*i),
            open=open_price,
            high=high,
            low=low,
            close=price,
            volume=1000.0 + i * 10
        )
        candles.append(candle)
    
    return candles


class TestStrategyParams:
    """Test strategy parameter validation and handling"""
    
    def test_default_params_creation(self):
        """Test creating default parameters"""
        params = StrategyParams()
        
        assert params.ema_fast_period == 20
        assert params.ema_slow_period == 50
        assert params.rsi_period == 14
        assert params.min_confidence == 0.6
    
    def test_params_validation(self):
        """Test parameter validation"""
        # Valid parameters
        params = StrategyParams(
            ema_fast_period=12,
            ema_slow_period=26,
            rsi_long_min=45,
            rsi_short_max=55
        )
        assert params.ema_fast_period == 12
        
        # Invalid parameters should raise validation error
        with pytest.raises(ValueError):
            StrategyParams(ema_fast_period=50, ema_slow_period=20)  # Fast > Slow
    
    def test_get_default_params(self):
        """Test getting default parameters with overrides"""
        # Default conservative
        params = get_default_params('conservative')
        assert params.min_confidence >= 0.6
        
        # Aggressive style
        params = get_default_params('aggressive')
        assert params.min_confidence <= 0.6
        
        # Symbol-specific overrides
        params = get_default_params('conservative', symbol='BTCUSDT')
        assert params is not None
        
        # Timeframe-specific overrides
        params = get_default_params('conservative', timeframe='1m')
        assert params.ema_fast_period <= 12  # Faster for lower timeframes
    
    def test_params_serialization(self, strategy_params):
        """Test parameter serialization"""
        # To dict
        params_dict = strategy_params.to_dict()
        assert isinstance(params_dict, dict)
        assert 'ema_fast_period' in params_dict
        
        # From dict
        new_params = StrategyParams.from_dict(params_dict)
        assert new_params.ema_fast_period == strategy_params.ema_fast_period


class TestCompositeStrategy:
    """Test composite trading strategy"""
    
    def test_strategy_initialization(self, strategy_params):
        """Test strategy initialization"""
        strategy = CompositeStrategy(strategy_params)
        assert strategy.params == strategy_params
    
    def test_insufficient_data(self, strategy_params):
        """Test strategy with insufficient data"""
        strategy = CompositeStrategy(strategy_params)
        
        # Empty data
        signal = strategy.generate_signal([])
        assert signal is None
        
        # Insufficient data
        few_candles = []
        for i in range(10):  # Less than min_data_points
            candle = Candle(
                symbol="BTCUSDT", timeframe="15m",
                timestamp=datetime.now(timezone.utc) + timedelta(minutes=15*i),
                open=100 + i, high=101 + i, low=99 + i, close=100.5 + i, volume=1000
            )
            few_candles.append(candle)
            
        signal = strategy.generate_signal(few_candles)
        assert signal is None
    
    def test_signal_generation_uptrend(self, strategy_params, trending_up_candles):
        """Test signal generation in uptrend"""
        strategy = CompositeStrategy(strategy_params)
        
        signal = strategy.generate_signal(trending_up_candles)
        
        if signal:  # Strategy might not always generate signals
            assert signal.symbol == "BTCUSDT"
            assert signal.timeframe == "15m"
            assert signal.direction in [Direction.LONG, Direction.SHORT]
            assert signal.entry_price > 0
            assert signal.stop_loss > 0
            assert len(signal.take_profits) > 0
            assert signal.risk_reward_ratio >= strategy_params.min_risk_reward
            assert signal.confidence >= strategy_params.min_confidence
    
    def test_signal_generation_downtrend(self, strategy_params, trending_down_candles):
        """Test signal generation in downtrend"""
        strategy = CompositeStrategy(strategy_params)
        
        signal = strategy.generate_signal(trending_down_candles)
        
        if signal:  # Strategy might not always generate signals
            assert signal.symbol == "BTCUSDT"
            assert signal.direction in [Direction.LONG, Direction.SHORT]
            # In downtrend, more likely to see SHORT signals
    
    def test_signal_generation_sideways(self, strategy_params, sideways_candles):
        """Test signal generation in sideways market"""
        strategy = CompositeStrategy(strategy_params)
        
        signal = strategy.generate_signal(sideways_candles)
        
        # Sideways markets should generate fewer signals
        # This is more about testing that the strategy doesn't crash
        if signal:
            assert signal.confidence >= strategy_params.min_confidence
    
    def test_signal_validation(self, strategy_params, trending_up_candles):
        """Test signal quality validation"""
        strategy = CompositeStrategy(strategy_params)
        
        signal = strategy.generate_signal(trending_up_candles)
        
        if signal:
            # Test signal validation
            is_valid = strategy.validate_signal_quality(signal, trending_up_candles)
            
            if is_valid:
                assert signal.risk_reward_ratio >= strategy_params.min_risk_reward
                assert signal.confidence >= strategy_params.min_confidence
                
                # Check price level logic
                if signal.direction == Direction.LONG:
                    assert signal.stop_loss < signal.entry_price
                    assert all(tp.price > signal.entry_price for tp in signal.take_profits)
                else:
                    assert signal.stop_loss > signal.entry_price
                    assert all(tp.price < signal.entry_price for tp in signal.take_profits)
    
    def test_strategy_parameters_effect(self, trending_up_candles):
        """Test that changing parameters affects strategy behavior"""
        # Conservative parameters
        conservative_params = StrategyParams(
            ema_fast_period=20,
            ema_slow_period=50,
            min_confidence=0.8,
            min_risk_reward=2.0
        )
        
        # Aggressive parameters
        aggressive_params = StrategyParams(
            ema_fast_period=8,
            ema_slow_period=21,
            min_confidence=0.4,
            min_risk_reward=1.0
        )
        
        conservative_strategy = CompositeStrategy(conservative_params)
        aggressive_strategy = CompositeStrategy(aggressive_params)
        
        conservative_signal = conservative_strategy.generate_signal(trending_up_candles)
        aggressive_signal = aggressive_strategy.generate_signal(trending_up_candles)
        
        # Aggressive strategy should be more likely to generate signals
        # Conservative strategy should have higher confidence when it does
        if conservative_signal and aggressive_signal:
            assert conservative_signal.confidence >= aggressive_signal.confidence
    
    @pytest.mark.parametrize("symbol,timeframe", [
        ("BTCUSDT", "15m"),
        ("ETHUSDT", "30m"),
        ("XAUUSD", "1h"),
    ])
    def test_strategy_different_symbols(self, symbol, timeframe, trending_up_candles):
        """Test strategy with different symbols and timeframes"""
        # Update candles for different symbol/timeframe
        for candle in trending_up_candles:
            candle.symbol = symbol
            candle.timeframe = timeframe
            
        params = get_default_params('conservative', symbol, timeframe)
        strategy = CompositeStrategy(params)
        
        signal = strategy.generate_signal(trending_up_candles)
        
        if signal:
            assert signal.symbol == symbol
            assert signal.timeframe == timeframe


class TestStrategyEdgeCases:
    """Test strategy edge cases and error handling"""
    
    def test_extreme_volatility(self, strategy_params):
        """Test strategy with extremely volatile data"""
        candles = []
        base_time = datetime(2023, 1, 1, tzinfo=timezone.utc)
        
        for i in range(100):
            # Extreme price swings
            base_price = 100.0
            if i % 2 == 0:
                price = base_price * 1.1  # +10%
            else:
                price = base_price * 0.9  # -10%
                
            candle = Candle(
                symbol="VOLATILE",
                timeframe="15m",
                timestamp=base_time + timedelta(minutes=15*i),
                open=price,
                high=price * 1.02,
                low=price * 0.98,
                close=price,
                volume=1000
            )
            candles.append(candle)
            
        strategy = CompositeStrategy(strategy_params)
        signal = strategy.generate_signal(candles)
        
        # Strategy should handle volatile data gracefully
        if signal:
            assert signal.entry_price > 0
            assert signal.stop_loss > 0
    
    def test_flat_prices(self, strategy_params):
        """Test strategy with completely flat prices"""
        candles = []
        base_time = datetime(2023, 1, 1, tzinfo=timezone.utc)
        flat_price = 100.0
        
        for i in range(100):
            candle = Candle(
                symbol="FLAT",
                timeframe="15m",
                timestamp=base_time + timedelta(minutes=15*i),
                open=flat_price,
                high=flat_price,
                low=flat_price,
                close=flat_price,
                volume=1000
            )
            candles.append(candle)
            
        strategy = CompositeStrategy(strategy_params)
        signal = strategy.generate_signal(candles)
        
        # Flat prices should not generate signals
        assert signal is None
    
    def test_missing_data_handling(self, strategy_params):
        """Test strategy with gaps in data"""
        candles = []
        base_time = datetime(2023, 1, 1, tzinfo=timezone.utc)
        
        # Create candles with gaps
        for i in range(50):
            if i % 10 != 5:  # Skip every 6th candle to create gaps
                candle = Candle(
                    symbol="GAPPED",
                    timeframe="15m",
                    timestamp=base_time + timedelta(minutes=15*i),
                    open=100 + i,
                    high=101 + i,
                    low=99 + i,
                    close=100.5 + i,
                    volume=1000
                )
                candles.append(candle)
                
        strategy = CompositeStrategy(strategy_params)
        
        # Should handle gaps gracefully
        try:
            signal = strategy.generate_signal(candles)
            # If it generates a signal, it should be valid
            if signal:
                assert signal.entry_price > 0
        except Exception as e:
            pytest.fail(f"Strategy should handle data gaps gracefully: {e}")


@pytest.mark.integration
class TestStrategyIntegration:
    """Integration tests for strategy components"""
    
    def test_full_strategy_pipeline(self, trending_up_candles):
        """Test full strategy pipeline from data to signal"""
        # Get parameters
        params = get_default_params('conservative', 'BTCUSDT', '15m')
        
        # Create strategy
        strategy = CompositeStrategy(params)
        
        # Generate signal
        signal = strategy.generate_signal(trending_up_candles)
        
        if signal:
            # Validate signal
            is_valid = strategy.validate_signal_quality(signal, trending_up_candles)
            
            if is_valid:
                # Check all components are working
                assert signal.signal_key is not None
                assert len(signal.signal_key) > 0
                assert signal.strategy_params is not None
                assert signal.risk_reward_ratio > 0
                assert 0 <= signal.confidence <= 1
    
    def test_strategy_reproducibility(self, trending_up_candles):
        """Test that strategy produces consistent results"""
        params = get_default_params('conservative', 'BTCUSDT', '15m')
        
        # Run strategy multiple times
        signals = []
        for _ in range(3):
            strategy = CompositeStrategy(params)
            signal = strategy.generate_signal(trending_up_candles)
            signals.append(signal)
            
        # Results should be consistent
        if all(s is not None for s in signals):
            # All signals should have same key (deterministic)
            assert all(s.signal_key == signals[0].signal_key for s in signals)
            assert all(s.entry_price == signals[0].entry_price for s in signals)
