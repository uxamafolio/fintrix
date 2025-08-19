"""Tests for technical indicators"""

import pytest
from datetime import datetime, timezone, timedelta
from src.data.schema import Candle
from src.indicators.ema import calculate_ema, ema_crossover_signals
from src.indicators.rsi import calculate_rsi, rsi_overbought_oversold
from src.indicators.atr import calculate_atr, calculate_true_range
from src.indicators.swings import find_swing_points, calculate_pullback


@pytest.fixture
def sample_candles():
    """Create sample candle data for testing"""
    candles = []
    base_time = datetime(2023, 1, 1, tzinfo=timezone.utc)
    
    # Create 100 candles with some price movement
    prices = [100.0]
    for i in range(99):
        # Simple random walk
        change = (i % 7 - 3) * 0.5  # Oscillating pattern
        new_price = max(50.0, prices[-1] + change)
        prices.append(new_price)
    
    for i, price in enumerate(prices):
        high = price + abs(i % 3) * 0.2
        low = price - abs(i % 3) * 0.2
        open_price = price + (i % 5 - 2) * 0.1
        
        candle = Candle(
            symbol="TESTUSDT",
            timeframe="1h",
            timestamp=base_time + timedelta(hours=i),
            open=open_price,
            high=high,
            low=low,
            close=price,
            volume=1000.0 + i * 10
        )
        candles.append(candle)
    
    return candles


class TestEMA:
    """Test EMA calculations"""
    
    def test_calculate_ema_basic(self, sample_candles):
        """Test basic EMA calculation"""
        ema_values = calculate_ema(sample_candles, period=20)
        
        assert len(ema_values) == len(sample_candles)
        assert all(v is None for v in ema_values[:19])  # First 19 should be None
        assert all(v is not None for v in ema_values[19:])  # Rest should have values
        assert all(isinstance(v, float) for v in ema_values[19:])
    
    def test_ema_insufficient_data(self):
        """Test EMA with insufficient data"""
        candles = []
        ema_values = calculate_ema(candles, period=20)
        assert ema_values == []
        
        # Test with period larger than data
        candles = [Candle(
            symbol="TEST", timeframe="1h", timestamp=datetime.now(timezone.utc),
            open=100, high=101, low=99, close=100.5, volume=1000
        )]
        ema_values = calculate_ema(candles, period=20)
        assert len(ema_values) == 1
        assert ema_values[0] is None
    
    def test_ema_crossover_signals(self, sample_candles):
        """Test EMA crossover signal detection"""
        fast_ema = calculate_ema(sample_candles, period=10)
        slow_ema = calculate_ema(sample_candles, period=20)
        
        signals = ema_crossover_signals(fast_ema, slow_ema)
        
        assert len(signals) == len(fast_ema)
        assert signals[0] is None  # First signal should be None
        
        # Check signal types
        valid_signals = [s for s in signals if s is not None]
        assert all(s in ['bullish', 'bearish'] for s in valid_signals)
    
    def test_ema_different_sources(self, sample_candles):
        """Test EMA calculation with different price sources"""
        for source in ['open', 'high', 'low', 'close']:
            ema_values = calculate_ema(sample_candles, period=20, source=source)
            assert len(ema_values) == len(sample_candles)
            assert all(v is not None for v in ema_values[19:])


class TestRSI:
    """Test RSI calculations"""
    
    def test_calculate_rsi_basic(self, sample_candles):
        """Test basic RSI calculation"""
        rsi_values = calculate_rsi(sample_candles, period=14)
        
        assert len(rsi_values) == len(sample_candles)
        assert rsi_values[0] is None  # First value should be None
        assert all(v is None for v in rsi_values[:14])  # First 14 should be None
        
        # Check RSI range (0-100)
        valid_rsi = [v for v in rsi_values if v is not None]
        assert all(0 <= v <= 100 for v in valid_rsi)
    
    def test_rsi_overbought_oversold(self, sample_candles):
        """Test RSI overbought/oversold detection"""
        rsi_values = calculate_rsi(sample_candles, period=14)
        conditions = rsi_overbought_oversold(rsi_values, 70, 30)
        
        assert len(conditions) == len(rsi_values)
        
        valid_conditions = [c for c in conditions if c is not None]
        assert all(c in ['overbought', 'oversold', 'neutral'] for c in valid_conditions)
    
    def test_rsi_edge_cases(self):
        """Test RSI edge cases"""
        # Empty data
        rsi_values = calculate_rsi([], period=14)
        assert rsi_values == []
        
        # Insufficient data
        single_candle = [Candle(
            symbol="TEST", timeframe="1h", timestamp=datetime.now(timezone.utc),
            open=100, high=101, low=99, close=100.5, volume=1000
        )]
        rsi_values = calculate_rsi(single_candle, period=14)
        assert len(rsi_values) == 1
        assert rsi_values[0] is None


class TestATR:
    """Test ATR calculations"""
    
    def test_calculate_true_range(self, sample_candles):
        """Test True Range calculation"""
        tr_values = calculate_true_range(sample_candles)
        
        assert len(tr_values) == len(sample_candles)
        assert tr_values[0] is None  # First TR should be None
        assert all(v is not None for v in tr_values[1:])
        assert all(v >= 0 for v in tr_values[1:])  # TR should be non-negative
    
    def test_calculate_atr_basic(self, sample_candles):
        """Test basic ATR calculation"""
        atr_values = calculate_atr(sample_candles, period=14)
        
        assert len(atr_values) == len(sample_candles)
        
        # Check ATR values are positive
        valid_atr = [v for v in atr_values if v is not None]
        assert all(v > 0 for v in valid_atr)
    
    def test_atr_insufficient_data(self):
        """Test ATR with insufficient data"""
        candles = []
        atr_values = calculate_atr(candles, period=14)
        assert atr_values == []
        
        # Test with period larger than data
        few_candles = []
        for i in range(5):
            candle = Candle(
                symbol="TEST", timeframe="1h", 
                timestamp=datetime.now(timezone.utc) + timedelta(hours=i),
                open=100 + i, high=101 + i, low=99 + i, close=100.5 + i, volume=1000
            )
            few_candles.append(candle)
            
        atr_values = calculate_atr(few_candles, period=14)
        assert all(v is None for v in atr_values)


class TestSwings:
    """Test swing point detection"""
    
    def test_find_swing_points_basic(self, sample_candles):
        """Test basic swing point detection"""
        swing_data = find_swing_points(sample_candles, swing_length=5)
        
        assert 'swing_highs' in swing_data
        assert 'swing_lows' in swing_data
        assert len(swing_data['swing_highs']) == len(sample_candles)
        assert len(swing_data['swing_lows']) == len(sample_candles)
        
        # Most values should be None (only swing points have values)
        highs = swing_data['swing_highs']
        lows = swing_data['swing_lows']
        
        swing_high_count = sum(1 for h in highs if h is not None)
        swing_low_count = sum(1 for l in lows if l is not None)
        
        # Should have some swing points but not too many
        assert swing_high_count > 0
        assert swing_low_count > 0
        assert swing_high_count < len(sample_candles) * 0.2  # Less than 20% should be swing points
    
    def test_calculate_pullback(self, sample_candles):
        """Test pullback calculation"""
        swing_data = find_swing_points(sample_candles, swing_length=5)
        pullbacks = calculate_pullback(
            sample_candles,
            swing_data['swing_highs'],
            swing_data['swing_lows'],
            lookback=20
        )
        
        assert len(pullbacks) == len(sample_candles)
        
        # Check pullback values are percentages
        valid_pullbacks = [p for p in pullbacks if p is not None]
        if valid_pullbacks:  # Only test if we have pullback data
            assert all(isinstance(p, float) for p in valid_pullbacks)
    
    def test_swing_points_insufficient_data(self):
        """Test swing point detection with insufficient data"""
        few_candles = []
        for i in range(3):
            candle = Candle(
                symbol="TEST", timeframe="1h",
                timestamp=datetime.now(timezone.utc) + timedelta(hours=i),
                open=100 + i, high=101 + i, low=99 + i, close=100.5 + i, volume=1000
            )
            few_candles.append(candle)
            
        swing_data = find_swing_points(few_candles, swing_length=5)
        
        # Should return empty results
        assert all(h is None for h in swing_data['swing_highs'])
        assert all(l is None for l in swing_data['swing_lows'])


class TestIndicatorValidation:
    """Test indicator parameter validation"""
    
    def test_ema_invalid_parameters(self, sample_candles):
        """Test EMA with invalid parameters"""
        # Zero period
        ema_values = calculate_ema(sample_candles, period=0)
        assert ema_values == []
        
        # Negative period
        ema_values = calculate_ema(sample_candles, period=-5)
        assert ema_values == []
        
        # Invalid source
        with pytest.raises(ValueError):
            calculate_ema(sample_candles, period=20, source='invalid')
    
    def test_rsi_invalid_parameters(self, sample_candles):
        """Test RSI with invalid parameters"""
        # Zero period
        rsi_values = calculate_rsi(sample_candles, period=0)
        assert rsi_values == []
        
        # Negative period
        rsi_values = calculate_rsi(sample_candles, period=-5)
        assert rsi_values == []
    
    def test_atr_invalid_parameters(self, sample_candles):
        """Test ATR with invalid parameters"""
        # Zero period
        atr_values = calculate_atr(sample_candles, period=0)
        assert atr_values == []
        
        # Negative period
        atr_values = calculate_atr(sample_candles, period=-5)
        assert atr_values == []


@pytest.mark.integration
class TestIndicatorIntegration:
    """Integration tests for indicators working together"""
    
    def test_indicators_together(self, sample_candles):
        """Test multiple indicators on the same data"""
        # Calculate all indicators
        fast_ema = calculate_ema(sample_candles, period=12)
        slow_ema = calculate_ema(sample_candles, period=26)
        rsi_values = calculate_rsi(sample_candles, period=14)
        atr_values = calculate_atr(sample_candles, period=14)
        
        # All should have same length
        assert len(fast_ema) == len(slow_ema) == len(rsi_values) == len(atr_values)
        assert len(fast_ema) == len(sample_candles)
        
        # Check we have valid data for recent periods
        assert fast_ema[-1] is not None
        assert slow_ema[-1] is not None
        assert rsi_values[-1] is not None
        assert atr_values[-1] is not None
        
        # Check realistic ranges
        assert 0 <= rsi_values[-1] <= 100
        assert atr_values[-1] > 0
