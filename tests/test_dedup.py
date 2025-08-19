"""Tests for signal deduplication system"""

import pytest
import time
import tempfile
from datetime import datetime, timezone, timedelta
from pathlib import Path
from src.config.settings import Settings
from src.scanner.dedup import SignalDeduplicator
from src.data.schema import Signal, Direction, TakeProfitLevel


@pytest.fixture
def test_settings():
    """Create test settings with temporary database"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        settings = Settings(
            data_dir=tmp_dir,
            dedup_expiry_hours=24
        )
        yield settings


@pytest.fixture
def sample_signal():
    """Create a sample signal for testing"""
    return Signal(
        symbol="BTCUSDT",
        timeframe="15m",
        direction=Direction.LONG,
        timestamp=datetime.now(timezone.utc),
        bar_open_time=datetime(2023, 1, 1, 12, 0, tzinfo=timezone.utc),
        entry_price=50000.0,
        stop_loss=49000.0,
        take_profits=[
            TakeProfitLevel(price=51000.0, quantity_pct=0.5),
            TakeProfitLevel(price=52000.0, quantity_pct=0.5)
        ],
        risk_reward_ratio=2.0,
        confidence=0.7,
        strategy_params={"ema_fast": 12, "ema_slow": 26}
    )


@pytest.fixture
def different_signal():
    """Create a different signal for testing"""
    return Signal(
        symbol="ETHUSDT",
        timeframe="30m",
        direction=Direction.SHORT,
        timestamp=datetime.now(timezone.utc),
        bar_open_time=datetime(2023, 1, 1, 13, 0, tzinfo=timezone.utc),
        entry_price=3000.0,
        stop_loss=3100.0,
        take_profits=[
            TakeProfitLevel(price=2900.0, quantity_pct=1.0)
        ],
        risk_reward_ratio=1.5,
        confidence=0.6,
        strategy_params={"ema_fast": 8, "ema_slow": 21}
    )


class TestSignalDeduplicator:
    """Test signal deduplication functionality"""
    
    def test_deduplicator_initialization(self, test_settings):
        """Test deduplicator initialization"""
        dedup = SignalDeduplicator(test_settings)
        
        assert dedup.settings == test_settings
        assert dedup.expiry_hours == test_settings.dedup_expiry_hours
        assert isinstance(dedup._cache, dict)
        assert len(dedup._cache) == 0
        
        # Check database file was created
        db_path = Path(test_settings.data_dir) / "signals.db"
        assert db_path.exists()
    
    def test_first_signal_not_duplicate(self, test_settings, sample_signal):
        """Test that first signal is not considered duplicate"""
        dedup = SignalDeduplicator(test_settings)
        
        is_duplicate = dedup.is_duplicate(sample_signal)
        assert not is_duplicate
        
        # Record the signal
        dedup.record_signal(sample_signal)
        
        # Now it should be a duplicate
        is_duplicate = dedup.is_duplicate(sample_signal)
        assert is_duplicate
    
    def test_signal_key_deterministic(self, sample_signal):
        """Test that signal key generation is deterministic"""
        key1 = sample_signal.signal_key
        key2 = sample_signal.signal_key
        
        assert key1 == key2
        assert len(key1) == 16  # SHA256 hash truncated to 16 chars
        assert isinstance(key1, str)
    
    def test_different_signals_different_keys(self, sample_signal, different_signal):
        """Test that different signals have different keys"""
        key1 = sample_signal.signal_key
        key2 = different_signal.signal_key
        
        assert key1 != key2
    
    def test_record_and_check_duplicate(self, test_settings, sample_signal):
        """Test recording signal and checking for duplicate"""
        dedup = SignalDeduplicator(test_settings)
        
        # First check - not duplicate
        assert not dedup.is_duplicate(sample_signal)
        
        # Record signal
        dedup.record_signal(sample_signal)
        
        # Second check - should be duplicate
        assert dedup.is_duplicate(sample_signal)
        
        # Different signal should not be duplicate
        different_sig = Signal(
            symbol="ETHUSDT",
            timeframe="15m",
            direction=Direction.LONG,
            timestamp=datetime.now(timezone.utc),
            bar_open_time=datetime(2023, 1, 1, 12, 15, tzinfo=timezone.utc),
            entry_price=3000.0,
            stop_loss=2900.0,
            take_profits=[TakeProfitLevel(price=3100.0, quantity_pct=1.0)],
            risk_reward_ratio=1.5,
            confidence=0.6
        )
        
        assert not dedup.is_duplicate(different_sig)
    
    def test_cache_functionality(self, test_settings, sample_signal):
        """Test in-memory cache functionality"""
        dedup = SignalDeduplicator(test_settings)
        
        # Record signal
        dedup.record_signal(sample_signal)
        
        # Check signal is in cache
        signal_key = sample_signal.signal_key
        assert signal_key in dedup._cache
        
        # Check duplicate detection uses cache
        stats_before = dedup._stats['cache_hits']
        is_duplicate = dedup.is_duplicate(sample_signal)
        stats_after = dedup._stats['cache_hits']
        
        assert is_duplicate
        assert stats_after > stats_before  # Cache hit recorded
    
    def test_database_persistence(self, test_settings, sample_signal):
        """Test database persistence across instances"""
        # Create first deduplicator and record signal
        dedup1 = SignalDeduplicator(test_settings)
        dedup1.record_signal(sample_signal)
        
        # Create second deduplicator (simulates restart)
        dedup2 = SignalDeduplicator(test_settings)
        
        # Should detect duplicate from database
        assert dedup2.is_duplicate(sample_signal)
    
    def test_expiry_functionality(self, test_settings, sample_signal):
        """Test signal expiry"""
        # Set very short expiry for testing
        test_settings.dedup_expiry_hours = 0.001  # ~3.6 seconds
        
        dedup = SignalDeduplicator(test_settings)
        
        # Record signal
        dedup.record_signal(sample_signal)
        assert dedup.is_duplicate(sample_signal)
        
        # Wait for expiry
        time.sleep(4)
        
        # Should no longer be duplicate
        assert not dedup.is_duplicate(sample_signal)
    
    def test_cleanup_expired(self, test_settings):
        """Test cleanup of expired signals"""
        dedup = SignalDeduplicator(test_settings)
        
        # Create expired signal
        old_signal = Signal(
            symbol="BTCUSDT",
            timeframe="15m",
            direction=Direction.LONG,
            timestamp=datetime.now(timezone.utc) - timedelta(days=2),
            bar_open_time=datetime.now(timezone.utc) - timedelta(days=2),
            entry_price=50000.0,
            stop_loss=49000.0,
            take_profits=[TakeProfitLevel(price=51000.0, quantity_pct=1.0)],
            risk_reward_ratio=1.0,
            confidence=0.5
        )
        
        # Manually insert expired signal
        import sqlite3
        current_time = time.time()
        expired_time = current_time - (test_settings.dedup_expiry_hours + 1) * 3600
        
        with sqlite3.connect(dedup.db_path) as conn:
            conn.execute("""
                INSERT INTO signals 
                (signal_key, symbol, timeframe, direction, bar_open_time, 
                 entry_price, stop_loss, confidence, created_at, expires_at, signal_data)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                old_signal.signal_key,
                old_signal.symbol,
                old_signal.timeframe,
                old_signal.direction.value,
                old_signal.bar_open_time.isoformat(),
                old_signal.entry_price,
                old_signal.stop_loss,
                old_signal.confidence,
                expired_time,
                expired_time + 3600,
                old_signal.json()
            ))
            conn.commit()
        
        # Cleanup expired signals
        cleaned_count = dedup.cleanup_expired()
        assert cleaned_count >= 1
        
        # Expired signal should not be found
        assert not dedup.is_duplicate(old_signal)
    
    def test_get_recent_signals(self, test_settings, sample_signal, different_signal):
        """Test retrieving recent signals"""
        dedup = SignalDeduplicator(test_settings)
        
        # Record multiple signals
        dedup.record_signal(sample_signal)
        dedup.record_signal(different_signal)
        
        # Get recent signals
        recent_signals = dedup.get_recent_signals(hours=24)
        
        assert len(recent_signals) >= 2
        assert any(s.symbol == sample_signal.symbol for s in recent_signals)
        assert any(s.symbol == different_signal.symbol for s in recent_signals)
        
        # Test filtering by symbol
        btc_signals = dedup.get_recent_signals(hours=24, symbol="BTCUSDT")
        assert all(s.symbol == "BTCUSDT" for s in btc_signals)
        
        # Test filtering by timeframe
        tf_signals = dedup.get_recent_signals(hours=24, timeframe="15m")
        assert all(s.timeframe == "15m" for s in tf_signals)
    
    def test_statistics_tracking(self, test_settings, sample_signal):
        """Test statistics tracking"""
        dedup = SignalDeduplicator(test_settings)
        
        stats_initial = dedup.get_stats()
        assert stats_initial['total_signals'] == 0
        assert stats_initial['duplicates_filtered'] == 0
        
        # Check first signal
        dedup.is_duplicate(sample_signal)
        stats_after_check = dedup.get_stats()
        assert stats_after_check['total_signals'] == 1
        assert stats_after_check['duplicates_filtered'] == 0
        
        # Record and check again
        dedup.record_signal(sample_signal)
        dedup.is_duplicate(sample_signal)
        
        stats_after_dup = dedup.get_stats()
        assert stats_after_dup['total_signals'] == 2
        assert stats_after_dup['duplicates_filtered'] == 1
        assert stats_after_dup['duplicate_rate'] == 50.0  # 1 out of 2
    
    def test_cache_size_limit(self, test_settings):
        """Test cache size limiting"""
        dedup = SignalDeduplicator(test_settings)
        dedup._cache_size_limit = 5  # Set small limit for testing
        
        # Add more signals than cache limit
        for i in range(10):
            signal = Signal(
                symbol=f"TEST{i}",
                timeframe="15m",
                direction=Direction.LONG,
                timestamp=datetime.now(timezone.utc),
                bar_open_time=datetime.now(timezone.utc),
                entry_price=1000.0 + i,
                stop_loss=900.0 + i,
                take_profits=[TakeProfitLevel(price=1100.0 + i, quantity_pct=1.0)],
                risk_reward_ratio=1.0,
                confidence=0.5
            )
            dedup.record_signal(signal)
        
        # Cache should be limited
        assert len(dedup._cache) <= dedup._cache_size_limit
    
    def test_signal_history_analysis(self, test_settings):
        """Test signal history analysis"""
        dedup = SignalDeduplicator(test_settings)
        
        # Record multiple signals for same symbol/timeframe
        for i in range(5):
            direction = Direction.LONG if i % 2 == 0 else Direction.SHORT
            signal = Signal(
                symbol="BTCUSDT",
                timeframe="15m",
                direction=direction,
                timestamp=datetime.now(timezone.utc),
                bar_open_time=datetime.now(timezone.utc) + timedelta(minutes=i),
                entry_price=50000.0 + i * 100,
                stop_loss=49000.0 + i * 100,
                take_profits=[TakeProfitLevel(price=51000.0 + i * 100, quantity_pct=1.0)],
                risk_reward_ratio=1.5,
                confidence=0.6 + i * 0.05
            )
            dedup.record_signal(signal)
        
        # Get history analysis
        history = dedup.get_signal_history("BTCUSDT", "15m", days=1)
        
        assert history['symbol'] == "BTCUSDT"
        assert history['timeframe'] == "15m"
        assert history['total_signals'] == 5
        assert history['long_signals'] == 3  # 0, 2, 4
        assert history['short_signals'] == 2  # 1, 3
        assert history['avg_confidence'] > 0.6
        assert history['signals_per_day'] > 0
    
    def test_clear_all_signals(self, test_settings, sample_signal):
        """Test clearing all signals"""
        dedup = SignalDeduplicator(test_settings)
        
        # Record signal
        dedup.record_signal(sample_signal)
        assert dedup.is_duplicate(sample_signal)
        
        # Clear all
        dedup.clear_all()
        
        # Should no longer be duplicate
        assert not dedup.is_duplicate(sample_signal)
        
        # Stats should be reset
        stats = dedup.get_stats()
        assert stats['total_signals'] == 0
        assert stats['duplicates_filtered'] == 0
    
    def test_reset_statistics(self, test_settings, sample_signal):
        """Test resetting statistics"""
        dedup = SignalDeduplicator(test_settings)
        
        # Generate some activity
        dedup.is_duplicate(sample_signal)
        dedup.record_signal(sample_signal)
        dedup.is_duplicate(sample_signal)
        
        stats_before = dedup.get_stats()
        assert stats_before['total_signals'] > 0
        
        # Reset stats
        dedup.reset_stats()
        
        stats_after = dedup.get_stats()
        assert stats_after['total_signals'] == 0
        assert stats_after['duplicates_filtered'] == 0
        
        # But signals should still be in database
        assert dedup.is_duplicate(sample_signal)  # Still duplicate


class TestSignalKeyGeneration:
    """Test signal key generation logic"""
    
    def test_same_signal_same_key(self):
        """Test that identical signals produce same key"""
        signal1 = Signal(
            symbol="BTCUSDT",
            timeframe="15m",
            direction=Direction.LONG,
            timestamp=datetime.now(timezone.utc),
            bar_open_time=datetime(2023, 1, 1, 12, 0, tzinfo=timezone.utc),
            entry_price=50000.0,
            stop_loss=49000.0,
            take_profits=[TakeProfitLevel(price=51000.0, quantity_pct=1.0)],
            risk_reward_ratio=2.0,
            confidence=0.7
        )
        
        signal2 = Signal(
            symbol="BTCUSDT",
            timeframe="15m",
            direction=Direction.LONG,
            timestamp=datetime.now(timezone.utc) + timedelta(minutes=5),  # Different timestamp
            bar_open_time=datetime(2023, 1, 1, 12, 0, tzinfo=timezone.utc),  # Same bar time
            entry_price=50000.0,
            stop_loss=49000.0,
            take_profits=[TakeProfitLevel(price=51000.0, quantity_pct=1.0)],
            risk_reward_ratio=2.0,
            confidence=0.7
        )
        
        # Should have same key despite different timestamp
        assert signal1.signal_key == signal2.signal_key
    
    def test_different_signals_different_keys(self):
        """Test that different signals produce different keys"""
        base_signal = Signal(
            symbol="BTCUSDT",
            timeframe="15m",
            direction=Direction.LONG,
            timestamp=datetime.now(timezone.utc),
            bar_open_time=datetime(2023, 1, 1, 12, 0, tzinfo=timezone.utc),
            entry_price=50000.0,
            stop_loss=49000.0,
            take_profits=[TakeProfitLevel(price=51000.0, quantity_pct=1.0)],
            risk_reward_ratio=2.0,
            confidence=0.7
        )
        
        # Different symbol
        signal_diff_symbol = Signal(
            symbol="ETHUSDT",
            timeframe="15m",
            direction=Direction.LONG,
            timestamp=datetime.now(timezone.utc),
            bar_open_time=datetime(2023, 1, 1, 12, 0, tzinfo=timezone.utc),
            entry_price=50000.0,
            stop_loss=49000.0,
            take_profits=[TakeProfitLevel(price=51000.0, quantity_pct=1.0)],
            risk_reward_ratio=2.0,
            confidence=0.7
        )
        
        # Different direction
        signal_diff_direction = Signal(
            symbol="BTCUSDT",
            timeframe="15m",
            direction=Direction.SHORT,
            timestamp=datetime.now(timezone.utc),
            bar_open_time=datetime(2023, 1, 1, 12, 0, tzinfo=timezone.utc),
            entry_price=50000.0,
            stop_loss=49000.0,
            take_profits=[TakeProfitLevel(price=51000.0, quantity_pct=1.0)],
            risk_reward_ratio=2.0,
            confidence=0.7
        )
        
        # Different entry price
        signal_diff_entry = Signal(
            symbol="BTCUSDT",
            timeframe="15m",
            direction=Direction.LONG,
            timestamp=datetime.now(timezone.utc),
            bar_open_time=datetime(2023, 1, 1, 12, 0, tzinfo=timezone.utc),
            entry_price=50001.0,  # Different price
            stop_loss=49000.0,
            take_profits=[TakeProfitLevel(price=51000.0, quantity_pct=1.0)],
            risk_reward_ratio=2.0,
            confidence=0.7
        )
        
        base_key = base_signal.signal_key
        
        assert signal_diff_symbol.signal_key != base_key
        assert signal_diff_direction.signal_key != base_key
        assert signal_diff_entry.signal_key != base_key
    
    def test_bar_open_time_affects_key(self):
        """Test that bar open time affects signal key"""
        signal1 = Signal(
            symbol="BTCUSDT",
            timeframe="15m",
            direction=Direction.LONG,
            timestamp=datetime.now(timezone.utc),
            bar_open_time=datetime(2023, 1, 1, 12, 0, tzinfo=timezone.utc),
            entry_price=50000.0,
            stop_loss=49000.0,
            take_profits=[TakeProfitLevel(price=51000.0, quantity_pct=1.0)],
            risk_reward_ratio=2.0,
            confidence=0.7
        )
        
        signal2 = Signal(
            symbol="BTCUSDT",
            timeframe="15m",
            direction=Direction.LONG,
            timestamp=datetime.now(timezone.utc),
            bar_open_time=datetime(2023, 1, 1, 12, 15, tzinfo=timezone.utc),  # Different bar
            entry_price=50000.0,
            stop_loss=49000.0,
            take_profits=[TakeProfitLevel(price=51000.0, quantity_pct=1.0)],
            risk_reward_ratio=2.0,
            confidence=0.7
        )
        
        # Different bar times should produce different keys
        assert signal1.signal_key != signal2.signal_key


@pytest.mark.integration
class TestDeduplicationIntegration:
    """Integration tests for deduplication system"""
    
    def test_dedup_with_scanner_workflow(self, test_settings):
        """Test deduplication in scanner-like workflow"""
        dedup = SignalDeduplicator(test_settings)
        
        # Simulate scanner generating signals
        signals_generated = []
        signals_allowed = []
        
        for i in range(10):
            # Generate signal (some duplicates, some unique)
            symbol = "BTCUSDT" if i < 5 else "ETHUSDT"
            bar_time = datetime(2023, 1, 1, 12, 0, tzinfo=timezone.utc) if i % 3 == 0 else datetime(2023, 1, 1, 12, 15, tzinfo=timezone.utc)
            
            signal = Signal(
                symbol=symbol,
                timeframe="15m",
                direction=Direction.LONG,
                timestamp=datetime.now(timezone.utc),
                bar_open_time=bar_time,
                entry_price=50000.0 + i,
                stop_loss=49000.0 + i,
                take_profits=[TakeProfitLevel(price=51000.0 + i, quantity_pct=1.0)],
                risk_reward_ratio=1.5,
                confidence=0.6
            )
            
            signals_generated.append(signal)
            
            # Check if duplicate
            if not dedup.is_duplicate(signal):
                dedup.record_signal(signal)
                signals_allowed.append(signal)
        
        # Should have filtered out some duplicates
        assert len(signals_allowed) < len(signals_generated)
        
        # Check statistics
        stats = dedup.get_stats()
        assert stats['total_signals'] == len(signals_generated)
        assert stats['duplicates_filtered'] > 0
    
    def test_concurrent_access_simulation(self, test_settings):
        """Test simulated concurrent access to deduplication"""
        import threading
        import queue
        
        dedup = SignalDeduplicator(test_settings)
        results = queue.Queue()
        
        def worker(worker_id):
            try:
                for i in range(5):
                    signal = Signal(
                        symbol=f"WORKER{worker_id}",
                        timeframe="15m",
                        direction=Direction.LONG,
                        timestamp=datetime.now(timezone.utc),
                        bar_open_time=datetime(2023, 1, 1, 12, i, tzinfo=timezone.utc),
                        entry_price=50000.0,
                        stop_loss=49000.0,
                        take_profits=[TakeProfitLevel(price=51000.0, quantity_pct=1.0)],
                        risk_reward_ratio=1.0,
                        confidence=0.5
                    )
                    
                    is_dup_before = dedup.is_duplicate(signal)
                    dedup.record_signal(signal)
                    is_dup_after = dedup.is_duplicate(signal)
                    
                    results.put((worker_id, i, is_dup_before, is_dup_after))
                    
            except Exception as e:
                results.put(("ERROR", worker_id, str(e)))
        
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
        
        # Should have no errors
        errors = [r for r in result_list if r[0] == "ERROR"]
        assert len(errors) == 0
        
        # Each signal should be not duplicate before recording, duplicate after
        valid_results = [r for r in result_list if r[0] != "ERROR"]
        for worker_id, i, before, after in valid_results:
            assert not before  # Not duplicate before recording
            assert after       # Duplicate after recording
