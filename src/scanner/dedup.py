"""Signal deduplication system to prevent duplicate alerts"""

import logging
import time
from datetime import datetime, timezone, timedelta
from typing import Dict, Set, Optional, Any
import sqlite3
import hashlib
import json
from pathlib import Path
from src.config.settings import Settings
from src.data.schema import Signal

logger = logging.getLogger(__name__)


class SignalDeduplicator:
    """Signal deduplication manager using SQLite backend"""
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self.db_path = Path(settings.data_dir) / "signals.db"
        self.expiry_hours = settings.dedup_expiry_hours
        
        # In-memory cache for performance
        self._cache: Dict[str, float] = {}  # signal_key -> timestamp
        self._cache_size_limit = 10000
        
        # Statistics
        self._stats = {
            'total_signals': 0,
            'duplicates_filtered': 0,
            'cache_hits': 0,
            'db_queries': 0
        }
        
        # Initialize database
        self._init_database()
        
    def _init_database(self) -> None:
        """Initialize SQLite database for signal storage"""
        try:
            # Create data directory if it doesn't exist
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS signals (
                        signal_key TEXT PRIMARY KEY,
                        symbol TEXT NOT NULL,
                        timeframe TEXT NOT NULL,
                        direction TEXT NOT NULL,
                        bar_open_time TEXT NOT NULL,
                        entry_price REAL NOT NULL,
                        stop_loss REAL NOT NULL,
                        confidence REAL NOT NULL,
                        created_at REAL NOT NULL,
                        expires_at REAL NOT NULL,
                        signal_data TEXT NOT NULL
                    )
                """)
                
                # Create index for efficient cleanup
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_expires_at 
                    ON signals(expires_at)
                """)
                
                # Create index for symbol/timeframe queries
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_symbol_timeframe 
                    ON signals(symbol, timeframe)
                """)
                
                conn.commit()
                
            logger.info(f"Signal deduplication database initialized at {self.db_path}")
            
        except Exception as e:
            logger.error(f"Failed to initialize deduplication database: {e}")
            raise
            
    def is_duplicate(self, signal: Signal) -> bool:
        """
        Check if signal is a duplicate
        
        Args:
            signal: Signal to check
            
        Returns:
            True if signal is a duplicate
        """
        self._stats['total_signals'] += 1
        
        signal_key = signal.signal_key
        current_time = time.time()
        
        # Check in-memory cache first
        if signal_key in self._cache:
            cache_timestamp = self._cache[signal_key]
            
            # Check if cached entry is still valid
            if current_time - cache_timestamp < (self.expiry_hours * 3600):
                self._stats['duplicates_filtered'] += 1
                self._stats['cache_hits'] += 1
                return True
            else:
                # Remove expired entry from cache
                del self._cache[signal_key]
                
        # Check database
        self._stats['db_queries'] += 1
        
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute(
                    "SELECT created_at FROM signals WHERE signal_key = ? AND expires_at > ?",
                    (signal_key, current_time)
                )
                
                result = cursor.fetchone()
                
                if result:
                    # Found duplicate in database, add to cache
                    self._cache[signal_key] = result[0]
                    self._stats['duplicates_filtered'] += 1
                    return True
                    
        except Exception as e:
            logger.error(f"Database error checking duplicate: {e}")
            # If database fails, allow signal through to avoid blocking
            return False
            
        return False
        
    def record_signal(self, signal: Signal) -> None:
        """
        Record a new signal
        
        Args:
            signal: Signal to record
        """
        signal_key = signal.signal_key
        current_time = time.time()
        expires_at = current_time + (self.expiry_hours * 3600)
        
        try:
            # Store in database
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO signals 
                    (signal_key, symbol, timeframe, direction, bar_open_time, 
                     entry_price, stop_loss, confidence, created_at, expires_at, signal_data)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    signal_key,
                    signal.symbol,
                    signal.timeframe,
                    signal.direction.value,
                    signal.bar_open_time.isoformat(),
                    signal.entry_price,
                    signal.stop_loss,
                    signal.confidence,
                    current_time,
                    expires_at,
                    signal.json()
                ))
                
                conn.commit()
                
            # Add to cache
            self._cache[signal_key] = current_time
            
            # Limit cache size
            if len(self._cache) > self._cache_size_limit:
                self._trim_cache()
                
            logger.debug(f"Recorded signal: {signal_key}")
            
        except Exception as e:
            logger.error(f"Failed to record signal: {e}")
            
    def _trim_cache(self) -> None:
        """Trim cache to size limit by removing oldest entries"""
        if len(self._cache) <= self._cache_size_limit:
            return
            
        # Sort by timestamp and keep newest entries
        sorted_items = sorted(self._cache.items(), key=lambda x: x[1], reverse=True)
        keep_items = sorted_items[:self._cache_size_limit // 2]  # Keep half
        
        self._cache = dict(keep_items)
        logger.debug(f"Trimmed cache to {len(self._cache)} entries")
        
    def cleanup_expired(self) -> int:
        """
        Clean up expired signals from database
        
        Returns:
            Number of signals cleaned up
        """
        current_time = time.time()
        
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute(
                    "DELETE FROM signals WHERE expires_at < ?",
                    (current_time,)
                )
                
                deleted_count = cursor.rowcount
                conn.commit()
                
            # Clean up cache as well
            expired_keys = [
                key for key, timestamp in self._cache.items()
                if current_time - timestamp >= (self.expiry_hours * 3600)
            ]
            
            for key in expired_keys:
                del self._cache[key]
                
            logger.info(f"Cleaned up {deleted_count} expired signals from database, {len(expired_keys)} from cache")
            return deleted_count
            
        except Exception as e:
            logger.error(f"Failed to cleanup expired signals: {e}")
            return 0
            
    def get_recent_signals(
        self,
        hours: int = 24,
        symbol: Optional[str] = None,
        timeframe: Optional[str] = None
    ) -> list:
        """
        Get recent signals from database
        
        Args:
            hours: Hours to look back
            symbol: Filter by symbol
            timeframe: Filter by timeframe
            
        Returns:
            List of recent signals
        """
        cutoff_time = time.time() - (hours * 3600)
        
        try:
            with sqlite3.connect(self.db_path) as conn:
                query = "SELECT signal_data FROM signals WHERE created_at > ?"
                params = [cutoff_time]
                
                if symbol:
                    query += " AND symbol = ?"
                    params.append(symbol)
                    
                if timeframe:
                    query += " AND timeframe = ?"
                    params.append(timeframe)
                    
                query += " ORDER BY created_at DESC"
                
                cursor = conn.execute(query, params)
                results = cursor.fetchall()
                
                signals = []
                for row in results:
                    try:
                        signal_data = json.loads(row[0])
                        signal = Signal.parse_obj(signal_data)
                        signals.append(signal)
                    except Exception as e:
                        logger.warning(f"Failed to parse signal data: {e}")
                        
                return signals
                
        except Exception as e:
            logger.error(f"Failed to get recent signals: {e}")
            return []
            
    def get_stats(self) -> Dict[str, Any]:
        """Get deduplication statistics"""
        stats = self._stats.copy()
        
        # Add database statistics
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute("SELECT COUNT(*) FROM signals")
                stats['db_total_signals'] = cursor.fetchone()[0]
                
                current_time = time.time()
                cursor = conn.execute(
                    "SELECT COUNT(*) FROM signals WHERE expires_at > ?",
                    (current_time,)
                )
                stats['db_active_signals'] = cursor.fetchone()[0]
                
        except Exception as e:
            logger.error(f"Failed to get database stats: {e}")
            stats['db_total_signals'] = 0
            stats['db_active_signals'] = 0
            
        # Add cache statistics
        stats['cache_size'] = len(self._cache)
        stats['cache_limit'] = self._cache_size_limit
        
        # Calculate rates
        if stats['total_signals'] > 0:
            stats['duplicate_rate'] = (stats['duplicates_filtered'] / stats['total_signals']) * 100
            stats['cache_hit_rate'] = (stats['cache_hits'] / stats['total_signals']) * 100
        else:
            stats['duplicate_rate'] = 0.0
            stats['cache_hit_rate'] = 0.0
            
        return stats
        
    def reset_stats(self) -> None:
        """Reset statistics counters"""
        self._stats = {
            'total_signals': 0,
            'duplicates_filtered': 0,
            'cache_hits': 0,
            'db_queries': 0
        }
        
    def clear_all(self) -> None:
        """Clear all signals from database and cache"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("DELETE FROM signals")
                conn.commit()
                
            self._cache.clear()
            self.reset_stats()
            
            logger.info("Cleared all signals from deduplication system")
            
        except Exception as e:
            logger.error(f"Failed to clear all signals: {e}")
            
    def get_signal_history(
        self,
        symbol: str,
        timeframe: str,
        days: int = 7
    ) -> Dict[str, Any]:
        """
        Get signal history for a specific symbol and timeframe
        
        Args:
            symbol: Trading symbol
            timeframe: Timeframe
            days: Days to look back
            
        Returns:
            Dictionary with signal history analysis
        """
        cutoff_time = time.time() - (days * 24 * 3600)
        
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute("""
                    SELECT direction, confidence, created_at, signal_data
                    FROM signals 
                    WHERE symbol = ? AND timeframe = ? AND created_at > ?
                    ORDER BY created_at DESC
                """, (symbol, timeframe, cutoff_time))
                
                results = cursor.fetchall()
                
                if not results:
                    return {
                        'symbol': symbol,
                        'timeframe': timeframe,
                        'days': days,
                        'total_signals': 0,
                        'long_signals': 0,
                        'short_signals': 0,
                        'avg_confidence': 0.0,
                        'signals_per_day': 0.0
                    }
                    
                # Analyze results
                total_signals = len(results)
                long_signals = sum(1 for row in results if row[0] == 'LONG')
                short_signals = sum(1 for row in results if row[0] == 'SHORT')
                avg_confidence = sum(row[1] for row in results) / total_signals
                signals_per_day = total_signals / days
                
                return {
                    'symbol': symbol,
                    'timeframe': timeframe,
                    'days': days,
                    'total_signals': total_signals,
                    'long_signals': long_signals,
                    'short_signals': short_signals,
                    'avg_confidence': avg_confidence,
                    'signals_per_day': signals_per_day,
                    'long_percentage': (long_signals / total_signals) * 100,
                    'short_percentage': (short_signals / total_signals) * 100
                }
                
        except Exception as e:
            logger.error(f"Failed to get signal history: {e}")
            return {
                'symbol': symbol,
                'timeframe': timeframe,
                'days': days,
                'error': str(e)
            }

