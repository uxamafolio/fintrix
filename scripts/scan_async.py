#!/usr/bin/env python3
"""Async signal scanning script"""

import asyncio
import logging
import argparse
import sys
import signal
from datetime import datetime, timezone
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.settings import get_settings
from src.scanner.runner import AsyncScanner

logger = logging.getLogger(__name__)


class ScannerManager:
    """Manages the async scanner with graceful shutdown"""
    
    def __init__(self):
        self.scanner = None
        self.running = False
        self.shutdown_event = asyncio.Event()
        
    async def start_scanner(self, args):
        """Start the scanner with given arguments"""
        settings = get_settings()
        
        # Override settings with command line arguments
        if args.symbols:
            settings.scanner_symbols = [s.strip() for s in args.symbols.split(',')]
        if args.timeframes:
            settings.scanner_timeframes = [tf.strip() for tf in args.timeframes.split(',')]
        if args.interval:
            settings.scanner_interval = args.interval
            
        logger.info(f"Starting scanner with symbols: {settings.scanner_symbols}")
        logger.info(f"Timeframes: {settings.scanner_timeframes}")
        logger.info(f"Interval: {settings.scanner_interval}s")
        
        # Initialize scanner
        self.scanner = AsyncScanner(settings)
        
        try:
            async with self.scanner:
                if args.test:
                    # Test connections only
                    await self.test_connections()
                elif args.once:
                    # Run single scan
                    await self.run_single_scan()
                else:
                    # Run continuous scanning
                    await self.run_continuous_scanning(args)
                    
        except Exception as e:
            logger.error(f"Scanner failed: {e}")
            raise
            
    async def test_connections(self):
        """Test all connections"""
        logger.info("Testing connections...")
        
        results = await self.scanner.test_connections()
        
        print("\n" + "="*50)
        print("           CONNECTION TEST RESULTS")
        print("="*50)
        
        all_good = True
        for service, connected in results.items():
            status = "✅ Connected" if connected else "❌ Failed"
            print(f"{service.upper():15} {status}")
            if not connected:
                all_good = False
                
        print("="*50)
        
        if all_good:
            print("🟢 All connections successful!")
            logger.info("All connection tests passed")
        else:
            print("🔴 Some connections failed!")
            logger.error("Some connection tests failed")
            
    async def run_single_scan(self):
        """Run a single scan"""
        logger.info("Running single scan...")
        
        signals = await self.scanner.run_single_scan()
        
        print(f"\n📊 Scan completed: {len(signals)} signals generated")
        
        for signal in signals:
            print(f"  🎯 {signal.symbol} {signal.timeframe} {signal.direction.value} @ {signal.entry_price}")
            
    async def run_continuous_scanning(self, args):
        """Run continuous scanning"""
        self.running = True
        
        # Setup signal handlers for graceful shutdown
        for sig in [signal.SIGTERM, signal.SIGINT]:
            signal.signal(sig, self.signal_handler)
            
        logger.info("Starting continuous scanning...")
        logger.info("Press Ctrl+C to stop")
        
        try:
            # Send startup notification
            if self.scanner.telegram_bot:
                await self.scanner.telegram_bot.send_startup_message()
                
            # Run scanner with shutdown event
            scanner_task = asyncio.create_task(
                self.scanner.run_continuous(args.sleep)
            )
            
            # Wait for shutdown signal or scanner completion
            done, pending = await asyncio.wait(
                [scanner_task, asyncio.create_task(self.shutdown_event.wait())],
                return_when=asyncio.FIRST_COMPLETED
            )
            
            # Cancel remaining tasks
            for task in pending:
                task.cancel()
                
            # Wait for cancellation to complete
            await asyncio.gather(*pending, return_exceptions=True)
            
        except asyncio.CancelledError:
            logger.info("Scanner cancelled")
        finally:
            # Send shutdown notification
            if self.scanner and self.scanner.telegram_bot:
                try:
                    await self.scanner.telegram_bot.send_shutdown_message()
                except Exception as e:
                    logger.error(f"Failed to send shutdown message: {e}")
                    
            self.running = False
            logger.info("Scanner stopped")
            
    def signal_handler(self, signum, frame):
        """Handle shutdown signals"""
        logger.info(f"Received signal {signum}, initiating shutdown...")
        self.shutdown_event.set()
        
    async def get_status(self):
        """Get and display scanner status"""
        if not self.scanner:
            print("Scanner not running")
            return
            
        status = self.scanner.get_status()
        
        print("\n" + "="*50)
        print("              SCANNER STATUS")
        print("="*50)
        print(f"Running:          {'Yes' if status['running'] else 'No'}")
        print(f"Scans Completed:  {status['scan_count']}")
        print(f"Symbols:          {len(status['symbols'])} ({', '.join(status['symbols'][:3])}...)")
        print(f"Timeframes:       {len(status['timeframes'])} ({', '.join(status['timeframes'])})")
        
        print("\nConnections:")
        for service, connected in status['connections'].items():
            status_icon = "✅" if connected else "❌"
            print(f"  {service:12} {status_icon}")
            
        print(f"\nDeduplication:")
        dedup_stats = status['dedup_stats']
        print(f"  Total Signals:   {dedup_stats.get('total_signals', 0)}")
        print(f"  Duplicates:      {dedup_stats.get('duplicates_filtered', 0)}")
        print(f"  Duplicate Rate:  {dedup_stats.get('duplicate_rate', 0):.1f}%")
        
        print(f"\nRisk Management:")
        risk_stats = status['risk_stats']
        print(f"  Signals Checked: {risk_stats.get('signals_checked', 0)}")
        print(f"  Rejected:        {risk_stats.get('signals_rejected', 0)}")
        print(f"  Acceptance Rate: {risk_stats.get('acceptance_rate', 0):.1f}%")
        
        print("="*50)


async def main_async(args):
    """Main async function"""
    manager = ScannerManager()
    
    try:
        await manager.start_scanner(args)
    except KeyboardInterrupt:
        logger.info("Scanner interrupted by user")
    except Exception as e:
        logger.error(f"Scanner error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Async signal scanner for Fintrix AI")
    
    # Scanner configuration
    parser.add_argument("--symbols", type=str,
                       help="Comma-separated list of symbols to scan")
    parser.add_argument("--tfs", "--timeframes", dest="timeframes", type=str,
                       help="Comma-separated list of timeframes")
    parser.add_argument("--interval", type=int,
                       help="Scan interval in seconds")
    
    # Run modes
    parser.add_argument("--once", action="store_true",
                       help="Run single scan and exit")
    parser.add_argument("--loop", action="store_true",
                       help="Run continuous scanning (default)")
    parser.add_argument("--sleep", type=int, default=300,
                       help="Sleep interval between scans (seconds)")
    parser.add_argument("--test", action="store_true",
                       help="Test connections only")
    parser.add_argument("--status", action="store_true",
                       help="Show scanner status")
    
    # Logging
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Verbose logging")
    parser.add_argument("--quiet", "-q", action="store_true",
                       help="Quiet mode (errors only)")
    
    args = parser.parse_args()
    
    # Setup logging
    if args.quiet:
        logging.basicConfig(level=logging.ERROR)
    elif args.verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)
        
    # Default to loop mode if no specific mode specified
    if not any([args.once, args.test, args.status]):
        args.loop = True
        
    logger.info("Fintrix AI Scanner starting...")
    
    # Run scanner
    try:
        asyncio.run(main_async(args))
    except KeyboardInterrupt:
        logger.info("Scanner stopped by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Scanner failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
